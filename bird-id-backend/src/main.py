# src/main.py
from __future__ import annotations

import io
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
from fastapi import Body, FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, HttpUrl

from .config import settings
from .exif_utils import exif_gps
from .firebase_client import init_firebase  # should return (BUCKET, DB) or (None, None)
from .llm_client import build_info_card
from .model_loader import BirdModel
from .predictor import Predictor
from .schemas import (
    GeoPoint,
    IdentifyFromStorageRequest,
    IdentifyResponse,
)
from .supabase_client import (
    init_supabase,
    storage_download_bytes,
    storage_signed_url,
    storage_public_url,
    db_insert_prediction,
)

# ----------------------------------------------------------------------------- 
# App & CORS (önce app, sonra decorator kullanan endpointler!)
# -----------------------------------------------------------------------------
app = FastAPI(title=settings.app_name)

_allow_origins = [o.strip() for o in os.getenv("ALLOW_ORIGINS", "*").split(",")]

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "*"   # tüm originlere izin ver, test için
]
app.add_middleware(
       CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------------------------------- 
# Globals
# -----------------------------------------------------------------------------
MODEL: Optional[BirdModel] = None
PRED: Optional[Predictor] = None
BUCKET = None
DB = None
SUPA = None

# ----------------------------------------------------------------------------- 
# Helpers
# -----------------------------------------------------------------------------
def _tmp_path_for(img_id: str) -> Path:
    td = Path(tempfile.gettempdir())
    td.mkdir(parents=True, exist_ok=True)
    return td / f"{img_id}.jpg"


def _exif_from_bytes(raw: bytes) -> tuple[Optional[float], Optional[float], Optional[str], str]:
    """
    EXIF okuyucun path bekliyorsa: bytes -> geçici dosya -> exif_gps(path)
    exif_gps: str -> (lat, lon, ts_iso, src)
    """
    img_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    p = _tmp_path_for(f"exif_{img_id}")
    try:
        # Önce ham yazmayı dene; olmazsa yeniden encode et
        try:
            p.write_bytes(raw)
        except Exception:
            Image.open(io.BytesIO(raw)).convert("RGB").save(p, format="JPEG", quality=92)
        return exif_gps(str(p))
    finally:
        try:
            p.unlink()
        except Exception:
            pass


def _signed_url(blob, minutes: int = 60) -> Optional[str]:
    try:
        return blob.generate_signed_url(
            expiration=datetime.now(timezone.utc) + timedelta(minutes=minutes),
            method="GET",
            version="v4",
            content_type=getattr(blob, "content_type", None),
        )
    except Exception as e:
        print(f"[signed_url] skip: {e}")
        return None


def _fallback_info(species: str) -> dict:
    return {
        "common_name": species,
        "scientific_name": "N/A",
        "description": "LLM kapalı veya ulaşılamadı.",
        "habitat": "N/A",
        "diet": "N/A",
        "conservation_status": "N/A",
        "fun_fact": "—",
        "sources": [],
    }


def _ensure_size_and_type(raw: bytes, content_type: str | None):
    max_mb = float(getattr(settings, "max_image_mb", 15))
    if (len(raw) / (1024 * 1024)) > max_mb:
        raise HTTPException(413, detail="Image too large")
    if content_type:
        ok_types = ("image/jpeg", "image/jpg", "image/png", "image/webp")
        if not any(content_type.startswith(x) for x in ok_types):
            raise HTTPException(415, detail="Unsupported image type")


# ----------------------------------------------------------------------------- 
# Startup / Health
# -----------------------------------------------------------------------------
@app.on_event("startup")
async def _startup():
    global MODEL, PRED, SUPA, BUCKET, DB

    # Model yükle
    MODEL = BirdModel(settings.model_ckpt, settings.classes_file, settings.device)
    PRED = Predictor(MODEL, settings.topk)

    # Firebase (opsiyonel, yakında kaldırılabilir)
    try:
        BUCKET, DB = init_firebase()
    except Exception as e:
        print(f"[firebase:init] skip: {e}")
        BUCKET, DB = None, None

    # Supabase (aktif)
    try:
        SUPA = init_supabase()  # None olabilir
        print("[supabase:init] done")
    except Exception as e:
        print(f"[supabase:init] skip: {e}")
        SUPA = None


@app.get(f"{settings.api_prefix}/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": PRED is not None,
        "supabase": {"enabled": SUPA is not None, "bucket": settings.supabase_bucket},
    }


@app.get(f"{settings.api_prefix}/selftest")
async def selftest(url: str):
    """
    Teşhis amaçlı: URL'den resmi indirir, içerik-tip ve boyutu kontrol eder,
    model sınıf sayısı ve logits uzunluğunu döndürür, top-1 tahmini gösterir.
    """
    info = {}
    try:
        # 1) model durumu
        info["model_loaded"] = PRED is not None
        info["num_classes"] = len(MODEL.classes) if MODEL else None

        # 2) resmi indir
        headers = {"User-Agent": "Mozilla/5.0"}
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(url, headers=headers)
        info["http_status"] = r.status_code
        info["content_type"] = r.headers.get("Content-Type", "")
        info["image_bytes_mb"] = round(len(r.content) / (1024 * 1024), 3)

        # 3) tip/boyut kontrol
        _ensure_size_and_type(r.content, info["content_type"])

        # 4) PIL aç
        pil = Image.open(io.BytesIO(r.content)).convert("RGB")

        # 5) logits & top-1
        logits = MODEL.predict_logits(pil)  # ham logits
        info["logits_len"] = len(logits)
        best, items = PRED.run(pil)
        info["top1"] = {"label": best[0], "prob": best[1], "class_id": best[2]}
        info["topk_count"] = len(items)

        # 6) EXIF kısa not
        lat, lon, ts_iso, src = _exif_from_bytes(r.content)
        info["exif"] = {"lat": lat, "lon": lon, "src": src, "ts": ts_iso}

        return info
    except Exception as e:
        # Hatanın kısa özetini dön
        info["error"] = str(e)
        return info


# ----------------------------------------------------------------------------- 
# Request models for identify-url
# -----------------------------------------------------------------------------
class Location(BaseModel):
    lat: float
    lon: float


class IdentifyURLRequest(BaseModel):
    image_url: HttpUrl = Field(
        ...,
        description="İndirilecek görselin (Firebase download veya direkt) URL'si",
    )
    location: Optional[Location] = None  # kullanıcı elle konum verdiyse


# ----------------------------------------------------------------------------- 
# /identify (multipart: dosya)
# -----------------------------------------------------------------------------
@app.post(f"{settings.api_prefix}/identify", response_model=IdentifyResponse)
async def identify_file(image: UploadFile = File(...)):
    # 1) Oku + tip/boyut kontrol
    raw = await image.read()
    _ensure_size_and_type(raw, image.content_type or "")

    # 2) PIL
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image")

    # 3) EXIF
    lat, lon, ts_iso, src = _exif_from_bytes(raw)

    # 4) Model
    if PRED is None:
        raise HTTPException(500, detail="Model not loaded")
    best, _items = PRED.run(pil)
    bird_name, confidence, class_id = best

    # 5) LLM
    try:
        llm_info = await build_info_card(bird_name)
    except Exception as e:
        print(f"[llm] skip: {e}")
        llm_info = _fallback_info(bird_name)

    # 6) Firestore (opsiyonel)
    saved_id = None
    img_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    try:
        if DB is not None:
            DB.collection(os.getenv("FIREBASE_COLLECTION", "predictions")).document(
                img_id
            ).set(
                {
                    "image_id": img_id,
                    "image_url": None,
                    "species_id": int(class_id),
                    "species_name": bird_name,
                    "confidence": float(confidence),
                    "geo": {
                        "lat": lat,
                        "lon": lon,
                        "source": src or "none",
                        "timestamp_utc": ts_iso,
                    },
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            saved_id = img_id
    except Exception as e:
        print(f"[firestore] skip: {e}")

    # 7) Response
    loc_obj = (
        GeoPoint(
            lat=lat,
            lon=lon,
            source=src or "none",
            timestamp_utc=ts_iso,
        )
        if (lat is not None and lon is not None)
        else None
    )
    return IdentifyResponse(
        image_url=None,
        bird_name=bird_name,
        confidence=float(confidence),
        location=loc_obj,
        llm_info=llm_info,
        saved_id=saved_id,
    )


# ----------------------------------------------------------------------------- 
# /identify-url (JSON: URL'den indir)
# -----------------------------------------------------------------------------
@app.post(f"{settings.api_prefix}/identify-url", response_model=IdentifyResponse)
async def identify_url(req: IdentifyURLRequest = Body(...)):
    # 1) URL'den indir
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(str(req.image_url), headers=headers)
    except httpx.RequestError as e:
        raise HTTPException(400, detail=f"Failed to fetch image: {e!s}")

    if r.status_code != 200:
        raise HTTPException(400, detail=f"Failed to fetch image: HTTP {r.status_code}")

    ctype = r.headers.get("Content-Type", "")
    raw = r.content
    _ensure_size_and_type(raw, ctype)

    # 2) PIL + EXIF
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, detail="Invalid image")

    lat, lon, ts_iso, src = _exif_from_bytes(raw)

    # 3) Model
    if PRED is None:
        raise HTTPException(500, detail="Model not loaded")
    best, _items = PRED.run(pil)
    bird_name, confidence, class_id = best

    # 4) LLM
    try:
        llm_info = await build_info_card(bird_name)
    except Exception as e:
        print(f"[llm] skip: {e}")
        llm_info = _fallback_info(bird_name)

    # 5) Firestore (opsiyonel)
    saved_id = None
    img_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    try:
        # kullanıcı location verdiyse öncelik ver; yoksa EXIF
        if req.location is not None:
            loc_lat, loc_lon, loc_src = req.location.lat, req.location.lon, "user"
        else:
            loc_lat, loc_lon, loc_src = lat, lon, (src or "none")

        if DB is not None:
            DB.collection(os.getenv("FIREBASE_COLLECTION", "predictions")).document(
                img_id
            ).set(
                {
                    "image_id": img_id,
                    "image_url": str(req.image_url),
                    "species_id": int(class_id),
                    "species_name": bird_name,
                    "confidence": float(confidence),
                    "geo": {
                        "lat": loc_lat,
                        "lon": loc_lon,
                        "source": loc_src,
                        "timestamp_utc": ts_iso,
                    },
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            saved_id = img_id
    except Exception as e:
        print(f"[firestore] skip: {e}")

    # 6) Response
    location = None
    if (lat is not None and lon is not None) or (req.location is not None):
        location = GeoPoint(
            lat=(req.location.lat if req.location else lat),
            lon=(req.location.lon if req.location else lon),
            source=("user" if req.location else (src or "none")),
            timestamp_utc=ts_iso,
        )

    return IdentifyResponse(
        image_url=str(req.image_url),
        bird_name=bird_name,
        confidence=float(confidence),
        location=location,
        llm_info=llm_info,
        saved_id=saved_id,
    )


# ----------------------------------------------------------------------------- 
# /identify-storage (Firebase / Supabase Storage path)
# -----------------------------------------------------------------------------
@app.post(f"{settings.api_prefix}/identify-storage", response_model=IdentifyResponse)
async def identify_from_storage(req: IdentifyFromStorageRequest = Body(...)):
    if SUPA is None:
        raise HTTPException(503, "Supabase not initialized")

    # 1) Storage’tan indir
    try:
        raw = storage_download_bytes(SUPA, req.storage_path)  # bytes
    except Exception:
        raise HTTPException(404, f"Not found in storage: {req.storage_path}")

    _ensure_size_and_type(raw, None)  # content-type yoksa sadece boyut kontrolü

    # 2) PIL
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Invalid image")

    # 3) EXIF
    lat, lon, ts_iso, src = _exif_from_bytes(raw)

    # 4) Model
    if PRED is None:
        raise HTTPException(500, "Model not loaded")
    best, _items = PRED.run(pil)
    bird_name, confidence, class_id = best

    # 5) LLM
    try:
        llm_info = await build_info_card(bird_name)
    except Exception as e:
        print(f"[llm] skip: {e}")
        llm_info = _fallback_info(bird_name)

    # 6) Public veya signed URL
    image_url = None
    try:
        # Public bucket ise:
        image_url = storage_public_url(SUPA, req.storage_path)
        # Private ise signed URL:
        if not image_url or "signed" not in image_url:
            ttl = int(os.getenv("SUPABASE_URL_TTL_SEC", settings.supabase_url_ttl_sec))
            signed = storage_signed_url(SUPA, req.storage_path, ttl)
            if signed:
                image_url = signed
    except Exception as e:
        print(f"[supabase:url] skip: {e}")

    # 7) DB insert
    saved_id = None
    try:
        geo = {
            "lat": req.location.lat if req.location else lat,
            "lon": req.location.lon if req.location else lon,
            "source": "user" if req.location else (src or "none"),
            "timestamp_utc": ts_iso,
        }
        row = {
            "image_path": req.storage_path,
            "image_url": image_url,
            "species_name": bird_name,
            "species_id": int(class_id),
            "confidence": float(confidence),
            "geo": geo,
            "llm_info": llm_info,
        }
        if SUPA:
            saved_id = db_insert_prediction(SUPA, row)
    except Exception as e:
        print(f"[supabase:db] skip: {e}")

    # 8) Response
    location = (
        GeoPoint(
            lat=geo["lat"],
            lon=geo["lon"],
            source=geo["source"],
            timestamp_utc=geo["timestamp_utc"],
        )
        if (geo.get("lat") is not None and geo.get("lon") is not None)
        else None
    )

    return IdentifyResponse(
        image_url=image_url,
        bird_name=bird_name,
        confidence=float(confidence),
        location=location,
        llm_info=llm_info,
        saved_id=saved_id,
        storage_path=req.storage_path,
    )


# -------------------------------------------------------------------------- 
# Test endpoint for Gemini / LLM
# --------------------------------------------------------------------------
@app.get(f"{settings.api_prefix}/llm-probe")
async def llm_probe(q: str = Query(..., description="species name")):
    """
    LLM bağlantısını hızlı test eder.
    """
    try:
        card = await build_info_card(q)
        return {
            "provider": os.getenv("LLM_PROVIDER", "openrouter"),
            "ok": True,
            "sample": card,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
