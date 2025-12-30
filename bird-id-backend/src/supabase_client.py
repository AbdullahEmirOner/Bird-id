# src/supabase_client.py
from supabase import create_client, Client
from typing import Optional, Dict, Any
from .config import settings

def init_supabase() -> Optional[Client]:
    """Supabase istemcisini başlatır."""
    if not settings.supabase_url or not settings.supabase_key:
        print("[supabase:init] missing credentials")
        return None
    try:
        client: Client = create_client(settings.supabase_url, settings.supabase_key)
        print("[supabase:init] ok")
        return client
    except Exception as e:
        print(f"[supabase:init] failed: {e}")
        return None

# ──────────────────────────────────────────────
# STORAGE işlemleri
# ──────────────────────────────────────────────
def storage_download_bytes(client: Client, path: str) -> bytes:
    """Bir dosyayı storage'dan indirir."""
    res = client.storage.from_(settings.supabase_bucket).download(path)
    return res

def storage_public_url(client: Client, path: str) -> str:
    """Public bucket için direkt URL döndürür."""
    return client.storage.from_(settings.supabase_bucket).get_public_url(path)

def storage_signed_url(client: Client, path: str, ttl_sec: int = 3600) -> Optional[str]:
    """Private bucket için signed URL döndürür."""
    try:
        res = client.storage.from_(settings.supabase_bucket).create_signed_url(path, ttl_sec)
        return res.get("signedURL") or res.get("signed_url")
    except Exception as e:
        print(f"[supabase:signed_url] failed: {e}")
        return None

# ──────────────────────────────────────────────
# VERİTABANI işlemleri
# ──────────────────────────────────────────────
def db_insert_prediction(client: Client, row: Dict[str, Any]) -> Optional[str]:
    """Yeni bir prediction kaydı ekler."""
    try:
        res = client.table("predictions").insert(row).execute()
        if res.data:
            return str(res.data[0].get("id"))
    except Exception as e:
        print(f"[supabase:insert] failed: {e}")
    return None
