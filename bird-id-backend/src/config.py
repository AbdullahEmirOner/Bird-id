# src/config.py
import os
from dotenv import load_dotenv
from pydantic import BaseModel

# .env dosyasını yükle
load_dotenv()

class Settings(BaseModel):
    # Genel
    app_name: str = "bird-id-backend"
    api_prefix: str = "/api/v1"

    # Model ayarları
    model_ckpt: str = os.getenv("MODEL_CKPT", "./data/models/cub_resnet50_best.pt")
    classes_file: str = os.getenv("CLASSES_FILE", "./data/CUB_200_2011/classes.txt")
    device: str = os.getenv("DEVICE", "cpu")
    max_image_mb: int = int(os.getenv("MAX_IMAGE_MB", "20"))
    topk: int = int(os.getenv("TOPK", "5"))

    # LLM
    llm_api_url: str = os.getenv("LLM_API_URL", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "")
    llm_timeout_s: int = int(os.getenv("LLM_TIMEOUT_S", "20"))

    # Supabase
    supabase_url: str = os.getenv("SUPABASE_URL", "")
    supabase_key: str = os.getenv("SUPABASE_KEY", "")
    supabase_bucket: str = os.getenv("SUPABASE_BUCKET", "")
    supabase_url_ttl_sec: int = int(os.getenv("SUPABASE_URL_TTL_SEC", "3600"))

    # CORS
    allow_origins: str = os.getenv("ALLOW_ORIGINS", "*")

    def warn_if_incomplete(self):
        if not self.supabase_url or not self.supabase_key:
            print("[warn] Supabase credentials not configured — storage/DB disabled.")

settings = Settings()
settings.warn_if_incomplete()
