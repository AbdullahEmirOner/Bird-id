# src/firebase_client.py
import os
import json
from typing import Tuple, Optional

from firebase_admin import credentials, initialize_app, storage, get_app
from google.cloud import firestore


def _load_credentials():
    """
    Credential'ı ya dosya yolundan ya da inline JSON'dan yükler.
    İkisi de yoksa None döner.
    """
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    cred_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()

    if cred_path:
        try:
            return credentials.Certificate(cred_path)
        except Exception as e:
            print(f"[firebase] invalid GOOGLE_APPLICATION_CREDENTIALS path: {e}")
            return None

    if cred_json:
        try:
            obj = json.loads(cred_json)
            return credentials.Certificate(obj)
        except Exception as e:
            print(f"[firebase] invalid FIREBASE_SERVICE_ACCOUNT_JSON: {e}")
            return None

    print("[firebase] no credentials provided; Firebase disabled")
    return None


def init_firebase() -> Tuple[Optional[object], Optional[firestore.Client]]:
    """
    Firebase Storage bucket ve Firestore client'ı başlatır.
    Kimlik bilgisi eksik veya hatalıysa bile process çökmez — (None, None) döner.
    Birden fazla çağrıda güvenle çalışır.
    """
    bucket_name = os.getenv("FIREBASE_BUCKET", "").strip()
    project_id = os.getenv("FIREBASE_PROJECT_ID", "").strip()  # opsiyonel ama faydalı
    cred = _load_credentials()

    if cred is None:
        # Hem Storage hem DB devre dışı
        return None, None

    # App init/idempotent
    try:
        app = get_app()
    except ValueError:
        try:
            options = {}
            if bucket_name:
                options["storageBucket"] = bucket_name
            if project_id:
                options["projectId"] = project_id  # bazı ortamlar için gerekli olabilir
            app = initialize_app(cred, options or None)
        except Exception as e:
            print(f"[firebase] initialize_app failed: {e}")
            return None, None

    # Bucket (opsiyonel)
    bucket = None
    if bucket_name:
        try:
            bucket = storage.bucket(app=app)
        except Exception as e:
            print(f"[firebase] storage.bucket init failed: {e}")
            bucket = None
    else:
        print("[firebase] FIREBASE_BUCKET not set — Storage disabled")

    # Firestore (opsiyonel)
    db = None
    try:
        # google-cloud-firestore, ADC ile çalışır (GOOGLE_APPLICATION_CREDENTIALS veya initialize_app)
        # project_id verilmişse kullanır; yoksa cred'den çıkarır.
        db = firestore.Client(project=project_id or None)
    except Exception as e:
        print(f"[firebase] firestore client init failed: {e}")
        db = None

    return bucket, db
