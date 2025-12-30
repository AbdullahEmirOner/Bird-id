# tests/test_health.py

from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_health():
    """Sunucunun sağlık endpoint'ini test eder."""
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
