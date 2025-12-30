# src/schemas.py
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, HttpUrl

class GeoPoint(BaseModel):
    lat: Optional[float] = None
    lon: Optional[float] = None
    source: str = Field("none", description="none | exif | user")
    timestamp_utc: Optional[str] = None

class ProbItem(BaseModel):
    label: str
    score: float

class InfoCard(BaseModel):
    common_name: str
    scientific_name: str
    description: str
    habitat: str
    diet: str
    conservation_status: str
    fun_fact: str
    sources: List[str] = Field(default_factory=list)

class PredictResponse(BaseModel):
    image_id: str
    species_id: int
    species_name: str
    confidence: float
    topk: List[ProbItem]
    geo: GeoPoint
    info_card: InfoCard

class HealthResponse(BaseModel):
    status: str = Field("ok", description="Service status (ok/error)")

# === Requests ===
class IdentifyFromStorageRequest(BaseModel):
    storage_path: str = Field(..., description="Firebase Storage path, e.g. 'uploads/abc123.jpg'")

# === Responses ===
class IdentifyResponse(BaseModel):
    image_url: Optional[HttpUrl] = None
    bird_name: str
    confidence: float
    location: Optional[GeoPoint] = None
    llm_info: Optional[Dict[str, Any]] = None
    saved_id: Optional[str] = None
    storage_path: Optional[str] = None
class IdentifyFromStorageRequest(BaseModel):
    storage_path: str
    # opsiyonel el ile konum
    location: Optional[GeoPoint] = None
