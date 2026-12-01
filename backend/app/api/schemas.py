"""
Pydantic Schemas for API requests and responses.
"""
from typing import Dict, List, Optional
from pydantic import BaseModel


class CategoryInfo(BaseModel):
    id: str
    display_name: str
    type: str  # "texture" or "object"
    default_img_size: int
    channels: int
    scoring_mode: Optional[str] = None
    calibrated_threshold: Optional[float] = None


class CategoriesResponse(BaseModel):
    total: int
    textures: List[CategoryInfo]
    objects: List[CategoryInfo]
    categories: List[CategoryInfo]


class ModelInfo(BaseModel):
    id: str
    name: str
    description: str
    artifact_extension: str


class ArtifactStatus(BaseModel):
    has_artifact: bool
    artifact_path: Optional[str] = None
    is_loaded: bool
    status: str
    expected_artifact_location: str


class SystemStatusResponse(BaseModel):
    status: str
    device: str
    models: Dict[str, Dict[str, ArtifactStatus]]


class InspectionResponse(BaseModel):
    id: Optional[str] = None
    timestamp: Optional[str] = None
    filename: Optional[str] = None
    category: str
    model_type: str
    anomaly_score: float
    threshold: float
    is_defective: bool
    prediction: str = "normal"
    heatmap_base64: Optional[str] = None
    overlay_base64: Optional[str] = None
    status: str = "success"
    scoring_mode: Optional[str] = None
    policy: Optional[str] = None
    inference_time_ms: Optional[float] = None


class InspectionHistoryResponse(BaseModel):
    total: int
    items: List[InspectionResponse]


class CategoryStatItem(BaseModel):
    category: str
    total: int
    defective: int
    normal: int


class StatsResponse(BaseModel):
    total_inspections: int
    defective_count: int
    normal_count: int
    defect_rate_pct: float
    avg_inference_time_ms: float
    loaded_categories: int
    total_categories: int
    device: str
    by_category: List[CategoryStatItem]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    category: Optional[str] = None
    model_type: Optional[str] = None
    expected_artifact_path: Optional[str] = None
