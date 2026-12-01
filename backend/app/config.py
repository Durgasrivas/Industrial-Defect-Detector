"""
Backend configuration settings with optional .env override support.
"""
import os
from pathlib import Path
from typing import List
from pydantic import BaseModel
from dotenv import load_dotenv
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

# Load environment variables from project root .env if present
load_dotenv(PROJECT_ROOT / ".env")


def _parse_cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    if raw.strip():
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


class Settings(BaseModel):
    PROJECT_NAME: str = os.getenv("PROJECT_NAME", "Industrial Surface Defect Detector")
    API_V1_PREFIX: str = os.getenv("API_V1_PREFIX", "/api")
    WEIGHTS_DIR: Path = Path(os.getenv("WEIGHTS_DIR", str(BASE_DIR / "weights")))
    FEATURE_EXTRACTOR_PATH: Path = Path(
        os.getenv("FEATURE_EXTRACTOR_PATH", str(BASE_DIR / "weights" / "feature_extractor.pth"))
    )
    MEMORY_BANKS_PATH: Path = Path(
        os.getenv("MEMORY_BANKS_PATH", str(BASE_DIR / "weights" / "memory_banks.pth"))
    )
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data" / "mvtec_ad")))
    HISTORY_DB_PATH: Path = Path(
        os.getenv("HISTORY_DB_PATH", str(BASE_DIR / "inspection_history.db"))
    )
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    DEVICE: str = os.getenv("INFERENCE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    CORS_ORIGINS: List[str] = _parse_cors_origins()


settings = Settings()
