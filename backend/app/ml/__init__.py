"""Machine Learning module for defect detection."""
from backend.app.ml.base import BaseAnomalyDetector
from backend.app.ml.registry import ModelRegistry, registry

__all__ = ["BaseAnomalyDetector", "ModelRegistry", "registry"]
