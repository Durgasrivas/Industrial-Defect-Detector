"""ML model architectures for defect detection."""
from backend.app.ml.models.autoencoder import ConvAutoencoder, AutoencoderAnomalyDetector
from backend.app.ml.models.patchcore import (
    PatchCorePipeline,
    PatchCoreAnomalyDetector,
    build_wideresnet50_feature_extractor,
)

__all__ = [
    "ConvAutoencoder",
    "AutoencoderAnomalyDetector",
    "PatchCorePipeline",
    "PatchCoreAnomalyDetector",
    "build_wideresnet50_feature_extractor",
]
