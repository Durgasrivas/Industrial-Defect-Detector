"""
Model Registry for managing anomaly detection models and trained artifacts.
Coordinates WideResNet50 feature extractor and category memory banks for PatchCore,
as well as individual autoencoders.
"""
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from backend.app.config import settings
from backend.app.constants import ALL_MVTEC_CATEGORIES, SUPPORTED_MODEL_TYPES
from backend.app.ml.base import BaseAnomalyDetector
from backend.app.ml.models.autoencoder import AutoencoderAnomalyDetector
from backend.app.ml.models.patchcore import PatchCorePipeline, PatchCoreAnomalyDetector
from backend.app.core.logging import logger

class ArtifactNotLoadedError(Exception):
    """Raised when an inference is requested but no trained artifact is loaded."""
    pass

class ModelRegistry:
    def __init__(
        self,
        weights_dir: Path = settings.WEIGHTS_DIR,
        feature_extractor_path: Path = settings.FEATURE_EXTRACTOR_PATH,
        memory_banks_path: Path = settings.MEMORY_BANKS_PATH,
        device: str = settings.DEVICE,
    ):
        self.weights_dir = weights_dir
        self.feature_extractor_path = feature_extractor_path
        self.memory_banks_path = memory_banks_path
        self.device = device
        
        # PatchCore shared inference pipeline
        self.patchcore_pipeline = PatchCorePipeline(
            feature_extractor_path=feature_extractor_path,
            memory_banks_path=memory_banks_path,
            device=device,
        )

        # Cache for instantiated category detectors
        self._loaded_models: Dict[Tuple[str, str], BaseAnomalyDetector] = {}

        # Auto-load PatchCore if weight artifacts are present
        self._try_autoload_patchcore()

    def _try_autoload_patchcore(self):
        """Attempts to load the PatchCore pipeline if artifacts are found."""
        if self.feature_extractor_path.exists() and self.memory_banks_path.exists():
            try:
                self.patchcore_pipeline.load()
                logger.info("PatchCore pipeline successfully initialized and ready for inference.")
            except Exception as e:
                logger.error(f"Failed to auto-load PatchCore pipeline: {e}")

    def get_artifact_path(self, model_type: str, category: str) -> Optional[Path]:
        """Checks for existing weight artifacts."""
        if model_type == "patchcore":
            if self.feature_extractor_path.exists() and self.memory_banks_path.exists():
                return self.memory_banks_path
            return None
        elif model_type == "autoencoder":
            category_dir = self.weights_dir / model_type
            for ext in [".pth", ".pt", ".pkl"]:
                candidate = category_dir / f"{category}{ext}"
                if candidate.exists():
                    return candidate
            return None
        return None

    def get_status(self) -> Dict[str, Any]:
        """
        Inspects artifact filesystem to report which categories have integrated trained weights.
        """
        status: Dict[str, Dict[str, Any]] = {}
        
        for model_type in SUPPORTED_MODEL_TYPES:
            status[model_type] = {}
            for cat in ALL_MVTEC_CATEGORIES:
                if model_type == "patchcore":
                    has_artifact = (
                        self.feature_extractor_path.exists()
                        and self.memory_banks_path.exists()
                    )
                    is_loaded = (
                        self.patchcore_pipeline.is_loaded
                        and cat in self.patchcore_pipeline.memory_banks
                    )
                    status[model_type][cat] = {
                        "has_artifact": has_artifact,
                        "artifact_path": str(self.memory_banks_path) if has_artifact else None,
                        "is_loaded": is_loaded,
                        "status": "ready" if is_loaded else ("available" if has_artifact else "missing_artifact"),
                        "expected_artifact_location": "backend/weights/memory_banks.pth & feature_extractor.pth",
                    }
                else:
                    artifact_path = self.get_artifact_path(model_type, cat)
                    is_loaded = (model_type, cat) in self._loaded_models
                    status[model_type][cat] = {
                        "has_artifact": artifact_path is not None,
                        "artifact_path": str(artifact_path) if artifact_path else None,
                        "is_loaded": is_loaded,
                        "status": "ready" if is_loaded else ("available" if artifact_path else "missing_artifact"),
                        "expected_artifact_location": f"backend/weights/{model_type}/{cat}.pth",
                    }
        return status

    def load_model(self, model_type: str, category: str) -> BaseAnomalyDetector:
        """
        Loads actual model weights from disk into memory.
        """
        if category not in ALL_MVTEC_CATEGORIES:
            raise ValueError(f"Category '{category}' is not one of the 15 MVTec AD categories.")
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"Model type '{model_type}' is not supported.")

        cache_key = (model_type, category)
        if cache_key in self._loaded_models:
            return self._loaded_models[cache_key]

        if model_type == "patchcore":
            if not self.patchcore_pipeline.is_loaded:
                self.patchcore_pipeline.load()
            detector = PatchCoreAnomalyDetector(category=category, pipeline=self.patchcore_pipeline)
            self._loaded_models[cache_key] = detector
            return detector

        elif model_type == "autoencoder":
            artifact_path = self.get_artifact_path(model_type, category)
            if not artifact_path:
                raise FileNotFoundError(
                    f"No trained weight artifact found for {model_type}/{category}. "
                    f"Expected file at: {self.weights_dir / model_type / f'{category}.pth'}"
                )
            detector = AutoencoderAnomalyDetector(category=category, device=self.device)
            detector.load_weights(artifact_path)
            self._loaded_models[cache_key] = detector
            return detector

        raise ValueError(f"Unsupported model type: {model_type}")

    def get_detector(self, model_type: str, category: str) -> BaseAnomalyDetector:
        """Retrieves a detector instance if already loaded or attempts to load if artifact exists."""
        cache_key = (model_type, category)
        if cache_key in self._loaded_models:
            return self._loaded_models[cache_key]
        return self.load_model(model_type, category)

# Singleton registry instance
registry = ModelRegistry()
