"""
PatchCore-style Anomaly Detector for industrial surface-defect detection.
Utilizes WideResNet50 feature extractor (layers 0 through 6) with coreset memory banks
trained across all 15 MVTec AD benchmark categories.

Supports both original maximum-patch distance scoring and improved border-masked
top-K scoring with empirically calibrated percentile thresholds.
"""
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
import numpy as np

from backend.app.ml.base import BaseAnomalyDetector
from backend.app.ml.preprocessor import preprocess_image
from backend.app.ml.utils.heatmap import generate_heatmap_and_overlay
from backend.app.constants import MVTEC_CATEGORY_METADATA, ALL_MVTEC_CATEGORIES
from backend.app.calibrated_thresholds import (
    CALIBRATED_CATEGORY_THRESHOLDS,
    get_calibrated_threshold,
    get_recommended_scoring_mode,
    CATEGORY_RECOMMENDED_SCORING,
    DEFAULT_SCORING_MODE,
    DEFAULT_BORDER_PAD,
    DEFAULT_TOP_K,
    USE_IMPROVED_SCORING,
)
from backend.app.core.logging import logger

def build_wideresnet50_feature_extractor() -> nn.Sequential:
    """
    Constructs the exact WideResNet50 feature extractor matching training checkpoint:
    nn.Sequential(*list(models.wide_resnet50_2(weights=None).children())[:7])
    Outputs: feature tensor of shape (B, 1024, 16, 16) for 256x256 input.
    """
    base = models.wide_resnet50_2(weights=None)
    # Extract layers 0 (conv1), 1 (bn1), 2 (relu), 3 (maxpool), 4 (layer1), 5 (layer2), 6 (layer3)
    extractor = nn.Sequential(*list(base.children())[:7])
    return extractor

class PatchCoreFeatureExtractor(nn.Module):
    """
    Multi-scale feature extractor interface for WideResNet50 backbone.
    Extracts intermediate layer2 and layer3 activations for PatchCore representation.
    """
    def __init__(self, backbone_name: str = "wide_resnet50_2"):
        super().__init__()
        base = models.wide_resnet50_2(weights=None)
        self.stage1 = nn.Sequential(*list(base.children())[:6])
        self.stage2 = base.layer3

    def forward(self, x: torch.Tensor):
        feat2 = self.stage1(x)
        feat3 = self.stage2(feat2)
        return [feat2, feat3]

class PatchCorePipeline:
    """
    Singleton pipeline holding the shared WideResNet50 feature extractor
    and all 15 MVTec AD category memory banks.
    """
    def __init__(
        self,
        feature_extractor_path: Path,
        memory_banks_path: Path,
        device: Optional[str] = None,
        scoring_mode: str = DEFAULT_SCORING_MODE,
        border_pad: int = DEFAULT_BORDER_PAD,
        top_k: int = DEFAULT_TOP_K,
        use_improved_scoring: bool = USE_IMPROVED_SCORING,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor_path = feature_extractor_path
        self.memory_banks_path = memory_banks_path
        self.scoring_mode = scoring_mode
        self.border_pad = border_pad
        self.top_k = top_k
        self.use_improved_scoring = use_improved_scoring
        
        self.feature_extractor: Optional[nn.Sequential] = None
        self.memory_banks: Dict[str, torch.Tensor] = {}
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def load(self) -> None:
        """
        Loads the trained feature extractor weights and all 15 memory banks into memory.
        """
        if not self.feature_extractor_path.exists():
            raise FileNotFoundError(
                f"Feature extractor weights not found at {self.feature_extractor_path}"
            )
        if not self.memory_banks_path.exists():
            raise FileNotFoundError(
                f"Memory banks artifact not found at {self.memory_banks_path}"
            )

        logger.info(f"Loading WideResNet50 feature extractor from {self.feature_extractor_path} to {self.device}...")
        extractor = build_wideresnet50_feature_extractor()
        state_dict = torch.load(self.feature_extractor_path, map_location=self.device, weights_only=False)
        extractor.load_state_dict(state_dict)
        extractor.to(self.device)
        extractor.eval()
        self.feature_extractor = extractor

        logger.info(f"Loading 15 category memory banks from {self.memory_banks_path}...")
        banks_dict = torch.load(self.memory_banks_path, map_location=self.device, weights_only=False)
        
        loaded_count = 0
        for category in ALL_MVTEC_CATEGORIES:
            if category in banks_dict:
                bank_tensor = banks_dict[category].to(self.device)
                self.memory_banks[category] = bank_tensor
                loaded_count += 1
            else:
                logger.warning(f"Category '{category}' not found in memory_banks.pth")

        self._is_loaded = True
        logger.info(f"Successfully loaded {loaded_count}/{len(ALL_MVTEC_CATEGORIES)} category memory banks on {self.device}.")

    def predict(
        self,
        image: Image.Image,
        category: str,
        threshold: Optional[float] = None,
        scoring_mode: Optional[str] = None,
        top_k: Optional[int] = None,
        use_improved_scoring: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Runs full PatchCore inference on an input image:
        1. Preprocesses image (256x256, ImageNet normalization).
        2. Extracts patch features using WideResNet50.
        3. Computes Euclidean distances to category memory bank.
        4. Calculates image anomaly score (with configurable scoring mode and border handling).
        5. Generates anomaly heatmap and defect overlay (full 16x16 resolution).
        6. Returns prediction, score, threshold, and visualizations.
        """
        if not self.is_loaded:
            self.load()

        if category not in self.memory_banks:
            raise ValueError(f"No memory bank available for category '{category}'.")

        mode = scoring_mode or self.scoring_mode
        if mode == "auto":
            mode = get_recommended_scoring_mode(category)
        improved = use_improved_scoring if use_improved_scoring is not None else self.use_improved_scoring
        effective_top_k = top_k or self.top_k

        if threshold is None:
            if improved:
                threshold = get_calibrated_threshold(category, mode=mode)
            else:
                threshold = MVTEC_CATEGORY_METADATA.get(category, {}).get("threshold", 20.0)

        # 1. Preprocess
        input_tensor = preprocess_image(
            image=image,
            model_type="patchcore",
            image_size=256,
            device=self.device,
        )

        # 2. Extract features
        self.feature_extractor.eval()
        with torch.no_grad():
            features = self.feature_extractor(input_tensor) # (1, 1024, 16, 16)
            _, c, h, w = features.shape
            
            # Permute to (H * W, C) -> (256, 1024)
            patch_features = features.squeeze(0).permute(1, 2, 0).reshape(-1, c)

            # 3. Nearest-neighbour distances to category memory bank
            category_bank = self.memory_banks[category] # (5000, 1024)
            distances = torch.cdist(patch_features, category_bank) # (256, 5000)
            min_distances, _ = torch.min(distances, dim=1) # (256,)

            raw_anomaly_map = min_distances.reshape(h, w).cpu().numpy()

            # Image anomaly score aggregation
            if improved and mode == "border_masked_topk":
                pad = self.border_pad
                inner_patches = raw_anomaly_map[pad:h-pad, pad:w-pad].reshape(-1)
                k = min(effective_top_k, len(inner_patches))
                anomaly_score = float(np.mean(np.sort(inner_patches)[-k:]))
            elif improved and mode == "border_masked_max":
                pad = self.border_pad
                inner_patches = raw_anomaly_map[pad:h-pad, pad:w-pad]
                anomaly_score = float(np.max(inner_patches))
            elif improved and mode == "topk":
                k = min(effective_top_k, len(min_distances))
                anomaly_score = float(np.mean(np.sort(min_distances.cpu().numpy())[-k:]))
            else:
                # Original unmasked maximum-patch distance across full grid
                anomaly_score = float(min_distances.max().item())

        # 4. Generate heatmap and overlay from full 16x16 map (preserves defect localization)
        heatmap_b64, overlay_b64, normalized_map = generate_heatmap_and_overlay(
            anomaly_map=raw_anomaly_map,
            original_image=image,
            target_size=(256, 256),
            sigma=4.0,
            alpha=0.45,
        )

        is_defective = anomaly_score > threshold
        prediction = "defective" if is_defective else "normal"

        return {
            "category": category,
            "model_type": "patchcore",
            "anomaly_score": anomaly_score,
            "threshold": threshold,
            "is_defective": is_defective,
            "prediction": prediction,
            "heatmap_base64": heatmap_b64,
            "overlay_base64": overlay_b64,
            "spatial_resolution": [h, w],
            "feature_dim": c,
            "status": "success",
            "scoring_mode": mode if improved else "original",
            "use_improved_scoring": improved,
        }

class PatchCoreAnomalyDetector(BaseAnomalyDetector):
    """
    Category-specific adapter satisfying the BaseAnomalyDetector interface
    backed by the shared PatchCorePipeline.
    """
    def __init__(
        self,
        category: str,
        pipeline: PatchCorePipeline,
        threshold: Optional[float] = None,
        scoring_mode: Optional[str] = None,
        use_improved_scoring: Optional[bool] = None,
    ):
        super().__init__(category=category, device=pipeline.device)
        self.pipeline = pipeline
        raw_mode = scoring_mode or pipeline.scoring_mode
        self.scoring_mode = get_recommended_scoring_mode(category) if raw_mode == "auto" else raw_mode
        self.use_improved_scoring = use_improved_scoring if use_improved_scoring is not None else pipeline.use_improved_scoring
        
        if threshold is not None:
            self.threshold = threshold
        elif self.use_improved_scoring:
            self.threshold = get_calibrated_threshold(category, mode=self.scoring_mode)
        else:
            self.threshold = MVTEC_CATEGORY_METADATA.get(category, {}).get("threshold", 20.0)

    @property
    def is_loaded(self) -> bool:
        return self.pipeline.is_loaded and self.category in self.pipeline.memory_banks

    def load_weights(self, weights_path: Path) -> None:
        if not self.pipeline.is_loaded:
            self.pipeline.load()
        self._is_loaded = self.category in self.pipeline.memory_banks

    def predict(self, input_tensor: torch.Tensor, original_image: Optional[Image.Image] = None) -> Dict[str, Any]:
        """Runs prediction using tensor."""
        if not self.is_loaded:
            raise RuntimeError(f"PatchCore detector for '{self.category}' is not loaded.")

        self.pipeline.feature_extractor.eval()
        with torch.no_grad():
            features = self.pipeline.feature_extractor(input_tensor.to(self.device))
            _, c, h, w = features.shape
            patch_features = features.squeeze(0).permute(1, 2, 0).reshape(-1, c)

            category_bank = self.pipeline.memory_banks[self.category]
            distances = torch.cdist(patch_features, category_bank)
            min_distances, _ = torch.min(distances, dim=1)

            raw_anomaly_map = min_distances.reshape(h, w).cpu().numpy()

            if self.use_improved_scoring and self.scoring_mode == "border_masked_topk":
                pad = self.pipeline.border_pad
                inner_patches = raw_anomaly_map[pad:h-pad, pad:w-pad].reshape(-1)
                k = min(self.pipeline.top_k, len(inner_patches))
                anomaly_score = float(np.mean(np.sort(inner_patches)[-k:]))
            elif self.use_improved_scoring and self.scoring_mode == "border_masked_max":
                pad = self.pipeline.border_pad
                inner_patches = raw_anomaly_map[pad:h-pad, pad:w-pad]
                anomaly_score = float(np.max(inner_patches))
            else:
                anomaly_score = float(min_distances.max().item())

        is_defective = anomaly_score > self.threshold
        prediction = "defective" if is_defective else "normal"

        heatmap_b64 = None
        overlay_b64 = None
        if original_image is not None:
            heatmap_b64, overlay_b64, _ = generate_heatmap_and_overlay(
                anomaly_map=raw_anomaly_map,
                original_image=original_image,
                target_size=(256, 256),
                sigma=4.0,
                alpha=0.45,
            )

        return {
            "category": self.category,
            "model_type": "patchcore",
            "anomaly_score": anomaly_score,
            "threshold": self.threshold,
            "is_defective": is_defective,
            "prediction": prediction,
            "anomaly_map": raw_anomaly_map,
            "heatmap_base64": heatmap_b64,
            "overlay_base64": overlay_b64,
            "scoring_mode": self.scoring_mode if self.use_improved_scoring else "original",
            "use_improved_scoring": self.use_improved_scoring,
        }
