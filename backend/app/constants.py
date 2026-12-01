"""
Application Constants for Industrial Defect Detector.
Covers all 15 MVTec Anomaly Detection (AD) benchmark categories.
"""
from typing import Dict, List, Literal

CategoryType = Literal["texture", "object"]
ModelType = Literal["autoencoder", "patchcore"]

MVTEC_TEXTURE_CATEGORIES: List[str] = [
    "carpet",
    "grid",
    "leather",
    "tile",
    "wood",
]

MVTEC_OBJECT_CATEGORIES: List[str] = [
    "bottle",
    "cable",
    "capsule",
    "hazelnut",
    "metal_nut",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
    "zipper",
]

ALL_MVTEC_CATEGORIES: List[str] = MVTEC_TEXTURE_CATEGORIES + MVTEC_OBJECT_CATEGORIES

MVTEC_CATEGORY_METADATA: Dict[str, Dict] = {
    "carpet": {"type": "texture", "display_name": "Carpet", "default_img_size": 256, "channels": 3, "threshold": 14.54},
    "grid": {"type": "texture", "display_name": "Grid", "default_img_size": 256, "channels": 3, "threshold": 20.25},
    "leather": {"type": "texture", "display_name": "Leather", "default_img_size": 256, "channels": 3, "threshold": 17.70},
    "tile": {"type": "texture", "display_name": "Tile", "default_img_size": 256, "channels": 3, "threshold": 21.25},
    "wood": {"type": "texture", "display_name": "Wood", "default_img_size": 256, "channels": 3, "threshold": 22.11},
    "bottle": {"type": "object", "display_name": "Bottle", "default_img_size": 256, "channels": 3, "threshold": 17.44},
    "cable": {"type": "object", "display_name": "Cable", "default_img_size": 256, "channels": 3, "threshold": 25.81},
    "capsule": {"type": "object", "display_name": "Capsule", "default_img_size": 256, "channels": 3, "threshold": 22.09},
    "hazelnut": {"type": "object", "display_name": "Hazelnut", "default_img_size": 256, "channels": 3, "threshold": 29.93},
    "metal_nut": {"type": "object", "display_name": "Metal Nut", "default_img_size": 256, "channels": 3, "threshold": 27.02},
    "pill": {"type": "object", "display_name": "Pill", "default_img_size": 256, "channels": 3, "threshold": 23.78},
    "screw": {"type": "object", "display_name": "Screw", "default_img_size": 256, "channels": 3, "threshold": 32.55},
    "toothbrush": {"type": "object", "display_name": "Toothbrush", "default_img_size": 256, "channels": 3, "threshold": 19.10},
    "transistor": {"type": "object", "display_name": "Transistor", "default_img_size": 256, "channels": 3, "threshold": 29.53},
    "zipper": {"type": "object", "display_name": "Zipper", "default_img_size": 256, "channels": 3, "threshold": 15.13},
}

SUPPORTED_MODEL_TYPES: List[str] = [
    "autoencoder",
    "patchcore",
]

MODEL_METADATA: Dict[str, Dict] = {
    "autoencoder": {
        "name": "Convolutional Autoencoder",
        "description": "Reconstruction-based unsupervised anomaly detector. Flags anomalies where reconstruction error is elevated.",
        "artifact_extension": ".pth",
    },
    "patchcore": {
        "name": "PatchCore Anomaly Detector",
        "description": "Memory bank and local patch feature extraction using PyTorch backbone (e.g. WideResNet50). Highly sensitive to localized surface defects.",
        "artifact_extension": ".pth",
    },
}
