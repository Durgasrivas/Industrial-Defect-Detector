"""
Category-aware conservative image augmentation configuration for MVTec AD.

Rules respect physical and structural invariance of each industrial category:
- No artificial defects, no extreme color shifts, no black-border artifacts.
- Flipping and rotation are restricted to physically valid symmetries.
- Only genuine defect-free train/good images (from the 80% training split) are augmented.
"""
from typing import Dict, Any, List

ALL_15_CATEGORIES: List[str] = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

TEXTURE_CATEGORIES: List[str] = ["carpet", "grid", "leather", "tile", "wood"]
CENTRED_OBJECT_CATEGORIES: List[str] = ["bottle", "capsule", "hazelnut", "metal_nut", "pill", "toothbrush"]
EDGE_REACHING_CATEGORIES: List[str] = ["cable", "screw", "transistor", "zipper"]

# Up to 2 augmented versions per original training image initially
AUG_VERSIONS: int = 2
TRAIN_VAL_RATIO: float = 0.80  # 80% train (augmented), 20% held-out unaugmented val
SEED: int = 42

# Category-specific conservative augmentation profiles
AUG_CONFIG: Dict[str, Dict[str, Any]] = {
    # --- 5 Textures ---
    "carpet": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 5.0,
        "translate_pct": 0.03,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Isotropic woven texture; flips, small rotation/shift, and mild lighting variation preserve normality.",
    },
    "grid": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 2.0,
        "translate_pct": 0.02,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Regular metallic mesh; rotation kept very small (<=2 deg) to avoid moire/aliasing distortion.",
    },
    "leather": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 5.0,
        "translate_pct": 0.03,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Homogeneous grain texture; symmetric flips and mild photometric/geometric jitter are valid.",
    },
    "tile": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 5.0,
        "translate_pct": 0.03,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Homogeneous ceramic tile texture; symmetric flips and mild jitter preserve surface statistics.",
    },
    "wood": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 3.0,
        "translate_pct": 0.03,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Natural wood grain; flips and small rotation/translation maintain grain continuity.",
    },

    # --- 6 Centered Objects ---
    "bottle": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 8.0,
        "translate_pct": 0.02,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Radially symmetric top-down glass bottle; flips and small rotation/shift are physically valid.",
    },
    "capsule": {
        "hflip": False,
        "vflip": False,
        "rotate_deg": 2.0,
        "translate_pct": 0.02,
        "brightness": 0.07,
        "contrast": 0.07,
        "gamma_range": (0.93, 1.07),
        "rationale": "Two-tone shell with printed '500' text; no flips to preserve orientation and legibility; mild pose/lighting jitter only.",
    },
    "hazelnut": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 10.0,
        "translate_pct": 0.02,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Arbitrarily oriented organic object on dark background; flips and mild rotation match natural variation.",
    },
    "metal_nut": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 10.0,
        "translate_pct": 0.02,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Symmetric metallic nut on dark background; flips and moderate rotation match industrial placement.",
    },
    "pill": {
        "hflip": False,
        "vflip": False,
        "rotate_deg": 3.0,
        "translate_pct": 0.02,
        "brightness": 0.07,
        "contrast": 0.07,
        "gamma_range": (0.93, 1.07),
        "rationale": "Contains directional 'FF' imprint; no flips so imprint geometry stays normal; mild pose/lighting jitter.",
    },
    "toothbrush": {
        "hflip": True,
        "vflip": False,
        "rotate_deg": 2.0,
        "translate_pct": 0.02,
        "brightness": 0.07,
        "contrast": 0.07,
        "gamma_range": (0.93, 1.07),
        "rationale": "Bilaterally symmetric left-to-right (hflip safe), vertical bristle-to-handle orientation preserved (no vflip).",
    },

    # --- 4 Edge-Reaching / Orientation-Sensitive Objects ---
    "cable": {
        "hflip": False,
        "vflip": False,
        "rotate_deg": 3.0,
        "translate_pct": 0.02,
        "brightness": 0.07,
        "contrast": 0.07,
        "gamma_range": (0.93, 1.07),
        "rationale": "Fixed color-coded 3-wire cross-section; no flips to avoid creating swap-like anomalies.",
    },
    "screw": {
        "hflip": True,
        "vflip": True,
        "rotate_deg": 5.0,
        "translate_pct": 0.02,
        "brightness": 0.08,
        "contrast": 0.08,
        "gamma_range": (0.92, 1.08),
        "rationale": "Screws appear at arbitrary orientations in MVTec AD; flips and mild rotation preserve normal thread structure.",
    },
    "transistor": {
        "hflip": False,
        "vflip": False,
        "rotate_deg": 2.0,
        "translate_pct": 0.02,
        "brightness": 0.07,
        "contrast": 0.07,
        "gamma_range": (0.93, 1.07),
        "rationale": "Fixed 3-lead electronic component alignment; no flips and minimal rotation to avoid mimicking bent/misplaced leads.",
    },
    "zipper": {
        "hflip": True,
        "vflip": False,
        "rotate_deg": 2.0,
        "translate_pct": 0.02,
        "brightness": 0.07,
        "contrast": 0.07,
        "gamma_range": (0.93, 1.07),
        "rationale": "Symmetric across vertical axis (hflip safe); no vflip to preserve teeth interlocking direction.",
    },
}
