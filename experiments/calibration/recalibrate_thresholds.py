"""
Phase 4 Experimental Threshold Calibration for Upgraded PatchCore Memory Banks.

Guarantees:
1. Uses ONLY held-out, unaugmented defect-free validation images recorded in
   experiments/results/val_split_manifest.json.
2. NEVER uses test images, defective images, or test labels.
3. Preserves the exact category-selective scoring policy:
   - 6 centered objects (capsule, bottle, hazelnut, metal_nut, pill, toothbrush): border_masked_topk (pad=1, k=5)
   - 5 textures + 4 edge-reaching objects: original unmasked max-patch
4. Evaluates P95, P97, P99, and P99.5 percentile candidates and documents sample-size limitations
   (especially toothbrush with ~12 held-out val images).
5. Saves results to experiments/results/upgraded_thresholds.json without modifying production code.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.app.ml.models.patchcore import build_wideresnet50_feature_extractor
from backend.app.ml.preprocessor import preprocess_image
from backend.app.calibrated_thresholds import (
    get_calibrated_threshold,
    get_recommended_scoring_mode,
    DEFAULT_BORDER_PAD,
    DEFAULT_TOP_K,
)
from experiments.augmentation.augmentation_config import ALL_15_CATEGORIES

FEATURE_EXTRACTOR_PATH = WORKSPACE_ROOT / "backend" / "weights" / "feature_extractor.pth"
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
UPGRADED_BANKS_PATH = RESULTS_DIR / "upgraded_memory_banks.pth"
VAL_SPLIT_PATH = RESULTS_DIR / "val_split_manifest.json"


def compute_score_from_map(raw_map: np.ndarray, mode: str, pad: int = DEFAULT_BORDER_PAD, top_k: int = DEFAULT_TOP_K) -> float:
    h, w = raw_map.shape
    if mode == "border_masked_topk":
        inner = raw_map[pad : h - pad, pad : w - pad].reshape(-1)
        k = min(top_k, len(inner))
        return float(np.mean(np.sort(inner)[-k:]))
    elif mode == "border_masked_max":
        inner = raw_map[pad : h - pad, pad : w - pad]
        return float(np.max(inner))
    else:
        return float(np.max(raw_map))


def calibrate_thresholds(active_percentile: str = "p95") -> int:
    if not UPGRADED_BANKS_PATH.exists():
        print("ERROR: upgraded_memory_banks.pth not found. Run rebuild_memory_banks.py first.")
        return 1
    if not VAL_SPLIT_PATH.exists():
        print("ERROR: val_split_manifest.json not found. Run augment_dataset.py first.")
        return 1

    with open(VAL_SPLIT_PATH, "r", encoding="utf-8") as f:
        split_manifest = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = build_wideresnet50_feature_extractor()
    extractor.load_state_dict(torch.load(FEATURE_EXTRACTOR_PATH, map_location=device, weights_only=False))
    extractor.to(device)
    extractor.eval()

    banks = torch.load(UPGRADED_BANKS_PATH, map_location=device, weights_only=False)

    output: Dict[str, Any] = {
        "calibration_method": "Empirical percentiles on held-out unaugmented train/good validation split (20%)",
        "active_percentile_policy": active_percentile,
        "scoring_policy": "category_selective",
        "border_pad": DEFAULT_BORDER_PAD,
        "top_k": DEFAULT_TOP_K,
        "categories": {},
    }

    print(f"Calibrating thresholds on held-out unaugmented validation images (device={device})...")
    print("-" * 102)
    print(
        f"{'Category':<13} {'Policy':<19} {'N_val':<6} {'Orig Thr':<9} "
        f"{'P95':<9} {'P97':<9} {'P99':<9} {'Val Mean':<9} {'Val Max':<9}"
    )
    print("-" * 102)

    for cat in ALL_15_CATEGORIES:
        mode = get_recommended_scoring_mode(cat)
        orig_thr = float(get_calibrated_threshold(cat, mode=mode))
        val_rels: List[str] = split_manifest["categories"][cat]["val_images"]
        bank = banks[cat].to(device)

        scores: List[float] = []
        with torch.no_grad():
            for rel in val_rels:
                img_path = WORKSPACE_ROOT / rel
                with Image.open(img_path) as im:
                    inp = preprocess_image(im, model_type="patchcore", image_size=256, device=device)
                feats = extractor(inp)
                _, c, h, w = feats.shape
                patches = feats.squeeze(0).permute(1, 2, 0).reshape(-1, c)
                dists = torch.cdist(patches, bank)
                min_dists, _ = torch.min(dists, dim=1)
                raw_map = min_dists.reshape(h, w).cpu().numpy()
                scores.append(compute_score_from_map(raw_map, mode))

        arr = np.array(scores, dtype=np.float64)
        p95 = float(np.percentile(arr, 95))
        p97 = float(np.percentile(arr, 97))
        p99 = float(np.percentile(arr, 99))
        p995 = float(np.percentile(arr, 99.5))

        candidates = {"p95": p95, "p97": p97, "p99": p99, "p995": p995}
        active = candidates.get(active_percentile, p95)

        limitation_note = (
            f"Small validation set (n={len(scores)}); upper percentiles (P97/P99) have higher variance."
            if len(scores) < 25
            else f"Adequate validation set (n={len(scores)})."
        )

        output["categories"][cat] = {
            "scoring_mode": mode,
            "n_val_images": len(scores),
            "original_threshold": round(orig_thr, 4),
            "val_mean": round(float(arr.mean()), 4),
            "val_std": round(float(arr.std()), 4),
            "val_min": round(float(arr.min()), 4),
            "val_max": round(float(arr.max()), 4),
            "p95": round(p95, 4),
            "p97": round(p97, 4),
            "p99": round(p99, 4),
            "p995": round(p995, 4),
            "active_threshold": round(active, 4),
            "sample_size_note": limitation_note,
        }

        print(
            f"{cat:<13} {mode:<19} {len(scores):<6} {orig_thr:<9.4f} "
            f"{p95:<9.4f} {p97:<9.4f} {p99:<9.4f} {arr.mean():<9.4f} {arr.max():<9.4f}"
        )

    out_path = RESULTS_DIR / "upgraded_thresholds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("-" * 102)
    print(f"Saved calibrated thresholds to: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Recalibrate PatchCore thresholds on held-out val images.")
    parser.add_argument(
        "--percentile",
        choices=["p95", "p97", "p99", "p995"],
        default="p95",
        help="Active percentile threshold to select.",
    )
    args = parser.parse_args()
    return calibrate_thresholds(active_percentile=args.percentile)


if __name__ == "__main__":
    sys.exit(main())
