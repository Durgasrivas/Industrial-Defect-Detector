"""
Phase 1 Data Audit for MVTec AD.
Records exact original image counts across all 15 categories (train/good, test/good,
test defects by type, ground truth masks, resolutions, and color modes) to
experiments/results/data_audit.json.
"""
import json
from pathlib import Path
from typing import Dict, Any, List
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = WORKSPACE_ROOT / "data" / "mvtec_ad"
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_15_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def audit_dataset() -> Dict[str, Any]:
    audit: Dict[str, Any] = {
        "dataset_root": str(DATA_ROOT),
        "categories": {},
        "totals": {
            "categories_present": 0,
            "train_good": 0,
            "test_good": 0,
            "test_defective": 0,
            "ground_truth_masks": 0,
        },
        "preprocessing_in_production": {
            "resize": [256, 256],
            "interpolation": "BICUBIC",
            "center_crop": 256,
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "training_augmentation_currently_applied": False,
        },
    }

    for cat in ALL_15_CATEGORIES:
        cat_dir = DATA_ROOT / cat
        if not cat_dir.exists():
            audit["categories"][cat] = {"present": False}
            continue

        train_good = list_images(cat_dir / "train" / "good")
        test_good = list_images(cat_dir / "test" / "good")

        defect_counts: Dict[str, int] = {}
        gt_counts: Dict[str, int] = {}
        test_dir = cat_dir / "test"
        if test_dir.exists():
            for d in sorted(p for p in test_dir.iterdir() if p.is_dir() and p.name != "good"):
                imgs = list_images(d)
                defect_counts[d.name] = len(imgs)
                gt_imgs = list_images(cat_dir / "ground_truth" / d.name)
                gt_counts[d.name] = len(gt_imgs)

        sample_size = None
        sample_mode = None
        if train_good:
            with Image.open(train_good[0]) as im:
                sample_size = list(im.size)
                sample_mode = im.mode

        total_def = sum(defect_counts.values())
        total_gt = sum(gt_counts.values())

        audit["categories"][cat] = {
            "present": True,
            "train_good": len(train_good),
            "test_good": len(test_good),
            "test_defective": total_def,
            "defect_types": defect_counts,
            "ground_truth_masks": total_gt,
            "sample_resolution": sample_size,
            "sample_mode": sample_mode,
        }

        audit["totals"]["categories_present"] += 1
        audit["totals"]["train_good"] += len(train_good)
        audit["totals"]["test_good"] += len(test_good)
        audit["totals"]["test_defective"] += total_def
        audit["totals"]["ground_truth_masks"] += total_gt

    out_path = RESULTS_DIR / "data_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"Data audit written to {out_path}")
    print(f"Present categories: {audit['totals']['categories_present']}/15")
    print(
        f"Totals -> train/good: {audit['totals']['train_good']}, "
        f"test/good: {audit['totals']['test_good']}, "
        f"test/defective: {audit['totals']['test_defective']}, "
        f"gt_masks: {audit['totals']['ground_truth_masks']}"
    )
    return audit


if __name__ == "__main__":
    audit_dataset()
