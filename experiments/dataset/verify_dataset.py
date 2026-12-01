"""
Verification gate for the MVTec AD dataset.
Verifies all 15 categories exist with complete directory structure:
  - train/good/
  - test/good/
  - test/<defect_type>/
  - ground_truth/<defect_type>/<stem>_mask.png
Also verifies every image and mask can be opened and decoded without corruption.
Exits 0 only if ALL 15 categories pass; otherwise exits 1.
"""
import json
import sys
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

# Official MVTec AD train/good reference counts
EXPECTED_TRAIN_GOOD_COUNTS: Dict[str, int] = {
    "bottle": 209,
    "cable": 224,
    "capsule": 219,
    "carpet": 280,
    "grid": 264,
    "hazelnut": 391,
    "leather": 245,
    "metal_nut": 220,
    "pill": 267,
    "screw": 320,
    "tile": 230,
    "toothbrush": 60,
    "transistor": 213,
    "wood": 247,
    "zipper": 240,
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def verify_image_decodable(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def verify_category(category: str, verify_all_pixels: bool = True) -> Dict[str, Any]:
    cat_dir = DATA_ROOT / category
    report: Dict[str, Any] = {
        "category": category,
        "exists": cat_dir.exists(),
        "train_good_count": 0,
        "expected_train_good": EXPECTED_TRAIN_GOOD_COUNTS[category],
        "test_good_count": 0,
        "test_defect_types": {},
        "total_test_defects": 0,
        "missing_masks": [],
        "corrupted_files": [],
        "errors": [],
        "passed": False,
    }

    if not cat_dir.exists():
        report["errors"].append(f"Category directory missing: {cat_dir}")
        return report

    # 1. train/good/
    train_good_dir = cat_dir / "train" / "good"
    train_good_imgs = list_images(train_good_dir)
    report["train_good_count"] = len(train_good_imgs)
    if len(train_good_imgs) == 0:
        report["errors"].append("Missing or empty train/good directory.")
    elif abs(len(train_good_imgs) - EXPECTED_TRAIN_GOOD_COUNTS[category]) > 5:
        report["errors"].append(
            f"train/good count mismatch: found {len(train_good_imgs)}, "
            f"expected ~{EXPECTED_TRAIN_GOOD_COUNTS[category]}."
        )

    # 2. test/good/
    test_good_dir = cat_dir / "test" / "good"
    test_good_imgs = list_images(test_good_dir)
    report["test_good_count"] = len(test_good_imgs)
    if len(test_good_imgs) == 0:
        report["errors"].append("Missing or empty test/good directory.")

    # 3. test/<defect_type>/ and ground_truth/<defect_type>/
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    if not test_dir.exists():
        report["errors"].append("Missing test directory.")
    else:
        defect_dirs = sorted(
            d for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
        )
        if not defect_dirs:
            report["errors"].append("No defect subdirectories found under test/.")

        for defect_dir in defect_dirs:
            defect_name = defect_dir.name
            defect_imgs = list_images(defect_dir)
            report["test_defect_types"][defect_name] = len(defect_imgs)
            report["total_test_defects"] += len(defect_imgs)
            if len(defect_imgs) == 0:
                report["errors"].append(f"Defect directory test/{defect_name} is empty.")
                continue

            gt_defect_dir = gt_dir / defect_name
            if not gt_defect_dir.exists():
                report["errors"].append(f"Missing ground_truth/{defect_name} directory.")
                continue

            for img_path in defect_imgs:
                mask_path = gt_defect_dir / f"{img_path.stem}_mask.png"
                if not mask_path.exists():
                    # Also check alternative naming without _mask suffix just in case
                    alt_mask = gt_defect_dir / f"{img_path.stem}.png"
                    if not alt_mask.exists():
                        report["missing_masks"].append(str(mask_path.relative_to(DATA_ROOT)))
                    else:
                        mask_path = alt_mask
                if mask_path.exists() and verify_all_pixels:
                    if not verify_image_decodable(mask_path):
                        report["corrupted_files"].append(str(mask_path.relative_to(DATA_ROOT)))

    # 4. Verify decodability of train/good, test/good, test/<defect>
    if verify_all_pixels:
        all_to_check = list(train_good_imgs) + list(test_good_imgs)
        if test_dir.exists():
            for d in test_dir.iterdir():
                if d.is_dir() and d.name != "good":
                    all_to_check.extend(list_images(d))
        for img_path in all_to_check:
            if not verify_image_decodable(img_path):
                report["corrupted_files"].append(str(img_path.relative_to(DATA_ROOT)))

    if report["missing_masks"]:
        report["errors"].append(f"{len(report['missing_masks'])} missing ground_truth masks.")
    if report["corrupted_files"]:
        report["errors"].append(f"{len(report['corrupted_files'])} corrupted/unreadable image files.")

    report["passed"] = len(report["errors"]) == 0
    return report


def main() -> int:
    print(f"Verifying MVTec AD dataset at: {DATA_ROOT}")
    print("-" * 78)
    print(f"{'Category':<14} {'Status':<8} {'Train Good':<12} {'Test Good':<11} {'Test Def':<10} {'Notes'}")
    print("-" * 78)

    category_reports: Dict[str, Any] = {}
    passed_count = 0

    for cat in ALL_15_CATEGORIES:
        rep = verify_category(cat, verify_all_pixels=True)
        category_reports[cat] = rep
        status_str = "PASS" if rep["passed"] else "FAIL"
        if rep["passed"]:
            passed_count += 1
        note = "OK" if rep["passed"] else "; ".join(rep["errors"][:2])
        print(
            f"{cat:<14} {status_str:<8} "
            f"{rep['train_good_count']:>4}/{rep['expected_train_good']:<7} "
            f"{rep['test_good_count']:<11} {rep['total_test_defects']:<10} {note}"
        )

    print("-" * 78)
    all_passed = passed_count == len(ALL_15_CATEGORIES)
    print(f"Summary: {passed_count}/{len(ALL_15_CATEGORIES)} categories PASSED.")

    out_path = RESULTS_DIR / "verification_report.json"
    summary = {
        "dataset_root": str(DATA_ROOT),
        "total_categories": len(ALL_15_CATEGORIES),
        "passed_categories": passed_count,
        "all_passed": all_passed,
        "categories": category_reports,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Verification report written to: {out_path}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
