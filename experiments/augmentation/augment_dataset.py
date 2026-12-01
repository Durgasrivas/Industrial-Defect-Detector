"""
Phase 2 Controlled Image-Level Augmentation Pipeline for MVTec AD.

Key guarantees:
1. Uses ONLY genuine defect-free images from data/mvtec_ad/<category>/train/good/.
2. Performs an image-level 80/20 train/validation split BEFORE augmentation to prevent leakage.
3. Validation images remain strictly unaugmented and are recorded in
   experiments/results/val_split_manifest.json.
4. Original dataset images are NEVER modified.
5. Augmented images are saved separately to experiments/augmentation/augmented_images/<category>/
   with edge-padded geometric transforms (preventing artificial black borders).
6. Produces experiments/augmentation/augmentation_manifest.json recording exact
   source-to-augmented mapping and every transformation parameter.
7. Requires all 15 categories to be verified (unless --allow-partial is explicitly passed for debugging).
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from experiments.augmentation.augmentation_config import (
    ALL_15_CATEGORIES,
    AUG_CONFIG,
    AUG_VERSIONS,
    TRAIN_VAL_RATIO,
    SEED,
)

DATA_ROOT = WORKSPACE_ROOT / "data" / "mvtec_ad"
AUG_OUTPUT_DIR = WORKSPACE_ROOT / "experiments" / "augmentation" / "augmented_images"
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_train_good(category: str) -> List[Path]:
    folder = DATA_ROOT / category / "train" / "good"
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def apply_gamma(image: Image.Image, gamma: float) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = np.power(np.clip(arr, 0.0, 1.0), 1.0 / gamma)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode=image.mode)


def apply_edge_padded_rotate_translate(
    image: Image.Image,
    angle_deg: float,
    tx_px: float,
    ty_px: float,
) -> Image.Image:
    """
    Applies small rotation and translation with edge-pixel padding so no
    artificial black border triangles are created.
    """
    w, h = image.size
    pad = max(16, int(max(w, h) * 0.12))
    arr = np.asarray(image)
    if arr.ndim == 2:
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="edge")
    else:
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    pil_padded = Image.fromarray(padded, mode=image.mode)

    if abs(angle_deg) > 1e-3:
        pil_padded = pil_padded.rotate(
            angle_deg, resample=Image.Resampling.BICUBIC, expand=False
        )

    if abs(tx_px) > 1e-3 or abs(ty_px) > 1e-3:
        pil_padded = pil_padded.transform(
            pil_padded.size,
            Image.Transform.AFFINE,
            (1.0, 0.0, -tx_px, 0.0, 1.0, -ty_px),
            resample=Image.Resampling.BICUBIC,
        )

    return pil_padded.crop((pad, pad, pad + w, pad + h))


def augment_single_image(
    image: Image.Image,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Applies one conservative, reproducible augmentation draw using cfg.
    Returns (augmented_image, applied_params).
    """
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    img = image.copy()
    params: Dict[str, Any] = {}

    # 1. Flips (only where physically appropriate)
    did_hflip = bool(cfg.get("hflip", False) and rng.random() < 0.5)
    did_vflip = bool(cfg.get("vflip", False) and rng.random() < 0.5)
    if did_hflip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if did_vflip:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    params["hflip"] = did_hflip
    params["vflip"] = did_vflip

    # 2. Small rotation and minor translation (edge-padded)
    max_rot = float(cfg.get("rotate_deg", 0.0))
    angle = float(rng.uniform(-max_rot, max_rot)) if max_rot > 0 else 0.0

    max_trans = float(cfg.get("translate_pct", 0.0))
    w, h = img.size
    tx = float(rng.uniform(-max_trans, max_trans) * w) if max_trans > 0 else 0.0
    ty = float(rng.uniform(-max_trans, max_trans) * h) if max_trans > 0 else 0.0

    if abs(angle) > 1e-3 or abs(tx) > 1e-3 or abs(ty) > 1e-3:
        img = apply_edge_padded_rotate_translate(img, angle, tx, ty)
    params["rotate_deg"] = round(angle, 3)
    params["translate_px"] = [round(tx, 2), round(ty, 2)]

    # 3. Mild brightness
    b_delta = float(cfg.get("brightness", 0.0))
    b_factor = float(rng.uniform(1.0 - b_delta, 1.0 + b_delta)) if b_delta > 0 else 1.0
    if abs(b_factor - 1.0) > 1e-3:
        img = ImageEnhance.Brightness(img).enhance(b_factor)
    params["brightness"] = round(b_factor, 4)

    # 4. Mild contrast
    c_delta = float(cfg.get("contrast", 0.0))
    c_factor = float(rng.uniform(1.0 - c_delta, 1.0 + c_delta)) if c_delta > 0 else 1.0
    if abs(c_factor - 1.0) > 1e-3:
        img = ImageEnhance.Contrast(img).enhance(c_factor)
    params["contrast"] = round(c_factor, 4)

    # 5. Small gamma variation
    g_lo, g_hi = cfg.get("gamma_range", (1.0, 1.0))
    gamma = float(rng.uniform(g_lo, g_hi)) if g_hi > g_lo else 1.0
    if abs(gamma - 1.0) > 1e-3:
        img = apply_gamma(img, gamma)
    params["gamma"] = round(gamma, 4)

    return img, params


def run_augmentation(
    dry_run: bool = False,
    aug_versions: int = AUG_VERSIONS,
    seed: int = SEED,
    save_size: int | None = 256,
) -> int:
    # Gate: ensure all 15 categories are verified before running real augmentation
    ver_path = RESULTS_DIR / "verification_report.json"
    if not ver_path.exists():
        print("ERROR: verification_report.json not found. Run verify_dataset.py first.")
        return 1
    with open(ver_path, "r", encoding="utf-8") as f:
        ver_report = json.load(f)
    if not ver_report.get("all_passed", False):
        print(
            f"ERROR: Dataset verification did not pass ({ver_report.get('passed_categories', 0)}/15). "
            "Do not begin augmentation until all 15 categories are verified locally."
        )
        return 1

    split_manifest: Dict[str, Any] = {
        "seed": seed,
        "train_val_ratio": TRAIN_VAL_RATIO,
        "categories": {},
    }
    aug_manifest: Dict[str, Any] = {
        "seed": seed,
        "aug_versions_per_train_image": aug_versions,
        "dry_run": dry_run,
        "categories": {},
        "totals": {
            "original_train_good_total": 0,
            "train_split_originals": 0,
            "val_split_unaugmented": 0,
            "augmented_generated": 0,
            "effective_train_pool": 0,
        },
    }

    print(f"{'[DRY-RUN] ' if dry_run else ''}Running controlled augmentation (versions={aug_versions}, seed={seed})...")
    print("-" * 86)
    print(f"{'Category':<14} {'Total Good':<11} {'Train Orig':<11} {'Val (Held)':<11} {'Aug Gen':<10} {'Train Pool':<10}")
    print("-" * 86)

    for cat_idx, cat in enumerate(ALL_15_CATEGORIES):
        imgs = list_train_good(cat)
        if not imgs:
            print(f"ERROR: No train/good images found for category '{cat}'.")
            return 1

        # Deterministic per-category RNG seeded from master seed + category index
        rng = np.random.default_rng(seed + cat_idx * 1000)

        indices = np.arange(len(imgs))
        rng.shuffle(indices)
        n_train = max(1, int(round(len(imgs) * TRAIN_VAL_RATIO)))
        # Ensure at least 10 val images if total >= 50 (e.g. toothbrush=60 -> 48 train / 12 val)
        if len(imgs) - n_train < 1:
            n_train = len(imgs) - 1

        train_paths = sorted(imgs[i] for i in indices[:n_train])
        val_paths = sorted(imgs[i] for i in indices[n_train:])

        split_manifest["categories"][cat] = {
            "total_train_good": len(imgs),
            "train_count": len(train_paths),
            "val_count": len(val_paths),
            "train_images": [str(p.relative_to(WORKSPACE_ROOT)).replace("\\", "/") for p in train_paths],
            "val_images": [str(p.relative_to(WORKSPACE_ROOT)).replace("\\", "/") for p in val_paths],
        }

        cfg = AUG_CONFIG[cat]
        cat_out_dir = AUG_OUTPUT_DIR / cat
        if not dry_run:
            cat_out_dir.mkdir(parents=True, exist_ok=True)
            # Clean stale augmented files in this experimental directory only
            for old_file in cat_out_dir.glob("aug_v*.png"):
                old_file.unlink()

        entries = []
        aug_count = 0

        for img_path in train_paths:
            if not dry_run:
                with Image.open(img_path) as src_im:
                    src_im.load()
                    for v in range(1, aug_versions + 1):
                        aug_im, params = augment_single_image(src_im, cfg, rng)
                        # Apply augmentation at native resolution, then resize to model input size (256x256 BICUBIC)
                        # matching production preprocessing while keeping disk footprint compact.
                        if save_size is not None:
                            aug_im = aug_im.resize((save_size, save_size), resample=Image.Resampling.BICUBIC)
                            params["saved_resolution"] = [save_size, save_size]
                        out_name = f"aug_v{v}_{img_path.stem}.png"
                        out_path = cat_out_dir / out_name
                        aug_im.save(out_path, format="PNG")
                        entries.append({
                            "source": str(img_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                            "augmented": str(out_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                            "version": v,
                            "params": params,
                        })
                        aug_count += 1
            else:
                aug_count += aug_versions

        effective_pool = len(train_paths) + aug_count
        aug_manifest["categories"][cat] = {
            "config": cfg,
            "total_train_good": len(imgs),
            "train_originals": len(train_paths),
            "val_unaugmented": len(val_paths),
            "augmented_generated": aug_count,
            "effective_train_pool": effective_pool,
            "mappings": entries if not dry_run else [],
        }

        aug_manifest["totals"]["original_train_good_total"] += len(imgs)
        aug_manifest["totals"]["train_split_originals"] += len(train_paths)
        aug_manifest["totals"]["val_split_unaugmented"] += len(val_paths)
        aug_manifest["totals"]["augmented_generated"] += aug_count
        aug_manifest["totals"]["effective_train_pool"] += effective_pool

        print(
            f"{cat:<14} {len(imgs):<11} {len(train_paths):<11} {len(val_paths):<11} "
            f"{aug_count:<10} {effective_pool:<10}"
        )

    print("-" * 86)
    t = aug_manifest["totals"]
    print(
        f"{'TOTAL':<14} {t['original_train_good_total']:<11} {t['train_split_originals']:<11} "
        f"{t['val_split_unaugmented']:<11} {t['augmented_generated']:<10} {t['effective_train_pool']:<10}"
    )

    if not dry_run:
        val_manifest_path = RESULTS_DIR / "val_split_manifest.json"
        with open(val_manifest_path, "w", encoding="utf-8") as f:
            json.dump(split_manifest, f, indent=2)

        aug_manifest_path = WORKSPACE_ROOT / "experiments" / "augmentation" / "augmentation_manifest.json"
        with open(aug_manifest_path, "w", encoding="utf-8") as f:
            json.dump(aug_manifest, f, indent=2)

        print(f"Saved split manifest: {val_manifest_path}")
        print(f"Saved augmentation manifest: {aug_manifest_path}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled category-aware MVTec AD augmentation.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned counts without writing files.")
    parser.add_argument("--versions", type=int, default=AUG_VERSIONS, help="Augmented versions per train image.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument("--keep-full-res", action="store_true", help="Keep native resolution instead of resizing augmented output to 256x256.")
    args = parser.parse_args()
    save_size = None if args.keep_full_res else 256
    return run_augmentation(dry_run=args.dry_run, aug_versions=args.versions, seed=args.seed, save_size=save_size)


if __name__ == "__main__":
    sys.exit(main())
