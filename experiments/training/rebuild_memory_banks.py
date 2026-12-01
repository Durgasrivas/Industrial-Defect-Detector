"""
Phase 3 Experimental Memory Bank Rebuild for PatchCore.

Guarantees:
1. Uses the exact frozen WideResNet50 feature extractor from backend/weights/feature_extractor.pth.
2. Uses the exact production preprocessing (256x256 BICUBIC, CenterCrop(256), ImageNet norm).
3. Extracts features ONLY from the 80% training split originals + their controlled augmented images
   (never validation images, never test images).
4. Uses greedy k-center (Farthest Point Sampling) coreset selection with random projection
   (PatchCore standard, Roth et al. CVPR 2022) to select up to 5,000 vectors x 1,024 dims per category.
5. Saves experimental memory banks separately to experiments/results/upgraded_memory_banks.pth.
   NEVER overwrites backend/weights/memory_banks.pth.
6. Writes experiments/results/bank_size_report.json comparing old vs new bank sizes and pools.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.app.ml.models.patchcore import build_wideresnet50_feature_extractor
from backend.app.ml.preprocessor import get_transforms
from experiments.augmentation.augmentation_config import ALL_15_CATEGORIES, SEED

WEIGHTS_DIR = WORKSPACE_ROOT / "backend" / "weights"
FEATURE_EXTRACTOR_PATH = WEIGHTS_DIR / "feature_extractor.pth"
PROD_MEMORY_BANKS_PATH = WEIGHTS_DIR / "memory_banks.pth"
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
AUG_DIR = WORKSPACE_ROOT / "experiments" / "augmentation" / "augmented_images"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CORESET_TARGET_SIZE = 5000
PROJECTION_DIM = 128


def greedy_kcenter_coreset(
    features: torch.Tensor,
    n_select: int,
    proj_dim: int = PROJECTION_DIM,
    seed: int = SEED,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Greedy Farthest Point Sampling (k-center) coreset selection matching PatchCore.
    Projects features to proj_dim for fast Euclidean distance approximation,
    then returns the selected full 1024-d vectors on CPU as float32.
    """
    n_total, dim = features.shape
    if n_total <= n_select:
        return features.cpu().float()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Random Gaussian projection matrix (Johnson-Lindenstrauss)
    if proj_dim and proj_dim < dim:
        proj_mat = torch.randn((dim, proj_dim), generator=gen, dtype=torch.float32) / np.sqrt(proj_dim)
        proj = (features.to(device) @ proj_mat.to(device))
    else:
        proj = features.to(device)

    norms_sq = (proj ** 2).sum(dim=1)  # (N,)
    start_idx = int(torch.randint(0, n_total, (1,), generator=gen).item())

    selected = [start_idx]
    # Initial squared distances to start_idx
    anchor = proj[start_idx]
    min_dist_sq = norms_sq + norms_sq[start_idx] - 2.0 * (proj @ anchor)
    min_dist_sq = torch.clamp(min_dist_sq, min=0.0)
    min_dist_sq[start_idx] = -1.0

    for _ in range(n_select - 1):
        next_idx = int(torch.argmax(min_dist_sq).item())
        selected.append(next_idx)
        anchor = proj[next_idx]
        dist_sq = norms_sq + norms_sq[next_idx] - 2.0 * (proj @ anchor)
        min_dist_sq = torch.minimum(min_dist_sq, torch.clamp(dist_sq, min=0.0))
        min_dist_sq[next_idx] = -1.0

    selected_tensor = torch.tensor(selected, dtype=torch.long)
    return features[selected_tensor].cpu().float()


def extract_features_for_paths(
    extractor: torch.nn.Module,
    image_paths: List[Path],
    device: str,
    batch_size: int = 16,
) -> torch.Tensor:
    transform = get_transforms(image_size=256, crop_size=256)
    all_patches: List[torch.Tensor] = []

    extractor.eval()
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    tensors.append(transform(im))
            batch = torch.stack(tensors, dim=0).to(device)
            feats = extractor(batch)  # (B, 1024, 16, 16)
            b, c, h, w = feats.shape
            patches = feats.permute(0, 2, 3, 1).reshape(-1, c).cpu().float()
            all_patches.append(patches)

    return torch.cat(all_patches, dim=0)


def rebuild_memory_banks(
    target_size: int = CORESET_TARGET_SIZE,
    batch_size: int = 16,
    seed: int = SEED,
) -> int:
    val_split_path = RESULTS_DIR / "val_split_manifest.json"
    if not val_split_path.exists():
        print("ERROR: val_split_manifest.json not found. Run augment_dataset.py first.")
        return 1

    with open(val_split_path, "r", encoding="utf-8") as f:
        split_manifest = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Rebuilding experimental PatchCore memory banks on device={device} (cap={target_size})...")

    # Load frozen WideResNet50 feature extractor
    extractor = build_wideresnet50_feature_extractor()
    state_dict = torch.load(FEATURE_EXTRACTOR_PATH, map_location=device, weights_only=False)
    extractor.load_state_dict(state_dict)
    extractor.to(device)
    extractor.eval()
    for p in extractor.parameters():
        p.requires_grad_(False)

    # Read original bank sizes for comparison (read-only)
    orig_banks = torch.load(PROD_MEMORY_BANKS_PATH, map_location="cpu", weights_only=False)

    upgraded_banks: Dict[str, torch.Tensor] = {}
    size_report: Dict[str, Any] = {
        "device": device,
        "coreset_target_size": target_size,
        "projection_dim": PROJECTION_DIM,
        "seed": seed,
        "categories": {},
    }

    print("-" * 92)
    print(f"{'Category':<14} {'Orig Imgs':<10} {'Aug Imgs':<10} {'Pool Vecs':<11} {'Old Bank':<14} {'New Bank':<14} {'Time(s)'}")
    print("-" * 92)

    total_start = time.time()
    for cat_idx, cat in enumerate(ALL_15_CATEGORIES):
        t0 = time.time()
        cat_split = split_manifest["categories"][cat]
        orig_paths = [WORKSPACE_ROOT / rel for rel in cat_split["train_images"]]

        cat_aug_dir = AUG_DIR / cat
        aug_paths = sorted(cat_aug_dir.glob("aug_v*.png")) if cat_aug_dir.exists() else []

        combined_paths = orig_paths + aug_paths
        pool = extract_features_for_paths(extractor, combined_paths, device=device, batch_size=batch_size)
        bank = greedy_kcenter_coreset(
            pool, n_select=target_size, proj_dim=PROJECTION_DIM, seed=seed + cat_idx, device=device
        )
        upgraded_banks[cat] = bank

        old_shape = list(orig_banks[cat].shape) if cat in orig_banks else None
        new_shape = list(bank.shape)
        elapsed = round(time.time() - t0, 2)

        size_report["categories"][cat] = {
            "train_original_images": len(orig_paths),
            "train_augmented_images": len(aug_paths),
            "total_training_images_used": len(combined_paths),
            "candidate_patch_vectors": int(pool.shape[0]),
            "old_bank_shape": old_shape,
            "new_bank_shape": new_shape,
            "build_seconds": elapsed,
        }

        print(
            f"{cat:<14} {len(orig_paths):<10} {len(aug_paths):<10} "
            f"{int(pool.shape[0]):<11} {str(old_shape):<14} {str(new_shape):<14} {elapsed:.2f}"
        )

    out_banks_path = RESULTS_DIR / "upgraded_memory_banks.pth"
    torch.save(upgraded_banks, out_banks_path)

    size_report["total_build_seconds"] = round(time.time() - total_start, 2)
    size_report["output_path"] = str(out_banks_path)
    size_report["output_size_bytes"] = out_banks_path.stat().st_size

    report_path = RESULTS_DIR / "bank_size_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(size_report, f, indent=2)

    print("-" * 92)
    print(f"Saved experimental memory banks: {out_banks_path} ({out_banks_path.stat().st_size / (1024*1024):.1f} MB)")
    print(f"Saved bank size report: {report_path}")
    print(f"Total build time: {size_report['total_build_seconds']:.2f}s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild experimental PatchCore memory banks.")
    parser.add_argument("--cap", type=int, default=CORESET_TARGET_SIZE, help="Max vectors per category.")
    parser.add_argument("--batch-size", type=int, default=16, help="Feature extraction batch size.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    args = parser.parse_args()
    return rebuild_memory_banks(target_size=args.cap, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    sys.exit(main())
