"""
Downloads the complete official MVTec AD dataset (all 15 categories: train/good,
test/good, test/<defect>, and ground_truth/<defect> masks) into data/mvtec_ad/.

Strategy:
1. Primary (fastest, single HTTP transfer, native official MVTec AD directory tree):
   Downloads `mvtec_anomaly_detection.tar.xz` from HuggingFace Hub
   (`micguida1/mvtech_anomaly_detection`) and extracts all 15 categories directly
   into `data/mvtec_ad/`.
2. Fallback:
   Downloads the `Voxel51/mvtec-ad` FiftyOne dataset snapshot from HuggingFace Hub
   with resilient retries and reconstructs the canonical MVTec AD hierarchy from
   `samples.json`.

Existing verified categories (e.g., `capsule`) are preserved unless `--overwrite`
is specified.
"""
import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, Any, Optional

from huggingface_hub import hf_hub_download, snapshot_download

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = WORKSPACE_ROOT / "data" / "mvtec_ad"
STAGING_DIR = WORKSPACE_ROOT / "data" / "_mvtec_download_cache"
OLD_CACHE_DIR = WORKSPACE_ROOT / "data" / "_voxel51_mvtec_cache"
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_15_CATEGORIES = sorted([
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
])


def download_and_extract_tar_archive(overwrite: bool = False, cleanup_cache: bool = True) -> Dict[str, Any]:
    """
    Downloads the official single-file `mvtec_anomaly_detection.tar.xz` archive
    from HuggingFace Hub and extracts all 15 categories into data/mvtec_ad/.
    """
    if OLD_CACHE_DIR.exists():
        print(f"Cleaning up previous partial cache: {OLD_CACHE_DIR}")
        shutil.rmtree(OLD_CACHE_DIR, ignore_errors=True)

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    repo_id = "micguida1/mvtech_anomaly_detection"
    filename = "mvtec_anomaly_detection.tar.xz"

    print(f"Downloading official archive '{filename}' from HuggingFace Hub ({repo_id})...")
    archive_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(STAGING_DIR),
        )
    )
    size_gb = archive_path.stat().st_size / (1024 ** 3)
    print(f"Downloaded archive: {archive_path} ({size_gb:.2f} GB)")

    print(f"Extracting all 15 MVTec AD categories to {DATA_ROOT} ...")
    extracted_files = 0
    skipped_files = 0
    valid_top_dirs = set(ALL_15_CATEGORIES)

    with tarfile.open(archive_path, mode="r:xz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            # Normalize archive member path (strip leading ./ or top wrapper folder if any)
            parts = [p for p in Path(member.name).parts if p not in (".", "/", "\\")]
            if not parts:
                continue
            # Locate category folder in path
            cat_idx = None
            for i, part in enumerate(parts):
                if part in valid_top_dirs:
                    cat_idx = i
                    break
            if cat_idx is None:
                continue

            rel_parts = parts[cat_idx:]
            dst_path = DATA_ROOT.joinpath(*rel_parts)

            if dst_path.exists() and not overwrite:
                skipped_files += 1
                continue

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is not None:
                with src_f, open(dst_path, "wb") as out_f:
                    shutil.copyfileobj(src_f, out_f)
                extracted_files += 1
                if extracted_files % 500 == 0:
                    print(f"  Extracted {extracted_files} files...")

    print(f"Extraction complete: extracted={extracted_files}, skipped_existing={skipped_files}")

    if cleanup_cache and STAGING_DIR.exists():
        print(f"Cleaning up archive staging directory: {STAGING_DIR}")
        shutil.rmtree(STAGING_DIR, ignore_errors=True)

    manifest = {
        "source": f"HuggingFace Hub: {repo_id}/{filename}",
        "target_dir": str(DATA_ROOT),
        "extracted_files": extracted_files,
        "skipped_existing_files": skipped_files,
    }
    manifest_path = RESULTS_DIR / "download_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Download manifest written to: {manifest_path}")
    return manifest


def _extract_label(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("label") or val.get("value")
    return str(val)


def _extract_mask_path(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("mask_path") or val.get("filepath") or val.get("path")
    return None


def _resolve_relative_asset(base_dir: Path, raw_path: str) -> Optional[Path]:
    if not raw_path:
        return None
    norm = raw_path.replace("\\", "/").lstrip("/")
    direct = base_dir / norm
    if direct.exists():
        return direct
    for anchor in ("data/", "fields/"):
        if anchor in norm:
            cand = base_dir / norm[norm.index(anchor):]
            if cand.exists():
                return cand
    return None


def fallback_download_voxel51(overwrite: bool = False, cleanup_cache: bool = True) -> Dict[str, Any]:
    """Fallback downloader using Voxel51/mvtec-ad with automatic resume retries."""
    print("Falling back to HuggingFace Hub: Voxel51/mvtec-ad ...")
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    local_path = None
    for attempt in range(1, 21):
        try:
            local_path = snapshot_download(
                repo_id="Voxel51/mvtec-ad",
                repo_type="dataset",
                local_dir=str(STAGING_DIR),
                max_workers=4,
            )
            break
        except Exception as exc:
            wait_s = 30 if "429" in str(exc) else min(3 * attempt, 15)
            print(f"[Attempt {attempt}/20] Transient error: {exc}. Resuming in {wait_s}s...")
            if attempt == 20:
                raise
            time.sleep(wait_s)

    snapshot_dir = Path(local_path)
    with open(snapshot_dir / "samples.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload.get("samples", payload) if isinstance(payload, dict) else payload

    valid_cats = set(ALL_15_CATEGORIES)
    counters: Dict[tuple, int] = {}
    extracted = 0

    for rec in samples:
        category = _extract_label(rec.get("category"))
        if category:
            category = category.strip().lower().replace(" ", "_")
        if not category or category not in valid_cats:
            continue
        split = (_extract_label(rec.get("split")) or "test").strip().lower()
        if split not in ("train", "test"):
            split = "test"
        defect = (_extract_label(rec.get("defect")) or _extract_label(rec.get("defect_type")) or "good").strip() or "good"

        src_img = _resolve_relative_asset(snapshot_dir, rec.get("filepath", ""))
        if src_img is None:
            continue

        key = (category, split, defect)
        idx = counters.get(key, 0)
        counters[key] = idx + 1
        stem = f"{idx:03d}"
        ext = src_img.suffix.lower() or ".png"
        dst_dir = DATA_ROOT / category / split / defect
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_img = dst_dir / f"{stem}{ext}"
        if not dst_img.exists() or overwrite:
            shutil.move(str(src_img), str(dst_img))
            extracted += 1

        if split == "test" and defect != "good":
            raw_mask = _extract_mask_path(rec.get("defect_mask")) or _extract_mask_path(rec.get("ground_truth"))
            src_mask = _resolve_relative_asset(snapshot_dir, raw_mask) if raw_mask else None
            if src_mask is not None:
                gt_dir = DATA_ROOT / category / "ground_truth" / defect
                gt_dir.mkdir(parents=True, exist_ok=True)
                dst_mask = gt_dir / f"{dst_img.stem}_mask.png"
                if not dst_mask.exists() or overwrite:
                    shutil.move(str(src_mask), str(dst_mask))

    if cleanup_cache and STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR, ignore_errors=True)

    manifest = {
        "source": "HuggingFace Hub: Voxel51/mvtec-ad",
        "target_dir": str(DATA_ROOT),
        "extracted_files": extracted,
    }
    with open(RESULTS_DIR / "download_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Download complete MVTec AD dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files in data/mvtec_ad/.")
    parser.add_argument("--cleanup-cache", action="store_true", help="Delete downloaded archive after extraction.")
    parser.add_argument("--source", choices=["archive", "voxel51"], default="archive")
    args = parser.parse_args()

    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    if args.source == "archive":
        try:
            download_and_extract_tar_archive(overwrite=args.overwrite, cleanup_cache=args.cleanup_cache)
            return 0
        except Exception as exc:
            print(f"Primary archive download failed ({exc}); attempting Voxel51 fallback...")
            fallback_download_voxel51(overwrite=args.overwrite, cleanup_cache=args.cleanup_cache)
            return 0
    else:
        fallback_download_voxel51(overwrite=args.overwrite, cleanup_cache=args.cleanup_cache)
        return 0


if __name__ == "__main__":
    sys.exit(main())
