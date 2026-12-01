"""
Phase 5 Complete 15-Category Evaluation Script.

Evaluates either the 'original' production model or the 'upgraded' experimental model
on the EXACT SAME untouched MVTec AD test set using identical preprocessing,
feature extraction, and category-selective scoring policies.

Reports per-category and overall:
- Image ROC-AUC
- Pixel ROC-AUC (with 256x256 upsampled + Gaussian-smoothed heatmap matching production)
- Normal-image False-Positive Rate (FPR)
- True-Positive Rate / Defect Recall (TPR)
- Precision, F1-score, Accuracy
- Confusion Matrix (TN, FP, FN, TP)
- Mean inference time (ms/image) and memory bank footprint (MB)
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, confusion_matrix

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

DATA_ROOT = WORKSPACE_ROOT / "data" / "mvtec_ad"
WEIGHTS_DIR = WORKSPACE_ROOT / "backend" / "weights"
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def compute_score(raw_map: np.ndarray, mode: str) -> float:
    h, w = raw_map.shape
    if mode == "border_masked_topk":
        pad = DEFAULT_BORDER_PAD
        inner = raw_map[pad : h - pad, pad : w - pad].reshape(-1)
        k = min(DEFAULT_TOP_K, len(inner))
        return float(np.mean(np.sort(inner)[-k:]))
    elif mode == "border_masked_max":
        pad = DEFAULT_BORDER_PAD
        return float(np.max(raw_map[pad : h - pad, pad : w - pad]))
    else:
        return float(np.max(raw_map))


def upsample_anomaly_map(raw_map: np.ndarray, target_size: Tuple[int, int] = (256, 256), sigma: float = 4.0) -> np.ndarray:
    raw_pil = Image.fromarray(raw_map.astype(np.float32))
    resized = np.asarray(raw_pil.resize(target_size, resample=Image.Resampling.BILINEAR), dtype=np.float32)
    if sigma > 0:
        resized = gaussian_filter(resized, sigma=sigma)
    return resized


def load_binary_mask(mask_path: Path, target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    with Image.open(mask_path) as m:
        m_gray = m.convert("L").resize(target_size, resample=Image.Resampling.NEAREST)
        arr = (np.asarray(m_gray) > 127).astype(np.uint8)
    return arr


def evaluate_model(model_variant: str, threshold_percentile: str = "active") -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feature_extractor_path = WEIGHTS_DIR / "feature_extractor.pth"

    if model_variant == "original":
        banks_path = WEIGHTS_DIR / "memory_banks.pth"
        upgraded_thr_data = None
    else:
        banks_path = RESULTS_DIR / "upgraded_memory_banks.pth"
        thr_path = RESULTS_DIR / "upgraded_thresholds.json"
        if not banks_path.exists() or not thr_path.exists():
            print("ERROR: Upgraded memory banks or thresholds not found. Run Phases 3 & 4 first.")
            return 1
        with open(thr_path, "r", encoding="utf-8") as f:
            upgraded_thr_data = json.load(f)

    extractor = build_wideresnet50_feature_extractor()
    extractor.load_state_dict(torch.load(feature_extractor_path, map_location=device, weights_only=False))
    extractor.to(device)
    extractor.eval()

    banks = torch.load(banks_path, map_location=device, weights_only=False)
    banks_file_mb = round(banks_path.stat().st_size / (1024 * 1024), 2)

    results: Dict[str, Any] = {
        "model_variant": model_variant,
        "threshold_percentile": threshold_percentile,
        "banks_path": str(banks_path),
        "banks_size_mb": banks_file_mb,
        "device": device,
        "categories": {},
        "skipped_categories": [],
        "overall": {},
    }

    print(f"Evaluating '{model_variant}' model (threshold={threshold_percentile}) on device={device}...")
    print("-" * 116)
    print(
        f"{'Category':<13} {'Policy':<18} {'Thr':<7} {'ImgAUC':<8} {'PixAUC':<8} "
        f"{'FPR':<7} {'Recall':<7} {'Prec':<7} {'F1':<7} {'TN/FP/FN/TP':<16} {'ms/img'}"
    )
    print("-" * 116)

    for cat in ALL_15_CATEGORIES:
        cat_dir = DATA_ROOT / cat
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        if not test_dir.exists():
            results["skipped_categories"].append(cat)
            continue

        mode = get_recommended_scoring_mode(cat)
        if model_variant == "original":
            threshold = float(get_calibrated_threshold(cat, mode=mode))
        else:
            cat_thr = upgraded_thr_data["categories"][cat]
            if threshold_percentile == "active":
                threshold = float(cat_thr["active_threshold"])
            else:
                threshold = float(cat_thr[threshold_percentile])

        bank = banks[cat].to(device)

        y_true: List[int] = []
        y_scores: List[float] = []
        pixel_gts: List[np.ndarray] = []
        pixel_preds: List[np.ndarray] = []
        inference_times_ms: List[float] = []

        # Collect test/good (label=0) and test/<defect> (label=1)
        samples: List[Tuple[Path, int, Path | None]] = []
        for p in list_images(test_dir / "good"):
            samples.append((p, 0, None))
        for d in sorted(x for x in test_dir.iterdir() if x.is_dir() and x.name != "good"):
            for p in list_images(d):
                m_path = gt_dir / d.name / f"{p.stem}_mask.png"
                if not m_path.exists():
                    alt = gt_dir / d.name / f"{p.stem}.png"
                    m_path = alt if alt.exists() else None
                samples.append((p, 1, m_path))

        if not samples:
            results["skipped_categories"].append(cat)
            continue

        with torch.no_grad():
            for img_path, label, mask_path in samples:
                with Image.open(img_path) as im:
                    im.load()
                    t0 = time.perf_counter()
                    inp = preprocess_image(im, model_type="patchcore", image_size=256, device=device)
                    feats = extractor(inp)
                    _, c, h, w = feats.shape
                    patches = feats.squeeze(0).permute(1, 2, 0).reshape(-1, c)
                    dists = torch.cdist(patches, bank)
                    min_dists, _ = torch.min(dists, dim=1)
                    raw_map = min_dists.reshape(h, w).cpu().numpy()
                    score = compute_score(raw_map, mode)
                    t1 = time.perf_counter()

                inference_times_ms.append((t1 - t0) * 1000.0)
                y_true.append(label)
                y_scores.append(score)

                up_map = upsample_anomaly_map(raw_map, target_size=(256, 256), sigma=4.0)
                if label == 0:
                    gt_mask = np.zeros((256, 256), dtype=np.uint8)
                elif mask_path is not None:
                    gt_mask = load_binary_mask(mask_path, target_size=(256, 256))
                else:
                    gt_mask = None

                if gt_mask is not None:
                    pixel_gts.append(gt_mask.reshape(-1))
                    pixel_preds.append(up_map.reshape(-1))

        y_true_arr = np.array(y_true, dtype=np.int32)
        y_scores_arr = np.array(y_scores, dtype=np.float64)
        y_pred_arr = (y_scores_arr > threshold).astype(np.int32)

        img_auc = float(roc_auc_score(y_true_arr, y_scores_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = float((tp + tn) / len(y_true_arr))

        if pixel_gts:
            all_px_gt = np.concatenate(pixel_gts)
            all_px_pred = np.concatenate(pixel_preds)
            pix_auc = float(roc_auc_score(all_px_gt, all_px_pred)) if len(np.unique(all_px_gt)) > 1 else 0.0
        else:
            pix_auc = 0.0

        mean_ms = float(np.mean(inference_times_ms))
        normal_scores = y_scores_arr[y_true_arr == 0]
        defect_scores = y_scores_arr[y_true_arr == 1]

        results["categories"][cat] = {
            "scoring_mode": mode,
            "threshold": round(threshold, 4),
            "n_test_good": int(tn + fp),
            "n_test_defective": int(tp + fn),
            "image_roc_auc": round(img_auc, 4),
            "pixel_roc_auc": round(pix_auc, 4),
            "fpr": round(fpr, 4),
            "tpr_recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "normal_score_mean": round(float(normal_scores.mean()), 4) if len(normal_scores) else None,
            "normal_score_max": round(float(normal_scores.max()), 4) if len(normal_scores) else None,
            "defect_score_mean": round(float(defect_scores.mean()), 4) if len(defect_scores) else None,
            "defect_score_min": round(float(defect_scores.min()), 4) if len(defect_scores) else None,
            "mean_inference_ms": round(mean_ms, 2),
        }

        cm_str = f"{tn}/{fp}/{fn}/{tp}"
        print(
            f"{cat:<13} {mode:<18} {threshold:<7.2f} {img_auc:<8.4f} {pix_auc:<8.4f} "
            f"{fpr:<7.4f} {recall:<7.4f} {precision:<7.4f} {f1:<7.4f} {cm_str:<16} {mean_ms:.1f}"
        )

    evaluated = list(results["categories"].values())
    if evaluated:
        results["overall"] = {
            "categories_evaluated": len(evaluated),
            "mean_image_roc_auc": round(float(np.mean([c["image_roc_auc"] for c in evaluated])), 4),
            "mean_pixel_roc_auc": round(float(np.mean([c["pixel_roc_auc"] for c in evaluated])), 4),
            "mean_fpr": round(float(np.mean([c["fpr"] for c in evaluated])), 4),
            "mean_recall": round(float(np.mean([c["tpr_recall"] for c in evaluated])), 4),
            "mean_precision": round(float(np.mean([c["precision"] for c in evaluated])), 4),
            "mean_f1": round(float(np.mean([c["f1_score"] for c in evaluated])), 4),
            "mean_accuracy": round(float(np.mean([c["accuracy"] for c in evaluated])), 4),
            "mean_inference_ms": round(float(np.mean([c["mean_inference_ms"] for c in evaluated])), 2),
            "total_tn": sum(c["confusion_matrix"]["tn"] for c in evaluated),
            "total_fp": sum(c["confusion_matrix"]["fp"] for c in evaluated),
            "total_fn": sum(c["confusion_matrix"]["fn"] for c in evaluated),
            "total_tp": sum(c["confusion_matrix"]["tp"] for c in evaluated),
        }
        ov = results["overall"]
        print("-" * 116)
        print(
            f"{'OVERALL':<13} {'mean (' + str(ov['categories_evaluated']) + ' cats)':<18} {'-':<7} "
            f"{ov['mean_image_roc_auc']:<8.4f} {ov['mean_pixel_roc_auc']:<8.4f} "
            f"{ov['mean_fpr']:<7.4f} {ov['mean_recall']:<7.4f} {ov['mean_precision']:<7.4f} "
            f"{ov['mean_f1']:<7.4f} "
            f"{ov['total_tn']}/{ov['total_fp']}/{ov['total_fn']}/{ov['total_tp']:<10} "
            f"{ov['mean_inference_ms']:.1f}"
        )

    suffix = f"{model_variant}" if threshold_percentile == "active" else f"{model_variant}_{threshold_percentile}"
    out_path = RESULTS_DIR / f"evaluation_{suffix}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore across MVTec AD test set.")
    parser.add_argument("--model", choices=["original", "upgraded"], required=True)
    parser.add_argument(
        "--percentile",
        choices=["active", "p95", "p97", "p99", "p995"],
        default="active",
        help="Threshold percentile to use when evaluating the upgraded model.",
    )
    args = parser.parse_args()
    return evaluate_model(args.model, threshold_percentile=args.percentile)


if __name__ == "__main__":
    sys.exit(main())
