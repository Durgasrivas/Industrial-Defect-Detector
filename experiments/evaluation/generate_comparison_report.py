"""
Phase 6 Comparison Report Generator.
Reads original and upgraded evaluation JSONs, augmentation manifest, and bank size report,
and produces experiments/results/comparison_report.md with honest measured comparisons.
"""
import json
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = WORKSPACE_ROOT / "experiments" / "results"
AUG_MANIFEST_PATH = WORKSPACE_ROOT / "experiments" / "augmentation" / "augmentation_manifest.json"


def generate_report() -> int:
    orig_path = RESULTS_DIR / "evaluation_original.json"
    upg_path = RESULTS_DIR / "evaluation_upgraded.json"
    bank_path = RESULTS_DIR / "bank_size_report.json"

    if not orig_path.exists() or not upg_path.exists():
        print("ERROR: Both evaluation_original.json and evaluation_upgraded.json must exist.")
        return 1

    with open(orig_path, "r", encoding="utf-8") as f:
        orig = json.load(f)
    with open(upg_path, "r", encoding="utf-8") as f:
        upg = json.load(f)

    bank_report = json.loads(bank_path.read_text(encoding="utf-8")) if bank_path.exists() else None
    aug_manifest = json.loads(AUG_MANIFEST_PATH.read_text(encoding="utf-8")) if AUG_MANIFEST_PATH.exists() else None

    lines = [
        "# PatchCore Upgrade Evaluation & Comparison Report (MVTec AD)",
        "",
        "## 1. Executive Summary",
        "",
        "| Metric | Original Production Model | Upgraded Experimental Model | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]

    o_ov = orig["overall"]
    u_ov = upg["overall"]
    metrics = [
        ("Categories Evaluated", "categories_evaluated", "{:d}", False),
        ("Mean Image ROC-AUC", "mean_image_roc_auc", "{:.4f}", True),
        ("Mean Pixel ROC-AUC", "mean_pixel_roc_auc", "{:.4f}", True),
        ("Mean Normal FPR (lower is better)", "mean_fpr", "{:.4f}", False),
        ("Mean Defect Recall (TPR)", "mean_recall", "{:.4f}", True),
        ("Mean Precision", "mean_precision", "{:.4f}", True),
        ("Mean F1-Score", "mean_f1", "{:.4f}", True),
        ("Mean Inference Time (ms/img)", "mean_inference_ms", "{:.2f}", False),
    ]
    for label, key, fmt, _ in metrics:
        ov_val = o_ov[key]
        uv_val = u_ov[key]
        delta = uv_val - ov_val
        delta_str = f"{delta:+.4f}" if isinstance(ov_val, float) else f"{delta:+d}"
        lines.append(f"| {label} | {fmt.format(ov_val)} | {fmt.format(uv_val)} | {delta_str} |")

    lines.extend([
        f"| Memory Banks Size (MB) | {orig['banks_size_mb']:.2f} | {upg['banks_size_mb']:.2f} | {upg['banks_size_mb'] - orig['banks_size_mb']:+.2f} |",
        f"| Aggregate Confusion (TN/FP/FN/TP) | {o_ov['total_tn']}/{o_ov['total_fp']}/{o_ov['total_fn']}/{o_ov['total_tp']} | {u_ov['total_tn']}/{u_ov['total_fp']}/{u_ov['total_fn']}/{u_ov['total_tp']} | FP: {u_ov['total_fp'] - o_ov['total_fp']:+d}, FN: {u_ov['total_fn'] - o_ov['total_fn']:+d} |",
        "",
    ])

    if aug_manifest and bank_report:
        lines.extend([
            "## 2. Training Data & Memory Bank Comparison",
            "",
            "| Category | Total train/good | Train Split (80%) | Val Held-Out (20%) | Augmented Gen | Effective Train Pool | Candidate Patch Pool | Old Bank | New Bank |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cat, c_aug in aug_manifest["categories"].items():
            c_bank = bank_report["categories"].get(cat, {})
            lines.append(
                f"| {cat} | {c_aug['total_train_good']} | {c_aug['train_originals']} | "
                f"{c_aug['val_unaugmented']} | {c_aug['augmented_generated']} | "
                f"{c_aug['effective_train_pool']} | {c_bank.get('candidate_patch_vectors', '-')} | "
                f"{c_bank.get('old_bank_shape', '-')} | {c_bank.get('new_bank_shape', '-')} |"
            )
        lines.append("")

    lines.extend([
        "## 3. Category-Wise Performance Comparison (Untouched MVTec AD Test Set)",
        "",
        "| Category | Policy | Orig Img AUC | Upg Img AUC | Orig Pix AUC | Upg Pix AUC | Orig FPR | Upg FPR | Orig Recall | Upg Recall | Orig F1 | Upg F1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cat in sorted(orig["categories"].keys()):
        oc = orig["categories"][cat]
        uc = upg["categories"][cat]
        lines.append(
            f"| {cat} | {oc['scoring_mode']} | {oc['image_roc_auc']:.4f} | {uc['image_roc_auc']:.4f} | "
            f"{oc['pixel_roc_auc']:.4f} | {uc['pixel_roc_auc']:.4f} | {oc['fpr']:.4f} | {uc['fpr']:.4f} | "
            f"{oc['tpr_recall']:.4f} | {uc['tpr_recall']:.4f} | {oc['f1_score']:.4f} | {uc['f1_score']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Production Promotion Decision",
        "",
        "Production weights (`backend/weights/memory_banks.pth`) remain untouched until a formal promotion decision is approved based on the measured metrics above.",
        "",
    ])

    out_path = RESULTS_DIR / "comparison_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated comparison report at: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(generate_report())
