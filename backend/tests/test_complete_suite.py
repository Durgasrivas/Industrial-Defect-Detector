"""
Comprehensive automated test suite for the Industrial Surface-Defect Detector:
- Model artifact shapes & PatchCore pipeline loading
- Category-selective scoring policy validation across all 15 MVTec AD categories
- Upload validation (non-image, empty, corrupted image, invalid category/model)
- End-to-end PatchCore inference on genuine MVTec AD capsule normal & defective images
- SQLite inspection history persistence & stats endpoint
"""
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.constants import ALL_MVTEC_CATEGORIES
from backend.app.calibrated_thresholds import (
    get_recommended_scoring_mode,
    get_calibrated_threshold,
)
from backend.app.ml.registry import registry
from backend.app.core.history_store import history_store

client = TestClient(app)
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
CAPSULE_DIR = WORKSPACE_ROOT / "data" / "mvtec_ad" / "capsule"

CENTERED_OBJECTS = {"bottle", "capsule", "hazelnut", "metal_nut", "pill", "toothbrush"}
UNMASKED_CATEGORIES = {"carpet", "grid", "leather", "tile", "wood", "cable", "screw", "transistor", "zipper"}


def test_patchcore_memory_banks_loaded_with_expected_shapes():
    assert registry.patchcore_pipeline.is_loaded, "PatchCore pipeline must load production weights."
    assert len(registry.patchcore_pipeline.memory_banks) == 15
    for cat in ALL_MVTEC_CATEGORIES:
        bank = registry.patchcore_pipeline.memory_banks[cat]
        assert tuple(bank.shape) == (5000, 1024), f"Unexpected bank shape for {cat}: {bank.shape}"


def test_category_selective_scoring_policy():
    assert CENTERED_OBJECTS | UNMASKED_CATEGORIES == set(ALL_MVTEC_CATEGORIES)
    assert CENTERED_OBJECTS.isdisjoint(UNMASKED_CATEGORIES)

    for cat in CENTERED_OBJECTS:
        assert get_recommended_scoring_mode(cat) == "border_masked_topk"
        assert get_calibrated_threshold(cat, mode="auto") > 0

    for cat in UNMASKED_CATEGORIES:
        assert get_recommended_scoring_mode(cat) == "original"
        assert get_calibrated_threshold(cat, mode="auto") > 0


def test_categories_include_policy_and_threshold():
    res = client.get("/api/categories")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 15
    for c in data["categories"]:
        assert c["scoring_mode"] in {"border_masked_topk", "original"}
        assert c["calibrated_threshold"] is not None and c["calibrated_threshold"] > 0


def test_inspect_validation_rejects_bad_inputs():
    # 1. Invalid category
    res = client.post(
        "/api/inspect/patchcore/not_a_category",
        files={"file": ("test.png", b"dummy", "image/png")},
    )
    assert res.status_code == 400

    # 2. Invalid model type
    res = client.post(
        "/api/inspect/unknown_model/capsule",
        files={"file": ("test.png", b"dummy", "image/png")},
    )
    assert res.status_code == 400

    # 3. Non-image upload
    res = client.post(
        "/api/inspect/patchcore/capsule",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert res.status_code == 400

    # 4. Empty upload
    res = client.post(
        "/api/inspect/patchcore/capsule",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert res.status_code == 400

    # 5. Corrupted image bytes
    res = client.post(
        "/api/inspect/patchcore/capsule",
        files={"file": ("corrupt.png", b"not-valid-png-bytes", "image/png")},
    )
    assert res.status_code == 400


def test_real_capsule_inference_and_history_persistence():
    normal_img = CAPSULE_DIR / "test" / "good" / "000.png"
    defect_img = CAPSULE_DIR / "test" / "crack" / "000.png"
    if not normal_img.exists() or not defect_img.exists():
        pytest.skip("Local MVTec capsule test images not present.")

    created_ids = []
    try:
        # Normal capsule inference
        res_norm = client.post(
            "/api/inspect/patchcore/capsule",
            files={"file": ("000.png", normal_img.read_bytes(), "image/png")},
        )
        assert res_norm.status_code == 200
        norm_data = res_norm.json()
        created_ids.append(norm_data["id"])
        assert norm_data["category"] == "capsule"
        assert norm_data["scoring_mode"] == "border_masked_topk"
        assert norm_data["heatmap_base64"]
        assert norm_data["overlay_base64"]
        assert norm_data["inference_time_ms"] > 0

        # Defective capsule inference
        res_def = client.post(
            "/api/inspect/patchcore/capsule",
            files={"file": ("000_crack.png", defect_img.read_bytes(), "image/png")},
        )
        assert res_def.status_code == 200
        def_data = res_def.json()
        created_ids.append(def_data["id"])
        assert def_data["is_defective"] is True
        assert def_data["prediction"] == "defective"
        assert def_data["anomaly_score"] > norm_data["anomaly_score"]

        # Verify SQLite persistence via /api/inspections and /api/stats
        hist_res = client.get("/api/inspections", params={"category": "capsule", "limit": 20})
        assert hist_res.status_code == 200
        hist_ids = {item["id"] for item in hist_res.json()["items"]}
        assert set(created_ids).issubset(hist_ids)

        stats_res = client.get("/api/stats")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["total_inspections"] >= 2
        assert stats["loaded_categories"] == 15
    finally:
        for rec_id in created_ids:
            history_store.delete_record(rec_id)
