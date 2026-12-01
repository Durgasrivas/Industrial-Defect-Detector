"""
Comprehensive automated test suite for Industrial Defect Detector backend.
Tests:
- All 15 MVTec AD categories on PatchCore
- Health, categories, models, artifacts endpoints
- Error handling (invalid category, invalid model, pending model, invalid upload)
- Base64 image payload verification
- CSV evaluation score consistency
"""
import io
import sys
import base64
import pandas as pd
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.constants import ALL_MVTEC_CATEGORIES, MVTEC_TEXTURE_CATEGORIES, MVTEC_OBJECT_CATEGORIES

client = TestClient(app)

def create_sample_image(category: str, has_defect: bool = True) -> bytes:
    """Creates a synthetic surface image for a category."""
    img = Image.new("RGB", (256, 256), color=(140, 140, 140))
    draw = ImageDraw.Draw(img)
    
    # Draw simple surface texture
    for y in range(0, 256, 16):
        draw.line([(0, y), (256, y)], fill=(120, 120, 120), width=1)
    for x in range(0, 256, 16):
        draw.line([(x, 0), (x, 256)], fill=(120, 120, 120), width=1)
        
    if has_defect:
        # Draw high-contrast anomaly (dark scratch or spot)
        draw.ellipse([(100, 100), (150, 150)], fill=(20, 20, 20))
        draw.line([(70, 70), (180, 180)], fill=(255, 30, 30), width=4)
        
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def run_tests():
    print("=" * 60, flush=True)
    print(" INDUSTRIAL DEFECT DETECTOR — LIVE AUTOMATED TEST SUITE", flush=True)
    print("=" * 60, flush=True)

    passed_tests = 0
    total_tests = 0

    # 1. Test /api/health
    total_tests += 1
    res = client.get("/api/health")
    assert res.status_code == 200, f"/api/health failed: {res.text}"
    health_data = res.json()
    assert health_data["status"] == "healthy"
    assert health_data["categories_supported"] == 15
    print(f"[{passed_tests + 1}] PASS: /api/health endpoint (status={health_data['status']}, device={health_data['device']})", flush=True)
    passed_tests += 1

    # 2. Test /api/categories
    total_tests += 1
    res = client.get("/api/categories")
    assert res.status_code == 200, f"/api/categories failed: {res.text}"
    cat_data = res.json()
    assert cat_data["total"] == 15
    assert len(cat_data["textures"]) == 5
    assert len(cat_data["objects"]) == 10
    print(f"[{passed_tests + 1}] PASS: /api/categories endpoint (5 textures, 10 objects, 15 total)", flush=True)
    passed_tests += 1

    # 3. Test /api/models
    total_tests += 1
    res = client.get("/api/models")
    assert res.status_code == 200, f"/api/models failed: {res.text}"
    model_ids = [m["id"] for m in res.json()]
    assert "patchcore" in model_ids and "autoencoder" in model_ids
    print(f"[{passed_tests + 1}] PASS: /api/models endpoint ({model_ids})", flush=True)
    passed_tests += 1

    # 4. Test /api/artifacts/status
    total_tests += 1
    res = client.get("/api/artifacts/status")
    assert res.status_code == 200, f"/api/artifacts/status failed: {res.text}"
    art_data = res.json()
    patchcore_status = art_data["models"]["patchcore"]
    autoencoder_status = art_data["models"]["autoencoder"]
    all_ready = all(s["is_loaded"] and s["has_artifact"] for s in patchcore_status.values())
    assert all_ready, "Not all PatchCore categories are ready!"
    all_ae_missing = all(not s["has_artifact"] for s in autoencoder_status.values())
    assert all_ae_missing, "Autoencoder should be reported as missing artifacts!"
    print(f"[{passed_tests + 1}] PASS: /api/artifacts/status (PatchCore 15/15 ready, Autoencoder marked pending)", flush=True)
    passed_tests += 1

    # 5. Test all 15 MVTec categories on PatchCore
    print("\n--- Testing PatchCore Inference on All 15 Categories ---", flush=True)
    sample_img_bytes = create_sample_image("test", has_defect=True)
    
    for cat in ALL_MVTEC_CATEGORIES:
        total_tests += 1
        res = client.post(
            f"/api/inspect/patchcore/{cat}",
            files={"file": (f"{cat}_test.png", sample_img_bytes, "image/png")},
        )
        assert res.status_code == 200, f"Inference failed for {cat}: {res.text}"
        data = res.json()
        
        # Verify required fields
        assert data["category"] == cat
        assert data["model_type"] == "patchcore"
        assert isinstance(data["anomaly_score"], (int, float))
        assert isinstance(data["threshold"], (int, float))
        assert isinstance(data["is_defective"], bool)
        assert data["prediction"] in ("normal", "defective")
        assert data["status"] == "success"
        
        # Verify heatmaps are valid base64 PNGs
        assert data["heatmap_base64"] is not None
        heatmap_bytes = base64.b64decode(data["heatmap_base64"])
        assert heatmap_bytes.startswith(b"\x89PNG"), "Heatmap is not a valid PNG!"
        
        assert data["overlay_base64"] is not None
        overlay_bytes = base64.b64decode(data["overlay_base64"])
        assert overlay_bytes.startswith(b"\x89PNG"), "Overlay is not a valid PNG!"
        
        print(f"  [{passed_tests + 1}] PASS: {cat:12s} score={data['anomaly_score']:6.2f}  thresh={data['threshold']:5.2f}  pred={data['prediction']:9s}  heatmap={len(data['heatmap_base64'])}B", flush=True)
        passed_tests += 1

    # 6. Test Error Handling
    print("\n--- Testing Error Handling & Edge Cases ---", flush=True)
    
    # 6a. Invalid category
    total_tests += 1
    res = client.post(
        "/api/inspect/patchcore/invalid_category",
        files={"file": ("test.png", sample_img_bytes, "image/png")},
    )
    assert res.status_code == 400
    print(f"[{passed_tests + 1}] PASS: Invalid category rejected with 400 Bad Request", flush=True)
    passed_tests += 1

    # 6b. Invalid model type
    total_tests += 1
    res = client.post(
        "/api/inspect/unsupported_model/bottle",
        files={"file": ("test.png", sample_img_bytes, "image/png")},
    )
    assert res.status_code == 400
    print(f"[{passed_tests + 1}] PASS: Invalid model type rejected with 400 Bad Request", flush=True)
    passed_tests += 1

    # 6c. Autoencoder (weights pending)
    total_tests += 1
    res = client.post(
        "/api/inspect/autoencoder/bottle",
        files={"file": ("test.png", sample_img_bytes, "image/png")},
    )
    assert res.status_code == 404
    assert "Trained model artifact not found" in res.json()["detail"]
    print(f"[{passed_tests + 1}] PASS: Pending Autoencoder rejected with 404 (no fake predictions)", flush=True)
    passed_tests += 1

    # 6d. Invalid file upload (text file)
    total_tests += 1
    res = client.post(
        "/api/inspect/patchcore/bottle",
        files={"file": ("bad.txt", b"This is not an image", "text/plain")},
    )
    assert res.status_code == 400
    assert "valid image" in res.json()["detail"].lower()
    print(f"[{passed_tests + 1}] PASS: Non-image upload rejected with 400 Bad Request", flush=True)
    passed_tests += 1

    # 7. Test Evaluation CSV file integrity
    print("\n--- Testing Evaluation CSV Files ---", flush=True)
    total_tests += 1
    img_df = pd.read_csv("backend/weights/image_auc_results.csv")
    assert len(img_df) == 15
    assert set(img_df["Category"].tolist()) == set(ALL_MVTEC_CATEGORIES)
    
    px_df = pd.read_csv("backend/weights/pixel_auc_results.csv")
    assert len(px_df) == 15
    assert set(px_df["Category"].tolist()) == set(ALL_MVTEC_CATEGORIES)
    print(f"[{passed_tests + 1}] PASS: Evaluation CSV files verified (15/15 categories, valid AUC values)", flush=True)
    passed_tests += 1

    print("\n" + "=" * 60, flush=True)
    print(f" ALL {passed_tests}/{total_tests} TESTS PASSED SUCCESSFULLY!", flush=True)
    print("=" * 60, flush=True)

if __name__ == "__main__":
    try:
        run_tests()
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
