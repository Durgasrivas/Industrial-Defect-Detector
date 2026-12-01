"""
Unit and integration tests for Defect Detector API endpoints and architectures.
"""
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.constants import (
    ALL_MVTEC_CATEGORIES,
    MVTEC_TEXTURE_CATEGORIES,
    MVTEC_OBJECT_CATEGORIES,
    SUPPORTED_MODEL_TYPES,
)
from backend.app.ml.models.autoencoder import ConvAutoencoder
from backend.app.ml.models.patchcore import PatchCoreFeatureExtractor
import torch

client = TestClient(app)

def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["categories_supported"] == 15

def test_categories_endpoint_has_all_15_mvtec_categories():
    response = client.get("/api/categories")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 15
    assert len(data["textures"]) == 5
    assert len(data["objects"]) == 10
    
    category_ids = {c["id"] for c in data["categories"]}
    assert category_ids == set(ALL_MVTEC_CATEGORIES)
    
    texture_ids = {c["id"] for c in data["textures"]}
    assert texture_ids == set(MVTEC_TEXTURE_CATEGORIES)
    
    object_ids = {c["id"] for c in data["objects"]}
    assert object_ids == set(MVTEC_OBJECT_CATEGORIES)

def test_models_endpoint():
    response = client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    model_ids = [m["id"] for m in models]
    assert "autoencoder" in model_ids
    assert "patchcore" in model_ids

def test_artifacts_status_endpoint():
    response = client.get("/api/artifacts/status")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert "autoencoder" in data["models"]
    assert "patchcore" in data["models"]
    for cat in ALL_MVTEC_CATEGORIES:
        assert cat in data["models"]["autoencoder"]
        assert cat in data["models"]["patchcore"]

def test_inspect_rejects_missing_model_artifacts_without_mocking():
    """
    Ensures the system does NOT mock or fake predictions when weights are missing.
    Must return 404 with informative detail.
    """
    # Create a small dummy image in memory
    from io import BytesIO
    from PIL import Image
    
    img = Image.new("RGB", (256, 256), color="red")
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/api/inspect/autoencoder/bottle",
        files={"file": ("test.png", buf.getvalue(), "image/png")}
    )
    # Must fail because no real trained artifact has been supplied yet
    assert response.status_code == 404
    data = response.json()
    assert "Trained model artifact not found" in data["detail"]
    assert "Mock or synthetic predictions are strictly disabled" in data["detail"]

def test_autoencoder_architecture():
    """Validates PyTorch ConvAutoencoder forward pass shape."""
    model = ConvAutoencoder(in_channels=3, latent_dim=128)
    dummy_input = torch.randn(1, 3, 256, 256)
    output = model(dummy_input)
    assert output.shape == (1, 3, 256, 256)

def test_patchcore_feature_extractor_architecture():
    """Validates PatchCore feature extractor multi-scale output shapes."""
    extractor = PatchCoreFeatureExtractor(backbone_name="wide_resnet50_2")
    dummy_input = torch.randn(1, 3, 256, 256)
    features = extractor(dummy_input)
    assert len(features) == 2
    # Layer 2 and Layer 3 spatial features
    assert features[0].ndim == 4
    assert features[1].ndim == 4
