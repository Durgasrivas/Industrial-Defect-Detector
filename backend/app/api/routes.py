"""
FastAPI route handlers for defect detector backend.
"""
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, status

from backend.app.config import settings
from backend.app.constants import (
    ALL_MVTEC_CATEGORIES,
    MVTEC_TEXTURE_CATEGORIES,
    MVTEC_OBJECT_CATEGORIES,
    MVTEC_CATEGORY_METADATA,
    SUPPORTED_MODEL_TYPES,
    MODEL_METADATA,
)
from backend.app.calibrated_thresholds import (
    get_recommended_scoring_mode,
    get_calibrated_threshold,
)
from backend.app.api.schemas import (
    CategoriesResponse,
    CategoryInfo,
    ModelInfo,
    SystemStatusResponse,
    InspectionResponse,
    InspectionHistoryResponse,
    StatsResponse,
)
from backend.app.core.history_store import history_store
from backend.app.ml.registry import registry
from backend.app.ml.preprocessor import preprocess_image
from backend.app.ml.utils.heatmap import anomaly_map_to_base64_heatmap

router = APIRouter()

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@router.get("/health")
def health_check():
    """Health check endpoint."""
    loaded_cats = (
        len(registry.patchcore_pipeline.memory_banks)
        if registry.patchcore_pipeline.is_loaded
        else 0
    )
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "device": settings.DEVICE,
        "categories_supported": len(ALL_MVTEC_CATEGORIES),
        "loaded_categories": loaded_cats,
        "patchcore_ready": registry.patchcore_pipeline.is_loaded,
    }


@router.get("/categories", response_model=CategoriesResponse)
def get_categories():
    """
    Returns all 15 MVTec AD categories partitioned by type (textures and objects),
    along with their active category-selective scoring mode and calibrated threshold.
    """
    def _build_cat_info(cat: str) -> CategoryInfo:
        mode = get_recommended_scoring_mode(cat)
        return CategoryInfo(
            id=cat,
            display_name=MVTEC_CATEGORY_METADATA[cat]["display_name"],
            type=MVTEC_CATEGORY_METADATA[cat]["type"],
            default_img_size=MVTEC_CATEGORY_METADATA[cat]["default_img_size"],
            channels=MVTEC_CATEGORY_METADATA[cat]["channels"],
            scoring_mode=mode,
            calibrated_threshold=round(float(get_calibrated_threshold(cat, mode=mode)), 4),
        )

    textures = [_build_cat_info(cat) for cat in MVTEC_TEXTURE_CATEGORIES]
    objects = [_build_cat_info(cat) for cat in MVTEC_OBJECT_CATEGORIES]
    all_cats = textures + objects

    return CategoriesResponse(
        total=len(all_cats),
        textures=textures,
        objects=objects,
        categories=all_cats,
    )


@router.get("/models", response_model=list[ModelInfo])
def get_models():
    """
    Returns list of supported unsupervised anomaly detection models.
    """
    return [
        ModelInfo(
            id=model_type,
            name=MODEL_METADATA[model_type]["name"],
            description=MODEL_METADATA[model_type]["description"],
            artifact_extension=MODEL_METADATA[model_type]["artifact_extension"],
        )
        for model_type in SUPPORTED_MODEL_TYPES
    ]


@router.get("/artifacts/status", response_model=SystemStatusResponse)
def get_artifact_status():
    """
    Scans the weights folder and reports whether trained model artifacts
    are present or missing for each of the 15 MVTec AD categories.
    """
    statuses = registry.get_status()
    return SystemStatusResponse(
        status="active",
        device=settings.DEVICE,
        models=statuses,
    )


@router.get("/stats", response_model=StatsResponse)
def get_system_stats():
    """
    Returns aggregated inspection statistics persisted in SQLite along with model readiness.
    """
    stats = history_store.get_stats()
    loaded_cats = (
        len(registry.patchcore_pipeline.memory_banks)
        if registry.patchcore_pipeline.is_loaded
        else 0
    )
    return StatsResponse(
        **stats,
        loaded_categories=loaded_cats,
        total_categories=len(ALL_MVTEC_CATEGORIES),
        device=settings.DEVICE,
    )


@router.get("/inspections", response_model=InspectionHistoryResponse)
def list_inspections(
    category: Optional[str] = Query(default=None, description="Filter by MVTec AD category"),
    status_filter: Optional[str] = Query(default=None, alias="status", description="'defective' or 'normal'"),
    limit: int = Query(default=100, ge=1, le=500),
):
    """Returns persisted inspection history records ordered newest-first."""
    items = history_store.list_records(category=category, status=status_filter, limit=limit)
    return InspectionHistoryResponse(
        total=len(items),
        items=[InspectionResponse(**item, status="success") for item in items],
    )


@router.delete("/inspections/{inspection_id}")
def delete_inspection(inspection_id: str):
    """Deletes a single inspection history record by ID."""
    deleted = history_store.delete_record(inspection_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection record '{inspection_id}' not found.",
        )
    return {"status": "deleted", "id": inspection_id}


@router.delete("/inspections")
def clear_inspections():
    """Clears all persisted inspection history records."""
    removed = history_store.clear_all()
    return {"status": "cleared", "deleted_count": removed}


@router.post("/models/{model_type}/{category}/load")
def load_model_weights(model_type: str, category: str):
    """
    Explicitly loads trained weights for a given model architecture and MVTec category.
    """
    if category not in ALL_MVTEC_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Category '{category}' is not a valid MVTec AD category.",
        )
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model type '{model_type}' is not supported.",
        )

    try:
        registry.load_model(model_type, category)
        return {
            "status": "success",
            "message": f"Successfully loaded weights for {model_type}/{category}.",
            "category": category,
            "model_type": model_type,
        }
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load weights: {str(e)}",
        )


@router.post("/inspect/{model_type}/{category}", response_model=InspectionResponse)
async def inspect_surface(
    model_type: str,
    category: str,
    file: UploadFile = File(...),
):
    """
    Performs surface defect detection on an uploaded inspection image.
    Strictly requires actual trained weights to be available.
    Will NOT output mock or simulated predictions.
    """
    if category not in ALL_MVTEC_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid category '{category}'. Must be one of the 15 MVTec AD categories.",
        )
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid model type '{model_type}'. Must be 'autoencoder' or 'patchcore'.",
        )

    # Check if real weights exist
    try:
        detector = registry.get_detector(model_type, category)
    except FileNotFoundError:
        expected_path = f"backend/weights/{model_type}/{category}.pth"
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Trained model artifact not found for {model_type} on category '{category}'. "
                f"Please place your trained model weights at '{expected_path}' to enable inference. "
                f"Mock or synthetic predictions are strictly disabled."
            ),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error loading model weights: {str(e)}",
        )

    # Validate file type and extension
    content_type = (file.content_type or "").lower()
    filename = file.filename or "uploaded_image.png"
    ext = Path(filename).suffix.lower()
    if not content_type.startswith("image/") and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be a valid image (PNG, JPEG, BMP, WEBP, or TIFF).",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded image exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB size limit.",
        )

    try:
        image = Image.open(BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError) as img_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not decode image file '{filename}': {str(img_err)}",
        )

    try:
        t0 = time.perf_counter()
        if model_type == "patchcore":
            result = registry.patchcore_pipeline.predict(
                image=image,
                category=category,
            )
            inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            saved = history_store.add_record(
                category=category,
                model_type=model_type,
                anomaly_score=result["anomaly_score"],
                threshold=result["threshold"],
                is_defective=result["is_defective"],
                prediction=result["prediction"],
                filename=filename,
                scoring_mode=result.get("scoring_mode"),
                policy=result.get("policy", "category_selective"),
                inference_time_ms=inference_ms,
                heatmap_base64=result["heatmap_base64"],
                overlay_base64=result["overlay_base64"],
            )
            return InspectionResponse(**saved, status="success")
        else:
            img_size = MVTEC_CATEGORY_METADATA[category]["default_img_size"]
            input_tensor = preprocess_image(
                image=image,
                model_type=model_type,
                image_size=img_size,
                device=settings.DEVICE,
            )
            result = detector.predict(input_tensor)
            inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            heatmap_b64 = anomaly_map_to_base64_heatmap(result["anomaly_map"])
            prediction = "defective" if result["is_defective"] else "normal"

            saved = history_store.add_record(
                category=category,
                model_type=model_type,
                anomaly_score=result["anomaly_score"],
                threshold=result["threshold"],
                is_defective=result["is_defective"],
                prediction=prediction,
                filename=filename,
                scoring_mode="reconstruction_mse",
                policy="autoencoder",
                inference_time_ms=inference_ms,
                heatmap_base64=heatmap_b64,
                overlay_base64=None,
            )
            return InspectionResponse(**saved, status="success")
    except RuntimeError as re:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(re),
        )
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference processing failed: {str(ex)}",
        )
