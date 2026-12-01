"""
Heatmap and visual overlay utilities for defect localization.
Produces both isolated defect heatmaps and alpha-blended overlays on the original image.
"""
import io
import base64
from typing import Tuple, Optional
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

def get_jet_rgb(normalized: np.ndarray) -> np.ndarray:
    """
    Applies standard Jet colormap to a [0, 1] normalized 2D numpy array.
    Returns RGB array with shape (H, W, 3) in range [0, 255].
    """
    val = np.clip(normalized, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(val * 4.0 - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(val * 4.0 - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(val * 4.0 - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

def normalize_anomaly_map(anomaly_map: np.ndarray) -> np.ndarray:
    """Normalize numpy anomaly map to range [0, 1]."""
    amin = float(anomaly_map.min())
    amax = float(anomaly_map.max())
    if amax - amin > 1e-8:
        return (anomaly_map - amin) / (amax - amin)
    return np.zeros_like(anomaly_map, dtype=np.float32)

def generate_heatmap_and_overlay(
    anomaly_map: np.ndarray,
    original_image: Image.Image,
    target_size: Tuple[int, int] = (256, 256),
    sigma: float = 4.0,
    alpha: float = 0.45,
) -> Tuple[str, str, np.ndarray]:
    """
    Processes the raw anomaly map:
    1. Upsamples to target_size (e.g. 256x256).
    2. Applies Gaussian filtering for smooth defect localization.
    3. Generates normalized Jet heatmap.
    4. Blends heatmap with original image to create an inspection overlay.
    
    Returns:
        (heatmap_base64, overlay_base64, normalized_map)
    """
    # 1. Bilinear upsample raw (e.g. 16x16) anomaly map to target_size
    raw_pil = Image.fromarray(anomaly_map.astype(np.float32))
    upsampled = np.array(raw_pil.resize(target_size, resample=Image.Resampling.BILINEAR))

    # 2. Gaussian smoothing
    if sigma > 0:
        smoothed = gaussian_filter(upsampled, sigma=sigma)
    else:
        smoothed = upsampled

    # 3. Normalization to [0, 1]
    normalized_map = normalize_anomaly_map(smoothed)

    # 4. Generate colorized heatmap (Jet colormap)
    heatmap_rgb = get_jet_rgb(normalized_map)
    heatmap_img = Image.fromarray(heatmap_rgb)

    # 5. Generate alpha-blended overlay with original image
    orig_resized = original_image.convert("RGB").resize(target_size, resample=Image.Resampling.BILINEAR)
    orig_np = np.array(orig_resized, dtype=np.float32)
    heat_np = heatmap_rgb.astype(np.float32)

    overlay_np = (orig_np * (1.0 - alpha) + heat_np * alpha).clip(0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_np)

    # Convert to base64
    buf_heat = io.BytesIO()
    heatmap_img.save(buf_heat, format="PNG")
    heatmap_b64 = base64.b64encode(buf_heat.getvalue()).decode("utf-8")

    buf_over = io.BytesIO()
    overlay_img.save(buf_over, format="PNG")
    overlay_b64 = base64.b64encode(buf_over.getvalue()).decode("utf-8")

    return heatmap_b64, overlay_b64, normalized_map

def anomaly_map_to_base64_heatmap(
    anomaly_map: np.ndarray,
    target_size: Tuple[int, int] = (256, 256)
) -> str:
    """Legacy helper for backward compatibility."""
    normalized = normalize_anomaly_map(anomaly_map)
    rgb = get_jet_rgb(normalized)
    img = Image.fromarray(rgb).resize(target_size, resample=Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
