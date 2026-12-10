import base64
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_ENTRY_BYTES = 25 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
from pydantic import BaseModel, Field
from scipy.ndimage import binary_dilation, label

from app.ml.profiler import DatasetValidationError
from app.schemas.preprocessing import ImagePreprocessingSpec

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_SPLIT_FOLDER_NAMES = {"train", "val", "valid", "validation", "test"}
_SPLIT_FOLDER_MAP = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


class ImageFeatureConfig(BaseModel):
    """Configurable, dataset-agnostic image preprocessing and feature extraction settings."""

    grid_size: int = Field(default=16, ge=8, le=64)
    color_mode: Literal["rgb", "grayscale"] = "rgb"
    foreground_crop: bool = True
    preserve_aspect_ratio: bool = True
    center_on_canvas: bool = True
    padding_ratio: float = Field(default=0.08, ge=0.0, le=0.35)
    normalize_intensity: bool = True
    canonicalize_polarity: bool = True
    exclude_grid_dots: bool = True
    contrast_enhancement: Literal["none", "autocontrast", "equalize"] = "none"
    noise_reduction: Literal["none", "median_filter", "gaussian_blur", "border_speckle_removal"] = (
        "border_speckle_removal"
    )
    include_pixels: bool = True
    extract_hog: bool = True
    hog_cells: int = Field(default=4, ge=2, le=8)
    hog_bins: int = Field(default=8, ge=4, le=12)
    include_color_stats: bool = True
    extract_lbp: bool = False
    extract_color_hist: bool = False
    color_hist_bins: int = Field(default=8, ge=4, le=32)
    extract_edge_descriptors: bool = False
    extract_texture_stats: bool = False

    @classmethod
    def from_app_settings(
        cls,
        app_settings: Any,
        *,
        grid_size: Optional[int] = None,
        extract_hog: Optional[bool] = None,
        include_color_stats: Optional[bool] = None,
    ) -> "ImageFeatureConfig":
        """Build a canonical ImageFeatureConfig shared between training ingestion and inference."""
        return cls(
            grid_size=grid_size if grid_size is not None else int(getattr(app_settings, "image_grid_size", 16)),
            foreground_crop=bool(getattr(app_settings, "image_foreground_crop", True)),
            preserve_aspect_ratio=bool(getattr(app_settings, "image_preserve_aspect_ratio", True)),
            center_on_canvas=bool(getattr(app_settings, "image_center_on_canvas", True)),
            canonicalize_polarity=bool(getattr(app_settings, "image_canonicalize_polarity", True)),
            exclude_grid_dots=bool(getattr(app_settings, "image_exclude_grid_dots", True)),
            extract_hog=extract_hog if extract_hog is not None else bool(getattr(app_settings, "image_extract_hog", True)),
            include_color_stats=True if include_color_stats is None else bool(include_color_stats),
        )

    @classmethod
    def from_image_spec(
        cls,
        spec: ImagePreprocessingSpec,
        *,
        extract_hog: Optional[bool] = None,
        include_color_stats: Optional[bool] = None,
    ) -> "ImageFeatureConfig":
        """Convert a generic Phase 2/3 ImagePreprocessingSpec into a canonical ImageFeatureConfig."""
        return cls(
            grid_size=spec.grid_size,
            color_mode=spec.color_mode,
            foreground_crop=spec.foreground_crop,
            preserve_aspect_ratio=spec.preserve_aspect_ratio,
            center_on_canvas=spec.center_on_canvas,
            padding_ratio=spec.padding_ratio,
            normalize_intensity=spec.normalize_intensity,
            canonicalize_polarity=spec.separate_foreground_background,
            exclude_grid_dots=(spec.noise_reduction == "border_speckle_removal"),
            contrast_enhancement=spec.contrast_enhancement,
            noise_reduction=spec.noise_reduction,
            include_pixels=spec.include_pixels,
            extract_hog=spec.extract_hog if extract_hog is None else extract_hog,
            hog_cells=spec.hog_cells,
            hog_bins=spec.hog_bins,
            include_color_stats=spec.include_color_stats if include_color_stats is None else include_color_stats,
            extract_lbp=spec.extract_lbp,
            extract_color_hist=spec.extract_color_hist,
            color_hist_bins=spec.color_hist_bins,
            extract_edge_descriptors=spec.extract_edge_descriptors,
            extract_texture_stats=spec.extract_texture_stats,
        )


def _to_grayscale(arr_rgb: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] RGB array to luminance grayscale."""
    return 0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]


def _estimate_border_background(arr_rgb: np.ndarray) -> Tuple[float, float, Tuple[int, int, int]]:
    """Estimate background grayscale median/std and RGB fill color from the 1-pixel image border."""
    gray = _to_grayscale(arr_rgb)
    border_gray = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_gray = float(np.median(border_gray))
    bg_std = float(np.std(border_gray))

    rgb_meds: List[int] = []
    for ch in range(3):
        b_ch = np.concatenate([arr_rgb[0, :, ch], arr_rgb[-1, :, ch], arr_rgb[:, 0, ch], arr_rgb[:, -1, ch]])
        rgb_meds.append(int(np.clip(round(float(np.median(b_ch)) * 255.0), 0, 255)))
    return bg_gray, bg_std, (rgb_meds[0], rgb_meds[1], rgb_meds[2])


def _canonicalize_and_denoise(
    rgb: Image.Image,
    arr_rgb: np.ndarray,
    *,
    canonicalize_polarity: bool,
    exclude_grid_dots: bool,
) -> Tuple[Image.Image, np.ndarray, float, float, Tuple[int, int, int], bool, bool]:
    """Canonicalize uniform light-background polarity and suppress isolated background grid dots."""
    arr = arr_rgb
    cur_rgb = rgb
    bg_gray, bg_std, bg_rgb = _estimate_border_background(arr)
    gray = _to_grayscale(arr)
    initial_light_bg = bool(bg_gray > 0.5 and bg_std < 0.20)
    border_noise_suppressed = False

    # Flip dark-foreground-on-uniform-light-background images to bright-foreground-on-dark-background
    # so pixel grid and intensity summary statistics remain invariant to canvas/paper polarity.
    if canonicalize_polarity and initial_light_bg:
        if float((bg_gray - gray).max()) >= 0.08:
            arr = 1.0 - arr
            cur_rgb = Image.fromarray(
                np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8),
            )
            bg_gray, bg_std, bg_rgb = _estimate_border_background(arr)
            gray = _to_grayscale(arr)

    # Remove tiny disconnected speckles / canvas grid dots before bounding-box cropping & feature extraction.
    if exclude_grid_dots:
        diff = np.abs(gray - bg_gray)
        if float(diff.max()) >= 0.08:
            thresh = max(0.08, 2.5 * bg_std)
            fg_mask = diff >= thresh
            labeled, num_features = label(fg_mask, structure=np.ones((3, 3), dtype=int))
            if num_features > 1:
                sizes = np.bincount(labeled.ravel())[1:]
                max_size = int(sizes.max()) if sizes.size else 0
                if max_size >= 24 and (num_features >= 4 or float(sizes.min()) / max_size < 0.02):
                    min_keep = max(5, int(0.04 * max_size))
                    keep_ids = np.where(sizes >= min_keep)[0] + 1
                    if keep_ids.size > 0 and keep_ids.size < num_features:
                        clean_mask = np.isin(labeled, keep_ids)
                        h, w = gray.shape
                        dilate_iters = max(1, min(3, max(h, w) // 96))
                        keep_region = binary_dilation(clean_mask, iterations=dilate_iters)
                        bg_fill = np.array([bg_rgb[0] / 255.0, bg_rgb[1] / 255.0, bg_rgb[2] / 255.0], dtype=np.float32)
                        arr = np.where(keep_region[:, :, None], arr, bg_fill)
                        cur_rgb = Image.fromarray(
                            np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8),
                        )
                        border_noise_suppressed = True

    return cur_rgb, arr, bg_gray, bg_std, bg_rgb, initial_light_bg, border_noise_suppressed


def _measure_foreground_ratio(arr_rgb: np.ndarray, bg_gray: float, bg_std: float) -> float:
    """Measure bounding-box foreground coverage relative to border background."""
    gray = _to_grayscale(arr_rgb)
    diff = np.abs(gray - bg_gray)
    max_diff = float(diff.max()) if diff.size else 0.0
    if max_diff < 0.04:
        return 0.0
    thresh = max(0.08, 2.5 * bg_std)
    mask = diff >= thresh
    if not mask.any():
        mask = diff >= (0.5 * max_diff)
    if not mask.any():
        return 0.0
    ys, xs = np.where(mask)
    h, w = gray.shape
    return float(((int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1)) / max(float(h * w), 1.0))


def _crop_foreground(
    rgb: Image.Image,
    arr_rgb: np.ndarray,
    bg_gray: float,
    bg_std: float,
    padding_ratio: float = 0.08,
) -> Image.Image:
    """Tightly crop around foreground content relative to the estimated border background."""
    gray = _to_grayscale(arr_rgb)
    diff = np.abs(gray - bg_gray)
    max_diff = float(diff.max()) if diff.size else 0.0
    if max_diff < 0.04:
        return rgb

    thresh = max(0.08, 2.5 * bg_std)
    mask = diff >= thresh
    if not mask.any():
        mask = diff >= (0.5 * max_diff)
    if not mask.any():
        return rgb

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = gray.shape
    box_area_ratio = ((y1 - y0 + 1) * (x1 - x0 + 1)) / max(float(h * w), 1.0)
    if box_area_ratio < 0.005 or box_area_ratio > 0.96:
        return rgb

    pad = max(1, int(round(float(padding_ratio) * max(y1 - y0 + 1, x1 - x0 + 1)))) if padding_ratio > 0 else 0
    return rgb.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad + 1), min(h, y1 + pad + 1)))


def _fit_to_canvas(
    img: Image.Image,
    size: int,
    bg_rgb: Tuple[int, int, int],
    preserve_aspect_ratio: bool,
    center_on_canvas: bool,
    padding_ratio: float = 0.0,
) -> Image.Image:
    """Resize image to target square size with optional aspect-ratio preservation, padding, and centering."""
    if not preserve_aspect_ratio and padding_ratio <= 0.0:
        return img.resize((size, size), Image.Resampling.LANCZOS)

    usable = max(1, int(round(size * (1.0 - min(0.6, 2.0 * max(0.0, padding_ratio))))))
    w, h = img.size
    if preserve_aspect_ratio:
        scale = min(usable / max(w, 1), usable / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
    else:
        new_w = usable
        new_h = usable
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size), bg_rgb)
    offset_x = (size - new_w) // 2 if center_on_canvas else int(round((size - usable) * 0.5))
    offset_y = (size - new_h) // 2 if center_on_canvas else int(round((size - usable) * 0.5))
    canvas.paste(resized, (max(0, offset_x), max(0, offset_y)))
    return canvas


def _compute_hog_features(gray_canvas: np.ndarray, cells: int, bins: int) -> np.ndarray:
    """Compute unsigned L2-Hys normalized Histogram of Oriented Gradients (HOG) features."""
    h, w = gray_canvas.shape
    gx = np.zeros_like(gray_canvas, dtype=np.float32)
    gy = np.zeros_like(gray_canvas, dtype=np.float32)
    gx[:, 1:-1] = gray_canvas[:, 2:] - gray_canvas[:, :-2]
    gy[1:-1, :] = gray_canvas[2:, :] - gray_canvas[:-2, :]

    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_edges = np.linspace(0.0, np.pi, bins + 1)

    cell_h = max(1, h // cells)
    cell_w = max(1, w // cells)
    hog_vec: List[np.ndarray] = []

    for cy in range(cells):
        y0, y1 = cy * cell_h, (cy + 1) * cell_h if cy < cells - 1 else h
        for cx in range(cells):
            x0, x1 = cx * cell_w, (cx + 1) * cell_w if cx < cells - 1 else w
            c_mag = mag[y0:y1, x0:x1].ravel()
            c_ang = ang[y0:y1, x0:x1].ravel()
            hist, _ = np.histogram(c_ang, bins=bin_edges, weights=c_mag)
            hist = hist.astype(np.float32)
            norm = float(np.sqrt(np.sum(hist * hist) + 1e-6))
            hist = np.clip(hist / norm, 0.0, 0.2)
            norm2 = float(np.sqrt(np.sum(hist * hist) + 1e-6))
            hog_vec.append(hist / norm2)

    return np.concatenate(hog_vec)


def encode_preprocessed_preview_data_url(grid_gray: np.ndarray, scale: int = 8) -> str:
    """Encode a normalized [0, 1] preprocessed grid image as a crisp nearest-neighbor PNG data URL."""
    img_u8 = np.clip(np.round(grid_gray * 255.0), 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_u8)
    if scale > 1:
        pil_img = pil_img.resize(
            (pil_img.width * scale, pil_img.height * scale),
            Image.Resampling.NEAREST,
        )
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _compute_image_sharpness(gray: np.ndarray) -> float:
    """Compute discrete Laplacian variance as a dimensionless sharpness metric."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _extract_image_with_telemetry(
    image_bytes: bytes,
    config: Optional[ImageFeatureConfig] = None,
) -> Tuple[Dict[str, float], np.ndarray, Dict[str, Any]]:
    """Run shared preprocessing and also collect raw image quality telemetry for EDA."""
    cfg = config or ImageFeatureConfig()
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            orig_w, orig_h = img.size
            rgb = img.convert("L").convert("RGB") if cfg.color_mode == "grayscale" else img.convert("RGB")
            raw_arr = np.asarray(rgb, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid image data: {exc}") from exc

    orig_gray = _to_grayscale(raw_arr)
    brightness = float(orig_gray.mean()) if orig_gray.size else 0.0
    contrast = float(orig_gray.std()) if orig_gray.size else 0.0
    sharpness = _compute_image_sharpness(orig_gray)

    if cfg.noise_reduction == "median_filter":
        rgb = rgb.filter(ImageFilter.MedianFilter(size=3))
        raw_arr = np.asarray(rgb, dtype=np.float32) / 255.0
    elif cfg.noise_reduction == "gaussian_blur":
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=1.0))
        raw_arr = np.asarray(rgb, dtype=np.float32) / 255.0

    if cfg.contrast_enhancement == "autocontrast":
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
        raw_arr = np.asarray(rgb, dtype=np.float32) / 255.0
    elif cfg.contrast_enhancement == "equalize":
        rgb = ImageOps.equalize(rgb)
        raw_arr = np.asarray(rgb, dtype=np.float32) / 255.0

    use_border_speckle = bool(cfg.exclude_grid_dots and cfg.noise_reduction in ("border_speckle_removal", "median_filter", "gaussian_blur"))
    if cfg.noise_reduction == "none":
        use_border_speckle = False

    rgb, raw_arr, bg_gray, bg_std, bg_rgb, is_light_bg, border_noise = _canonicalize_and_denoise(
        rgb,
        raw_arr,
        canonicalize_polarity=cfg.canonicalize_polarity,
        exclude_grid_dots=use_border_speckle,
    )
    fg_area_ratio = _measure_foreground_ratio(raw_arr, bg_gray=bg_gray, bg_std=bg_std)
    processed = (
        _crop_foreground(rgb, raw_arr, bg_gray=bg_gray, bg_std=bg_std, padding_ratio=cfg.padding_ratio)
        if cfg.foreground_crop
        else rgb
    )

    telemetry = {
        "width": int(orig_w),
        "height": int(orig_h),
        "aspect_ratio": round(float(orig_w) / max(int(orig_h), 1), 4),
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "sharpness": round(sharpness, 6),
        "is_light_bg": is_light_bg,
        "fg_area_ratio": round(fg_area_ratio, 4),
        "border_noise": border_noise,
        "file_hash": hashlib.sha256(image_bytes).hexdigest()[:16],
    }

    canvas_pad = 0.0 if cfg.padding_ratio <= 0.08 else min(0.25, cfg.padding_ratio - 0.08)
    hog_canvas_size = max(32, cfg.grid_size * 2)
    hog_rgb = _fit_to_canvas(
        processed,
        size=hog_canvas_size,
        bg_rgb=bg_rgb,
        preserve_aspect_ratio=cfg.preserve_aspect_ratio,
        center_on_canvas=cfg.center_on_canvas,
        padding_ratio=canvas_pad,
    )
    grid_rgb = _fit_to_canvas(
        processed,
        size=cfg.grid_size,
        bg_rgb=bg_rgb,
        preserve_aspect_ratio=cfg.preserve_aspect_ratio,
        center_on_canvas=cfg.center_on_canvas,
        padding_ratio=canvas_pad,
    )

    stats_arr = np.asarray(hog_rgb, dtype=np.float32) / 255.0
    stats_gray = _to_grayscale(stats_arr)

    features: Dict[str, float] = {}
    if cfg.include_color_stats:
        gx = np.abs(np.diff(stats_gray, axis=1))
        gy = np.abs(np.diff(stats_gray, axis=0))
        gx_mean = float(gx.mean()) if gx.size else 0.0
        gy_mean = float(gy.mean()) if gy.size else 0.0
        features.update(
            {
                "r_mean": round(float(stats_arr[:, :, 0].mean()), 6),
                "g_mean": round(float(stats_arr[:, :, 1].mean()), 6),
                "b_mean": round(float(stats_arr[:, :, 2].mean()), 6),
                "r_std": round(float(stats_arr[:, :, 0].std()), 6),
                "g_std": round(float(stats_arr[:, :, 1].std()), 6),
                "b_std": round(float(stats_arr[:, :, 2].std()), 6),
                "gray_mean": round(float(stats_gray.mean()), 6),
                "gray_std": round(float(stats_gray.std()), 6),
                "gray_p10": round(float(np.percentile(stats_gray, 10)), 6),
                "gray_p50": round(float(np.percentile(stats_gray, 50)), 6),
                "gray_p90": round(float(np.percentile(stats_gray, 90)), 6),
                "grad_x_mean": round(gx_mean, 6),
                "grad_y_mean": round(gy_mean, 6),
                "edge_energy": round(float(np.hypot(gx_mean, gy_mean)), 6),
            }
        )

    grid_gray = np.asarray(grid_rgb.convert("L"), dtype=np.float32) / 255.0
    if cfg.normalize_intensity:
        vmin, vmax = float(grid_gray.min()), float(grid_gray.max())
        if vmax - vmin > 1e-4:
            grid_gray = (grid_gray - vmin) / (vmax - vmin)
        h_min, h_max = float(stats_gray.min()), float(stats_gray.max())
        if h_max - h_min > 1e-4:
            stats_gray = (stats_gray - h_min) / (h_max - h_min)

    for idx, val in enumerate(grid_gray.ravel()):
        if cfg.include_pixels:
            features[f"grid_{idx}"] = round(float(val), 6)

    if cfg.extract_hog:
        hog_vals = _compute_hog_features(stats_gray, cells=cfg.hog_cells, bins=cfg.hog_bins)
        for idx, val in enumerate(hog_vals):
            features[f"hog_{idx}"] = round(float(val), 6)

    if cfg.extract_lbp:
        lbp_vals = _compute_lbp_features(stats_gray)
        for idx, val in enumerate(lbp_vals):
            features[f"lbp_{idx}"] = round(float(val), 6)

    if cfg.extract_color_hist:
        chist = _compute_color_histogram(stats_arr, bins=cfg.color_hist_bins)
        for idx, val in enumerate(chist):
            features[f"chist_{idx}"] = round(float(val), 6)

    if cfg.extract_edge_descriptors:
        features.update(_compute_edge_descriptors(stats_gray))

    if cfg.extract_texture_stats:
        features.update(_compute_texture_stats(stats_gray))

    if not features:
        for idx, val in enumerate(grid_gray.ravel()):
            features[f"grid_{idx}"] = round(float(val), 6)

    return features, grid_gray, telemetry


def _compute_lbp_features(gray_canvas: np.ndarray, bins: int = 16) -> np.ndarray:
    """Compute a rotation/lighting-resilient 8-neighbor Local Binary Pattern normalized histogram."""
    if gray_canvas.shape[0] < 3 or gray_canvas.shape[1] < 3:
        return np.zeros(bins, dtype=np.float32)
    center = gray_canvas[1:-1, 1:-1]
    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    h, w = center.shape
    codes = np.zeros((h, w), dtype=np.uint16)
    for bit, (dy, dx) in enumerate(offsets):
        nbr = gray_canvas[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        codes |= ((nbr >= center).astype(np.uint16) << bit)
    hist, _ = np.histogram(codes.ravel(), bins=bins, range=(0, 256))
    hist_f = hist.astype(np.float32)
    total = float(hist_f.sum())
    return hist_f / total if total > 0 else hist_f


def _compute_color_histogram(rgb_arr: np.ndarray, bins: int = 8) -> np.ndarray:
    """Compute normalized per-channel color intensity histograms over [0, 1]."""
    parts: List[np.ndarray] = []
    for ch in range(3):
        hist, _ = np.histogram(np.clip(rgb_arr[:, :, ch].ravel(), 0.0, 1.0), bins=bins, range=(0.0, 1.0))
        h_f = hist.astype(np.float32)
        total = float(h_f.sum())
        parts.append(h_f / total if total > 0 else h_f)
    return np.concatenate(parts)


def _compute_edge_descriptors(gray_canvas: np.ndarray) -> Dict[str, float]:
    """Compute gradient magnitude percentiles, active edge density, and 4 orientation energies."""
    if gray_canvas.shape[0] < 3 or gray_canvas.shape[1] < 3:
        return {"edge_density": 0.0, "edge_mag_p50": 0.0, "edge_mag_p90": 0.0}
    gx = gray_canvas[:, 2:] - gray_canvas[:, :-2]
    gy = gray_canvas[2:, :] - gray_canvas[:-2, :]
    h = min(gx.shape[0], gy.shape[0])
    w = min(gx.shape[1], gy.shape[1])
    mag = np.hypot(gx[:h, :w], gy[:h, :w])
    ang = np.mod(np.arctan2(gy[:h, :w], gx[:h, :w]), np.pi)
    thresh = max(0.05, float(np.mean(mag)) + float(np.std(mag)))
    edge_density = float((mag >= thresh).mean()) if mag.size else 0.0
    hist, _ = np.histogram(ang.ravel(), bins=4, range=(0.0, np.pi), weights=mag.ravel())
    norm = float(hist.sum()) + 1e-6
    return {
        "edge_density": round(edge_density, 6),
        "edge_mag_p50": round(float(np.percentile(mag, 50)), 6),
        "edge_mag_p90": round(float(np.percentile(mag, 90)), 6),
        "edge_orient_0": round(float(hist[0] / norm), 6),
        "edge_orient_1": round(float(hist[1] / norm), 6),
        "edge_orient_2": round(float(hist[2] / norm), 6),
        "edge_orient_3": round(float(hist[3] / norm), 6),
    }


def _compute_texture_stats(gray_canvas: np.ndarray) -> Dict[str, float]:
    """Compute generic gray-level intensity entropy and pairwise spatial difference texture metrics."""
    if gray_canvas.size < 4:
        return {"tex_contrast": 0.0, "tex_homogeneity": 1.0, "tex_energy": 1.0, "tex_entropy": 0.0}
    dx = np.abs(gray_canvas[:, 1:] - gray_canvas[:, :-1]).ravel()
    dy = np.abs(gray_canvas[1:, :] - gray_canvas[:-1, :]).ravel()
    diffs = np.concatenate([dx, dy]) if dx.size and dy.size else np.array([0.0], dtype=np.float32)
    tex_contrast = float(np.mean(diffs * diffs))
    tex_homogeneity = float(np.mean(1.0 / (1.0 + diffs)))
    hist, _ = np.histogram(np.clip(gray_canvas.ravel(), 0.0, 1.0), bins=16, range=(0.0, 1.0))
    probs = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0]
    tex_energy = float(np.sum(probs * probs))
    tex_entropy = float(-np.sum(nz * np.log2(nz)))
    return {
        "tex_contrast": round(tex_contrast, 6),
        "tex_homogeneity": round(tex_homogeneity, 6),
        "tex_energy": round(tex_energy, 6),
        "tex_entropy": round(tex_entropy, 6),
    }


def apply_image_preprocessing(
    image_bytes: bytes,
    config: Optional[ImageFeatureConfig] = None,
) -> Tuple[bytes, np.ndarray, Dict[str, Any]]:
    """Apply canonical generic image preprocessing and return (png_bytes, normalized_grid, telemetry)."""
    features, grid_gray, raw_tel = _extract_image_with_telemetry(image_bytes, config=config)
    img_u8 = np.clip(np.round(grid_gray * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG")
    out_telemetry = {
        **raw_tel,
        "output_grid_shape": [int(grid_gray.shape[0]), int(grid_gray.shape[1])],
        "output_brightness": round(float(grid_gray.mean()), 4) if grid_gray.size else 0.0,
        "output_contrast": round(float(grid_gray.std()), 4) if grid_gray.size else 0.0,
        "feature_count": len(features),
        "feature_names": list(features.keys()),
    }
    return buf.getvalue(), grid_gray, out_telemetry


def extract_image_and_features(
    image_bytes: bytes,
    config: Optional[ImageFeatureConfig] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Run shared training/inference preprocessing and return (features_dict, grid_gray_array)."""
    features, grid_gray, _ = _extract_image_with_telemetry(image_bytes, config=config)
    return features, grid_gray


def extract_image_features(
    image_bytes: bytes,
    config: Optional[ImageFeatureConfig] = None,
) -> Dict[str, float]:
    """Extract normalized spatial pixels, optional HOG descriptors, and summary stats from an image."""
    features, _ = extract_image_and_features(image_bytes, config=config)
    return features


def _parse_image_entries(zf: zipfile.ZipFile) -> List[Tuple[zipfile.ZipInfo, Tuple[str, ...]]]:
    """Filter valid image entries and guard against symlinks or path-traversal names."""
    entries: List[Tuple[zipfile.ZipInfo, Tuple[str, ...]]] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        unix_mode = info.external_attr >> 16
        if stat.S_ISLNK(unix_mode):
            continue
        raw_parts = PurePosixPath(info.filename).parts
        parts = tuple(p for p in raw_parts if p not in ("", ".", "/"))
        if not parts:
            continue
        if any(p == "__MACOSX" or p.startswith(".") or p == ".." for p in parts):
            continue
        if PurePosixPath(parts[-1]).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        entries.append((info, parts))
    return entries


def _resolve_label_and_split(parts: Tuple[str, ...], strip_root: bool) -> Tuple[str, Optional[str]]:
    rel = parts[1:] if strip_root else parts
    if len(rel) < 2:
        raise DatasetValidationError(
            "Images inside the ZIP archive must be organized inside class subfolders (e.g., cats/img1.jpg, dogs/img2.jpg)."
        )
    if len(rel) >= 3 and rel[0].lower() in _SPLIT_FOLDER_NAMES:
        return rel[1].strip(), _SPLIT_FOLDER_MAP.get(rel[0].lower())
    return rel[0].strip(), None


def _summarize_image_eda(
    df: pd.DataFrame,
    per_row_meta: List[Dict[str, Any]],
    total_entries: int,
    corrupted_files: List[str],
) -> Dict[str, Any]:
    """Compute unsupervised ZIP image quality, geometry, photometric, bg/fg, and similarity stats."""
    widths = np.array([m["width"] for m in per_row_meta], dtype=float)
    heights = np.array([m["height"] for m in per_row_meta], dtype=float)
    aspects = np.array([m["aspect_ratio"] for m in per_row_meta], dtype=float)
    brightness = np.array([m["brightness"] for m in per_row_meta], dtype=float)
    contrast = np.array([m["contrast"] for m in per_row_meta], dtype=float)
    sharpness = np.array([m["sharpness"] for m in per_row_meta], dtype=float)
    fg_ratios = np.array([m["fg_area_ratio"] for m in per_row_meta], dtype=float)
    light_bgs = np.array([bool(m["is_light_bg"]) for m in per_row_meta], dtype=bool)
    border_noise = int(sum(1 for m in per_row_meta if m.get("border_noise")))
    hashes = [m["file_hash"] for m in per_row_meta]

    unique_dims = len({(int(m["width"]), int(m["height"])) for m in per_row_meta})
    corrupted_n = len(corrupted_files)
    light_ratio = round(float(light_bgs.mean()), 4) if len(light_bgs) else 0.0

    # Bounded pairwise cosine similarity on normalized grid_* features (target-free)
    grid_cols = [c for c in df.columns if str(c).startswith("grid_")]
    near_dup_pairs = 0
    mean_sim = 0.0
    if grid_cols and len(df) >= 2:
        sample_n = min(len(df), 300)
        mat = df[grid_cols].iloc[:sample_n].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        normed = mat / norms
        sim_mat = normed @ normed.T
        ui, uj = np.triu_indices(sample_n, k=1)
        if ui.size > 0:
            pair_sims = sim_mat[ui, uj]
            mean_sim = round(float(np.mean(pair_sims)), 4)
            near_dup_pairs = int(np.sum(pair_sims >= 0.985))

    split_labels = [m.get("split") for m in per_row_meta if m.get("split") is not None]
    split_counts: Dict[str, int] = {}
    for lbl in split_labels:
        split_counts[lbl] = split_counts.get(lbl, 0) + 1
    has_predefined = len(split_labels) == len(per_row_meta) and {"train", "val", "test"}.issubset(split_counts.keys())

    return {
        "integrity": {
            "total_image_entries": int(total_entries),
            "valid_image_count": int(len(per_row_meta)),
            "corrupted_image_count": corrupted_n,
            "corrupted_image_ratio": round(corrupted_n / max(int(total_entries), 1), 4),
            "corrupted_examples": corrupted_files[:15],
        },
        "dimensions": {
            "unique_dimensions_count": unique_dims,
            "width_min": int(widths.min()),
            "width_median": float(np.median(widths)),
            "width_max": int(widths.max()),
            "height_min": int(heights.min()),
            "height_median": float(np.median(heights)),
            "height_max": int(heights.max()),
            "aspect_ratio_min": round(float(aspects.min()), 4),
            "aspect_ratio_median": round(float(np.median(aspects)), 4),
            "aspect_ratio_max": round(float(aspects.max()), 4),
            "variable_dimensions": unique_dims > 1,
            "variable_aspect_ratios": bool((aspects.max() - aspects.min()) > 0.15),
        },
        "photometrics": {
            "brightness_mean": round(float(brightness.mean()), 4),
            "brightness_std": round(float(brightness.std()), 4),
            "brightness_min": round(float(brightness.min()), 4),
            "brightness_max": round(float(brightness.max()), 4),
            "contrast_mean": round(float(contrast.mean()), 4),
            "contrast_min": round(float(contrast.min()), 4),
            "sharpness_mean": round(float(sharpness.mean()), 6),
            "sharpness_median": round(float(np.median(sharpness)), 6),
            "sharpness_min": round(float(sharpness.min()), 6),
            "dark_image_count": int((brightness < 0.15).sum()),
            "overexposed_image_count": int((brightness > 0.85).sum()),
            "low_contrast_image_count": int((contrast < 0.05).sum()),
            "blurry_image_count": int((sharpness < 0.002).sum()),
        },
        "background_foreground": {
            "light_background_ratio": light_ratio,
            "dark_background_ratio": round(1.0 - light_ratio, 4),
            "mixed_polarity_detected": bool(0.1 <= light_ratio <= 0.9),
            "fg_area_ratio_mean": round(float(fg_ratios.mean()), 4),
            "fg_area_ratio_min": round(float(fg_ratios.min()), 4),
            "fg_area_ratio_max": round(float(fg_ratios.max()), 4),
            "tiny_foreground_count": int((fg_ratios < 0.05).sum()),
            "border_noise_count": border_noise,
        },
        "similarity": {
            "exact_duplicate_image_files": int(len(hashes) - len(set(hashes))),
            "near_duplicate_grid_pairs_sampled": near_dup_pairs,
            "mean_sampled_cosine_similarity": mean_sim,
        },
        "predefined_split": {
            "has_predefined_split": has_predefined,
            "split_counts": split_counts,
        },
    }


def extract_zip_image_dataset(
    zip_path: Path,
    output_csv_path: Path,
    max_rows: int = 500_000,
    config: Optional[ImageFeatureConfig] = None,
) -> pd.DataFrame:
    """Validate a ZIP folder of class-labeled images and materialize a tabular feature CSV + image EDA sidecar."""
    cfg = config or ImageFeatureConfig()
    try:
        zf_ctx = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise DatasetValidationError("Uploaded file is not a valid ZIP archive.") from exc

    with zf_ctx as zf:
        entries = _parse_image_entries(zf)
        if not entries:
            raise DatasetValidationError(
                "ZIP archive contains no supported images (.jpg, .jpeg, .png, .bmp, .webp, .tif, .tiff)."
            )
        if len(entries) > max_rows:
            raise DatasetValidationError(f"ZIP archive contains {len(entries)} images, exceeding max_rows={max_rows}.")

        top_dirs = {parts[0] for _, parts in entries if len(parts) >= 2}
        strip_root = len(top_dirs) == 1 and all(len(parts) >= 3 for _, parts in entries)

        rows: List[Dict[str, object]] = []
        per_row_meta: List[Dict[str, Any]] = []
        corrupted_files: List[str] = []
        cumulative_uncompressed = 0
        for info, parts in entries:
            if info.flag_bits & 0x1:
                raise DatasetValidationError("Encrypted ZIP entries are not supported.")
            if int(getattr(info, "file_size", 0) or 0) > MAX_IMAGE_ENTRY_BYTES:
                raise DatasetValidationError(
                    f"Image entry '{parts[-1]}' exceeds max uncompressed per-image limit ({MAX_IMAGE_ENTRY_BYTES // (1024 * 1024)} MB)."
                )
            cumulative_uncompressed += int(getattr(info, "file_size", 0) or 0)
            if cumulative_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise DatasetValidationError(
                    f"Archive uncompressed image size exceeds safety limit ({MAX_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MB)."
                )
            label, split_lbl = _resolve_label_and_split(parts, strip_root=strip_root)
            if not label:
                continue
            try:
                img_bytes = zf.read(info)
                if len(img_bytes) > MAX_IMAGE_ENTRY_BYTES:
                    corrupted_files.append(parts[-1])
                    continue
                feats, _, telemetry = _extract_image_with_telemetry(img_bytes, config=cfg)
            except Exception:
                corrupted_files.append(parts[-1])
                continue
            feats["label"] = label
            rows.append(feats)
            telemetry["split"] = split_lbl
            per_row_meta.append(telemetry)

    if len(rows) < 8:
        raise DatasetValidationError(
            f"Only {len(rows)} valid labeled images were extracted (skipped {len(corrupted_files)} unreadable); "
            "at least 8 valid images are required."
        )

    df = pd.DataFrame(rows)
    class_counts = df["label"].value_counts()
    if len(class_counts) < 2:
        raise DatasetValidationError(
            "ZIP image dataset must contain at least 2 distinct class folders."
        )
    if int(class_counts.min()) < 4:
        rare = class_counts[class_counts < 4].to_dict()
        raise DatasetValidationError(
            f"Each image class folder must contain at least 4 valid images; found fewer in {rare}."
        )

    image_eda = _summarize_image_eda(
        df=df,
        per_row_meta=per_row_meta,
        total_entries=len(entries),
        corrupted_files=corrupted_files,
    )
    meta_sidecar = output_csv_path.parent / "image_meta.json"
    meta_sidecar.write_text(
        json.dumps({"image_eda": image_eda, "per_row": per_row_meta}),
        encoding="utf-8",
    )
    df.to_csv(output_csv_path, index=False)
    return df
