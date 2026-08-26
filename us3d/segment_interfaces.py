"""Exploratory 2D detection of bright internal interfaces in B-mode images.

Foreground extraction and internal-interface detection are deliberately
separate. Interface candidates are image features, not anatomical labels and
must not be used as insertion guidance without expert annotation and
independent validation.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class InterfaceSegmentationConfig:
    foreground_sigma_px: float = 10.0
    foreground_closing_px: float = 14.0
    exclude_top_fraction: float = 0.08
    ridge_scales_px: tuple = (2.0, 4.0, 7.0)
    local_contrast_sigma_px: float = 14.0
    sheet_ratio: float = 0.45
    high_percentile: float = 97.5
    low_percentile: float = 93.0
    min_component_pixels: int = 45
    interior_margin_px: int = 3


@dataclass
class InterfaceSegmentationResult:
    normalized: np.ndarray
    tissue_mask: np.ndarray
    tissue_boundary: np.ndarray
    interface_response: np.ndarray
    interface_candidates: np.ndarray
    diagnostics: dict


def _normalize(image):
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("image must be a 2D grayscale array")
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("image contains no finite values")
    low, high = np.percentile(values[finite], (1.0, 99.5))
    scale = max(float(high - low), 1e-6)
    values = np.nan_to_num(values, nan=float(low), posinf=float(high), neginf=float(low))
    return np.clip((values - low) / scale, 0.0, 1.0).astype(np.float32)


def _otsu(values, bins=256):
    samples = np.asarray(values, dtype=np.float32)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0 or float(samples.max()) <= float(samples.min()):
        return float(samples[0]) if samples.size else 0.0
    hist, edges = np.histogram(
        samples, bins=bins, range=(float(samples.min()), float(samples.max())))
    centers = 0.5 * (edges[:-1] + edges[1:])
    low_weight = np.cumsum(hist, dtype=float)
    high_weight = hist.sum() - low_weight
    low_mean = np.cumsum(hist * centers) / np.maximum(low_weight, 1.0)
    moment = np.cumsum(hist * centers)
    high_mean = (moment[-1] - moment) / np.maximum(high_weight, 1.0)
    score = low_weight * high_weight * (low_mean - high_mean) ** 2
    score[(low_weight == 0) | (high_weight == 0)] = -1.0
    return float(centers[int(np.argmax(score))])


def _disk(radius):
    radius = max(int(round(radius)), 1)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return xx * xx + yy * yy <= radius * radius


def _largest_component(mask):
    labels, count = ndi.label(mask, np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    return labels == int(np.argmax(sizes[1:]) + 1)


def _tissue_mask(image, config):
    smooth = ndi.gaussian_filter(
        image, sigma=config.foreground_sigma_px, mode="nearest")
    top = int(round(config.exclude_top_fraction * image.shape[0]))
    samples = smooth[top:]
    threshold = _otsu(samples)
    mask = smooth > threshold
    if top:
        mask[:top] = False
    mask = ndi.binary_closing(
        mask, structure=_disk(config.foreground_closing_px))
    mask = _largest_component(mask)
    mask = ndi.binary_fill_holes(mask)
    boundary = mask & ~ndi.binary_erosion(mask, structure=_disk(2))
    return mask, boundary, threshold


def _multiscale_bright_line_response(image, config):
    broad = ndi.gaussian_filter(
        image, sigma=config.local_contrast_sigma_px, mode="reflect")
    residual = image - broad
    variance = ndi.gaussian_filter(
        residual * residual, sigma=config.local_contrast_sigma_px,
        mode="reflect")
    standardized = residual / np.sqrt(np.maximum(variance, 1e-5))

    response = np.zeros_like(image, dtype=np.float32)
    selected_scale = np.zeros_like(image, dtype=np.float32)
    for sigma in config.ridge_scales_px:
        dyy = ndi.gaussian_filter(
            standardized, sigma=sigma, order=(2, 0), mode="reflect") * sigma ** 2
        dxx = ndi.gaussian_filter(
            standardized, sigma=sigma, order=(0, 2), mode="reflect") * sigma ** 2
        dyx = ndi.gaussian_filter(
            standardized, sigma=sigma, order=(1, 1), mode="reflect") * sigma ** 2
        midpoint = 0.5 * (dxx + dyy)
        radius = np.sqrt((0.5 * (dxx - dyy)) ** 2 + dyx ** 2)
        across = midpoint - radius
        along = midpoint + radius
        strength = np.maximum(-across, 0.0)
        ratio = np.abs(along) / np.maximum(strength, 1e-6)
        line_likeness = np.exp(
            -(ratio ** 2) / (2.0 * config.sheet_ratio ** 2))
        local_brightness = np.clip(standardized / 2.0, 0.0, 1.0)
        current = strength * line_likeness * local_brightness
        improved = current > response
        response[improved] = current[improved]
        selected_scale[improved] = float(sigma)

    nonzero = response[response > 0]
    scale = float(np.percentile(nonzero, 99.5)) if nonzero.size else 1.0
    response = np.clip(response / max(scale, 1e-6), 0.0, 1.0)
    return response.astype(np.float32), selected_scale


def segment_interfaces(image, config=None):
    """Segment tissue and bright line-like internal interface candidates."""
    config = config or InterfaceSegmentationConfig()
    normalized = _normalize(image)
    tissue, boundary, foreground_threshold = _tissue_mask(normalized, config)
    response, selected_scale = _multiscale_bright_line_response(
        normalized, config)

    valid = tissue.copy()
    if config.interior_margin_px > 0:
        valid = ndi.binary_erosion(
            valid, structure=_disk(config.interior_margin_px))
    values = response[valid]
    if values.size and np.any(values > 0):
        high_threshold = float(np.percentile(values, config.high_percentile))
        low_threshold = float(np.percentile(values, config.low_percentile))
        high = valid & (response >= high_threshold) & (response > 0)
        low = valid & (response >= low_threshold) & (response > 0)
        labels, count = ndi.label(low, np.ones((3, 3), dtype=bool))
        touching = np.unique(labels[high])
        touching = touching[touching > 0]
        candidates = np.isin(labels, touching)
        sizes = np.bincount(labels.ravel())
        accepted = [
            int(label) for label in touching
            if sizes[label] >= config.min_component_pixels
        ]
        candidates = np.isin(labels, accepted)
    else:
        high_threshold = 0.0
        low_threshold = 0.0
        candidates = np.zeros_like(tissue, dtype=bool)
        accepted = []

    diagnostics = {
        "foreground_threshold": foreground_threshold,
        "tissue_fraction": float(tissue.mean()),
        "high_response_threshold": high_threshold,
        "low_response_threshold": low_threshold,
        "candidate_fraction_of_tissue": float(
            candidates.sum() / max(int(tissue.sum()), 1)),
        "candidate_component_count": len(accepted),
        "ridge_scales_px": [float(v) for v in config.ridge_scales_px],
        "median_selected_scale_px": float(
            np.median(selected_scale[candidates])) if np.any(candidates) else 0.0,
        "warning": (
            "Image-feature candidates only; no anatomical identity or insertion "
            "guidance is inferred."
        ),
    }
    return InterfaceSegmentationResult(
        normalized=normalized,
        tissue_mask=tissue.astype(np.uint8),
        tissue_boundary=boundary.astype(np.uint8),
        interface_response=response,
        interface_candidates=candidates.astype(np.uint8),
        diagnostics=diagnostics,
    )
