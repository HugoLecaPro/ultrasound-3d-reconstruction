"""Exploratory outer-envelope and cortical-interface segmentation.

This module intentionally avoids anatomical naming. Bright, sheet-like echoes
inside a surface-constrained cortical band are *candidates*, not identified
gyri or sulci. Without manual labels and independent calibration these outputs
must not be used to plan or approve an insertion trajectory.
"""
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy import ndimage as ndi


@dataclass
class CorticalSegmentationConfig:
    """Physical-scale parameters for exploratory cortical segmentation."""

    despeckle_sigma_mm: float = 0.45
    envelope_sigma_mm: float = 1.0
    envelope_opening_mm: float = 0.75
    envelope_closing_mm: float = 1.5
    envelope_threshold: Optional[float] = None
    cortical_depth_min_mm: float = 2.5
    cortical_depth_max_mm: float = 8.0
    fold_ridge_sigma_mm: float = 1.0
    fold_sweep_coherence_mm: float = 0.5
    fold_sheet_ratio: float = 0.35
    fold_percentile: float = 98.0
    fold_closing_mm: float = 0.0
    min_fold_volume_mm3: float = 2.0
    min_fold_second_extent_mm: float = 2.0
    min_fold_planarity: float = 1.3


@dataclass
class CorticalSegmentationResult:
    despeckled: np.ndarray
    outer_envelope: np.ndarray
    outer_boundary: np.ndarray
    cortical_band: np.ndarray
    fold_confidence: np.ndarray
    fold_candidates: np.ndarray
    fold_components: np.ndarray
    diagnostics: dict

    def report(self):
        return {
            "method": "exploratory surface-constrained bright-interface POC",
            "warning": (
                "Candidates are non-semantic and unvalidated; they do not "
                "identify gyri/sulci and are not insertion-safety guidance."
            ),
            "diagnostics": self.diagnostics,
        }


def _validate(volume, spacing_zyx, config):
    values = np.asarray(volume, dtype=np.float32)
    spacing = np.asarray(spacing_zyx, dtype=float)
    if values.ndim != 3:
        raise ValueError("volume must be a 3D array")
    if spacing.shape != (3,) or np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite values")
    if config.despeckle_sigma_mm <= 0 or config.envelope_sigma_mm <= 0:
        raise ValueError("smoothing scales must be positive")
    if not 0 <= config.cortical_depth_min_mm < config.cortical_depth_max_mm:
        raise ValueError("cortical depth limits must be increasing and non-negative")
    if not 0 < config.fold_percentile < 100:
        raise ValueError("fold_percentile must lie between 0 and 100")
    return values, spacing


def _robust_normalize(values):
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("volume contains no finite values")
    low, high = np.percentile(values[finite], (1.0, 99.0))
    scale = max(float(high - low), 1e-6)
    normalized = np.clip((np.nan_to_num(values, nan=low) - low) / scale, 0.0, 1.0)
    return normalized.astype(np.float32), float(low), float(high)


def _ellipsoid(radius_mm, spacing_zyx):
    if radius_mm <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    radii = np.maximum(np.ceil(radius_mm / spacing_zyx).astype(int), 1)
    axes = [np.arange(-r, r + 1, dtype=float) * s for r, s in zip(radii, spacing_zyx)]
    zz, yy, xx = np.meshgrid(*axes, indexing="ij")
    return (zz * zz + yy * yy + xx * xx) <= radius_mm * radius_mm + 1e-9


def _largest_component(mask):
    labels, count = ndi.label(mask, np.ones((3, 3, 3), dtype=bool))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    return labels == int(np.argmax(sizes[1:]) + 1)


def _otsu(values, bins=256):
    samples = np.asarray(values, dtype=np.float32)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0 or float(samples.max()) <= float(samples.min()):
        return float(samples[0]) if samples.size else 0.0
    hist, edges = np.histogram(samples, bins=bins, range=(float(samples.min()), float(samples.max())))
    centers = (edges[:-1] + edges[1:]) * 0.5
    weight_low = np.cumsum(hist, dtype=float)
    weight_high = hist.sum() - weight_low
    mean_low = np.cumsum(hist * centers) / np.maximum(weight_low, 1.0)
    total_moment = float(np.sum(hist * centers))
    mean_high = (total_moment - np.cumsum(hist * centers)) / np.maximum(weight_high, 1.0)
    score = weight_low * weight_high * (mean_low - mean_high) ** 2
    score[(weight_low == 0) | (weight_high == 0)] = -1.0
    return float(centers[int(np.argmax(score))])


def _filter_sheet_components(mask, spacing_zyx, config):
    """Keep physically substantial, sheet-like 6-connected components."""
    labels, count = ndi.label(mask, ndi.generate_binary_structure(3, 1))
    if count == 0:
        return np.zeros_like(labels, dtype=np.uint16), []
    sizes = np.bincount(labels.ravel())
    output = np.zeros_like(labels, dtype=np.uint16)
    voxel_volume = float(np.prod(spacing_zyx))
    accepted = []
    for source_label in range(1, count + 1):
        volume = float(sizes[source_label] * voxel_volume)
        if volume < config.min_fold_volume_mm3:
            continue
        points = np.argwhere(labels == source_label) * spacing_zyx
        if len(points) < 4:
            continue
        eigenvalues = np.sort(np.linalg.eigvalsh(np.cov(points, rowvar=False)))[::-1]
        extents = 4.0 * np.sqrt(np.maximum(eigenvalues, 0.0))
        planarity = float(np.sqrt(
            max(eigenvalues[1], 0.0) / max(eigenvalues[2], 1e-9)))
        if (extents[1] < config.min_fold_second_extent_mm
                or planarity < config.min_fold_planarity):
            continue
        output_label = len(accepted) + 1
        output[labels == source_label] = output_label
        accepted.append({
            "label": output_label,
            "voxel_count": int(sizes[source_label]),
            "volume_mm3": volume,
            "principal_extents_mm": [float(v) for v in extents],
            "planarity": planarity,
        })
    return output, accepted


def segment_cortical_folds(volume, spacing_zyx, config=None):
    """Recover one outer envelope and non-semantic bright fold candidates.

    Input and output arrays use Z,Y,X order. All scale parameters are in mm,
    making behavior stable when voxel spacing changes. The cortical-band depth
    is measured inward from the recovered outer envelope.
    """
    config = config or CorticalSegmentationConfig()
    values, spacing = _validate(volume, spacing_zyx, config)
    normalized, robust_low, robust_high = _robust_normalize(values)

    # Log-domain smoothing reduces multiplicative ultrasound speckle. Gaussian
    # sigma is converted from mm independently on each array axis.
    sigma = np.maximum(config.despeckle_sigma_mm / spacing, 0.25)
    log_values = np.log1p(4.0 * normalized)
    despeckled = np.expm1(ndi.gaussian_filter(log_values, sigma=sigma, mode="nearest")) / 4.0
    despeckled = np.clip(despeckled, 0.0, 1.0).astype(np.float32)

    envelope_sigma = np.maximum(config.envelope_sigma_mm / spacing, 0.25)
    envelope_signal = ndi.gaussian_filter(despeckled, sigma=envelope_sigma, mode="nearest")
    threshold = (
        _otsu(envelope_signal)
        if config.envelope_threshold is None
        else float(config.envelope_threshold)
    )
    foreground = envelope_signal > threshold
    foreground = ndi.binary_opening(
        foreground, structure=_ellipsoid(config.envelope_opening_mm, spacing))
    foreground = _largest_component(foreground)
    foreground = ndi.binary_closing(
        foreground, structure=_ellipsoid(config.envelope_closing_mm, spacing))
    outer_envelope = _largest_component(ndi.binary_fill_holes(foreground))

    if not np.any(outer_envelope):
        empty_u8 = np.zeros(values.shape, dtype=np.uint8)
        empty_f = np.zeros(values.shape, dtype=np.float32)
        return CorticalSegmentationResult(
            despeckled, empty_u8, empty_u8, empty_u8, empty_f,
            empty_u8, empty_u8.astype(np.uint16), {
                "config": asdict(config),
                "reason": "no connected outer envelope detected",
                "robust_intensity_low": robust_low,
                "robust_intensity_high": robust_high,
            })

    eroded = ndi.binary_erosion(outer_envelope, structure=_ellipsoid(0.5, spacing))
    outer_boundary = outer_envelope & ~eroded
    depth = ndi.distance_transform_edt(outer_envelope, sampling=spacing)
    cortical_band = (
        outer_envelope
        & (depth >= config.cortical_depth_min_mm)
        & (depth <= config.cortical_depth_max_mm)
    )

    # In-plane Hessian: a bright interface has one strongly negative
    # curvature eigenvalue across the echo and one small tangent eigenvalue.
    # Restricting derivatives to each acquired plane avoids treating sweep-axis
    # interpolation bands as anatomical sheets. A short physical smoothing on
    # Z then requires persistence through neighboring acquired planes.
    ridge_sigma = np.maximum(config.fold_ridge_sigma_mm / spacing, 0.25)
    dyy = ndi.gaussian_filter(
        despeckled, sigma=ridge_sigma, order=(0, 2, 0), mode="nearest") * ridge_sigma[1] ** 2
    dxx = ndi.gaussian_filter(
        despeckled, sigma=ridge_sigma, order=(0, 0, 2), mode="nearest") * ridge_sigma[2] ** 2
    dyx = ndi.gaussian_filter(
        despeckled, sigma=ridge_sigma, order=(0, 1, 1), mode="nearest") * ridge_sigma[1] * ridge_sigma[2]
    midpoint = 0.5 * (dxx + dyy)
    radius = np.sqrt((0.5 * (dxx - dyy)) ** 2 + dyx ** 2)
    transverse = midpoint - radius
    tangent = midpoint + radius
    ridge_strength = np.maximum(-transverse, 0.0)
    band_strength = ridge_strength[cortical_band]
    strength_scale = float(np.percentile(band_strength, 90.0)) if band_strength.size else 1.0
    tangent_ratio = np.abs(tangent) / np.maximum(ridge_strength, 1e-6)
    fold_confidence = (
        np.exp(-(tangent_ratio ** 2) / (2.0 * config.fold_sheet_ratio ** 2))
        * (1.0 - np.exp(-(ridge_strength ** 2) / (2.0 * max(strength_scale, 1e-6) ** 2)))
    )
    coherence_sigma = max(config.fold_sweep_coherence_mm / spacing[0], 0.25)
    fold_confidence = ndi.gaussian_filter1d(
        fold_confidence, sigma=coherence_sigma, axis=0, mode="nearest")
    fold_confidence = np.clip(fold_confidence, 0.0, 1.0).astype(np.float32)
    fold_confidence *= cortical_band.astype(np.float32)

    band_values = fold_confidence[cortical_band]
    if band_values.size:
        fold_threshold = float(np.percentile(band_values, config.fold_percentile))
    else:
        fold_threshold = 0.0

    candidates = cortical_band & (fold_confidence >= fold_threshold) & (fold_confidence > 0)
    if config.fold_closing_mm > 0:
        candidates = ndi.binary_closing(
            candidates, structure=_ellipsoid(config.fold_closing_mm, spacing))
    candidates &= cortical_band
    voxel_volume = float(np.prod(spacing))
    fold_components, component_statistics = _filter_sheet_components(
        candidates, spacing, config)
    fold_component_count = len(component_statistics)
    fold_candidates = fold_components > 0

    boundary_count = int(outer_boundary.sum())
    diagnostics = {
        "config": asdict(config),
        "robust_intensity_low": robust_low,
        "robust_intensity_high": robust_high,
        "envelope_threshold_normalized": float(threshold),
        "outer_envelope_voxels": int(outer_envelope.sum()),
        "outer_envelope_volume_mm3": float(outer_envelope.sum() * voxel_volume),
        "outer_boundary_voxels": boundary_count,
        "outer_boundary_fraction": float(boundary_count / max(int(outer_envelope.sum()), 1)),
        "cortical_band_voxels": int(cortical_band.sum()),
        "fold_threshold_normalized_contrast": fold_threshold,
        "fold_candidate_voxels": int(fold_candidates.sum()),
        "fold_candidate_volume_mm3": float(fold_candidates.sum() * voxel_volume),
        "fold_component_count": fold_component_count,
        "fold_component_statistics": component_statistics,
        "voxel_spacing_zyx_mm": [float(v) for v in spacing],
    }
    return CorticalSegmentationResult(
        despeckled=despeckled,
        outer_envelope=outer_envelope.astype(np.uint8),
        outer_boundary=outer_boundary.astype(np.uint8),
        cortical_band=cortical_band.astype(np.uint8),
        fold_confidence=fold_confidence,
        fold_candidates=fold_candidates.astype(np.uint8),
        fold_components=fold_components,
        diagnostics=diagnostics,
    )
