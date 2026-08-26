"""Ground-truth-blind 3D segmentation of surgical tracks in US volumes.

Inference uses only reconstructed intensity and voxel spacing. The first POC
targets a hypoechoic cavity with an echogenic rim that starts at the sample
surface, extends deeply, and is approximately tubular. Reference masks belong
only in a separate evaluation step.
"""
from dataclasses import asdict, dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


@dataclass
class DamageSegmentationConfig:
    smoothing_mm: float = 0.5
    brain_closing_mm: float = 6.0
    surface_margin_mm: float = 2.5
    dark_fraction: float = 0.16
    candidate_closing_mm: float = 1.0
    shell_mm: float = 2.5
    bright_shell_fraction: float = 0.25
    bright_shell_level: float = 0.90
    min_volume_mm3: float = 500.0
    min_path_length_mm: float = 15.0
    min_elongation: float = 2.0
    min_depth_mm: float = 15.0
    recovery_growth_mm: float = 3.0


@dataclass
class DamageComponent:
    label: int
    voxel_count: int
    volume_mm3: float
    centroid_xyz_mm: tuple
    principal_direction_xyz: tuple
    path_length_mm: float
    equivalent_diameter_mm: float
    elongation: float
    minimum_surface_distance_mm: float
    maximum_depth_mm: float
    bright_shell_fraction: float
    mean_normalized_intensity: float


@dataclass
class DamageSegmentationResult:
    damage_mask: np.ndarray
    component_labels: np.ndarray
    brain_envelope: np.ndarray
    components: list
    diagnostics: dict

    def report(self):
        return {
            "method": "GT-blind hypoechoic + echogenic-rim topology POC",
            "diagnostics": self.diagnostics,
            "components": [asdict(component) for component in self.components],
        }


def _largest_component(mask):
    labels, count = ndi.label(mask, np.ones((3, 3, 3), dtype=bool))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    return labels == int(np.argmax(sizes[1:]) + 1)


def _iterations(distance_mm, spacing_zyx):
    return max(1, int(np.ceil(float(distance_mm) /
                              float(np.min(spacing_zyx)))))


def _physical_points(indices_zyx, spacing_zyx, origin_xyz, direction):
    spacing_xyz = np.asarray(spacing_zyx, dtype=float)[::-1]
    indices_xyz = np.asarray(indices_zyx, dtype=float)[:, ::-1]
    scaled = indices_xyz * spacing_xyz
    direction = np.asarray(direction, dtype=float).reshape(3, 3)
    return np.asarray(origin_xyz, dtype=float) + scaled @ direction.T


def _measure_component(mask, label, normalized, depth_map, spacing_zyx,
                       origin_xyz, direction, bright_fraction):
    indices = np.argwhere(mask)
    points = _physical_points(
        indices, spacing_zyx, origin_xyz, direction)
    centroid = points.mean(axis=0)
    centered = points - centroid
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    principal = eigenvectors[:, order[0]]
    projection = centered @ principal
    path_length = float(projection.max() - projection.min())
    elongation = float(np.sqrt(
        max(eigenvalues[0], 0.0) / max(eigenvalues[1], 1e-9)))
    voxel_volume = float(np.prod(spacing_zyx))
    volume = float(mask.sum() * voxel_volume)
    equivalent_diameter = float(
        2.0 * np.sqrt(volume / (np.pi * max(path_length, 1e-9))))
    return DamageComponent(
        label=int(label),
        voxel_count=int(mask.sum()),
        volume_mm3=volume,
        centroid_xyz_mm=tuple(float(v) for v in centroid),
        principal_direction_xyz=tuple(float(v) for v in principal),
        path_length_mm=path_length,
        equivalent_diameter_mm=equivalent_diameter,
        elongation=elongation,
        minimum_surface_distance_mm=float(depth_map[mask].min()),
        maximum_depth_mm=float(depth_map[mask].max()),
        bright_shell_fraction=float(bright_fraction),
        mean_normalized_intensity=float(normalized[mask].mean()),
    )


def segment_damage(volume, spacing_zyx, config=None, origin_xyz=(0, 0, 0),
                   direction=(1, 0, 0, 0, 1, 0, 0, 0, 1)):
    """Segment damage from reconstructed US intensity without a reference.

    Parameters use array-order ``spacing_zyx``. Physical component outputs use
    XYZ convention and honor image origin/direction.
    """
    config = config or DamageSegmentationConfig()
    values = np.asarray(volume, dtype=np.float32)
    spacing_zyx = np.asarray(spacing_zyx, dtype=float)
    if values.ndim != 3:
        raise ValueError("volume must be a 3D array")
    if spacing_zyx.shape != (3,) or np.any(spacing_zyx <= 0):
        raise ValueError("spacing_zyx must contain three positive values")

    sigma = np.maximum(config.smoothing_mm / spacing_zyx, 0.25)
    smoothed = ndi.gaussian_filter(values, sigma=sigma)
    otsu_filter = sitk.OtsuThresholdImageFilter()
    otsu_filter.Execute(sitk.GetImageFromArray(smoothed))
    background_threshold = float(otsu_filter.GetThreshold())
    tissue = _largest_component(smoothed > background_threshold)
    close_iterations = _iterations(config.brain_closing_mm, spacing_zyx)
    brain_envelope = ndi.binary_closing(
        tissue, structure=ndi.generate_binary_structure(3, 2),
        iterations=close_iterations)
    brain_envelope = ndi.binary_fill_holes(brain_envelope)

    if not np.any(brain_envelope):
        empty = np.zeros_like(values, dtype=np.uint8)
        return DamageSegmentationResult(
            empty, empty.astype(np.uint16), empty, [],
            {"reason": "no brain foreground detected"})

    envelope_values = values[brain_envelope]
    robust_low, robust_high = np.percentile(envelope_values, (2, 98))
    intensity_range = max(float(robust_high - robust_low), 1e-9)
    normalized = np.clip(
        (values - robust_low) / intensity_range, 0.0, 1.0)

    margin_iterations = _iterations(config.surface_margin_mm, spacing_zyx)
    interior = ndi.binary_erosion(
        brain_envelope, structure=ndi.generate_binary_structure(3, 2),
        iterations=margin_iterations)
    dark_candidates = interior & (normalized < config.dark_fraction)
    candidate_iterations = _iterations(
        config.candidate_closing_mm, spacing_zyx)
    dark_candidates = ndi.binary_closing(
        dark_candidates, structure=ndi.generate_binary_structure(3, 1),
        iterations=candidate_iterations)
    candidate_labels, candidate_count = ndi.label(
        dark_candidates, np.ones((3, 3, 3), dtype=bool))
    depth_map = ndi.distance_transform_edt(
        brain_envelope, sampling=spacing_zyx)

    shell_iterations = _iterations(config.shell_mm, spacing_zyx)
    accepted = []
    candidate_stats = []
    voxel_volume = float(np.prod(spacing_zyx))
    for candidate_label in range(1, candidate_count + 1):
        candidate = candidate_labels == candidate_label
        voxel_count = int(candidate.sum())
        if voxel_count < 3:
            continue
        points = _physical_points(
            np.argwhere(candidate), spacing_zyx, origin_xyz, direction)
        covariance = np.cov(points, rowvar=False)
        if not np.all(np.isfinite(covariance)):
            continue
        eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
        elongation = float(np.sqrt(
            max(eigenvalues[0], 0.0) / max(eigenvalues[1], 1e-9)))
        centered = points - points.mean(axis=0)
        principal = np.linalg.eigh(covariance)[1][:, -1]
        projection = centered @ principal
        path_length = float(projection.max() - projection.min())
        shell = (ndi.binary_dilation(
            candidate, iterations=shell_iterations) &
            ~candidate & brain_envelope)
        shell_fraction = float(
            np.mean(normalized[shell] > config.bright_shell_level))
        volume_mm3 = float(voxel_count * voxel_volume)
        minimum_surface_distance = float(depth_map[candidate].min())
        maximum_depth = float(depth_map[candidate].max())
        keep = (
            volume_mm3 >= config.min_volume_mm3 and
            path_length >= config.min_path_length_mm and
            elongation >= config.min_elongation and
            minimum_surface_distance <= 2.0 * config.surface_margin_mm and
            maximum_depth >= config.min_depth_mm and
            shell_fraction >= config.bright_shell_fraction)
        candidate_stats.append({
            "label": int(candidate_label),
            "volume_mm3": volume_mm3,
            "path_length_mm": path_length,
            "elongation": elongation,
            "minimum_surface_distance_mm": minimum_surface_distance,
            "maximum_depth_mm": maximum_depth,
            "bright_shell_fraction": shell_fraction,
            "accepted": bool(keep),
        })
        if keep:
            accepted.append((candidate_label, shell_fraction))

    component_labels = np.zeros(values.shape, dtype=np.uint16)
    components = []
    growth_iterations = _iterations(
        config.recovery_growth_mm, spacing_zyx)
    growth_domain = brain_envelope & (normalized < config.dark_fraction)
    for output_label, (candidate_label, shell_fraction) in enumerate(
            accepted, start=1):
        core = candidate_labels == candidate_label
        grown = ndi.binary_dilation(
            core, iterations=growth_iterations) & growth_domain
        grown &= component_labels == 0
        if not np.any(grown):
            continue
        component_labels[grown] = output_label
        components.append(_measure_component(
            grown, output_label, normalized, depth_map, spacing_zyx,
            origin_xyz, direction, shell_fraction))

    damage_mask = component_labels > 0
    diagnostics = {
        "config": asdict(config),
        "background_threshold": background_threshold,
        "robust_intensity_low": float(robust_low),
        "robust_intensity_high": float(robust_high),
        "brain_voxels": int(brain_envelope.sum()),
        "candidate_count": int(candidate_count),
        "accepted_component_count": int(len(components)),
        "candidate_statistics": candidate_stats,
    }
    return DamageSegmentationResult(
        damage_mask.astype(np.uint8), component_labels,
        brain_envelope.astype(np.uint8), components, diagnostics)
