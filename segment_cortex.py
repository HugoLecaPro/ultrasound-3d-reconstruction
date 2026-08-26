#!/usr/bin/env python3
"""Export exploratory outer-brain and cortical-interface assets."""
import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import SimpleITK as sitk

from us3d.segment_cortex import CorticalSegmentationConfig, segment_cortical_folds


WARNING = (
    "EXPLORATORY / NON-SEMANTIC: no manual anatomical labels were used. "
    "Candidates do not identify gyri or sulci and are not insertion-safety guidance."
)


def _image_like(array, reference, pixel_type=None):
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return sitk.Cast(image, pixel_type) if pixel_type is not None else image


def _padded_image(array, reference):
    """Zero-pad a mask so exported acquisition-boundary surfaces are closed."""
    padded = np.pad(np.asarray(array, dtype=np.uint8), 1)
    image = sitk.GetImageFromArray(padded)
    image.SetSpacing(reference.GetSpacing())
    direction = np.asarray(reference.GetDirection(), dtype=float).reshape(3, 3)
    offset = direction @ -np.asarray(reference.GetSpacing(), dtype=float)
    image.SetOrigin(tuple(np.asarray(reference.GetOrigin()) + offset))
    image.SetDirection(reference.GetDirection())
    return image


def _write_qc(values, result, spacing_zyx, path):
    indices = tuple(size // 2 for size in values.shape)
    planes = (
        (values[indices[0]], result.despeckled[indices[0]], result.outer_boundary[indices[0]],
         result.cortical_band[indices[0]], result.fold_candidates[indices[0]], "Acquired plane"),
        (values[:, indices[1], :], result.despeckled[:, indices[1], :], result.outer_boundary[:, indices[1], :],
         result.cortical_band[:, indices[1], :], result.fold_candidates[:, indices[1], :], "Medial-temporal cut"),
        (values[:, :, indices[2]], result.despeckled[:, :, indices[2]], result.outer_boundary[:, :, indices[2]],
         result.cortical_band[:, :, indices[2]], result.fold_candidates[:, :, indices[2]], "Superior-inferior cut"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    for column, (raw, smooth, boundary, band, folds, title) in enumerate(planes):
        lo, hi = np.percentile(raw, (1, 99))
        axes[0, column].imshow(raw, cmap="gray", vmin=lo, vmax=hi, origin="upper")
        axes[0, column].set_title(f"{title} · raw")
        axes[1, column].imshow(smooth, cmap="gray", vmin=0, vmax=1, origin="upper")
        if np.any(band):
            axes[1, column].contour(band, levels=[0.5], colors=["#ffc928"], linewidths=0.55)
        if np.any(boundary):
            axes[1, column].contour(boundary, levels=[0.5], colors=["#00d5ff"], linewidths=0.8)
        overlay = np.ma.masked_where(~folds.astype(bool), folds)
        axes[1, column].imshow(
            overlay, cmap=ListedColormap(["#e326a6"]), alpha=0.85,
            vmin=0, vmax=1, origin="upper")
        axes[1, column].set_title("despeckled · cyan envelope · yellow band · magenta candidates")
        for row in range(2):
            axes[row, column].set_axis_off()
    fig.suptitle(f"Cortical-interface QC — {WARNING}", color="#a40000", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_meshes(result, image, out_dir):
    from us3d.view import load_grid, surface

    envelope_image = _padded_image(result.outer_envelope, image)
    fold_image = _padded_image(result.fold_candidates, image)
    envelope_mesh = surface(load_grid(envelope_image)[0], level=0.5, smooth_iter=10)
    fold_mesh = surface(load_grid(fold_image)[0], level=0.5, smooth_iter=5)
    mesh_stats = {}
    for name, mesh in (("outer_envelope", envelope_mesh), ("fold_candidates", fold_mesh)):
        if mesh.n_points:
            mesh.save(os.path.join(out_dir, f"{name}.stl"))
            mesh.save(os.path.join(out_dir, f"{name}.vtp"))
        mesh_stats[name] = {
            "points": int(mesh.n_points),
            "faces": int(mesh.n_cells),
            "area_mm2": float(mesh.area) if mesh.n_points else 0.0,
            "open_edges": int(mesh.n_open_edges) if mesh.n_points else 0,
            "padded_at_acquisition_boundary": True,
        }

    try:
        import pyvista as pv
        plotter = pv.Plotter(off_screen=True, window_size=(1100, 850))
        plotter.set_background("white")
        if envelope_mesh.n_points:
            plotter.add_mesh(envelope_mesh, color="#8dbce6", opacity=0.12, smooth_shading=True)
        if fold_mesh.n_points:
            plotter.add_mesh(fold_mesh, color="#e326a6", opacity=1.0, smooth_shading=True)
        plotter.add_axes()
        plotter.camera_position = "iso"
        plotter.reset_camera()
        plotter.screenshot(os.path.join(out_dir, "cortical_candidates_3d.png"))
        plotter.close()
    except Exception as error:  # render is optional; masks/meshes remain valid
        mesh_stats["render_warning"] = str(error)
    return mesh_stats


def _field_boundary_stats(mask, spacing_zyx, margin_mm=2.0):
    """Detect masks that approach a field edge, not only exact border voxels."""
    near_boundary = np.zeros_like(mask, dtype=bool)
    faces = {}
    for axis in range(3):
        width = max(1, int(np.ceil(margin_mm / spacing_zyx[axis])))
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis] = slice(0, width)
        high[axis] = slice(-width, None)
        low_count = int(mask[tuple(low)].sum())
        high_count = int(mask[tuple(high)].sum())
        faces[f"axis_{axis}_low_voxels"] = low_count
        faces[f"axis_{axis}_high_voxels"] = high_count
        near_boundary[tuple(low)] |= mask[tuple(low)]
        near_boundary[tuple(high)] |= mask[tuple(high)]
    return {
        "margin_mm": float(margin_mm),
        "near_field_boundary_voxels": int(near_boundary.sum()),
        "near_field_boundary_fraction_of_envelope": float(
            near_boundary.sum() / max(int(mask.sum()), 1)),
        "field_truncated_or_uncertain": bool(np.any(near_boundary)),
        "faces": faces,
    }


def run_cortical_segmentation(input_path, out_dir, config=None):
    config = config or CorticalSegmentationConfig()
    os.makedirs(out_dir, exist_ok=True)
    image = sitk.ReadImage(input_path)
    values = sitk.GetArrayFromImage(image).astype(np.float32)
    result = segment_cortical_folds(values, image.GetSpacing()[::-1], config=config)

    outputs = {
        "despeckled_intensity.nrrd": (result.despeckled, sitk.sitkFloat32),
        "outer_envelope.nrrd": (result.outer_envelope, sitk.sitkUInt8),
        "outer_boundary.nrrd": (result.outer_boundary, sitk.sitkUInt8),
        "cortical_band.nrrd": (result.cortical_band, sitk.sitkUInt8),
        "fold_confidence.nrrd": (result.fold_confidence, sitk.sitkFloat32),
        "fold_candidates.nrrd": (result.fold_candidates, sitk.sitkUInt8),
        "fold_components.nrrd": (result.fold_components, sitk.sitkUInt16),
    }
    for filename, (array, pixel_type) in outputs.items():
        sitk.WriteImage(_image_like(array, image, pixel_type), os.path.join(out_dir, filename))

    _write_qc(
        values, result, image.GetSpacing()[::-1],
        os.path.join(out_dir, "cortical_candidates_qc.png"))
    mesh_stats = _write_meshes(result, image, out_dir)
    report = result.report()
    report["input"] = os.path.abspath(input_path)
    report["output_directory"] = os.path.abspath(out_dir)
    report["field_boundary"] = _field_boundary_stats(
        result.outer_envelope.astype(bool), image.GetSpacing()[::-1])
    report["meshes"] = mesh_stats
    with open(os.path.join(out_dir, "cortical_metrics.json"), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(WARNING)
    print(
        f"outer envelope: {result.diagnostics.get('outer_envelope_volume_mm3', 0):.1f} mm^3; "
        f"fold candidates: {result.diagnostics.get('fold_candidate_volume_mm3', 0):.1f} mm^3 "
        f"in {result.diagnostics.get('fold_component_count', 0)} components")
    print(f"wrote exploratory assets to {out_dir}/")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Exploratory outer-envelope and cortical-interface segmentation")
    parser.add_argument("input", help="reconstructed ultrasound volume")
    parser.add_argument("--out-dir", default="cortical_results")
    parser.add_argument("--despeckle-mm", type=float, default=0.45)
    parser.add_argument("--envelope-threshold", type=float)
    parser.add_argument("--cortical-depth-min-mm", type=float, default=2.5)
    parser.add_argument("--cortical-depth-max-mm", type=float, default=8.0)
    parser.add_argument("--fold-percentile", type=float, default=98.0)
    parser.add_argument("--min-fold-volume-mm3", type=float, default=2.0)
    args = parser.parse_args()
    config = CorticalSegmentationConfig(
        despeckle_sigma_mm=args.despeckle_mm,
        envelope_threshold=args.envelope_threshold,
        cortical_depth_min_mm=args.cortical_depth_min_mm,
        cortical_depth_max_mm=args.cortical_depth_max_mm,
        fold_percentile=args.fold_percentile,
        min_fold_volume_mm3=args.min_fold_volume_mm3,
    )
    run_cortical_segmentation(args.input, args.out_dir, config=config)


if __name__ == "__main__":
    main()
