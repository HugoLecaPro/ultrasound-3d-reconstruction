#!/usr/bin/env python3
"""Segment and export surgical damage from reconstructed ultrasound only."""
import argparse
import json
import os

import numpy as np
import pyvista as pv
import SimpleITK as sitk

from us3d.segment_damage import DamageSegmentationConfig, segment_damage
from us3d.view import load_grid, surface


def _image_like(array, reference, pixel_type=None):
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return sitk.Cast(image, pixel_type) if pixel_type is not None else image


def _write_context_render(brain_mesh, damage_mesh, path):
    plotter = pv.Plotter(off_screen=True, window_size=(1100, 850))
    plotter.set_background("white")
    if brain_mesh.n_points:
        plotter.add_mesh(
            brain_mesh, color="#8dbce6", opacity=0.10,
            smooth_shading=True, specular=0.12)
    if damage_mesh.n_points:
        plotter.add_mesh(
            damage_mesh, color="#e32636", opacity=1.0,
            smooth_shading=True, specular=0.25)
    plotter.add_axes()
    plotter.camera_position = "iso"
    plotter.reset_camera()
    plotter.camera.zoom(1.25)
    plotter.screenshot(path)
    plotter.close()


def run_damage_segmentation(input_path, out_dir, config=None):
    """Run inference and write standalone review/quantification assets."""
    config = config or DamageSegmentationConfig()
    os.makedirs(out_dir, exist_ok=True)
    image = sitk.ReadImage(input_path)
    values = sitk.GetArrayFromImage(image).astype(np.float32)
    result = segment_damage(
        values, spacing_zyx=image.GetSpacing()[::-1], config=config,
        origin_xyz=image.GetOrigin(), direction=image.GetDirection())

    damage_image = _image_like(
        result.damage_mask.astype(np.uint8), image, sitk.sitkUInt8)
    labels_image = _image_like(
        result.component_labels.astype(np.uint16), image, sitk.sitkUInt16)
    brain_image = _image_like(
        result.brain_envelope.astype(np.uint8), image, sitk.sitkUInt8)
    isolated_values = np.where(result.damage_mask, values, 0.0)
    isolated_image = _image_like(
        isolated_values.astype(np.float32), image, sitk.sitkFloat32)
    sitk.WriteImage(damage_image, os.path.join(out_dir, "damage_mask.nrrd"))
    sitk.WriteImage(
        labels_image, os.path.join(out_dir, "damage_components.nrrd"))
    sitk.WriteImage(
        brain_image, os.path.join(out_dir, "brain_envelope.nrrd"))
    sitk.WriteImage(
        isolated_image, os.path.join(out_dir, "damage_intensity.nrrd"))

    damage_grid, _ = load_grid(damage_image)
    brain_grid, _ = load_grid(brain_image)
    damage_mesh = surface(damage_grid, level=0.5, smooth_iter=10)
    brain_mesh = surface(brain_grid, level=0.5, smooth_iter=20)
    if damage_mesh.n_points:
        damage_mesh.save(os.path.join(out_dir, "damage_mesh.stl"))
        damage_mesh.save(os.path.join(out_dir, "damage_mesh.vtp"))
        for component in result.components:
            component_mask = (
                result.component_labels == component.label).astype(np.uint8)
            component_image = _image_like(
                component_mask, image, sitk.sitkUInt8)
            component_grid, _ = load_grid(component_image)
            component_mesh = surface(
                component_grid, level=0.5, smooth_iter=10)
            component_mesh.save(os.path.join(
                out_dir, f"damage_component_{component.label:03d}.stl"))
    _write_context_render(
        brain_mesh, damage_mesh,
        os.path.join(out_dir, "damage_context.png"))

    report = result.report()
    report["input"] = os.path.abspath(input_path)
    report["output_directory"] = os.path.abspath(out_dir)
    with open(os.path.join(out_dir, "damage_metrics.json"), "w") as file:
        json.dump(report, file, indent=2)

    print(f"accepted damage components: {len(result.components)}")
    for component in result.components:
        print(
            f"  #{component.label}: {component.volume_mm3:.1f} mm^3, "
            f"length {component.path_length_mm:.1f} mm, "
            f"equivalent diameter {component.equivalent_diameter_mm:.1f} mm")
    print(f"wrote standalone damage assets to {out_dir}/")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="GT-blind 3D surgical-track segmentation")
    parser.add_argument("input", help="reconstructed US volume")
    parser.add_argument("--out-dir", default="damage_results")
    parser.add_argument("--dark-fraction", type=float, default=0.16)
    parser.add_argument("--min-volume-mm3", type=float, default=500.0)
    parser.add_argument("--min-length-mm", type=float, default=15.0)
    parser.add_argument("--min-elongation", type=float, default=2.0)
    parser.add_argument("--min-depth-mm", type=float, default=15.0)
    parser.add_argument("--bright-shell-fraction", type=float, default=0.25)
    args = parser.parse_args()
    config = DamageSegmentationConfig(
        dark_fraction=args.dark_fraction,
        min_volume_mm3=args.min_volume_mm3,
        min_path_length_mm=args.min_length_mm,
        min_elongation=args.min_elongation,
        min_depth_mm=args.min_depth_mm,
        bright_shell_fraction=args.bright_shell_fraction)
    run_damage_segmentation(args.input, args.out_dir, config=config)


if __name__ == "__main__":
    main()
