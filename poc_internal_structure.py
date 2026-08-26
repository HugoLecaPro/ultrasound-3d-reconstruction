#!/usr/bin/env python3
"""
poc_internal_structure.py — POC entry point.

Demonstrates internal-structure reconstruction end to end:
  composite brain STL (labelled greyscale, internal structures)
    -> virtual ultrasound coronal sweep (speckle, PSF, attenuation,
       anisotropic z-sampling, jitter)
    -> stack + space + denoise reconstruction
    -> re-segment into tissue classes  [PLACEHOLDER classifier]
    -> per-structure Dice vs ground truth + figure + .nrrd outputs

The reconstruction is method-agnostic; only the classifier is a
placeholder (see us3d/segment_structures.py) to be replaced by your
real segmentation module. No lesion handling here (separate module).

Usage:
    python poc_internal_structure.py --stl /path/to/composite_brain.stl \
        --grid 160 --stage-step 3 --out-dir poc_results
"""
import os
import json
import argparse
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from us3d.brain import (
    insert_cylindrical_tunnel, insert_helicoidal_tunnel,
    insert_screw_track, labels_to_greyscale, voxelize_composite,
)
from us3d.synth import (
    GREYSCALE_US_PRESETS, apply_ultrasound_greyscale, sample_volume_planes,
)
from us3d.reconstruct import build_volume, denoise, Spacing
from us3d.segment_structures import nearest_level_classify, score_classes


def gt_class_map(lab, grey):
    """Map structure labels -> class index ordered by intensity, and the
    sorted list of reference intensity levels."""
    n = int(lab.max())
    label_level = {l: round(float(grey[lab == l][0]), 3) for l in range(1, n + 1)}
    levels = sorted(set(label_level.values()))
    level_to_class = {lv: i + 1 for i, lv in enumerate(levels)}
    gt_class = np.zeros_like(lab)
    for l, lv in label_level.items():
        gt_class[lab == l] = level_to_class[lv]
    return gt_class, levels


def resample_stack(frames, dz, mm, ref, denoise_iter=0):
    """Build a spaced stack and resample it onto the ground-truth grid."""
    vol = build_volume(frames, Spacing(dz, mm, mm))
    source = denoise(vol, iterations=denoise_iter) if denoise_iter else vol
    return sitk.Resample(source, ref, sitk.Transform(),
                         sitk.sitkLinear, 0.0, sitk.sitkFloat32)


def rmse(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.sqrt(np.mean((a.astype(float) - b.astype(float)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl", required=True)
    ap.add_argument("--grid", type=int, default=160)
    sampling = ap.add_mutually_exclusive_group()
    sampling.add_argument(
        "--slice-spacing-mm", type=float,
        help="physical stage pitch; default 0.100 mm")
    sampling.add_argument(
        "--stage-step", type=int,
        help="legacy integer GT-voxel step (overrides 0.100 mm default)")
    ap.add_argument(
        "--in-plane-resolution-mm", type=float, default=0.5,
        help="ultrasound in-plane PSF FWHM")
    ap.add_argument(
        "--elevational-resolution-mm", type=float, default=0.5,
        help="ultrasound elevational PSF FWHM; independent of stage pitch")
    ap.add_argument("--denoise-iter", type=int, default=0)
    ap.add_argument("--us-quality", choices=sorted(GREYSCALE_US_PRESETS),
                    default="crisp")
    ap.add_argument(
        "--save-acquisition-stack", action="store_true",
        help="write the full true-spacing virtual US stack (large file)")
    damage_shape = ap.add_mutually_exclusive_group()
    damage_shape.add_argument(
        "--tunnel", action="store_true",
        help="insert an exterior-to-deep cylindrical surgical tunnel")
    damage_shape.add_argument(
        "--helix", action="store_true",
        help="insert a partial-volume helicoidal surgical track")
    damage_shape.add_argument(
        "--screw", action="store_true",
        help="insert solid cylindrical screw core plus helical thread")
    ap.add_argument("--tunnel-radius-mm", type=float, default=5.0)
    ap.add_argument("--tunnel-depth-mm", type=float, default=95.0)
    ap.add_argument("--tunnel-rim-mm", type=float, default=1.0)
    ap.add_argument(
        "--tunnel-entry-rel", type=float, nargs=3,
        default=(0.78, 0.55, 0.94), metavar=("X", "Y", "Z"),
        help="entry in volume-relative XYZ; default is superior-lateral")
    ap.add_argument(
        "--tunnel-direction", type=float, nargs=3,
        default=(-0.558, -0.170, -0.813), metavar=("DX", "DY", "DZ"),
        help="trajectory vector; normalized internally")
    ap.add_argument("--tunnel-threshold", type=float, default=0.10,
                    help="POC dark-core recovery threshold")
    ap.add_argument("--helix-core-radius-mm", type=float, default=2.0,
                    help="radius of cylinder around which helix winds")
    ap.add_argument("--helix-tube-radius-mm", type=float, default=0.5,
                    help="radial cross-section radius of helical damage")
    ap.add_argument("--helix-length-mm", type=float, default=30.0,
                    help="helical path axial extent")
    ap.add_argument("--helix-pitch-mm", type=float, default=5.0)
    ap.add_argument("--helix-rim-mm", type=float, default=0.0)
    ap.add_argument("--helix-supersample", type=int, default=4)
    ap.add_argument("--screw-core-diameter-mm", type=float, default=2.0)
    ap.add_argument("--screw-outer-diameter-mm", type=float, default=3.0)
    ap.add_argument("--screw-length-mm", type=float, default=30.0)
    ap.add_argument("--screw-pitch-mm", type=float, default=0.5)
    ap.add_argument("--screw-thread-width-mm", type=float, default=0.25)
    ap.add_argument("--screw-supersample", type=int, default=4)
    ap.add_argument("--out-dir", default="poc_results")
    args = ap.parse_args()
    if args.slice_spacing_mm is not None and args.slice_spacing_mm <= 0:
        ap.error("--slice-spacing-mm must be > 0")
    if args.stage_step is not None and args.stage_step < 1:
        ap.error("--stage-step must be >= 1")
    if args.elevational_resolution_mm < 0:
        ap.error("--elevational-resolution-mm must be >= 0")
    if args.in_plane_resolution_mm < 0:
        ap.error("--in-plane-resolution-mm must be >= 0")
    if min(args.tunnel_radius_mm, args.tunnel_depth_mm) <= 0:
        ap.error("tunnel radius and depth must be > 0")
    if args.tunnel_rim_mm < 0:
        ap.error("--tunnel-rim-mm must be >= 0")
    if min(args.helix_core_radius_mm, args.helix_tube_radius_mm,
           args.helix_length_mm, args.helix_pitch_mm,
           args.helix_supersample) <= 0:
        ap.error("helix dimensions and supersampling must be > 0")
    if args.helix_rim_mm < 0:
        ap.error("--helix-rim-mm must be >= 0")
    if min(args.screw_core_diameter_mm, args.screw_outer_diameter_mm,
           args.screw_length_mm, args.screw_pitch_mm,
           args.screw_thread_width_mm, args.screw_supersample) <= 0:
        ap.error("screw dimensions and supersampling must be > 0")
    if args.screw_outer_diameter_mm <= args.screw_core_diameter_mm:
        ap.error("screw outer diameter must exceed core diameter")
    if args.screw_thread_width_mm > args.screw_pitch_mm:
        ap.error("screw thread width cannot exceed pitch")
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. ground truth
    print("voxelizing composite brain (preserves internal structures)...")
    lab, mm, info = voxelize_composite(args.stl, grid=args.grid)
    clean_grey = labels_to_greyscale(lab)
    grey = clean_grey.copy()
    damage_core = np.zeros_like(lab, dtype=np.uint8)
    damage_rim = np.zeros_like(lab, dtype=np.uint8)
    damage_info = None
    has_damage = args.tunnel or args.helix or args.screw
    if args.tunnel:
        grey, damage_core, damage_rim, damage_info = insert_cylindrical_tunnel(
            grey, lab, spacing_mm=(mm, mm, mm),
            entry_rel=args.tunnel_entry_rel,
            direction=args.tunnel_direction,
            depth_mm=args.tunnel_depth_mm, radius_mm=args.tunnel_radius_mm,
            rim_thickness_mm=args.tunnel_rim_mm,
            tunnel_value=0.02, rim_value=0.95)
    elif args.helix:
        grey, damage_core, damage_rim, damage_info = insert_helicoidal_tunnel(
            grey, lab, spacing_mm=(mm, mm, mm),
            entry_rel=args.tunnel_entry_rel,
            direction=args.tunnel_direction,
            axial_length_mm=args.helix_length_mm,
            core_radius_mm=args.helix_core_radius_mm,
            tube_radius_mm=args.helix_tube_radius_mm,
            pitch_mm=args.helix_pitch_mm,
            rim_thickness_mm=args.helix_rim_mm,
            tunnel_value=0.02, rim_value=0.95,
            supersample=args.helix_supersample)
    elif args.screw:
        grey, damage_core, damage_rim, damage_info = insert_screw_track(
            grey, lab, spacing_mm=(mm, mm, mm),
            entry_rel=args.tunnel_entry_rel,
            direction=args.tunnel_direction,
            axial_length_mm=args.screw_length_mm,
            core_diameter_mm=args.screw_core_diameter_mm,
            outer_diameter_mm=args.screw_outer_diameter_mm,
            pitch_mm=args.screw_pitch_mm,
            thread_axial_width_mm=args.screw_thread_width_mm,
            damage_value=0.02, supersample=args.screw_supersample)
    if has_damage:
        ventricle = lab == int(lab.max())
        distance_to_ventricle = ndi.distance_transform_edt(
            ~ventricle, sampling=(mm, mm, mm))
        damage_info["minimum_distance_to_ventricle_mm"] = float(
            distance_to_ventricle[damage_core > 0].min())
        if args.screw:
            print(
                f"  screw: core diameter {args.screw_core_diameter_mm:.1f} mm, "
                f"outer diameter {args.screw_outer_diameter_mm:.1f} mm, "
                f"radial thread {damage_info['thread_radial_height_mm']:.1f} mm, "
                f"length {args.screw_length_mm:.1f} mm, "
                f"pitch {args.screw_pitch_mm:.1f} mm, "
                f"turns {damage_info['turns']:.0f}, "
                f"partial volume "
                f"{damage_info['partial_volume_damage_mm3']:.1f} mm3")
        elif args.helix:
            print(
                f"  helix: core radius {args.helix_core_radius_mm:.1f} mm, "
                f"tube radius {args.helix_tube_radius_mm:.1f} mm, "
                f"axial length {args.helix_length_mm:.1f} mm, "
                f"pitch {args.helix_pitch_mm:.1f} mm, "
                f"turns {damage_info['turns']:.1f}, "
                f"partial volume {damage_info['partial_volume_core_mm3']:.1f} mm3")
        else:
            print(f"  tunnel: radius {args.tunnel_radius_mm:.1f} mm, "
                  f"depth {args.tunnel_depth_mm:.1f} mm, "
                  f"core {damage_info['core_voxels']} voxels, "
                  f"angle {damage_info['angle_from_inferior_axis_deg']:.1f} deg, "
                  f"ventricle gap "
                  f"{damage_info['minimum_distance_to_ventricle_mm']:.1f} mm, "
                  f"opens_to_exterior={damage_info['opens_to_exterior']}")
    n_struct = int(lab.max())
    print(f"  {args.grid}^3 @ {mm:.3f} mm/vox, {n_struct} structures")

    gt_class, levels = gt_class_map(lab, clean_grey)
    n_classes = len(levels)

    # 2. Physical acquisition sampling. Default: one frame every 100 um,
    # independent of the coarser ground-truth voxel grid.
    dz = (mm * args.stage_step if args.stage_step is not None else
          (args.slice_spacing_mm if args.slice_spacing_mm is not None else 0.100))
    dy = dx = mm
    source_frames, positions_mm = sample_volume_planes(
        grey, source_spacing_mm=mm, slice_spacing_mm=dz)
    if has_damage:
        diagnostic_z = int(np.argmax(damage_core.sum(axis=(1, 2))))
        middle_frame = int(np.argmin(np.abs(
            positions_mm - diagnostic_z * mm)))
    else:
        middle_frame = len(source_frames) // 2
    pristine_middle = source_frames[middle_frame].copy()
    print(f"  {len(source_frames)} acquired-plane frames @ {dz:.3f} mm, "
          f"dz/dxy={dz/dx:.3f}x")
    print(f"  ultrasound={args.us_quality}, elevational PSF FWHM="
          f"{args.elevational_resolution_mm:.3f} mm, in-plane PSF FWHM="
          f"{args.in_plane_resolution_mm:.3f} mm")

    # 3. Baselines. Sampling-only uses the real acquisition pitch but no
    # imaging degradation. Exact round-trip uses every source GT voxel plane.
    ref = sitk.GetImageFromArray(grey.astype(np.float32)); ref.SetSpacing((mm, mm, mm))
    pre_us_sampling = resample_stack(source_frames, dz, mm, ref)
    pre_us_exact = resample_stack(grey.astype(np.float32), mm, mm, ref)
    sampling_arr = sitk.GetArrayFromImage(pre_us_sampling)
    exact_arr = sitk.GetArrayFromImage(pre_us_exact)
    sampling_rmse = rmse(sampling_arr, grey)
    sampling_tissue_rmse = rmse(sampling_arr, grey, grey > 0)
    exact_rmse = rmse(exact_arr, grey)
    print(f"  pre-US exact round-trip RMSE: {exact_rmse:.6f}")
    print(f"  pre-US acquisition sampling RMSE: {sampling_rmse:.6f} "
          f"(tissue {sampling_tissue_rmse:.6f})")

    # 4. Ultrasound model. Work in-place so a dense 100 um sweep does not
    # require a second ~200 MB frame stack.
    frames = apply_ultrasound_greyscale(
        source_frames, slice_spacing_mm=dz, quality=args.us_quality,
        elevational_fwhm_mm=args.elevational_resolution_mm,
        in_plane_fwhm_mm=args.in_plane_resolution_mm,
        in_plane_spacing_mm=(dy, dx), in_place=True)
    recon_iso = resample_stack(frames, dz, mm, ref, args.denoise_iter)
    R = sitk.GetArrayFromImage(recon_iso)

    # Synthetic POC recovery: threshold dark voxels inside a dilated tunnel
    # neighbourhood and known brain envelope. This verifies signal survival;
    # it is intentionally not presented as a production damage segmenter.
    rec_damage = np.zeros_like(damage_core, dtype=np.uint8)
    damage_dice = None
    if has_damage:
        if args.tunnel:
            damage_radius_mm = args.tunnel_radius_mm
        elif args.screw:
            damage_radius_mm = args.screw_outer_diameter_mm / 2.0
        else:
            damage_radius_mm = (
                args.helix_core_radius_mm + args.helix_tube_radius_mm)
        roi_iterations = max(2, int(np.ceil(2 * damage_radius_mm / mm)))
        tunnel_roi = ndi.binary_dilation(
            damage_core.astype(bool), iterations=roi_iterations)
        rec_damage = (
            (R < float(args.tunnel_threshold)) & tunnel_roi & (lab > 0)
        ).astype(np.uint8)
        intersection = np.logical_and(rec_damage > 0, damage_core > 0).sum()
        damage_dice = float(
            2 * intersection /
            ((rec_damage > 0).sum() + (damage_core > 0).sum() + 1e-9))
        print(f"  damage recovery [GT-localized threshold POC]: Dice "
              f"{damage_dice:.3f}, recon {int(rec_damage.sum())} voxels")

    # 5. re-segment into tissue classes  [PLACEHOLDER]
    seg = nearest_level_classify(recon_iso, levels)

    # 6. score
    res = score_classes(seg, gt_class, n_classes)
    print("\nper-structure recovery (placeholder classifier):")
    for c in range(1, n_classes + 1):
        r = res[c]
        print(f"  class {c} (I={levels[c-1]:.2f}): GT {r['gt_vox']:>7} "
              f"recon {r['rec_vox']:>7}  Dice {r['dice']:.3f}")
    print(f"  whole-tissue outline Dice: {res['outline']['dice']:.3f}")

    # 7. figure
    common = [min(seg.shape[i], gt_class.shape[i]) for i in range(3)]
    zc = min(int(round(positions_mm[middle_frame] / mm)), grey.shape[0] - 1)
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    ax[0,0].imshow(grey[zc], cmap="gray"); ax[0,0].set_title("GT damaged greyscale" if has_damage else "GT greyscale")
    ax[0,1].imshow(gt_class[zc], cmap="viridis", vmin=0, vmax=n_classes); ax[0,1].set_title("GT tissue classes")
    if has_damage:
        ax[0,1].imshow(np.ma.masked_where(damage_core[zc] == 0, damage_core[zc]),
                       cmap="Reds", alpha=0.9, vmin=0, vmax=1)
    ax[0,2].imshow(pristine_middle, cmap="gray"); ax[0,2].set_title("pre-US source plane")
    ax[0,3].imshow(frames[middle_frame], cmap="gray"); ax[0,3].set_title(f"virtual US ({args.us_quality})")
    ax[1,0].imshow(sampling_arr[zc], cmap="gray"); ax[1,0].set_title("sampling-only reconstruction")
    ax[1,1].imshow(R[zc], cmap="gray"); ax[1,1].set_title("US reconstruction")
    ax[1,2].imshow(seg[zc], cmap="viridis", vmin=0, vmax=n_classes); ax[1,2].set_title("reconstructed classes [placeholder]")
    if has_damage:
        ax[1,3].imshow(R[zc], cmap="gray")
        ax[1,3].imshow(
            np.ma.masked_where(rec_damage[zc] == 0, rec_damage[zc]),
            cmap="Reds", alpha=0.85, vmin=0, vmax=1)
        ax[1,3].set_title(f"recovered damage (red), Dice {damage_dice:.3f}")
    else:
        diff = (seg[zc] != gt_class[zc]) & (gt_class[zc] > 0)
        ax[1,3].imshow(gt_class[zc], cmap="gray")
        ax[1,3].imshow(np.ma.masked_where(~diff, diff), cmap="Reds")
        ax[1,3].set_title("misclassified (red)")
    for a_ in ax.ravel(): a_.axis("off")
    plt.tight_layout()
    figp = os.path.join(args.out_dir, "poc_internal.png")
    plt.savefig(figp, dpi=90)
    plt.close(fig)

    if has_damage:
        # Sagittal diagnostic through the trajectory. Unlike one acquired
        # axial frame, this exposes the full superior-lateral oblique track.
        trajectory_y = int(np.argmax(damage_core.sum(axis=(0, 2))))
        ventricle = lab == int(lab.max())
        fig2, ax2 = plt.subplots(1, 3, figsize=(14, 5))
        ax2[0].imshow(clean_grey[:, trajectory_y, :], cmap="gray",
                      origin="lower", vmin=0, vmax=1)
        ax2[0].imshow(np.ma.masked_where(
            ventricle[:, trajectory_y, :] == 0,
            ventricle[:, trajectory_y, :]), cmap="Blues", alpha=0.65,
            origin="lower", vmin=0, vmax=1)
        ax2[0].imshow(np.ma.masked_where(
            damage_core[:, trajectory_y, :] == 0,
            damage_core[:, trajectory_y, :]), cmap="Reds", alpha=0.9,
            origin="lower", vmin=0, vmax=1)
        ax2[0].set_title("GT trajectory (red) + ventricle (blue)")
        ax2[1].imshow(grey[:, trajectory_y, :], cmap="gray",
                      origin="lower", vmin=0, vmax=1)
        ax2[1].set_title("Damaged ground truth")
        ax2[2].imshow(R[:, trajectory_y, :], cmap="gray", origin="lower",
                      vmin=0, vmax=1)
        ax2[2].imshow(np.ma.masked_where(
            rec_damage[:, trajectory_y, :] == 0,
            rec_damage[:, trajectory_y, :]), cmap="Reds", alpha=0.85,
            origin="lower", vmin=0, vmax=1)
        ax2[2].set_title(f"US reconstruction + recovered track\nDice {damage_dice:.3f}")
        for a_ in ax2:
            a_.axis("off")
            a_.set_aspect("equal")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "trajectory_views.png"), dpi=110)
        plt.close(fig2)

    # outputs for the viewer
    sitk.WriteImage(sitk.Cast(recon_iso, sitk.sitkFloat32),
                    os.path.join(args.out_dir, "recon_intensity.nrrd"))
    class_img = sitk.GetImageFromArray(seg.astype(np.uint8))
    class_img.CopyInformation(recon_iso)
    sitk.WriteImage(class_img, os.path.join(args.out_dir, "recon_classes.nrrd"))
    gt_img = sitk.GetImageFromArray(grey.astype(np.float32)); gt_img.SetSpacing((mm,mm,mm))
    sitk.WriteImage(gt_img, os.path.join(args.out_dir, "ground_truth.nrrd"))
    clean_gt_img = sitk.GetImageFromArray(clean_grey.astype(np.float32))
    clean_gt_img.CopyInformation(gt_img)
    sitk.WriteImage(clean_gt_img,
                    os.path.join(args.out_dir, "ground_truth_clean.nrrd"))
    if has_damage:
        damage_img = sitk.GetImageFromArray(damage_core.astype(np.uint8))
        damage_img.CopyInformation(gt_img)
        sitk.WriteImage(
            damage_img,
            os.path.join(args.out_dir, "ground_truth_damage_mask.nrrd"))
        rim_img = sitk.GetImageFromArray(damage_rim.astype(np.uint8))
        rim_img.CopyInformation(gt_img)
        sitk.WriteImage(
            rim_img,
            os.path.join(args.out_dir, "ground_truth_damage_rim.nrrd"))
        rec_damage_img = sitk.GetImageFromArray(rec_damage.astype(np.uint8))
        rec_damage_img.CopyInformation(recon_iso)
        sitk.WriteImage(
            rec_damage_img,
            os.path.join(args.out_dir, "recon_damage_mask.nrrd"))
        metadata_name = (
            "screw.json" if args.screw else
            ("helix.json" if args.helix else "tunnel.json"))
        with open(os.path.join(args.out_dir, metadata_name), "w") as f:
            json.dump(damage_info, f, indent=2)
    sitk.WriteImage(pre_us_sampling,
                    os.path.join(args.out_dir, "pre_us_sampling_recon.nrrd"))
    # Compatibility alias for earlier POC output consumers.
    sitk.WriteImage(pre_us_sampling,
                    os.path.join(args.out_dir, "pre_us_sparse_recon.nrrd"))
    sitk.WriteImage(pre_us_exact,
                    os.path.join(args.out_dir, "pre_us_exact_recon.nrrd"))
    if args.save_acquisition_stack:
        acquisition = build_volume(frames, Spacing(dz, dy, dx))
        acquisition_path = os.path.join(
            args.out_dir, "virtual_us_acquisition_100um.nrrd")
        sitk.WriteImage(acquisition, acquisition_path, True)
        print(f"  saved true-spacing acquisition stack: {acquisition_path}")

    # write a short report
    with open(os.path.join(args.out_dir, "report.txt"), "w") as f:
        f.write(f"grid {args.grid}^3 @ {mm:.3f} mm/vox, {n_struct} structures\n")
        f.write(f"acquisition slice spacing {dz:.3f} mm ({dz * 1000:.0f} um)\n")
        f.write(f"sampled frames {len(frames)}\n")
        f.write(f"acquisition stack saved: {args.save_acquisition_stack}\n")
        f.write(f"sampling ratio dz/dxy = {dz/dx:.3f}x\n")
        f.write(f"virtual ultrasound preset: {args.us_quality}\n")
        f.write(f"in-plane PSF FWHM {args.in_plane_resolution_mm:.3f} mm\n")
        f.write(f"elevational PSF FWHM {args.elevational_resolution_mm:.3f} mm\n")
        f.write(f"pre-US exact round-trip RMSE {exact_rmse:.6f}\n")
        f.write(f"pre-US acquisition sampling RMSE {sampling_rmse:.6f} "
                f"(tissue {sampling_tissue_rmse:.6f})\n")
        f.write(f"outline Dice {res['outline']['dice']:.3f}\n")
        if has_damage:
            geometry_name = (
                "screw" if args.screw else
                ("helix" if args.helix else "cylinder"))
            f.write(f"damage geometry {geometry_name}\n")
            f.write(f"damage entry relative XYZ {tuple(args.tunnel_entry_rel)}\n")
            f.write(f"damage direction XYZ {damage_info['direction_xyz']}\n")
            f.write(f"damage minimum distance to ventricle "
                    f"{damage_info['minimum_distance_to_ventricle_mm']:.3f} mm\n")
            f.write(f"damage opens to exterior {damage_info['opens_to_exterior']}\n")
            f.write(f"damage core voxels {damage_info['core_voxels']}\n")
            f.write(f"damage recovery threshold {args.tunnel_threshold:.3f}\n")
            f.write(f"damage recovery Dice {damage_dice:.3f} "
                    f"(GT-localized threshold POC)\n")
        if args.tunnel:
            f.write(f"tunnel radius {args.tunnel_radius_mm:.3f} mm\n")
            f.write(f"tunnel depth {args.tunnel_depth_mm:.3f} mm\n")
            f.write(f"tunnel rim {args.tunnel_rim_mm:.3f} mm\n")
            f.write(f"tunnel angle from inferior axis "
                    f"{damage_info['angle_from_inferior_axis_deg']:.3f} deg\n")
        if args.helix:
            f.write(f"helix core radius {args.helix_core_radius_mm:.3f} mm\n")
            f.write(f"helix tube radius {args.helix_tube_radius_mm:.3f} mm\n")
            f.write(f"helix axial length {args.helix_length_mm:.3f} mm\n")
            f.write(f"helix centerline length "
                    f"{damage_info['centerline_length_mm']:.3f} mm\n")
            f.write(f"helix pitch {args.helix_pitch_mm:.3f} mm\n")
            f.write(f"helix turns {damage_info['turns']:.3f}\n")
            f.write(f"helix partial volume "
                    f"{damage_info['partial_volume_core_mm3']:.3f} mm3\n")
        if args.screw:
            f.write(f"screw core diameter "
                    f"{args.screw_core_diameter_mm:.3f} mm\n")
            f.write(f"screw outer diameter "
                    f"{args.screw_outer_diameter_mm:.3f} mm\n")
            f.write(f"screw thread radial height "
                    f"{damage_info['thread_radial_height_mm']:.3f} mm\n")
            f.write(f"screw axial length {args.screw_length_mm:.3f} mm\n")
            f.write(f"screw pitch {args.screw_pitch_mm:.3f} mm\n")
            f.write(f"screw turns {damage_info['turns']:.3f}\n")
            f.write(f"screw partial volume "
                    f"{damage_info['partial_volume_damage_mm3']:.3f} mm3\n")
        for c in range(1, n_classes+1):
            f.write(f"class {c} I={levels[c-1]:.2f} Dice {res[c]['dice']:.3f} "
                    f"(GT {res[c]['gt_vox']} rec {res[c]['rec_vox']})\n")
        f.write("\nNOTE: classifier is a PLACEHOLDER; per-class Dice is a\n")
        f.write("lower bound. Reconstruction preserves structure (see figure).\n")
        f.write("NOTE: 0.100 mm acquisition positions are interpolated from the\n")
        f.write(f"{mm:.3f} mm source atlas. This models stage density and PSF,\n")
        f.write("not sub-voxel anatomy; use a higher-resolution GT for that.\n")

    print(f"\nwrote outputs to {args.out_dir}/")


if __name__ == "__main__":
    main()
