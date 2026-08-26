#!/usr/bin/env python3
"""
run_pipeline.py — single entry point for the full workflow.

REAL DATA:
  python run_pipeline.py real --frames PATH --dz 0.6 --dy 0.2 --dx 0.2 \
         [--format folder|tiff|dicom|npy] [--pattern '*.png'] \
         [--seg otsu|manual] [--threshold VALUE] [--damage] [--out-dir results]

SYNTHETIC (validation, needs an .obj mesh):
  python run_pipeline.py synth --obj bunny.obj --stage-step 3 [--out-dir results]

Outputs (in --out-dir):
  recon_intensity.nrrd        stacked, spaced intensity volume
  recon_mask_isotropic.nrrd   segmented object, isotropic (open in 3D Slicer)
  surface.stl                 extracted 3D surface mesh
  surface.png                 headless render preview
  report.txt                  spacing, voxel counts, object volume (+Dice if synth)
"""
import os
import argparse
import numpy as np
import SimpleITK as sitk

from us3d import Spacing, reconstruct, io
from us3d import view as us_view


def _write_common(out_dir, vol, mask_iso, vol_mm3, extra_lines=None):
    os.makedirs(out_dir, exist_ok=True)
    io.write_volume(sitk.Cast(vol, sitk.sitkFloat32),
                    os.path.join(out_dir, "recon_intensity.nrrd"))
    io.write_volume(mask_iso, os.path.join(out_dir, "recon_mask_isotropic.nrrd"))

    # surface export + preview (skips gracefully if pyvista absent)
    surf_note = ""
    try:
        grid, _ = us_view.load_grid(mask_iso)
        mesh = us_view.surface(grid, level=0.5)
        us_view.export_mesh(mesh, os.path.join(out_dir, "surface.stl"))
        us_view.render_png(mask_iso, os.path.join(out_dir, "surface.png"))
        surf_note = f"surface: {mesh.n_points} pts, {mesh.n_cells} faces\n"
    except ImportError:
        surf_note = "surface: skipped (pyvista not installed)\n"

    sp = mask_iso.GetSpacing()
    lines = [
        f"isotropic spacing (mm): {sp}\n",
        f"object volume: {vol_mm3:.1f} mm^3\n",
        surf_note,
    ]
    if extra_lines:
        lines += extra_lines
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.writelines(lines)
    print("".join(lines).rstrip())
    print(f"\nwrote outputs to {out_dir}/")


def run_real(args):
    fmt = args.format
    detected_spacing = None
    if fmt == "folder":
        frames, _ = io.load_image_folder(args.frames, args.pattern)
    elif fmt == "tiff":
        frames = io.load_multipage_tiff(args.frames)
    elif fmt == "dicom":
        frames, detected_spacing = io.load_dicom_series(args.frames)
    elif fmt == "npy":
        frames = io.load_npy(args.frames)
    else:
        raise ValueError(fmt)

    if detected_spacing and (args.dz is None):
        dz, dy, dx = detected_spacing
        print(f"using spacing from DICOM: dz={dz}, dy={dy}, dx={dx}")
    else:
        if None in (args.dz, args.dy, args.dx):
            raise SystemExit("provide --dz --dy --dx (mm) for this format")
        dz, dy, dx = args.dz, args.dy, args.dx

    print(f"loaded {frames.shape[0]} frames of {frames.shape[1]}x{frames.shape[2]}")
    vol, mask_iso, vol_mm3 = reconstruct(
        frames, Spacing(dz, dy, dx),
        seg_method=args.seg, threshold=args.threshold)
    aniso = dz / min(dx, dy)
    _write_common(args.out_dir, vol, mask_iso, vol_mm3,
                  extra_lines=[f"anisotropy dz/dxy: {aniso:.2f}x\n"])
    if args.damage:
        from segment_damage import run_damage_segmentation
        run_damage_segmentation(
            os.path.join(args.out_dir, "recon_intensity.nrrd"),
            os.path.join(args.out_dir, "damage"))


def run_synth(args):
    from us3d import synth
    verts, faces = synth.load_obj(args.obj)
    print(f"mesh: {len(verts)} verts, {len(faces)} faces")
    gt = synth.voxelize(verts, faces, grid=args.grid)
    print(f"ground truth: {int(gt.sum())} solid voxels")

    gt_sp = (0.20, 0.20, 0.20)               # isotropic gt (dz,dy,dx)
    frames, kept = synth.simulate_frames(gt, stage_step=args.stage_step)
    dz = gt_sp[0] * args.stage_step
    dy, dx = gt_sp[1], gt_sp[2]
    print(f"simulated {len(frames)} frames, spacing dz={dz} dy={dy} dx={dx} "
          f"(anisotropy {dz/dx:.1f}x)")

    vol, mask_iso, vol_mm3 = reconstruct(frames, Spacing(dz, dy, dx),
                                         seg_method="otsu")

    # score against ground truth
    rec = sitk.GetArrayFromImage(mask_iso).astype(bool)
    g = gt.astype(bool)
    s = [min(rec.shape[i], g.shape[i]) for i in range(3)]
    rec_c, g_c = rec[:s[0], :s[1], :s[2]], g[:s[0], :s[1], :s[2]]
    inter = np.logical_and(rec_c, g_c).sum()
    dice = 2 * inter / (rec_c.sum() + g_c.sum())
    gt_mm3 = g_c.sum() * (0.2 ** 3)
    verr = 100 * (vol_mm3 - gt_mm3) / gt_mm3
    _write_common(args.out_dir, vol, mask_iso, vol_mm3, extra_lines=[
        f"ground-truth volume: {gt_mm3:.1f} mm^3\n",
        f"Dice vs ground truth: {dice:.3f}\n",
        f"volume error: {verr:+.1f} %\n",
    ])


def main():
    p = argparse.ArgumentParser(description="Ultrasound serial-plane 3D reconstruction")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("real", help="reconstruct from real frames")
    r.add_argument("--frames", required=True, help="file or folder")
    r.add_argument("--format", default="folder",
                   choices=["folder", "tiff", "dicom", "npy"])
    r.add_argument("--pattern", default="*", help="glob for folder format")
    r.add_argument("--dz", type=float, help="inter-frame spacing mm (stage step)")
    r.add_argument("--dy", type=float, help="in-plane pixel height mm")
    r.add_argument("--dx", type=float, help="in-plane pixel width mm")
    r.add_argument("--seg", default="otsu", choices=["otsu", "manual"])
    r.add_argument("--threshold", type=float, help="for --seg manual")
    r.add_argument(
        "--damage", action="store_true",
        help="run GT-blind surgical-damage segmentation and mesh export")
    r.add_argument("--out-dir", default="results")
    r.set_defaults(func=run_real)

    s = sub.add_parser("synth", help="generate synthetic data and validate")
    s.add_argument("--obj", required=True, help="triangulated .obj mesh")
    s.add_argument("--grid", type=int, default=128)
    s.add_argument("--stage-step", type=int, default=3,
                   help="take every Nth plane (controls anisotropy)")
    s.add_argument("--out-dir", default="results")
    s.set_defaults(func=run_synth)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
