"""
us3d.reconstruct — core reconstruction logic (the real workflow).

Frames (any parallel, evenly-spaced stack) -> spaced 3D volume ->
denoise -> segment -> largest component + fill -> isotropic mask.

This module is acquisition-source agnostic: it takes a numpy stack plus
the known spacing. Loading real files (DICOM/TIFF/PNG) is in us3d.io.
Nothing here depends on ground truth or on the GUI.
"""
from dataclasses import dataclass
import numpy as np
import SimpleITK as sitk


@dataclass
class Spacing:
    dz: float  # inter-frame (stage step), mm
    dy: float  # in-plane pixel height, mm
    dx: float  # in-plane pixel width, mm


def build_volume(frames: np.ndarray, spacing: Spacing) -> sitk.Image:
    """Stack (n,Y,X) frames into a spaced 3D volume. sitk spacing = (x,y,z)."""
    # Direct 3D conversion avoids thousands of temporary SimpleITK slice
    # objects for densely sampled acquisitions (for example, 0.100 mm pitch).
    vol = sitk.GetImageFromArray(np.asarray(frames, dtype=np.float32))
    vol.SetSpacing((float(spacing.dx), float(spacing.dy), float(spacing.dz)))
    vol.SetOrigin((0.0, 0.0, 0.0))
    return vol


def denoise(vol: sitk.Image, iterations: int = 5) -> sitk.Image:
    """Edge-preserving speckle reduction (curvature flow)."""
    return sitk.CurvatureFlow(image1=vol, timeStep=0.125,
                              numberOfIterations=iterations)


def segment(vol: sitk.Image, method: str = "otsu",
            threshold: float | None = None,
            keep_largest: bool = True) -> sitk.Image:
    """Binary-segment the object from background.

    method='otsu'   -> automatic threshold.
    method='manual' -> use `threshold` (in image intensity units).
    """
    if method == "otsu":
        mask = sitk.OtsuThreshold(vol, 0, 1)          # inside = 1
    elif method == "manual":
        if threshold is None:
            raise ValueError("manual segmentation needs threshold=")
        mask = sitk.BinaryThreshold(vol, float(threshold), 1e12, 1, 0)
    else:
        raise ValueError(f"unknown method {method!r}")

    mask = sitk.BinaryMorphologicalClosing(mask, [2, 2, 2])
    mask = sitk.BinaryFillhole(mask)
    if keep_largest:
        cc = sitk.RelabelComponent(sitk.ConnectedComponent(mask),
                                   sortByObjectSize=True)
        mask = sitk.BinaryThreshold(cc, 1, 1, 1, 0)
    return mask


def resample_isotropic(mask: sitk.Image, iso_mm: float | None = None) -> sitk.Image:
    """Resample to isotropic voxels (needed for correct rendering &
    measurement of an anisotropic stack). Returns a binary mask."""
    sp = np.array(mask.GetSpacing())
    sz = np.array(mask.GetSize())
    if iso_mm is None:
        iso_mm = float(sp.min())
    new_sp = np.array([iso_mm] * 3)
    new_sz = np.round(sz * sp / new_sp).astype(int)

    rs = sitk.ResampleImageFilter()
    rs.SetOutputSpacing(new_sp.tolist())
    rs.SetSize([int(s) for s in new_sz])
    rs.SetOutputOrigin(mask.GetOrigin())
    rs.SetOutputDirection(mask.GetDirection())
    rs.SetInterpolator(sitk.sitkLinear)
    rs.SetOutputPixelType(sitk.sitkFloat32)
    out = rs.Execute(sitk.Cast(mask, sitk.sitkFloat32))
    return sitk.BinaryThreshold(out, 0.5, 1e12, 1, 0)


def object_volume_mm3(mask: sitk.Image) -> float:
    sp = mask.GetSpacing()
    voxvol = sp[0] * sp[1] * sp[2]
    n = int(np.array(sitk.GetArrayViewFromImage(mask)).sum())
    return n * voxvol


def reconstruct(frames: np.ndarray, spacing: Spacing,
                seg_method: str = "otsu", threshold: float | None = None,
                denoise_iter: int = 5, iso_mm: float | None = None):
    """Full pipeline. Returns (intensity_volume, isotropic_mask, volume_mm3)."""
    vol = build_volume(frames, spacing)
    dn = denoise(vol, denoise_iter)
    mask = segment(dn, method=seg_method, threshold=threshold)
    mask_iso = resample_isotropic(mask, iso_mm)
    return vol, mask_iso, object_volume_mm3(mask_iso)
