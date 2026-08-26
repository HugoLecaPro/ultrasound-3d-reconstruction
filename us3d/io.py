"""
us3d.io — load a stack of parallel frames from real acquisition formats
and write reconstructed volumes.

Supported inputs:
  * a directory of 2D images (PNG/TIFF/JPG), sorted naturally
  * a multi-page TIFF
  * a DICOM series directory
  * a pre-stacked .npy array (n, Y, X)

All loaders return a numpy array of shape (n_frames, Y, X), float32.
"""
import os
import re
import glob
import numpy as np
import SimpleITK as sitk


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r'(\d+)', s)]


def load_image_folder(folder, pattern="*"):
    """Directory of 2D images -> (n,Y,X). Natural-sorted so frame_2 < frame_10."""
    files = glob.glob(os.path.join(folder, pattern))
    files = [f for f in files if os.path.isfile(f)]
    files.sort(key=lambda p: _natural_key(os.path.basename(p)))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern} in {folder}")
    frames = []
    for f in files:
        img = sitk.ReadImage(f)
        a = sitk.GetArrayFromImage(img).astype(np.float32)
        if a.ndim == 3:                     # RGB -> luminance
            a = a[..., :3].mean(axis=-1) if a.shape[-1] >= 3 else a[..., 0]
        frames.append(a)
    return np.stack(frames), files


def load_multipage_tiff(path):
    """Multi-page TIFF -> (n,Y,X)."""
    img = sitk.ReadImage(path)
    a = sitk.GetArrayFromImage(img).astype(np.float32)   # (n,Y,X)
    if a.ndim != 3:
        raise ValueError(f"expected 3D TIFF stack, got shape {a.shape}")
    return a


def load_dicom_series(folder):
    """DICOM series directory -> (n,Y,X) plus detected spacing (dz,dy,dx)."""
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(folder)
    if not ids:
        raise FileNotFoundError(f"no DICOM series in {folder}")
    files = reader.GetGDCMSeriesFileNames(folder, ids[0])
    reader.SetFileNames(files)
    vol = reader.Execute()                 # 3D image with spacing
    a = sitk.GetArrayFromImage(vol).astype(np.float32)   # (z,y,x)
    sx, sy, sz = vol.GetSpacing()
    return a, (sz, sy, sx)


def load_npy(path):
    a = np.load(path).astype(np.float32)
    if a.ndim != 3:
        raise ValueError(f"expected (n,Y,X) array, got {a.shape}")
    return a


def write_volume(image, path):
    """Write a sitk image (.nrrd/.mha/.nii...) — opens in 3D Slicer etc."""
    sitk.WriteImage(image, path)
