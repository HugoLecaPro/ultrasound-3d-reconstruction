"""
us3d.segment_structures — recover internal tissue classes from a
reconstructed intensity volume.

⚠ PLACEHOLDER CLASSIFIER ⚠
`nearest_level_classify` is a deliberately simple nearest-intensity
classifier used only to demonstrate that internal structure survives the
acquisition+reconstruction. It is NOT a production segmenter: it flips
voxels between adjacent intensity classes under speckle. Replace it with
your real segmentation module (region growing, graph cuts, atlas-based,
or a learned model) via the same signature:

    classify(recon_iso_image, n_classes, tissue_mask=None) -> label array

Everything else in the pipeline is method-agnostic and will work unchanged.
"""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


def tissue_mask_from(recon_iso: sitk.Image) -> np.ndarray:
    """Otsu tissue-vs-background mask, hole-filled. (Z,Y,X) bool."""
    m = sitk.GetArrayFromImage(sitk.OtsuThreshold(recon_iso, 0, 1)).astype(bool)
    return ndi.binary_fill_holes(m)


def nearest_level_classify(recon_iso: sitk.Image, levels, tissue_mask=None,
                           smooth_sigma=1.2):
    """PLACEHOLDER. Assign each tissue voxel to the nearest reference
    intensity in `levels` (sorted ascending). Returns uint8 class volume
    with class index 1..len(levels); 0 = background.

    `levels` are the reference intensities of the structures you expect
    (e.g. taken from a training GT or estimated from histogram peaks)."""
    R = sitk.GetArrayFromImage(recon_iso).astype(np.float32)
    if tissue_mask is None:
        tissue_mask = tissue_mask_from(recon_iso)
    Rs = ndi.gaussian_filter(R, sigma=smooth_sigma)

    levels = np.sort(np.asarray(levels, dtype=float))
    # robustly rescale recon intensities onto the reference level range
    tv = Rs[tissue_mask]
    lo, hi = np.percentile(tv, 2), np.percentile(tv, 98)
    scaled = (Rs - lo) / (hi - lo + 1e-9) * (levels[-1] - levels[0]) + levels[0]

    out = np.zeros(R.shape, np.uint8)
    flat = scaled[tissue_mask]
    nearest = np.argmin(np.abs(flat[:, None] - levels[None, :]), axis=1)
    out[tissue_mask] = (nearest + 1).astype(np.uint8)
    return out


def score_classes(seg, gt_class, n_classes):
    """Per-class + overall Dice between two label volumes."""
    common = [min(seg.shape[i], gt_class.shape[i]) for i in range(3)]
    s = seg[:common[0], :common[1], :common[2]]
    g = gt_class[:common[0], :common[1], :common[2]]
    res = {}
    for c in range(1, n_classes + 1):
        a, b = (s == c), (g == c)
        inter = np.logical_and(a, b).sum()
        res[c] = {
            "dice": float(2 * inter / (a.sum() + b.sum() + 1e-9)),
            "gt_vox": int(b.sum()), "rec_vox": int(a.sum()),
        }
    a, b = (s > 0), (g > 0)
    res["outline"] = {"dice": float(2 * np.logical_and(a, b).sum() /
                                    (a.sum() + b.sum() + 1e-9))}
    return res
