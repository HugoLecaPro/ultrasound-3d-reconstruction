"""
us3d.synth — OPTIONAL. Generate synthetic test data to validate the
pipeline end to end without a real scanner: voxelize a mesh into a
ground-truth volume, then simulate degraded ultrasound frames from it.

Only needed for testing. Real runs use us3d.io to load actual frames.
"""
import numpy as np
from scipy import ndimage
from collections import defaultdict


def load_obj(path):
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('v '):
                _, x, y, z = line.split()[:4]
                verts.append((float(x), float(y), float(z)))
            elif line.startswith('f '):
                idx = [int(p.split('/')[0]) - 1 for p in line.split()[1:4]]
                faces.append(idx)
    return np.array(verts), np.array(faces)


def voxelize(verts, faces, grid=128):
    """Solid voxelization by per-column z ray casting (even-odd rule)."""
    vmin, vmax = verts.min(0), verts.max(0)
    extent = (vmax - vmin).max()
    margin = 0.06 * extent
    scale = (grid - 1 - 2 * (margin / extent) * (grid - 1)) / extent
    offset = margin / extent * (grid - 1)
    V = (verts - vmin) * scale + offset
    tris = V[faces]
    tymin = np.floor(tris[:, :, 1].min(1)).astype(int)
    tymax = np.ceil(tris[:, :, 1].max(1)).astype(int)
    vol = np.zeros((grid, grid, grid), dtype=np.uint8)
    rows = defaultdict(list)
    for i in range(len(tris)):
        for yy in range(max(0, tymin[i]), min(grid, tymax[i] + 1)):
            rows[yy].append(i)
    A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]
    for yy in range(grid):
        cand = rows.get(yy)
        if not cand:
            continue
        cand = np.array(cand)
        a, b, c = A[cand], B[cand], C[cand]
        ax0, ay0 = a[:, 0], a[:, 1]
        bx0, by0 = b[:, 0], b[:, 1]
        cx0, cy0 = c[:, 0], c[:, 1]
        for xx in range(grid):
            px, py = xx + 0.0, yy + 0.0
            v0x, v0y = bx0 - ax0, by0 - ay0
            v1x, v1y = cx0 - ax0, cy0 - ay0
            v2x, v2y = px - ax0, py - ay0
            den = v0x * v1y - v1x * v0y
            valid = np.abs(den) > 1e-9
            with np.errstate(invalid='ignore', divide='ignore'):
                u = (v2x * v1y - v1x * v2y) / den
                w = (v0x * v2y - v2x * v0y) / den
            inside = valid & (u >= 0) & (w >= 0) & (u + w <= 1)
            if not inside.any():
                continue
            zc = (a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2]))[inside]
            zc = np.sort(zc)
            for k in range(0, len(zc) - 1, 2):
                z0 = int(np.ceil(zc[k])); z1 = int(np.floor(zc[k + 1]))
                if z1 >= z0:
                    vol[max(0, z0):min(grid, z1 + 1), yy, xx] = 1
    return ndimage.binary_closing(vol, iterations=1).astype(np.uint8)


GREYSCALE_US_PRESETS = {
    # Exact source planes. Useful for separating sampling/interpolation loss
    # from the virtual ultrasound model.
    "pristine": {
        "texture_mean": 1.0, "texture_std": 0.0, "edge_gain": 0.0,
        "psf_sigma": (0.0, 0.0), "speckle_strength": 0.0,
        "attenuation": 0.0, "noise_std": 0.0, "jitter_std": 0.0,
    },
    # Default for crisp, high-contrast real acquisitions. Speckle and blur are
    # present but deliberately light; anatomical boundaries remain readable.
    "crisp": {
        "texture_mean": 1.0, "texture_std": 0.035, "edge_gain": 0.25,
        "psf_sigma": (0.30, 0.55), "speckle_strength": 0.15,
        "attenuation": 0.08, "noise_std": 0.006, "jitter_std": 0.05,
    },
    # Original, deliberately difficult POC settings retained for comparison.
    "degraded": {
        "texture_mean": 0.85, "texture_std": 0.15, "edge_gain": 0.5,
        "psf_sigma": (0.8, 1.6), "speckle_strength": 1.0,
        "attenuation": 0.30, "noise_std": 0.03, "jitter_std": 0.4,
    },
}


def sample_volume_planes(vol, source_spacing_mm=1.0, slice_spacing_mm=None,
                         stage_step=1):
    """Sample ``vol`` along Z at an explicit physical pitch.

    Linear interpolation decouples acquisition pitch from source voxel pitch.
    This permits a 0.100 mm virtual stage step even when the source atlas is
    coarser. It does not invent anatomical detail beyond the source volume.
    Returns ``(frames, positions_mm)``.
    """
    source_spacing_mm = float(source_spacing_mm)
    if source_spacing_mm <= 0:
        raise ValueError("source_spacing_mm must be > 0")
    if slice_spacing_mm is None:
        if stage_step < 1:
            raise ValueError("stage_step must be >= 1")
        slice_spacing_mm = source_spacing_mm * int(stage_step)
    slice_spacing_mm = float(slice_spacing_mm)
    if slice_spacing_mm <= 0:
        raise ValueError("slice_spacing_mm must be > 0")

    extent_mm = (vol.shape[0] - 1) * source_spacing_mm
    count = int(np.floor(extent_mm / slice_spacing_mm + 1e-9)) + 1
    positions_mm = np.arange(count, dtype=np.float64) * slice_spacing_mm
    source_z = positions_mm / source_spacing_mm
    frames = np.empty((count, vol.shape[1], vol.shape[2]), dtype=np.float32)
    for out_z, source_index in enumerate(source_z):
        low = int(np.floor(source_index))
        high = min(low + 1, vol.shape[0] - 1)
        fraction = source_index - low
        frames[out_z] = ((1.0 - fraction) * vol[low] +
                         fraction * vol[high]).astype(np.float32)
    return frames, positions_mm


def apply_ultrasound_greyscale(frames, slice_spacing_mm, seed=42,
                               quality="crisp",
                               elevational_fwhm_mm=0.0,
                               in_plane_fwhm_mm=None,
                               in_plane_spacing_mm=None,
                               in_place=False):
    """Apply virtual ultrasound effects to already sampled planes.

    ``elevational_fwhm_mm`` models finite resolution along the stage axis and
    is independent of acquisition pitch. At 0.100 mm pitch and 1.0 mm FWHM,
    adjacent frames therefore overlap strongly, as real measurements would.
    """
    if quality not in GREYSCALE_US_PRESETS:
        choices = ", ".join(sorted(GREYSCALE_US_PRESETS))
        raise ValueError(f"unknown ultrasound quality {quality!r}; choose {choices}")
    if slice_spacing_mm <= 0:
        raise ValueError("slice_spacing_mm must be > 0")
    if elevational_fwhm_mm < 0:
        raise ValueError("elevational_fwhm_mm must be >= 0")
    if in_plane_fwhm_mm is not None and in_plane_fwhm_mm < 0:
        raise ValueError("in_plane_fwhm_mm must be >= 0")
    if ((in_plane_fwhm_mm is None) != (in_plane_spacing_mm is None)):
        raise ValueError("provide both in_plane_fwhm_mm and in_plane_spacing_mm")
    cfg = GREYSCALE_US_PRESETS[quality]
    if in_place:
        if frames.dtype != np.float32:
            raise ValueError("in-place ultrasound simulation needs float32 frames")
        out = frames
    else:
        out = np.asarray(frames, dtype=np.float32).copy()

    # Pristine means sampling only: no PSF or image degradation.
    if quality == "pristine":
        return out

    if elevational_fwhm_mm:
        sigma_slices = (float(elevational_fwhm_mm) /
                        (2.355 * float(slice_spacing_mm)))
        ndimage.gaussian_filter1d(
            out, sigma=sigma_slices, axis=0, output=out, mode="nearest")

    psf_sigma = cfg["psf_sigma"]
    if in_plane_fwhm_mm is not None:
        if np.isscalar(in_plane_spacing_mm):
            sy = sx = float(in_plane_spacing_mm)
        else:
            sy, sx = (float(v) for v in in_plane_spacing_mm)
        if min(sy, sx) <= 0:
            raise ValueError("in_plane_spacing_mm must be > 0")
        psf_sigma = (
            float(in_plane_fwhm_mm) / (2.355 * sy),
            float(in_plane_fwhm_mm) / (2.355 * sx),
        )

    rng = np.random.default_rng(seed)
    for zi in range(len(out)):
        base = out[zi].astype(np.float64)
        # Texture modulation on tissue. A blend is used for speckle so its
        # strength can be reduced without changing mean intensity.
        tex = np.clip(
            cfg["texture_mean"] + cfg["texture_std"] * rng.normal(size=base.shape),
            0.4, 1.4,
        )
        img = base * tex

        if cfg["edge_gain"]:
            gy, gx = np.gradient(base)
            img += cfg["edge_gain"] * np.hypot(gy, gx)
        if any(psf_sigma):
            img = ndimage.gaussian_filter(img, sigma=psf_sigma)
        if cfg["speckle_strength"]:
            speck = rng.rayleigh(1.0, size=img.shape)
            speck /= speck.mean()
            strength = cfg["speckle_strength"]
            img *= (1.0 - strength) + strength * speck
        if cfg["attenuation"]:
            depth = np.linspace(0, 1, img.shape[0])[:, None]
            img *= np.exp(-cfg["attenuation"] * depth)
        if cfg["noise_std"]:
            img += rng.normal(scale=cfg["noise_std"], size=img.shape)
        img = np.clip(img, 0, None)
        if cfg["jitter_std"]:
            img = ndimage.shift(
                img, rng.normal(scale=cfg["jitter_std"], size=2),
                order=1, mode="nearest",
            )
        out[zi] = img.astype(np.float32)
    return out


def simulate_frames_greyscale(vol, stage_step=3, seed=42, quality="crisp",
                              source_spacing_mm=1.0,
                              slice_spacing_mm=None,
                              elevational_fwhm_mm=0.0,
                              in_plane_fwhm_mm=None,
                              in_plane_spacing_mm=None):
    """Physically sample a greyscale volume, then apply virtual ultrasound.

    ``slice_spacing_mm`` overrides legacy integer ``stage_step``. Returns
    ``(frames (n,Y,X), positions_mm)``.
    """
    sampled, positions_mm = sample_volume_planes(
        vol, source_spacing_mm=source_spacing_mm,
        slice_spacing_mm=slice_spacing_mm, stage_step=stage_step)
    dz = (float(slice_spacing_mm) if slice_spacing_mm is not None else
          float(source_spacing_mm) * int(stage_step))
    frames = apply_ultrasound_greyscale(
        sampled, slice_spacing_mm=dz, seed=seed, quality=quality,
        elevational_fwhm_mm=elevational_fwhm_mm,
        in_plane_fwhm_mm=in_plane_fwhm_mm,
        in_plane_spacing_mm=in_plane_spacing_mm, in_place=True)
    return frames, positions_mm


def simulate_frames(vol, stage_step=3, seed=42):
    """Sweep coronal planes and degrade them like real ultrasound.
    Returns (frames (n,Y,X), kept_indices)."""
    rng = np.random.default_rng(seed)
    Z = vol.shape[0]
    idx = list(range(0, Z, stage_step))
    frames = []
    for zi in idx:
        base = vol[zi].astype(np.float64)
        tex = np.clip(0.75 + 0.25 * rng.normal(size=base.shape), 0.2, 1.4)
        img = base * tex
        edge = base - ndimage.binary_erosion(base).astype(float)
        img += 0.6 * edge
        img = ndimage.gaussian_filter(img, sigma=(0.8, 1.6))     # PSF
        speck = rng.rayleigh(1.0, size=img.shape); speck /= speck.mean()
        img *= speck                                             # speckle
        depth = np.linspace(0, 1, img.shape[0])[:, None]
        img *= np.exp(-0.30 * depth)                             # attenuation
        img += rng.normal(scale=0.04, size=img.shape)           # noise
        img = ndimage.shift(np.clip(img, 0, None),
                            rng.normal(scale=0.4, size=2),
                            order=1, mode='nearest')             # jitter
        frames.append(img.astype(np.float32))
    return np.array(frames), idx
