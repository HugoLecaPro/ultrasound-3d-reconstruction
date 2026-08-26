"""
us3d.brain — build a labelled greyscale ground-truth volume from a
COMPOSITE brain STL (nested sub-meshes for internal structures), assign
echo-like tissue intensities, and optionally insert a damage lesion.

This replaces the toy bunny asset with an anatomically structured brain
whose interior is NOT homogeneous: slicing it reveals ventricles, deep
nuclei, cerebellum/brainstem, etc., each as its own label/intensity.
"""
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree


# echo-like intensities per structure class (arbitrary but ordered so
# ultrasound-style contrast is realistic: fluid dark, tissue mid, bright edges)
DEFAULT_INTENSITIES = {
    "background": 0.00,
    "cortex":     0.55,   # outer cerebrum (label 1)
    "deep1":      0.70,   # largest internal body
    "deep2":      0.62,
    "ventricle":  0.15,   # smallest central body -> fluid, hypoechoic
}


def voxelize_composite(stl_path, grid=192, min_faces=1000):
    """Return (label_vol (Z,Y,X) uint8, mm_per_voxel, components_info).
    Largest component painted first; smaller interior bodies overwrite,
    so nested structures are preserved when sliced."""
    m = trimesh.load(stl_path)
    parts = sorted(m.split(only_watertight=False), key=lambda p: -len(p.faces))
    parts = [p for p in parts if len(p.faces) >= min_faces]

    vmin, vmax = m.bounds
    extent = (vmax - vmin).max()
    margin = 0.05 * extent
    denom = (grid - 1 - 2 * (margin / extent) * (grid - 1))
    scale = denom / extent
    offset = margin / extent * (grid - 1)
    mm_per_voxel = extent / denom

    lab = np.zeros((grid, grid, grid), dtype=np.uint8)
    info = []
    for idx, p in enumerate(parts):
        pv = p.copy()
        pv.vertices = (p.vertices - vmin) * scale + offset
        vg = pv.voxelized(pitch=1.0).fill()
        ijk = np.round(vg.points).astype(int)
        ok = np.all((ijk >= 0) & (ijk < grid), axis=1)
        ijk = ijk[ok]
        lab[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = idx + 1
        info.append({"label": idx + 1, "faces": len(p.faces),
                     "n_vox": int(ok.sum())})
    return lab, mm_per_voxel, info


def labels_to_greyscale(lab, intensities=None):
    """Map integer labels to echo-like float intensities.
    Assumes label 1 = cortex (biggest), highest label = smallest interior
    body (treated as ventricle/fluid). Middle labels are deep structures."""
    if intensities is None:
        intensities = DEFAULT_INTENSITIES
    n = int(lab.max())
    vol = np.zeros(lab.shape, np.float32)
    # order-based assignment
    order_map = {}
    if n >= 1: order_map[1] = intensities["cortex"]
    if n >= 2: order_map[n] = intensities["ventricle"]      # smallest = fluid
    if n >= 3: order_map[2] = intensities["deep1"]
    if n >= 4: order_map[3] = intensities["deep2"]
    for l in range(1, n + 1):
        vol[lab == l] = order_map.get(l, intensities["deep1"])
    return vol


def insert_lesion(vol, lab, center_rel=(0.60, 0.55, 0.55),
                  radius_vox=6, kind="hyper", value=None):
    """Insert a spherical damage lesion inside brain tissue.
    center_rel is (x,y,z) fraction of the grid. kind='hyper' (bright) or
    'hypo' (dark). Returns (vol_with_lesion, lesion_mask)."""
    g = vol.shape[0]
    cz = int(center_rel[2] * vol.shape[0])
    cy = int(center_rel[1] * vol.shape[1])
    cx = int(center_rel[0] * vol.shape[2])
    zz, yy, xx = np.ogrid[:vol.shape[0], :vol.shape[1], :vol.shape[2]]
    dist2 = (zz - cz)**2 + (yy - cy)**2 + (xx - cx)**2
    sphere = dist2 <= radius_vox**2
    # only place lesion where there is brain tissue
    lesion = sphere & (lab > 0)
    if value is None:
        value = 0.95 if kind == "hyper" else 0.05
    out = vol.copy()
    out[lesion] = value
    return out, lesion.astype(np.uint8)


def insert_cylindrical_tunnel(
        vol, lab, spacing_mm, entry_rel=(0.78, 0.55, 0.94),
        direction=(-0.558, -0.170, -0.813), depth_mm=95.0, radius_mm=5.0,
        rim_thickness_mm=1.0, tunnel_value=0.02, rim_value=0.95):
    """Insert an exterior-to-deep cylindrical surgical-tool tunnel.

    Coordinates use physical XYZ convention while arrays remain ZYX.
    ``entry_rel`` may lie at/outside the volume edge; only voxels already
    inside brain tissue are changed. Dark core models the cavity. Bright rim
    models the echogenic tissue/tool boundary expected in ultrasound.

    Returns ``(damaged_volume, core_mask, rim_mask, metadata)``.
    """
    if np.isscalar(spacing_mm):
        dz = dy = dx = float(spacing_mm)
    else:
        dz, dy, dx = (float(v) for v in spacing_mm)
    if min(dx, dy, dz, depth_mm, radius_mm) <= 0:
        raise ValueError("spacing, depth, and radius must be > 0")
    if rim_thickness_mm < 0:
        raise ValueError("rim_thickness_mm must be >= 0")

    direction = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm == 0:
        raise ValueError("tunnel direction must be non-zero")
    direction /= norm

    nz, ny, nx = lab.shape
    entry_vox_xyz = np.array([
        float(entry_rel[0]) * (nx - 1),
        float(entry_rel[1]) * (ny - 1),
        float(entry_rel[2]) * (nz - 1),
    ])
    entry_mm_xyz = entry_vox_xyz * np.array([dx, dy, dz])

    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    rx = xx * dx - entry_mm_xyz[0]
    ry = yy * dy - entry_mm_xyz[1]
    rz = zz * dz - entry_mm_xyz[2]
    projection = (rx * direction[0] + ry * direction[1] +
                  rz * direction[2])
    radial2 = np.maximum(
        rx * rx + ry * ry + rz * rz - projection * projection, 0.0)
    along = (projection >= 0.0) & (projection <= float(depth_mm))
    brain = lab > 0

    core_geometry = along & (radial2 <= float(radius_mm) ** 2)
    core = core_geometry & brain

    outer_radius = float(radius_mm + rim_thickness_mm)
    side_rim = along & (radial2 > float(radius_mm) ** 2) & (
        radial2 <= outer_radius ** 2)
    distal_rim = (
        (projection > float(depth_mm)) &
        (projection <= float(depth_mm + rim_thickness_mm)) &
        (radial2 <= outer_radius ** 2)
    )
    rim = (side_rim | distal_rim) & brain & ~core

    out = vol.copy()
    out[core] = float(tunnel_value)
    out[rim] = float(rim_value)

    adjacent_to_background = ndimage.binary_dilation(lab == 0, iterations=1)
    endpoint_mm_xyz = entry_mm_xyz + direction * float(depth_mm)
    if np.any(core):
        core_projection = projection[core]
        core_entry_mm_xyz = entry_mm_xyz + direction * float(
            core_projection.min())
        core_endpoint_mm_xyz = entry_mm_xyz + direction * float(
            core_projection.max())
    else:
        core_entry_mm_xyz = entry_mm_xyz
        core_endpoint_mm_xyz = entry_mm_xyz
    angle_from_inferior_deg = float(np.degrees(np.arccos(np.clip(
        np.dot(direction, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))))
    metadata = {
        "entry_mm_xyz": tuple(float(v) for v in entry_mm_xyz),
        "endpoint_mm_xyz": tuple(float(v) for v in endpoint_mm_xyz),
        "brain_surface_entry_mm_xyz": tuple(
            float(v) for v in core_entry_mm_xyz),
        "brain_core_endpoint_mm_xyz": tuple(
            float(v) for v in core_endpoint_mm_xyz),
        "direction_xyz": tuple(float(v) for v in direction),
        "angle_from_inferior_axis_deg": angle_from_inferior_deg,
        "depth_mm": float(depth_mm),
        "radius_mm": float(radius_mm),
        "rim_thickness_mm": float(rim_thickness_mm),
        "core_voxels": int(core.sum()),
        "rim_voxels": int(rim.sum()),
        "opens_to_exterior": bool(np.any(core & adjacent_to_background)),
    }
    return out, core.astype(np.uint8), rim.astype(np.uint8), metadata


def insert_helicoidal_tunnel(
        vol, lab, spacing_mm, entry_rel=(0.78, 0.55, 0.94),
        direction=(-0.558, -0.170, -0.813), axial_length_mm=30.0,
        core_radius_mm=2.0, tube_radius_mm=0.5, pitch_mm=5.0,
        rim_thickness_mm=0.0, tunnel_value=0.02, rim_value=0.95,
        supersample=4, mask_coverage_threshold=0.25,
        surface_clearance_mm=None):
    """Insert a partial-volume helicoidal surgical track.

    ``core_radius_mm`` is radius of the notional cylinder around which the
    helix winds. ``tube_radius_mm`` is radius of the damaged helical tube.
    ``axial_length_mm`` measures the helix along its central axis. The nominal
    entry may be outside the brain; the helix begins at first axis/brain
    intersection. Local supersampling preserves sub-voxel tube occupancy.
    """
    if np.isscalar(spacing_mm):
        dz = dy = dx = float(spacing_mm)
    else:
        dz, dy, dx = (float(v) for v in spacing_mm)
    if min(dx, dy, dz, axial_length_mm, core_radius_mm,
           tube_radius_mm, pitch_mm) <= 0:
        raise ValueError("spacing and helix dimensions must be > 0")
    if (rim_thickness_mm < 0 or supersample < 1 or
            not 0 < mask_coverage_threshold <= 1):
        raise ValueError("rim thickness must be >= 0 and supersample >= 1")

    direction = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm == 0:
        raise ValueError("helix direction must be non-zero")
    direction /= norm

    nz, ny, nx = lab.shape
    spacing_xyz = np.array([dx, dy, dz], dtype=float)
    nominal_entry_xyz = np.array([
        float(entry_rel[0]) * (nx - 1) * dx,
        float(entry_rel[1]) * (ny - 1) * dy,
        float(entry_rel[2]) * (nz - 1) * dz,
    ])

    # Find first central-axis intersection with brain. This makes the requested
    # 30 mm length an in-sample axial length rather than external travel.
    diagonal = float(np.linalg.norm(
        np.array([nx * dx, ny * dy, nz * dz])))
    search_s = np.arange(0.0, diagonal + 0.25, 0.25)
    search_points = nominal_entry_xyz + search_s[:, None] * direction
    search_indices = np.rint(search_points / spacing_xyz).astype(int)
    valid = np.all((search_indices >= 0) &
                   (search_indices < np.array([nx, ny, nz])), axis=1)
    inside = np.zeros(len(search_s), dtype=bool)
    valid_indices = search_indices[valid]
    inside[valid] = lab[
        valid_indices[:, 2], valid_indices[:, 1], valid_indices[:, 0]] > 0
    if not np.any(inside):
        raise ValueError("helix axis does not intersect brain")
    surface_s = float(search_s[np.flatnonzero(inside)[0]])
    surface_axis_entry_xyz = nominal_entry_xyz + surface_s * direction
    if surface_clearance_mm is None:
        surface_clearance_mm = core_radius_mm + tube_radius_mm
    if surface_clearance_mm < 0:
        raise ValueError("surface clearance must be >= 0")
    axis_entry_xyz = (
        surface_axis_entry_xyz + float(surface_clearance_mm) * direction)

    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, direction))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    basis_u = np.cross(direction, reference)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(direction, basis_u)
    basis_v /= np.linalg.norm(basis_v)

    sample_step = min(0.10, tube_radius_mm / 5.0)
    axial_s = np.arange(0.0, axial_length_mm + sample_step, sample_step)
    phase = 2.0 * np.pi * axial_s / pitch_mm
    centerline = (
        axis_entry_xyz + axial_s[:, None] * direction +
        core_radius_mm * (
            np.cos(phase)[:, None] * basis_u +
            np.sin(phase)[:, None] * basis_v))
    tree = cKDTree(centerline)

    outer_radius = tube_radius_mm + rim_thickness_mm
    lower_xyz = np.floor(
        (centerline.min(axis=0) - outer_radius - spacing_xyz) /
        spacing_xyz).astype(int)
    upper_xyz = np.ceil(
        (centerline.max(axis=0) + outer_radius + spacing_xyz) /
        spacing_xyz).astype(int)
    lower_xyz = np.maximum(lower_xyz, 0)
    upper_xyz = np.minimum(upper_xyz, np.array([nx - 1, ny - 1, nz - 1]))
    xx, yy, zz = np.meshgrid(
        np.arange(lower_xyz[0], upper_xyz[0] + 1),
        np.arange(lower_xyz[1], upper_xyz[1] + 1),
        np.arange(lower_xyz[2], upper_xyz[2] + 1), indexing="ij")
    voxel_indices_xyz = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    voxel_centers = voxel_indices_xyz * spacing_xyz

    offsets_1d = ((np.arange(supersample) + 0.5) / supersample - 0.5)
    ox, oy, oz = np.meshgrid(
        offsets_1d * dx, offsets_1d * dy, offsets_1d * dz, indexing="ij")
    offsets = np.column_stack((ox.ravel(), oy.ravel(), oz.ravel()))
    core_hits = np.zeros(len(voxel_centers), dtype=float)
    outer_hits = np.zeros(len(voxel_centers), dtype=float)
    for offset in offsets:
        distances, _ = tree.query(voxel_centers + offset, workers=-1)
        core_hits += distances <= tube_radius_mm
        outer_hits += distances <= outer_radius
    core_fraction_local = core_hits / len(offsets)
    outer_fraction_local = outer_hits / len(offsets)

    core_fraction = np.zeros(lab.shape, dtype=np.float32)
    outer_fraction = np.zeros(lab.shape, dtype=np.float32)
    xi, yi, zi = voxel_indices_xyz.T
    brain_local = lab[zi, yi, xi] > 0
    core_fraction[zi[brain_local], yi[brain_local], xi[brain_local]] = (
        core_fraction_local[brain_local])
    outer_fraction[zi[brain_local], yi[brain_local], xi[brain_local]] = (
        outer_fraction_local[brain_local])
    rim_fraction = np.maximum(outer_fraction - core_fraction, 0.0)

    out = vol.copy()
    occupied = outer_fraction > 0
    out[occupied] = (
        vol[occupied] * (1.0 - outer_fraction[occupied]) +
        float(tunnel_value) * core_fraction[occupied] +
        float(rim_value) * rim_fraction[occupied])
    core = core_fraction >= float(mask_coverage_threshold)
    rim = ((rim_fraction >= float(mask_coverage_threshold)) & ~core)
    voxel_volume = dx * dy * dz
    centerline_length = float(axial_length_mm * np.sqrt(
        1.0 + (2.0 * np.pi * core_radius_mm / pitch_mm) ** 2))
    metadata = {
        "geometry": "helicoidal_tube",
        "nominal_entry_mm_xyz": tuple(float(v) for v in nominal_entry_xyz),
        "brain_surface_axis_entry_mm_xyz": tuple(
            float(v) for v in surface_axis_entry_xyz),
        "helix_start_mm_xyz": tuple(float(v) for v in axis_entry_xyz),
        "axis_endpoint_mm_xyz": tuple(
            float(v) for v in axis_entry_xyz + axial_length_mm * direction),
        "direction_xyz": tuple(float(v) for v in direction),
        "axial_length_mm": float(axial_length_mm),
        "centerline_length_mm": centerline_length,
        "core_radius_mm": float(core_radius_mm),
        "tube_radius_mm": float(tube_radius_mm),
        "pitch_mm": float(pitch_mm),
        "turns": float(axial_length_mm / pitch_mm),
        "rim_thickness_mm": float(rim_thickness_mm),
        "supersample": int(supersample),
        "mask_coverage_threshold": float(mask_coverage_threshold),
        "surface_clearance_mm": float(surface_clearance_mm),
        "core_voxels": int(core.sum()),
        "rim_voxels": int(rim.sum()),
        "partial_volume_core_mm3": float(core_fraction.sum() * voxel_volume),
        "theoretical_core_mm3": float(
            np.pi * tube_radius_mm ** 2 * centerline_length),
        "opens_to_exterior": bool(np.any(
            core & ndimage.binary_dilation(lab == 0, iterations=1))),
    }
    return out, core.astype(np.uint8), rim.astype(np.uint8), metadata


def insert_screw_track(
        vol, lab, spacing_mm, entry_rel=(0.78, 0.55, 0.94),
        direction=(-0.558, -0.170, -0.813), axial_length_mm=30.0,
        core_diameter_mm=2.0, outer_diameter_mm=3.0, pitch_mm=0.5,
        thread_axial_width_mm=0.25, damage_value=0.02, supersample=4,
        mask_coverage_threshold=0.25):
    """Insert damage matching a solid screw shaft plus helical thread.

    The 2 mm core and 3 mm total span are diameters. Thread radial height is
    therefore 0.5 mm. A helical ridge occupies ``thread_axial_width_mm`` of
    each pitch. Local supersampling preserves the sub-voxel M3-like thread.
    """
    if np.isscalar(spacing_mm):
        dz = dy = dx = float(spacing_mm)
    else:
        dz, dy, dx = (float(v) for v in spacing_mm)
    if min(dx, dy, dz, axial_length_mm, core_diameter_mm,
           outer_diameter_mm, pitch_mm, thread_axial_width_mm,
           supersample) <= 0:
        raise ValueError("spacing and screw dimensions must be > 0")
    if outer_diameter_mm <= core_diameter_mm:
        raise ValueError("outer diameter must exceed core diameter")
    if thread_axial_width_mm > pitch_mm:
        raise ValueError("thread axial width cannot exceed pitch")
    if not 0 < mask_coverage_threshold <= 1:
        raise ValueError("mask coverage threshold must be in (0, 1]")

    direction = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm == 0:
        raise ValueError("screw direction must be non-zero")
    direction /= norm
    core_radius = core_diameter_mm / 2.0
    outer_radius = outer_diameter_mm / 2.0

    nz, ny, nx = lab.shape
    spacing_xyz = np.array([dx, dy, dz], dtype=float)
    nominal_entry_xyz = np.array([
        float(entry_rel[0]) * (nx - 1) * dx,
        float(entry_rel[1]) * (ny - 1) * dy,
        float(entry_rel[2]) * (nz - 1) * dz,
    ])
    diagonal = float(np.linalg.norm(
        np.array([nx * dx, ny * dy, nz * dz])))
    search_s = np.arange(0.0, diagonal + 0.25, 0.25)
    search_points = nominal_entry_xyz + search_s[:, None] * direction
    search_indices = np.rint(search_points / spacing_xyz).astype(int)
    valid = np.all((search_indices >= 0) &
                   (search_indices < np.array([nx, ny, nz])), axis=1)
    inside = np.zeros(len(search_s), dtype=bool)
    valid_indices = search_indices[valid]
    inside[valid] = lab[
        valid_indices[:, 2], valid_indices[:, 1], valid_indices[:, 0]] > 0
    if not np.any(inside):
        raise ValueError("screw axis does not intersect brain")
    surface_s = float(search_s[np.flatnonzero(inside)[0]])
    axis_entry_xyz = nominal_entry_xyz + surface_s * direction
    axis_endpoint_xyz = axis_entry_xyz + axial_length_mm * direction

    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, direction))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    basis_u = np.cross(direction, reference)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(direction, basis_u)
    basis_v /= np.linalg.norm(basis_v)

    endpoints = np.vstack((axis_entry_xyz, axis_endpoint_xyz))
    lower_xyz = np.floor(
        (endpoints.min(axis=0) - outer_radius - spacing_xyz) /
        spacing_xyz).astype(int)
    upper_xyz = np.ceil(
        (endpoints.max(axis=0) + outer_radius + spacing_xyz) /
        spacing_xyz).astype(int)
    lower_xyz = np.maximum(lower_xyz, 0)
    upper_xyz = np.minimum(upper_xyz, np.array([nx - 1, ny - 1, nz - 1]))
    xx, yy, zz = np.meshgrid(
        np.arange(lower_xyz[0], upper_xyz[0] + 1),
        np.arange(lower_xyz[1], upper_xyz[1] + 1),
        np.arange(lower_xyz[2], upper_xyz[2] + 1), indexing="ij")
    voxel_indices_xyz = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    voxel_centers = voxel_indices_xyz * spacing_xyz

    offsets_1d = ((np.arange(supersample) + 0.5) / supersample - 0.5)
    ox, oy, oz = np.meshgrid(
        offsets_1d * dx, offsets_1d * dy, offsets_1d * dz, indexing="ij")
    offsets = np.column_stack((ox.ravel(), oy.ravel(), oz.ravel()))
    damage_hits = np.zeros(len(voxel_centers), dtype=float)
    core_hits = np.zeros(len(voxel_centers), dtype=float)
    thread_hits = np.zeros(len(voxel_centers), dtype=float)
    for offset in offsets:
        relative = voxel_centers + offset - axis_entry_xyz
        axial = relative @ direction
        radial_vector = relative - axial[:, None] * direction
        radial_u = radial_vector @ basis_u
        radial_v = radial_vector @ basis_v
        radius = np.sqrt(radial_u ** 2 + radial_v ** 2)
        theta = np.arctan2(radial_v, radial_u)
        helical_coordinate = axial - pitch_mm * theta / (2.0 * np.pi)
        phase_distance = np.abs(
            (helical_coordinate + pitch_mm / 2.0) % pitch_mm -
            pitch_mm / 2.0)
        along = (axial >= 0.0) & (axial <= axial_length_mm)
        in_core = along & (radius <= core_radius)
        in_thread = (
            along & (radius > core_radius) & (radius <= outer_radius) &
            (phase_distance <= thread_axial_width_mm / 2.0))
        core_hits += in_core
        thread_hits += in_thread
        damage_hits += in_core | in_thread

    sample_count = float(len(offsets))
    damage_fraction_local = damage_hits / sample_count
    core_fraction_local = core_hits / sample_count
    thread_fraction_local = thread_hits / sample_count
    damage_fraction = np.zeros(lab.shape, dtype=np.float32)
    xi, yi, zi = voxel_indices_xyz.T
    brain_local = lab[zi, yi, xi] > 0
    damage_fraction[zi[brain_local], yi[brain_local], xi[brain_local]] = (
        damage_fraction_local[brain_local])

    out = vol.copy()
    occupied = damage_fraction > 0
    out[occupied] = (
        vol[occupied] * (1.0 - damage_fraction[occupied]) +
        float(damage_value) * damage_fraction[occupied])
    damage = damage_fraction >= float(mask_coverage_threshold)
    voxel_volume = dx * dy * dz
    duty_cycle = thread_axial_width_mm / pitch_mm
    theoretical_core_volume = np.pi * core_radius ** 2 * axial_length_mm
    theoretical_thread_volume = (
        duty_cycle * np.pi *
        (outer_radius ** 2 - core_radius ** 2) * axial_length_mm)
    metadata = {
        "geometry": "solid_screw_track",
        "nominal_entry_mm_xyz": tuple(float(v) for v in nominal_entry_xyz),
        "brain_surface_axis_entry_mm_xyz": tuple(
            float(v) for v in axis_entry_xyz),
        "axis_endpoint_mm_xyz": tuple(float(v) for v in axis_endpoint_xyz),
        "direction_xyz": tuple(float(v) for v in direction),
        "axial_length_mm": float(axial_length_mm),
        "core_diameter_mm": float(core_diameter_mm),
        "core_radius_mm": float(core_radius),
        "outer_diameter_mm": float(outer_diameter_mm),
        "outer_radius_mm": float(outer_radius),
        "thread_radial_height_mm": float(outer_radius - core_radius),
        "pitch_mm": float(pitch_mm),
        "turns": float(axial_length_mm / pitch_mm),
        "thread_axial_width_mm": float(thread_axial_width_mm),
        "supersample": int(supersample),
        "mask_coverage_threshold": float(mask_coverage_threshold),
        "core_voxels": int(damage.sum()),
        "rim_voxels": 0,
        "partial_volume_damage_mm3": float(
            damage_fraction.sum() * voxel_volume),
        "partial_volume_core_mm3": float(
            core_fraction_local[brain_local].sum() * voxel_volume),
        "partial_volume_thread_mm3": float(
            thread_fraction_local[brain_local].sum() * voxel_volume),
        "theoretical_core_mm3": float(theoretical_core_volume),
        "theoretical_thread_mm3": float(theoretical_thread_volume),
        "theoretical_total_mm3": float(
            theoretical_core_volume + theoretical_thread_volume),
        "opens_to_exterior": bool(np.any(
            damage & ndimage.binary_dilation(lab == 0, iterations=1))),
    }
    return (out, damage.astype(np.uint8),
            np.zeros_like(damage, dtype=np.uint8), metadata)


def build_ground_truth(stl_path, grid=192, lesion=True,
                       lesion_kwargs=None):
    """Full ground-truth asset: labelled greyscale brain (+optional lesion).
    Returns dict with vol (greyscale), lab (labels), lesion mask, spacing."""
    lab, mm, info = voxelize_composite(stl_path, grid=grid)
    grey = labels_to_greyscale(lab)
    lesion_mask = np.zeros_like(lab)
    if lesion:
        lesion_kwargs = lesion_kwargs or {}
        grey, lesion_mask = insert_lesion(grey, lab, **lesion_kwargs)
    return {
        "vol": grey,                 # greyscale ground truth (Z,Y,X)
        "lab": lab,                  # integer structure labels
        "lesion": lesion_mask,       # ground-truth damage mask
        "spacing": (mm, mm, mm),     # isotropic mm/voxel (dz,dy,dx)
        "components": info,
    }
