"""
us3d.view — turn a reconstructed volume into a correctly-spaced PyVista
grid, extract a surface, render headlessly, or export a mesh.

PyVista/VTK are only imported here so the core pipeline (us3d.reconstruct)
has no heavy GUI dependency.
"""
import numpy as np
import SimpleITK as sitk


def _require_pyvista():
    try:
        import pyvista as pv       # noqa
        return pv
    except ImportError as e:
        raise ImportError(
            "pyvista is needed for viewing/export. Install: pip install pyvista"
        ) from e


def load_grid(path_or_image):
    """ITK volume (path or sitk.Image) -> PyVista ImageData with physical
    spacing applied. Handles the (z,y,x)->(x,y,z) transpose so anisotropic
    volumes render at correct proportions."""
    pv = _require_pyvista()
    img = (sitk.ReadImage(path_or_image)
           if isinstance(path_or_image, str) else path_or_image)
    arr_zyx = sitk.GetArrayFromImage(img)
    arr_xyz = np.transpose(arr_zyx, (2, 1, 0))
    grid = pv.ImageData()
    grid.dimensions = np.array(arr_xyz.shape)
    grid.spacing = img.GetSpacing()
    grid.origin = img.GetOrigin()
    grid.point_data["values"] = arr_xyz.flatten(order="F")
    return grid, img


def surface(grid, level=0.5, smooth_iter=30):
    """Marching-cubes isosurface, lightly smoothed -> PolyData."""
    mesh = grid.contour([level], scalars="values")
    if mesh.n_points and smooth_iter:
        mesh = mesh.smooth(n_iter=smooth_iter, relaxation_factor=0.1)
    return mesh


def export_mesh(mesh, path):
    """Write a surface mesh (.stl/.ply/.vtk...) for CAD / other tools."""
    mesh.save(path)


def render_png(volume_path_or_image, out_png, level=0.5, color="#d98a6b"):
    """Headless surface render to PNG (thumbnails / reports)."""
    pv = _require_pyvista()
    grid, _ = load_grid(volume_path_or_image)
    mesh = surface(grid, level=level)
    pl = pv.Plotter(off_screen=True, window_size=(800, 700))
    if mesh.n_points:
        pl.add_mesh(mesh, color=color, smooth_shading=True)
    pl.add_axes()
    pl.camera_position = "iso"
    pl.screenshot(out_png)
    pl.close()
    return mesh
