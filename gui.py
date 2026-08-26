#!/usr/bin/env python3
"""Interactive NRRD viewer with BigBrain-style linked cut views.

Layout: three orthogonal slice views plus one registered 3D view. Moving any
slice updates crosshairs in the other views. The 3D panel can show a full
surface, volume rendering, a navigable cutaway, or all three slice planes.

Run:
    python gui.py [optional_path.nrrd]
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv
import SimpleITK as sitk
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox,
    QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from us3d.view import load_grid, surface


AXES = (
    ("Axial / acquired plane (Z)", 2, (0.0, 0.0, 1.0)),
    ("Coronal (Y)", 1, (0.0, 1.0, 0.0)),
    ("Sagittal (X)", 0, (1.0, 0.0, 0.0)),
)


class NrrdViewer(QMainWindow):
    def __init__(self, path=None, damage_path=None, overlay_name="damage",
                 overlay_color="#ff3030"):
        super().__init__()
        self.setWindowTitle("US3D linked volume viewer")
        self.resize(1700, 1000)

        self.grid = None
        self.sitk_img = None
        self.arr_zyx = None
        self.render_grid = None
        self.render_arr_zyx = None
        self.damage_grid = None
        self.damage_arr_zyx = None
        self.damage_path = None
        self.overlay_name = overlay_name
        self.overlay_color = overlay_color
        self._damage_surface_cache = None
        self.vmin = 0.0
        self.vmax = 1.0
        self.tissue_floor = 0.01
        self.is_label_volume = False
        self._surface_cache = None
        self._surface_level = None
        self._opened_volume_cache = None
        self._opened_volume_key = None
        self._camera_initialized = False
        self._slice_cameras_initialized = False
        self._refresh_3d_timer = QTimer(self)
        self._refresh_3d_timer.setSingleShot(True)
        self._refresh_3d_timer.setInterval(120)
        self._refresh_3d_timer.timeout.connect(self.refresh_3d)

        self.slice_plotters = {}
        self.slice_sliders = {}
        self.slice_labels = {}

        central = QWidget()
        self.setCentralWidget(central)
        root = QGridLayout(central)
        root.setContentsMargins(4, 4, 4, 4)

        # Compact slice column + dominant full-height 3D workspace.
        self._add_slice_panel(root, axis=2, row=0, col=0)  # sagittal
        self._add_slice_panel(root, axis=1, row=1, col=0)  # coronal
        self._add_slice_panel(root, axis=0, row=2, col=0)  # axial/acquired
        self._add_3d_panel(root, row=0, col=1, row_span=3)
        root.setRowStretch(0, 1)
        root.setRowStretch(1, 1)
        root.setRowStretch(2, 1)
        root.setColumnStretch(0, 2)
        root.setColumnStretch(1, 5)

        toolbar = self.addToolBar("main")
        open_button = QPushButton("Open volume")
        open_button.clicked.connect(self.open_dialog)
        toolbar.addWidget(open_button)
        center_button = QPushButton("Center cuts")
        center_button.clicked.connect(self.center_cuts)
        toolbar.addWidget(center_button)
        reset_button = QPushButton("Reset cameras")
        reset_button.clicked.connect(self.reset_cameras)
        toolbar.addWidget(reset_button)

        if path:
            self.load(path, damage_path=damage_path)

    def _add_slice_panel(self, root, axis, row, col):
        box = QGroupBox(AXES[axis][0])
        layout = QVBoxLayout(box)
        plotter = QtInteractor(self)
        layout.addWidget(plotter.interactor, stretch=1)

        label = QLabel("Slice: 0")
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(0)
        slider.valueChanged.connect(
            lambda value, selected_axis=axis: self.on_slice(selected_axis, value))
        slider.sliderReleased.connect(self.flush_3d_refresh)
        slider.sliderPressed.connect(
            lambda selected_axis=axis: self.cut_axis.setCurrentIndex(selected_axis))
        layout.addWidget(label)
        layout.addWidget(slider)

        self.slice_plotters[axis] = plotter
        self.slice_sliders[axis] = slider
        self.slice_labels[axis] = label
        root.addWidget(box, row, col)

    def _add_3d_panel(self, root, row, col, row_span=1):
        box = QGroupBox("Registered 3D view")
        layout = QVBoxLayout(box)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor, stretch=1)

        controls = QGridLayout()
        self.mode = QComboBox()
        self.mode.addItems([
            "Surface", "Volume render", "Cutaway + active slice",
            "Orthogonal opening (3 planes)",
            f"{self.overlay_name.capitalize()} focus",
        ])
        self.mode.setCurrentIndex(3)
        self.mode.currentIndexChanged.connect(self.refresh_3d)
        controls.addWidget(QLabel("3D mode"), 0, 0)
        controls.addWidget(self.mode, 0, 1)

        self.cut_axis = QComboBox()
        self.cut_axis.addItems([a[0] for a in AXES])
        self.cut_axis.currentIndexChanged.connect(self.refresh_3d)
        controls.addWidget(QLabel("Active cut"), 1, 0)
        controls.addWidget(self.cut_axis, 1, 1)

        self.keep_upper = QCheckBox("Reverse cut / opening direction")
        self.keep_upper.toggled.connect(self.refresh_3d)
        controls.addWidget(self.keep_upper, 2, 0, 1, 2)

        self.thr_label = QLabel("Surface threshold: 0.50")
        self.thr = QSlider(Qt.Horizontal)
        self.thr.setRange(0, 100)
        self.thr.setValue(50)
        self.thr.valueChanged.connect(self.on_threshold)
        controls.addWidget(self.thr_label, 3, 0, 1, 2)
        controls.addWidget(self.thr, 4, 0, 1, 2)

        self.volume_density_label = QLabel("Volume density: 55%")
        self.volume_density = QSlider(Qt.Horizontal)
        self.volume_density.setRange(5, 100)
        self.volume_density.setValue(55)
        self.volume_density.valueChanged.connect(self.on_volume_density)
        controls.addWidget(self.volume_density_label, 5, 0, 1, 2)
        controls.addWidget(self.volume_density, 6, 0, 1, 2)
        self.show_damage = QCheckBox(
            f"Show {self.overlay_name} overlay")
        self.show_damage.setChecked(True)
        self.show_damage.toggled.connect(self.on_damage_visibility)
        controls.addWidget(self.show_damage, 7, 0, 1, 2)
        self.cut_label = QLabel("Cut: —")
        controls.addWidget(self.cut_label, 8, 0, 1, 2)
        layout.addLayout(controls)
        root.addWidget(box, row, col, row_span, 1)

    # ---------- data ----------
    def load(self, path, damage_path=None):
        self.grid, self.sitk_img = load_grid(path)
        raw = sitk.GetArrayFromImage(self.sitk_img)
        self.arr_zyx = raw.astype(float)
        self.vmin = float(self.arr_zyx.min())
        self.vmax = float(self.arr_zyx.max())
        self.is_label_volume = (
            np.issubdtype(raw.dtype, np.integer) and np.unique(raw).size <= 32)
        self._build_render_proxy()
        self._load_damage_overlay(path, explicit_path=damage_path)

        otsu = sitk.OtsuThresholdImageFilter()
        otsu.Execute(sitk.Cast(self.sitk_img, sitk.sitkFloat32))
        otsu_level = float(otsu.GetThreshold())
        dynamic = max(self.vmax - self.vmin, 1e-12)
        self.tissue_floor = max(self.vmin + 0.01 * dynamic,
                                self.vmin + 0.5 * (otsu_level - self.vmin))
        threshold_percent = int(round(
            100.0 * (otsu_level - self.vmin) / dynamic))

        for axis, slider in self.slice_sliders.items():
            slider.blockSignals(True)
            slider.setRange(0, self.arr_zyx.shape[axis] - 1)
            slider.setValue(self.arr_zyx.shape[axis] // 2)
            slider.blockSignals(False)
        self.thr.blockSignals(True)
        self.thr.setValue(max(1, min(99, threshold_percent)))
        self.thr.blockSignals(False)

        self._surface_cache = None
        self._surface_level = None
        self._opened_volume_cache = None
        self._opened_volume_key = None
        self._damage_surface_cache = None
        self._camera_initialized = False
        self._slice_cameras_initialized = False
        overlay_note = (
            f" · {self.overlay_name} overlay"
            if self.damage_grid is not None else "")
        self.setWindowTitle(f"US3D linked volume viewer — {path}{overlay_note}")
        if self.damage_grid is not None:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(4)
            self.mode.blockSignals(False)
        self.on_threshold(refresh=False)
        self.refresh_slices(reset_camera=True)
        self.refresh_3d(reset_camera=True)

    def _build_render_proxy(self, max_dimension=80):
        """Downsample only the 3D ray-cast volume; 2D cuts stay full-res."""
        size = np.asarray(self.sitk_img.GetSize(), dtype=int)
        if int(size.max()) <= max_dimension:
            self.render_grid = self.grid
            self.render_arr_zyx = self.arr_zyx
            return
        scale = float(max_dimension) / float(size.max())
        new_size = np.maximum(2, np.rint(size * scale).astype(int))
        old_spacing = np.asarray(self.sitk_img.GetSpacing(), dtype=float)
        new_spacing = old_spacing * (size - 1) / (new_size - 1)
        interpolator = (sitk.sitkNearestNeighbor if self.is_label_volume
                        else sitk.sitkLinear)
        proxy_img = sitk.Resample(
            self.sitk_img, [int(v) for v in new_size], sitk.Transform(),
            interpolator, self.sitk_img.GetOrigin(),
            [float(v) for v in new_spacing], self.sitk_img.GetDirection(),
            float(self.vmin), sitk.sitkFloat32)
        self.render_grid, _ = load_grid(proxy_img)
        self.render_arr_zyx = sitk.GetArrayFromImage(proxy_img).astype(float)

    def _load_damage_overlay(self, volume_path, explicit_path=None):
        """Auto-load a matching GT/reconstruction damage mask when present."""
        self.damage_grid = None
        self.damage_arr_zyx = None
        self.damage_path = None
        directory = os.path.dirname(os.path.abspath(volume_path))
        name = os.path.basename(volume_path)
        candidates = [os.path.abspath(explicit_path)] if explicit_path else []
        if name == "ground_truth.nrrd":
            candidates.append(os.path.join(
                directory, "ground_truth_damage_mask.nrrd"))
        if name == "recon_intensity.nrrd":
            candidates.append(os.path.join(directory, "recon_damage_mask.nrrd"))
        for candidate in candidates:
            candidate_path = candidate
            if not os.path.isfile(candidate_path):
                continue
            damage_grid, damage_img = load_grid(candidate_path)
            damage_arr = sitk.GetArrayFromImage(damage_img)
            if damage_arr.shape != self.arr_zyx.shape:
                continue
            if not np.allclose(damage_img.GetSpacing(), self.sitk_img.GetSpacing()):
                continue
            self.damage_grid = damage_grid
            self.damage_arr_zyx = damage_arr.astype(bool)
            self.damage_path = candidate_path
            break

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open volume", "",
            "Volumes (*.nrrd *.nhdr *.mha *.mhd *.nii *.nii.gz)")
        if path:
            self.load(path)

    # ---------- 3D ----------
    def current_threshold(self):
        fraction = self.thr.value() / 100.0
        return self.vmin + fraction * (self.vmax - self.vmin)

    def on_threshold(self, *_args, refresh=True):
        level = self.current_threshold()
        self.thr_label.setText(f"Surface threshold: {level:.3f}")
        self._surface_cache = None
        self._surface_level = None
        if refresh and self.mode.currentIndex() != 1:
            self.schedule_3d_refresh()

    def on_volume_density(self, value):
        self.volume_density_label.setText(f"Volume density: {value}%")
        if self.grid is not None and self.mode.currentIndex() in (1, 3):
            self.schedule_3d_refresh()

    def schedule_3d_refresh(self):
        """Coalesce rapid slider events into one expensive 3D rebuild."""
        if self.grid is not None:
            self._refresh_3d_timer.start()

    def flush_3d_refresh(self):
        if self._refresh_3d_timer.isActive():
            self._refresh_3d_timer.stop()
        if self.grid is not None and self.mode.currentIndex() in (2, 3):
            self.refresh_3d()

    def on_damage_visibility(self, _checked):
        if self.grid is None:
            return
        self.refresh_slices()
        self.refresh_3d()

    def _volume_opacity(self, density_override=None):
        """Solid-looking transfer function with transparent background."""
        n = 256
        dynamic = max(self.vmax - self.vmin, 1e-12)
        cutoff = int(np.clip(
            255 * (self.tissue_floor - self.vmin) / dynamic, 0, 255))
        density = (self.volume_density.value() / 100.0
                   if density_override is None else float(density_override))
        opacity = np.zeros(n, dtype=float)
        if cutoff < n:
            ramp = np.linspace(0.0, 1.0, n - cutoff)
            opacity[cutoff:] = 255.0 * density * (0.18 + 0.82 * ramp)
        return opacity.astype(np.uint8)

    def _add_shaded_volume(self, grid, density_override=None):
        """GPU volume rendering with lighting for depth and shadow cues."""
        self.plotter.remove_all_lights()
        self.plotter.add_light(pv.Light(
            light_type="headlight", color="white", intensity=0.95))
        self.plotter.add_light(pv.Light(
            position=(1.0, -1.0, 1.0), focal_point=(0.0, 0.0, 0.0),
            light_type="camera light", color="#d9eaff", intensity=0.35))
        self.plotter.add_volume(
            grid, scalars="values", clim=(self.vmin, self.vmax),
            opacity=self._volume_opacity(density_override), n_colors=256,
            cmap=["#a9cdef", "#a9cdef"],
            blending="composite", mapper="smart", shade=True,
            ambient=0.58, diffuse=0.42, specular=0.18,
            specular_power=18.0, show_scalar_bar=False,
            opacity_unit_distance=0.65 * min(grid.spacing),
        )

    def _opened_volume(self):
        """Regular GPU-friendly grid with one slider-defined corner removed."""
        render_indices = []
        for axis in range(3):
            _, grid_axis, _ = AXES[axis]
            physical_position = (
                self.grid.origin[grid_axis] +
                self.slice_sliders[axis].value() * self.grid.spacing[grid_axis])
            render_index = int(round(
                (physical_position - self.render_grid.origin[grid_axis]) /
                self.render_grid.spacing[grid_axis]))
            render_indices.append(int(np.clip(
                render_index, 0, self.render_arr_zyx.shape[axis] - 1)))
        z, y, x = render_indices
        reverse = self.keep_upper.isChecked()
        key = (z, y, x, reverse)
        if self._opened_volume_cache is not None and key == self._opened_volume_key:
            return self._opened_volume_cache

        opened = self.render_arr_zyx.astype(np.float32, copy=True)
        if reverse:
            opened[:z + 1, :y + 1, :x + 1] = self.vmin
        else:
            opened[z:, y:, x:] = self.vmin
        opened_xyz = np.transpose(opened, (2, 1, 0))
        volume_grid = self.render_grid.copy(deep=True)
        volume_grid.point_data["values"] = opened_xyz.flatten(order="F")
        self._opened_volume_cache = volume_grid
        self._opened_volume_key = key
        return volume_grid

    def _surface(self):
        level = self.current_threshold()
        if self._surface_cache is None or self._surface_level != level:
            self._surface_cache = surface(self.grid, level=level)
            self._surface_level = level
        return self._surface_cache

    def _damage_surface(self):
        if self.damage_grid is None:
            return None
        if self._damage_surface_cache is None:
            self._damage_surface_cache = self.damage_grid.contour(
                [0.5], scalars="values")
            if self._damage_surface_cache.n_points:
                self._damage_surface_cache = self._damage_surface_cache.smooth(
                    n_iter=10, relaxation_factor=0.08)
        return self._damage_surface_cache

    def _plane_geometry(self, axis):
        _, grid_axis, normal = AXES[axis]
        index = self.slice_sliders[axis].value()
        position = (self.grid.origin[grid_axis] +
                    index * self.grid.spacing[grid_axis])
        origin = list(self.grid.center)
        origin[grid_axis] = position
        return normal, origin, position

    def _add_cut_plane(self, axis, opacity=1.0, clip_constraints=None):
        normal, origin, _ = self._plane_geometry(axis)
        plane = self.grid.slice(normal=normal, origin=origin)
        if plane.n_points == 0:
            return
        for constraint_axis, keep_high in (clip_constraints or []):
            constraint_normal, constraint_origin, _ = self._plane_geometry(
                constraint_axis)
            plane = plane.clip(
                normal=constraint_normal, origin=constraint_origin,
                invert=not keep_high)
            if plane.n_points == 0:
                return
        try:
            visible = plane.threshold(
                value=(self.tissue_floor, self.vmax + 1e-9), scalars="values")
        except ValueError:
            visible = plane
        if visible.n_points == 0:
            return
        self.plotter.add_mesh(
            visible, scalars="values",
            cmap="viridis" if self.is_label_volume else "gray",
            clim=(self.vmin, self.vmax), categories=self.is_label_volume,
            interpolate_before_map=not self.is_label_volume,
            opacity=opacity, lighting=False, show_scalar_bar=False,
        )
        if self.damage_grid is None or not self.show_damage.isChecked():
            return
        damage_plane = self.damage_grid.slice(normal=normal, origin=origin)
        for constraint_axis, keep_high in (clip_constraints or []):
            constraint_normal, constraint_origin, _ = self._plane_geometry(
                constraint_axis)
            damage_plane = damage_plane.clip(
                normal=constraint_normal, origin=constraint_origin,
                invert=not keep_high)
            if damage_plane.n_points == 0:
                return
        try:
            damage_visible = damage_plane.threshold(
                value=0.5, scalars="values")
        except ValueError:
            return
        if damage_visible.n_points:
            self.plotter.add_mesh(
                damage_visible, color=self.overlay_color, opacity=0.85,
                lighting=False, show_scalar_bar=False)

    def refresh_3d(self, *_args, reset_camera=False):
        if self.grid is None:
            return
        old_camera = self.plotter.camera_position if self._camera_initialized else None
        self.plotter.clear()
        mode = self.mode.currentIndex()

        if mode == 0:
            mesh = self._surface()
            if mesh.n_points:
                self.plotter.add_mesh(mesh, color="#729fcf", smooth_shading=True)
        elif mode == 1:
            self._add_shaded_volume(self.render_grid)
        elif mode == 2:
            axis = self.cut_axis.currentIndex()
            normal, origin, position = self._plane_geometry(axis)
            mesh = self._surface()
            if mesh.n_points:
                clipped = mesh.clip(
                    normal=normal, origin=origin,
                    invert=not self.keep_upper.isChecked())
                self.plotter.add_mesh(
                    clipped, color="#729fcf", smooth_shading=True)
            self._add_cut_plane(axis)
            self.cut_label.setText(
                f"Cut: {AXES[axis][0]} · {position:.2f} mm")
        elif mode == 3:
            # Mask one corner in a regular ImageData volume. GPU ray casting
            # stays interactive while volume shading provides depth/shadows.
            self._add_shaded_volume(self._opened_volume())
            for axis in range(3):
                constraints = [
                    (other, not self.keep_upper.isChecked())
                    for other in range(3) if other != axis
                ]
                self._add_cut_plane(
                    axis, opacity=1.0, clip_constraints=constraints)
            corner = "low-coordinate" if self.keep_upper.isChecked() else "high-coordinate"
            self.cut_label.setText(
                f"Shaded volume opening: removed {corner} corner")
        else:
            self._add_shaded_volume(self.render_grid, density_override=0.10)
            damage_surface = self._damage_surface()
            if (damage_surface is not None and damage_surface.n_points and
                    self.show_damage.isChecked()):
                self.plotter.add_mesh(
                    damage_surface, color=self.overlay_color, opacity=1.0,
                    smooth_shading=True, specular=0.25,
                    show_scalar_bar=False)
            self.cut_label.setText(
                f"{self.overlay_name.capitalize()} focus: translucent volume + "
                f"isolated {self.overlay_name}")

        self.plotter.add_axes()
        self.plotter.add_mesh(self.grid.outline(), color="white", opacity=0.15)
        if reset_camera or not self._camera_initialized:
            self.plotter.camera_position = "iso"
            self.plotter.reset_camera()
            self.plotter.camera.zoom(1.45)
            self._camera_initialized = True
        elif old_camera is not None:
            self.plotter.camera_position = old_camera
        self.plotter.render()

    # ---------- linked 2D slices ----------
    def _slice_data(self, axis):
        index = self.slice_sliders[axis].value()
        sx, sy, sz = self.sitk_img.GetSpacing()
        if axis == 0:  # z: horizontal x, vertical y
            return self.arr_zyx[index, :, :], (sx, sy), (
                self.slice_sliders[2].value() * sx,
                self.slice_sliders[1].value() * sy,
            )
        if axis == 1:  # y: horizontal x, vertical z
            return self.arr_zyx[:, index, :], (sx, sz), (
                self.slice_sliders[2].value() * sx,
                self.slice_sliders[0].value() * sz,
            )
        # x: horizontal y, vertical z
        return self.arr_zyx[:, :, index], (sy, sz), (
            self.slice_sliders[1].value() * sy,
            self.slice_sliders[0].value() * sz,
        )

    def _damage_slice_data(self, axis):
        if self.damage_arr_zyx is None:
            return None
        index = self.slice_sliders[axis].value()
        if axis == 0:
            return self.damage_arr_zyx[index, :, :]
        if axis == 1:
            return self.damage_arr_zyx[:, index, :]
        return self.damage_arr_zyx[:, :, index]

    def _refresh_slice(self, axis, reset_camera=False):
        plotter = self.slice_plotters[axis]
        old_camera = (plotter.camera_position
                      if self._slice_cameras_initialized else None)
        sl, spacing, crosshair = self._slice_data(axis)
        image = pv.ImageData(
            dimensions=(sl.shape[1], sl.shape[0], 1),
            spacing=(spacing[0], spacing[1], 1.0),
        )
        image.point_data["values"] = sl.flatten(order="C")
        plotter.clear()
        plotter.add_mesh(
            image, scalars="values",
            cmap="viridis" if self.is_label_volume else "gray",
            clim=(self.vmin, self.vmax), categories=self.is_label_volume,
            interpolate_before_map=not self.is_label_volume,
            lighting=False, show_scalar_bar=False,
        )
        damage_slice = self._damage_slice_data(axis)
        if damage_slice is not None and self.show_damage.isChecked():
            damage_image = pv.ImageData(
                dimensions=(damage_slice.shape[1], damage_slice.shape[0], 1),
                spacing=(spacing[0], spacing[1], 1.0),
                origin=(0.0, 0.0, 0.02),
            )
            damage_image.point_data["damage"] = damage_slice.astype(
                np.uint8).flatten(order="C")
            try:
                damage_visible = damage_image.threshold(
                    value=0.5, scalars="damage")
            except ValueError:
                damage_visible = None
            if damage_visible is not None and damage_visible.n_points:
                plotter.add_mesh(
                    damage_visible, color=self.overlay_color, opacity=0.72,
                    lighting=False, show_scalar_bar=False)

        xmax = (sl.shape[1] - 1) * spacing[0]
        ymax = (sl.shape[0] - 1) * spacing[1]
        cx, cy = crosshair
        z = 0.01
        plotter.add_mesh(pv.Line((cx, 0, z), (cx, ymax, z)),
                         color="#ffcc00", line_width=1)
        plotter.add_mesh(pv.Line((0, cy, z), (xmax, cy, z)),
                         color="#ffcc00", line_width=1)
        if reset_camera or not self._slice_cameras_initialized:
            plotter.view_xy()
            plotter.reset_camera()
        elif old_camera is not None:
            plotter.camera_position = old_camera
        plotter.render()

    def refresh_slices(self, reset_camera=False):
        if self.arr_zyx is None:
            return
        for axis in range(3):
            index = self.slice_sliders[axis].value()
            _, grid_axis, _ = AXES[axis]
            mm = (self.grid.origin[grid_axis] +
                  index * self.grid.spacing[grid_axis])
            self.slice_labels[axis].setText(
                f"Slice {index}/{self.arr_zyx.shape[axis] - 1} · {mm:.2f} mm")
            self._refresh_slice(axis, reset_camera=reset_camera)
        self._slice_cameras_initialized = True

    def on_slice(self, axis, _value):
        if self.arr_zyx is None:
            return
        needs_3d = self.mode.currentIndex() == 3 or (
            self.mode.currentIndex() == 2 and
            self.cut_axis.currentIndex() == axis)
        if needs_3d:
            if self.slice_sliders[axis].isSliderDown():
                # Keep the linked 2D views live while dragging. Rebuild the
                # expensive 3D opening exactly once on slider release.
                self._refresh_3d_timer.stop()
            else:
                self.schedule_3d_refresh()
        self.refresh_slices()

    def center_cuts(self):
        if self.arr_zyx is None:
            return
        for axis, slider in self.slice_sliders.items():
            slider.setValue(self.arr_zyx.shape[axis] // 2)

    def reset_cameras(self):
        if self.grid is None:
            return
        self.refresh_slices(reset_camera=True)
        self.refresh_3d(reset_camera=True)


def main():
    parser = argparse.ArgumentParser(
        description="Interactive NRRD viewer with optional isolated overlay")
    parser.add_argument("volume", nargs="?", help="NRRD volume to display")
    parser.add_argument("overlay", nargs="?", help="optional aligned binary mask")
    parser.add_argument("--overlay-name", default="damage",
                        help="human-readable overlay label")
    parser.add_argument("--overlay-color", default="#ff3030",
                        help="PyVista-compatible overlay color")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    viewer = NrrdViewer(
        args.volume, damage_path=args.overlay,
        overlay_name=args.overlay_name, overlay_color=args.overlay_color)
    viewer.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
