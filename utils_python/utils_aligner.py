# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Manual vertex alignment GUI and cleanup helpers.
"""

import gc
import time

import numpy as np

from utils_python.utils_window_sizing import get_adaptive_window_size


ALIGNER_PANEL_WIDTH_FRACTION = 0.30
ALIGNER_PANEL_MIN_WIDTH = 300
ALIGNER_PANEL_MAX_WIDTH = 430
ALIGNER_SCENE_MIN_WIDTH = 480


o3d = None


def _get_o3d():
    """Import Open3D lazily so non-GUI code starts with fewer native libraries."""
    global o3d
    if o3d is None:
        import open3d as imported_o3d
        o3d = imported_o3d
    return o3d


def cleanup_gui_resources(label=None, sleep_seconds=0.2):
    """Close plotting/GUI resources and give native backends time to release memory."""
    try:
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception:
        pass

    try:
        from open3d.visualization import gui
        gui.Application.instance.quit()
    except Exception:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    gc.collect()
    if sleep_seconds:
        time.sleep(sleep_seconds)


def run_vertex_aligner_subprocess(source_vertices, target_vertices, downsample_voxel=None):
    """Run vertex aligner in an isolated GUI process."""
    from utils_python.utils_gui_subprocess import run_vertex_aligner_subprocess as _run_in_worker

    return _run_in_worker(source_vertices, target_vertices, downsample_voxel=downsample_voxel)


class VertexAlignerGUI:
    """Single-window Open3D aligner for manual scan-to-template correction."""

    def __init__(self, source_vertices, target_vertices, downsample_voxel=None,
                 on_complete=None):
        """
        Single-window Open3D GUI for manually aligning two vertex sets.

        Parameters:
        source_vertices: numpy array of shape (N, 3)
        target_vertices: numpy array of shape (M, 3)
        """
        from open3d.visualization import gui, rendering

        _get_o3d()
        self.gui = gui
        self.rendering = rendering
        self.source_vertices = np.asarray(source_vertices, dtype=np.float64)
        self.target_vertices = np.asarray(target_vertices, dtype=np.float64)
        self.working_vertices = np.copy(self.source_vertices)
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.scale = 1.0
        self.downsample_voxel = downsample_voxel
        self._on_complete_callback = on_complete
        self._completion_emitted = False
        self._closed = False
        self._geometry_ready = False

        self.app = gui.Application.instance
        self.app.initialize()

        window_width, window_height = self._get_initial_window_size()
        self.window = self.app.create_window("Vertex Alignment", window_width, window_height)
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_close(self._on_close)

        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.95, 0.95, 0.95, 1.0])
        self.scene_widget.scene.show_axes(True)

        self.panel = self._build_control_panel()
        self.window.add_child(self.scene_widget)
        self.window.add_child(self.panel)

        self._create_geometry()
        self._add_scene_geometry()
        self.change_view("free")

    @staticmethod
    def _get_initial_window_size():
        return get_adaptive_window_size()

    def _build_control_panel(self):
        gui = self.gui
        em = self.window.theme.font_size
        margins = gui.Margins(0.75 * em, 0.75 * em, 0.75 * em, 0.75 * em)
        panel = gui.Vert(0.55 * em, margins)

        panel.add_child(gui.Label("Alignment Controls"))
        panel.add_child(gui.Label("Blue: scan"))
        panel.add_child(gui.Label("Red: template"))
        panel.add_child(gui.Label("Axes: X red, Y green, Z blue"))

        self.tx_slider, self.tx_label = self._add_slider(
            panel, "Trans X", -0.5, 0.5, 0.0, lambda value: self.update_translation(0, value)
        )
        self.ty_slider, self.ty_label = self._add_slider(
            panel, "Trans Y", -0.5, 0.5, 0.0, lambda value: self.update_translation(1, value)
        )
        self.tz_slider, self.tz_label = self._add_slider(
            panel, "Trans Z", -0.5, 0.5, 0.0, lambda value: self.update_translation(2, value)
        )

        panel.add_child(gui.Label("Rotation"))
        self.rx_slider, self.rx_label = self._add_slider(
            panel, "Rot X", -180.0, 180.0, 0.0, lambda value: self.update_rotation(0, value)
        )
        self.ry_slider, self.ry_label = self._add_slider(
            panel, "Rot Y", -180.0, 180.0, 0.0, lambda value: self.update_rotation(1, value)
        )
        self.rz_slider, self.rz_label = self._add_slider(
            panel, "Rot Z", -180.0, 180.0, 0.0, lambda value: self.update_rotation(2, value)
        )

        panel.add_child(gui.Label("Scale"))
        self.scale_slider, self.scale_label = self._add_slider(
            panel, "Scale", 0.3, 2.0, 1.0, self.update_scale
        )

        panel.add_child(gui.Label("View"))
        view_row = gui.Horiz(0.45 * em)
        view_row.add_child(self._make_button("X", lambda: self.change_view("x"), role="view"))
        view_row.add_child(self._make_button("Y", lambda: self.change_view("y"), role="view"))
        view_row.add_child(self._make_button("Z", lambda: self.change_view("z"), role="view"))
        panel.add_child(view_row)
        free_row = gui.Horiz(0.45 * em)
        free_row.add_child(self._make_button("Free", lambda: self.change_view("free"), role="view"))
        panel.add_child(free_row)

        action_row = gui.Horiz(0.45 * em)
        action_row.add_child(self._make_button("Reset", self.reset_transformation, role="reset"))
        action_row.add_child(self._make_button("Apply", self.apply_transformation, role="apply"))
        panel.add_child(action_row)

        self.status_label = gui.Label("Status: Ready")
        panel.add_child(self.status_label)
        return panel

    def _add_slider(self, parent, name, minimum, maximum, value, callback):
        gui = self.gui
        label = gui.Label(f"{name}: {value:.3f}")
        slider = gui.Slider(gui.Slider.DOUBLE)
        slider.set_limits(minimum, maximum)
        slider.double_value = value

        def on_value_changed(new_value):
            label.text = f"{name}: {float(new_value):.3f}"
            callback(float(new_value))

        slider.set_on_value_changed(on_value_changed)
        parent.add_child(label)
        parent.add_child(slider)
        return slider, label

    def _make_button(self, text, callback, role="default"):
        button = self.gui.Button(text)
        button.horizontal_padding_em = 0.9
        button.vertical_padding_em = 0.50
        button.set_on_clicked(callback)
        return button

    def _on_layout(self, layout_context):
        content_rect = self.window.content_rect
        panel_width = int(content_rect.width * ALIGNER_PANEL_WIDTH_FRACTION)
        panel_width = min(max(panel_width, ALIGNER_PANEL_MIN_WIDTH), ALIGNER_PANEL_MAX_WIDTH)
        panel_width = min(panel_width, max(ALIGNER_PANEL_MIN_WIDTH, content_rect.width - ALIGNER_SCENE_MIN_WIDTH))
        self.scene_widget.frame = self.gui.Rect(
            content_rect.x,
            content_rect.y,
            content_rect.width - panel_width,
            content_rect.height
        )
        self.panel.frame = self.gui.Rect(
            content_rect.get_right() - panel_width,
            content_rect.y,
            panel_width,
            content_rect.height
        )

    def _create_point_cloud(self, vertices, color):
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
        cloud.paint_uniform_color(color)
        if self.downsample_voxel is not None:
            cloud = cloud.voxel_down_sample(voxel_size=self.downsample_voxel)
            cloud.paint_uniform_color(color)
        return cloud

    def _create_geometry(self):
        self.target_cloud = self._create_point_cloud(self.target_vertices, [1.0, 0.1, 0.1])
        self.working_cloud = self._create_point_cloud(self.working_vertices, [0.1, 0.25, 1.0])

        all_points = np.vstack([self.target_vertices, self.working_vertices])
        bbox = o3d.geometry.AxisAlignedBoundingBox(
            all_points.min(axis=0),
            all_points.max(axis=0)
        )
        extent = bbox.get_extent()
        frame_size = max(float(np.max(extent)) * 0.08, 0.05)
        self.coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=frame_size,
            origin=bbox.get_center()
        )

    def _make_point_material(self, color):
        material = self.rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.base_color = color
        material.point_size = 3.0
        return material

    def _add_scene_geometry(self):
        scene = self.scene_widget.scene
        scene.clear_geometry()
        scene.add_geometry(
            "target",
            self.target_cloud,
            self._make_point_material([1.0, 0.1, 0.1, 1.0])
        )
        scene.add_geometry(
            "working",
            self.working_cloud,
            self._make_point_material([0.1, 0.25, 1.0, 1.0])
        )
        frame_material = self.rendering.MaterialRecord()
        frame_material.shader = "defaultLit"
        scene.add_geometry("axes", self.coordinate_frame, frame_material)
        self._geometry_ready = True

    def _combined_bounds(self):
        all_points = np.vstack([self.target_vertices, self.working_vertices])
        min_bound = all_points.min(axis=0)
        max_bound = all_points.max(axis=0)
        extent = max_bound - min_bound
        pad = max(float(np.max(extent)) * 0.025, 0.01)
        return o3d.geometry.AxisAlignedBoundingBox(min_bound - pad, max_bound + pad)

    def _update_working_geometry(self):
        self.working_cloud = self._create_point_cloud(self.working_vertices, [0.1, 0.25, 1.0])
        scene = self.scene_widget.scene
        if scene.has_geometry("working"):
            scene.remove_geometry("working")
        scene.add_geometry(
            "working",
            self.working_cloud,
            self._make_point_material([0.1, 0.25, 1.0, 1.0])
        )
        self.scene_widget.force_redraw()

    def change_view(self, view_direction):
        if not self._geometry_ready:
            return

        bbox = self._combined_bounds()
        center = bbox.get_center()
        extent = bbox.get_extent()
        max_extent = max(float(np.max(extent)), 0.1)
        side_distance = max_extent * 1.6
        free_distance = max_extent * 1.25

        if view_direction == "x":
            eye = center + np.array([side_distance, 0.0, 0.0])
            up = [0.0, 0.0, 1.0]
        elif view_direction == "y":
            eye = center + np.array([0.0, side_distance, 0.0])
            up = [0.0, 0.0, 1.0]
        elif view_direction == "z":
            eye = center + np.array([0.0, 0.0, side_distance])
            up = [0.0, 1.0, 0.0]
        else:
            eye = center + np.array([free_distance, -free_distance, free_distance * 0.75])
            up = [0.0, 0.0, 1.0]

        self.scene_widget.setup_camera(60.0, bbox, center)
        self.scene_widget.look_at(center, eye, up)
        self.status_label.text = f"Status: {view_direction.upper()} view"

    def update_translation(self, axis, value):
        self.translation[axis] = float(value)
        self.update_transformation()

    def update_rotation(self, axis, value):
        self.rotation[axis] = np.radians(value)
        self.update_transformation()

    def update_scale(self, value):
        self.scale = float(value)
        self.update_transformation()

    def update_transformation(self):
        self.working_vertices = np.copy(self.source_vertices)
        centroid = np.mean(self.working_vertices, axis=0)
        self.working_vertices = (self.working_vertices - centroid) * self.scale + centroid
        rotation_matrix = self.get_rotation_matrix()
        self.working_vertices = (self.working_vertices - centroid) @ rotation_matrix.T + centroid
        self.working_vertices += np.array(self.translation)

        if self._geometry_ready:
            self._update_working_geometry()
            self.status_label.text = (
                f"Status: T={np.round(self.translation, 3).tolist()} "
                f"R={np.round(np.degrees(self.rotation), 1).tolist()} "
                f"S={self.scale:.3f}"
            )

    def get_rotation_matrix(self):
        rx = np.array([
            [1, 0, 0],
            [0, np.cos(self.rotation[0]), -np.sin(self.rotation[0])],
            [0, np.sin(self.rotation[0]), np.cos(self.rotation[0])]
        ])
        ry = np.array([
            [np.cos(self.rotation[1]), 0, np.sin(self.rotation[1])],
            [0, 1, 0],
            [-np.sin(self.rotation[1]), 0, np.cos(self.rotation[1])]
        ])
        rz = np.array([
            [np.cos(self.rotation[2]), -np.sin(self.rotation[2]), 0],
            [np.sin(self.rotation[2]), np.cos(self.rotation[2]), 0],
            [0, 0, 1]
        ])
        return rz @ ry @ rx

    def reset_transformation(self):
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.scale = 1.0

        for slider, label, name, value in [
            (self.tx_slider, self.tx_label, "Trans X", 0.0),
            (self.ty_slider, self.ty_label, "Trans Y", 0.0),
            (self.tz_slider, self.tz_label, "Trans Z", 0.0),
            (self.rx_slider, self.rx_label, "Rot X", 0.0),
            (self.ry_slider, self.ry_label, "Rot Y", 0.0),
            (self.rz_slider, self.rz_label, "Rot Z", 0.0),
            (self.scale_slider, self.scale_label, "Scale", 1.0),
        ]:
            slider.double_value = value
            label.text = f"{name}: {value:.3f}"

        self.update_transformation()
        self.change_view("free")
        self.status_label.text = "Status: Reset to original"

    def apply_transformation(self):
        self._emit_completion()
        self.close()

    def _on_close(self):
        if self._closed:
            return True

        self._emit_completion()
        self._closed = True
        self._release_scene()
        # On Linux, closing the last Open3D window does not reliably stop the
        # application event loop. The caller is waiting for this GUI process,
        # so explicitly quit just as the Apply-button path does.
        try:
            self.app.quit()
        except Exception:
            pass
        gc.collect()
        return True

    def _current_transformation(self):
        return {
            'translation': list(self.translation),
            'rotation': list(self.rotation),
            'scale': self.scale,
        }

    def _emit_completion(self):
        """Persist the result before asking Open3D's native event loop to exit."""
        if self._completion_emitted or self._on_complete_callback is None:
            return
        self._on_complete_callback(
            np.copy(self.working_vertices),
            self._current_transformation(),
        )
        self._completion_emitted = True

    def _release_scene(self):
        try:
            scene_widget = getattr(self, "scene_widget", None)
            if scene_widget is not None and scene_widget.scene is not None:
                scene_widget.scene.clear_geometry()
        except Exception:
            pass
        self.target_cloud = None
        self.working_cloud = None
        self.coordinate_frame = None

    def close(self):
        self._closed = True
        self._release_scene()
        try:
            self.window.close()
        except Exception:
            pass
        try:
            self.app.quit()
        except Exception:
            pass
        self.scene_widget = None
        self.window = None
        self.panel = None
        gc.collect()

    def run(self):
        try:
            self.app.run()
        finally:
            self._closed = True
            self._release_scene()
            gc.collect()

        return self.working_vertices, self._current_transformation()
