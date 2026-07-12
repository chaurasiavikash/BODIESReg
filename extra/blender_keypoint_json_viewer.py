# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
View exported MediaPipe and converted SMPL keypoints in Blender.

Run from Blender Text Editor, or from terminal:
    blender --python extra/blender_keypoint_json_viewer.py

Before running, set EXPORT_DIR below to the folder containing:
    mediapipe_landmarks_3d.json
    smpl_keypoints_3d.json
"""

from pathlib import Path
import json
import math

import bpy
from mathutils import Vector


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------

# Example:
# EXPORT_DIR = "./results/colored_data/keypoint_exports"
EXPORT_DIR = "./results/3DScan_002_01_mesh_open/keypoint_exports"

# "overlay" keeps both skeletons in their saved frame.
# "side_by_side" shifts MediaPipe left and SMPL right for comparison.
DISPLAY_MODE = "overlay"
SIDE_BY_SIDE_OFFSET = 10.5

SHOW_LABELS = True
JOINT_RADIUS = 0.023
BONE_RADIUS = 0.006

SAVE_RENDER = False
OUTPUT_IMAGE = "figures/keypoint_skeletons.png"
RENDER_RESOLUTION = (1800, 1400)


# ---------------------------------------------------------------------------
# SKELETON DEFINITIONS
# ---------------------------------------------------------------------------

MEDIAPIPE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (3, 7), (6, 8), (9, 10),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

SMPL_PARENTS = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 12, 12, 12, 13, 14, 16, 17, 18, 19,
]


# ---------------------------------------------------------------------------
# LOADERS
# ---------------------------------------------------------------------------

def project_root():
    return Path(__file__).resolve().parents[1]


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return project_root() / path


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_mediapipe_points(path):
    landmarks = load_json(path)
    points = {}
    for landmark in landmarks:
        idx = int(landmark["landmark_index"])
        point = landmark["point_3d"]
        if point is not None and all(value is not None for value in point):
            points[idx] = tuple(float(value) for value in point)
    return points


def load_smpl_points(path):
    data = load_json(path)
    points = {}
    for key, point in data["points"].items():
        if point is not None and all(value is not None for value in point):
            points[int(key)] = tuple(float(value) for value in point)
    return points


# ---------------------------------------------------------------------------
# BLENDER HELPERS
# ---------------------------------------------------------------------------

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def make_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = False
    return mat


def add_sphere(name, location, radius, material):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24,
        ring_count=12,
        radius=radius,
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return obj


def add_cylinder_between(name, start, end, radius, material):
    start_v = Vector(start)
    end_v = Vector(end)
    delta = end_v - start_v
    length = delta.length
    if length <= 1e-8:
        return None

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=20,
        radius=radius,
        depth=length,
        location=(start_v + end_v) / 2.0,
    )
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = delta.to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return obj


def add_label(name, text, location, material, size=0.035):
    bpy.ops.object.text_add(
        location=location,
        rotation=(math.radians(270), math.radians(180), 0.0),
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.body = text
    obj.data.align_x = "CENTER"
    obj.data.align_y = "CENTER"
    obj.data.size = 0.1#size
    obj.data.materials.append(material)
    return obj


def shift_points(points, offset):
    return {
        idx: (point[0] + offset[0], point[1] + offset[1], point[2] + offset[2])
        for idx, point in points.items()
    }


def center_points(*point_sets):
    all_points = []
    for points in point_sets:
        all_points.extend(points.values())
    if not all_points:
        return point_sets

    center = Vector((0.0, 0.0, 0.0))
    for point in all_points:
        center += Vector(point)
    center /= len(all_points)

    centered = []
    for points in point_sets:
        centered.append({
            idx: tuple(Vector(point) - center)
            for idx, point in points.items()
        })
    return centered


def draw_skeleton(name, points, connections, joint_mat, bone_mat, label_mat):
    for a, b in connections:
        if a in points and b in points:
            material = bone_mat(b) if callable(bone_mat) else bone_mat
            add_cylinder_between(f"{name}_bone_{a}_{b}", points[a], points[b], BONE_RADIUS, material)

    for idx, point in points.items():
        material = joint_mat(idx) if callable(joint_mat) else joint_mat
        add_sphere(f"{name}_joint_{idx}", point, JOINT_RADIUS, material)
        if SHOW_LABELS:
            add_label(
                f"{name}_label_{idx}",
                str(idx),
                (point[0], point[1], point[2] + JOINT_RADIUS * 2.0),
                label_mat,
            )


def smpl_connections():
    return [(parent, child) for child, parent in enumerate(SMPL_PARENTS) if parent != -1]


SMPL_BODY_PARTS = {
    0: "torso", 3: "torso", 6: "torso", 9: "torso", 12: "torso",
    1: "left_leg", 4: "left_leg", 7: "left_leg", 10: "left_leg",
    2: "right_leg", 5: "right_leg", 8: "right_leg", 11: "right_leg",
    13: "left_arm", 16: "left_arm", 18: "left_arm", 20: "left_arm",
    14: "right_arm", 17: "right_arm", 19: "right_arm", 21: "right_arm",
    15: "head",
}


def setup_camera(points):
    all_points = list(points.values())
    if not all_points:
        camera_center = Vector((0.0, 0.0, 0.0))
        radius = 2.0
    else:
        min_v = Vector((
            min(p[0] for p in all_points),
            min(p[1] for p in all_points),
            min(p[2] for p in all_points),
        ))
        max_v = Vector((
            max(p[0] for p in all_points),
            max(p[1] for p in all_points),
            max(p[2] for p in all_points),
        ))
        camera_center = (min_v + max_v) / 2.0
        radius = max((max_v - min_v).length, 1.0)

    bpy.ops.object.light_add(type="AREA", location=(camera_center.x, camera_center.y - radius, camera_center.z + radius))
    light = bpy.context.object
    light.name = "Key_Light"
    light.data.energy = 500
    light.data.size = radius * 2.0

    bpy.ops.object.camera_add(
        location=(camera_center.x, camera_center.y - radius * 2.6, camera_center.z),
        rotation=(math.radians(90), 0.0, 0.0),
    )
    camera = bpy.context.object
    camera.name = "Camera"
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = radius * 1.25
    bpy.context.scene.camera = camera


def setup_render():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.world.color = (1.0, 1.0, 1.0)
    scene.render.resolution_x = RENDER_RESOLUTION[0]
    scene.render.resolution_y = RENDER_RESOLUTION[1]
    scene.view_settings.view_transform = "Standard"


def maybe_save_render():
    if not SAVE_RENDER:
        return
    output_path = resolve_path(OUTPUT_IMAGE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(output_path)
    bpy.ops.render.render(write_still=True)
    print(f"Saved render: {output_path}")


def main():
    export_dir = resolve_path(EXPORT_DIR)
    mp_path = export_dir / "mediapipe_landmarks_3d.json"
    smpl_path = export_dir / "smpl_keypoints_3d.json"

    mediapipe_points = load_mediapipe_points(mp_path)
    smpl_points = load_smpl_points(smpl_path)

    mediapipe_points, smpl_points = center_points(mediapipe_points, smpl_points)

    if DISPLAY_MODE == "side_by_side":
        mediapipe_points = shift_points(mediapipe_points, (-SIDE_BY_SIDE_OFFSET, 0.0, 0.0))
        smpl_points = shift_points(smpl_points, (SIDE_BY_SIDE_OFFSET, 0.0, 0.0))

    clear_scene()

    mp_joint_mat = make_material("MediaPipe_Joints", (1.0, 0.0, 0.0, 1.0))
    mp_bone_mat = make_material("MediaPipe_Bones", (0.0, 0.0, 1.0, 1.0))
    smpl_mats = {
        "torso": make_material("SMPL_Torso_Blue", (0.0, 0.0, 1.0, 1.0)),
        "left_leg": make_material("SMPL_Left_Leg_Green", (0.0, 1.0, 0.0, 1.0)),
        "right_leg": make_material("SMPL_Right_Leg_Cyan", (0.0, 1.0, 1.0, 1.0)),
        "left_arm": make_material("SMPL_Left_Arm_Red", (1.0, 0.0, 0.0, 1.0)),
        "right_arm": make_material("SMPL_Right_Arm_Magenta", (1.0, 0.0, 1.0, 1.0)),
        "head": make_material("SMPL_Head_Yellow", (1.0, 1.0, 0.0, 1.0)),
    }
    label_mat = make_material("Labels", (0.02, 0.02, 0.02, 1.0))

    draw_skeleton(
        "mediapipe",
        mediapipe_points,
        MEDIAPIPE_CONNECTIONS,
        mp_joint_mat,
        mp_bone_mat,
        label_mat,
    )
    draw_skeleton(
        "smpl",
        smpl_points,
        smpl_connections(),
        lambda idx: smpl_mats[SMPL_BODY_PARTS.get(idx, "torso")],
        lambda idx: smpl_mats[SMPL_BODY_PARTS.get(idx, "torso")],
        label_mat,
    )

    all_points = {}
    all_points.update({f"mp_{idx}": point for idx, point in mediapipe_points.items()})
    all_points.update({f"smpl_{idx}": point for idx, point in smpl_points.items()})
    setup_camera(all_points)
    setup_render()
    maybe_save_render()

    print(f"Loaded MediaPipe points: {len(mediapipe_points)}")
    print(f"Loaded SMPL points: {len(smpl_points)}")


if __name__ == "__main__":
    main()
