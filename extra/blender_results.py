# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Visualize BODIESReg results in Blender.

Run from Blender Text Editor, or from terminal:
    blender --python extra/blender_results.py

This script loads the original scan and the registered SMPL vertices saved in
`transformed_smpl_vertices.npy`. Both are displayed in the original scan frame.
"""

from pathlib import Path
import json

import bpy
import numpy as np


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------

INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "colored_data.obj"

# Leave None to infer from OBJ_FILE_NAME without extension.
RESULT_NAME = None

# Options: "points", "wireframe", "solid"
ORIGINAL_DISPLAY_MODE = "points"
REGISTERED_DISPLAY_MODE = "solid"

# Point display settings.
DOWNSAMPLE_ORIGINAL = True
ORIGINAL_TARGET_POINTS = 10000
ORIGINAL_POINT_RADIUS = 0.004
REGISTERED_POINT_RADIUS = 0.004

# Blender display normalization.
# This does not change saved result files. It only makes scans in m/cm/mm
# appear at a consistent size near the scene origin.
NORMALIZE_VIEW_TO_METERS = True
CENTER_VIEW_ON_SCAN = True

# Hide scan vertices that fall inside registered SMPL segment boxes.
# Examples: ["head"], ["leftHand", "rightHand"]
SCAN_PARTS_TO_HIDE = []
SCAN_PART_HIDE_MARGIN = 0.02

# Colors.
ORIGINAL_COLOR = (0.05, 0.25, 1.0, 1.0)
REGISTERED_COLOR = (0.90, 0.05, 0.03, 0.65)
WIREFRAME_COLOR = (0.02, 0.02, 0.02, 1.0)
BACKGROUND_COLOR = (1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# PATHS AND LOADING
# ---------------------------------------------------------------------------

def project_root():
    """Return repository root from this file location."""
    return Path(__file__).resolve().parents[1]


def resolve_paths():
    """Resolve input scan, result folder, and common output files."""
    root = project_root()
    input_dir = (root / INPUT_DIR).resolve() if not Path(INPUT_DIR).is_absolute() else Path(INPUT_DIR)
    output_dir = (root / OUTPUT_DIR).resolve() if not Path(OUTPUT_DIR).is_absolute() else Path(OUTPUT_DIR)
    scan_path = input_dir / OBJ_FILE_NAME
    result_name = RESULT_NAME or Path(OBJ_FILE_NAME).stem
    result_dir = output_dir / result_name

    paths = {
        "scan": scan_path,
        "result_dir": result_dir,
        "registered_vertices": result_dir / "transformed_smpl_vertices.npy",
        "segmentation": result_dir / "segmentation.json",
        "faces": result_dir / "faces.npy",
    }
    return paths


def require_file(path, label):
    """Raise a clear error when a required file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def load_obj_mesh(path):
    """Load vertices and faces from OBJ without relying on Blender import operators."""
    vertices = []
    faces = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                face = [int(part.split("/")[0]) - 1 for part in parts]
                if len(face) >= 3:
                    faces.append(face)

    if not vertices:
        raise ValueError(f"No vertices found in OBJ: {path}")
    return np.asarray(vertices, dtype=np.float32), faces


def import_mesh_with_blender(path):
    """Import non-OBJ mesh with Blender, then extract vertices and faces."""
    before = set(bpy.data.objects)
    suffix = path.suffix.lower()

    if suffix == ".ply":
        bpy.ops.import_mesh.ply(filepath=str(path))
    elif suffix == ".stl":
        bpy.ops.import_mesh.stl(filepath=str(path))
    elif suffix == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    else:
        raise ValueError(f"Unsupported scan format for Blender visualizer: {path.suffix}")

    created = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if not created:
        raise ValueError(f"Blender import produced no mesh object: {path}")

    obj = created[0]
    vertices = np.array([list(obj.matrix_world @ v.co) for v in obj.data.vertices], dtype=np.float32)
    faces = [[v for v in poly.vertices] for poly in obj.data.polygons]

    bpy.data.objects.remove(obj, do_unlink=True)
    return vertices, faces


def load_original_scan(path):
    """Load original scan vertices and faces."""
    suffix = path.suffix.lower()
    if suffix == ".obj":
        vertices, faces = load_obj_mesh(path)
    else:
        vertices, faces = import_mesh_with_blender(path)

    print(f"Loaded original scan: {path}")
    print(f"  vertices: {len(vertices)}")
    print(f"  faces: {len(faces)}")
    return vertices, faces


def load_registered_vertices(path):
    """Load registered SMPL vertices in original scan frame."""
    vertices = np.load(path)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected registered vertices shape (N, 3), got {vertices.shape}: {path}")
    print(f"Loaded registered vertices: {path}")
    print(f"  vertices: {len(vertices)}")
    return vertices.astype(np.float32)


def load_registered_faces(path, vertex_count):
    """Load result-specific faces when indices match registered vertices."""
    if not path.exists():
        print(f"Registered faces not found: {path}. Registered display will use points.")
        return None
    faces = np.load(path)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected faces shape (N, 3), got {faces.shape}: {path}")
    if faces.size and (int(np.min(faces)) < 0 or int(np.max(faces)) >= vertex_count):
        raise ValueError(f"Face indices are incompatible with {vertex_count} vertices: {path}")
    print(f"Loaded registered mesh faces: {path}")
    return faces.astype(int).tolist()


def load_segmentation(path):
    """Load optional registered segmentation JSON."""
    if not path.exists():
        print(f"Segmentation not found, scan-part hiding disabled: {path}")
        return None
    with open(path, "r") as f:
        segmentation = json.load(f)
    print(f"Loaded segmentation: {path}")
    return segmentation


# ---------------------------------------------------------------------------
# DISPLAY NORMALIZATION
# ---------------------------------------------------------------------------

def detect_display_unit_scale(vertices, label):
    """Detect display unit and return scale to meters."""
    robust_min = np.percentile(vertices, 1, axis=0)
    robust_max = np.percentile(vertices, 99, axis=0)
    robust_extent = robust_max - robust_min
    max_extent = float(np.max(robust_extent))

    if max_extent > 100:
        unit = "mm"
        scale = 0.001
    elif max_extent > 10:
        unit = "cm"
        scale = 0.01
    else:
        unit = "m"
        scale = 1.0

    print(f"Detected {label} display unit: {unit} (scale to meters: {scale})")
    print(f"Robust {label} extent before display scaling: {robust_extent}")
    return unit, scale


def normalize_vertices_for_view(scan_vertices, registered_vertices):
    """
    Convert both datasets to meter-scale display coordinates and center on scan.
    """
    if NORMALIZE_VIEW_TO_METERS:
        _, scan_scale = detect_display_unit_scale(scan_vertices, "scan")
        _, registered_scale = detect_display_unit_scale(registered_vertices, "registered")
    else:
        scan_scale = 1.0
        registered_scale = 1.0
        print("Display unit normalization disabled.")

    scan_display = scan_vertices * scan_scale
    registered_display = registered_vertices * registered_scale

    if CENTER_VIEW_ON_SCAN:
        center = np.mean(scan_display, axis=0)
        scan_display = scan_display - center
        registered_display = registered_display - center
        print(f"Centered Blender view on scan centroid: {center}")
    else:
        print("Blender view centering disabled.")

    return scan_display.astype(np.float32), registered_display.astype(np.float32)


# ---------------------------------------------------------------------------
# FILTERING AND DOWNSAMPLING
# ---------------------------------------------------------------------------

def make_scan_keep_mask(scan_vertices, registered_vertices, segmentation, parts_to_hide, margin):
    """Return mask for scan vertices outside registered segment bounding boxes."""
    keep = np.ones(len(scan_vertices), dtype=bool)
    if not parts_to_hide:
        return keep
    if segmentation is None:
        print("SCAN_PARTS_TO_HIDE was set, but segmentation is unavailable.")
        return keep

    total_removed = 0
    for part in parts_to_hide:
        if part not in segmentation:
            print(f"Segment not found, skipping: {part}")
            continue

        indices = np.asarray(segmentation[part], dtype=int)
        indices = indices[(indices >= 0) & (indices < len(registered_vertices))]
        if len(indices) == 0:
            print(f"Segment has no valid indices, skipping: {part}")
            continue

        part_vertices = registered_vertices[indices]
        bb_min = part_vertices.min(axis=0) - margin
        bb_max = part_vertices.max(axis=0) + margin
        inside = np.all((scan_vertices >= bb_min) & (scan_vertices <= bb_max), axis=1)
        newly_removed = int(np.count_nonzero(keep & inside))
        keep &= ~inside
        total_removed += newly_removed
        print(f"Hidden scan part '{part}': removed {newly_removed} vertices")

    print(f"Total hidden scan vertices: {total_removed}")
    return keep


def filter_faces_by_mask(vertices, faces, keep_mask):
    """Filter vertices and faces after scan-part hiding."""
    old_to_new = -np.ones(len(vertices), dtype=int)
    kept_indices = np.where(keep_mask)[0]
    old_to_new[kept_indices] = np.arange(len(kept_indices))
    filtered_vertices = vertices[kept_indices]

    filtered_faces = []
    for face in faces:
        if all(0 <= idx < len(keep_mask) and keep_mask[idx] for idx in face):
            filtered_faces.append([int(old_to_new[idx]) for idx in face])

    print(f"Filtered scan mesh: {len(filtered_vertices)} vertices, {len(filtered_faces)} faces")
    return filtered_vertices, filtered_faces


def downsample_points(vertices, target_count):
    """Randomly downsample vertices for point display."""
    if target_count is None or len(vertices) <= target_count:
        return vertices
    rng = np.random.default_rng(12345)
    indices = rng.choice(len(vertices), size=target_count, replace=False)
    print(f"Downsampled original scan points: {len(vertices)} -> {target_count}")
    return vertices[np.sort(indices)]


# ---------------------------------------------------------------------------
# BLENDER OBJECT CREATION
# ---------------------------------------------------------------------------

def clear_scene():
    """Delete all scene objects."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def make_material(name, color, transparent=False):
    """Create flat emission material."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.node_tree.nodes.clear()

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    emission = nodes.new(type="ShaderNodeEmission")
    output = nodes.new(type="ShaderNodeOutputMaterial")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    links.new(emission.outputs["Emission"], output.inputs["Surface"])

    if transparent or color[3] < 1.0:
        material.blend_method = "BLEND"
        if hasattr(material, "use_screen_refraction"):
            material.use_screen_refraction = True
    return material


def create_solid_mesh(name, vertices, faces, color):
    """Create solid mesh object."""
    if not faces:
        print(f"No faces for {name}; using points instead.")
        return create_point_cloud(name, vertices, color, REGISTERED_POINT_RADIUS)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(make_material(f"{name}_Material", color, transparent=color[3] < 1.0))
    print(f"Created solid mesh: {name}")
    return obj


def create_wireframe_mesh(name, vertices, faces, color):
    """Create mesh with wireframe shader."""
    if not faces:
        print(f"No faces for {name}; using points instead.")
        return create_point_cloud(name, vertices, color, REGISTERED_POINT_RADIUS)

    obj = create_solid_mesh(name, vertices, faces, color)
    material = bpy.data.materials.new(f"{name}_WireframeMaterial")
    material.use_nodes = True
    material.node_tree.nodes.clear()

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    wire = nodes.new(type="ShaderNodeWireframe")
    wire.use_pixel_size = True
    wire.inputs["Size"].default_value = 1.5
    transparent = nodes.new(type="ShaderNodeBsdfTransparent")
    emission = nodes.new(type="ShaderNodeEmission")
    emission.inputs["Color"].default_value = WIREFRAME_COLOR
    emission.inputs["Strength"].default_value = 1.0
    mix = nodes.new(type="ShaderNodeMixShader")
    output = nodes.new(type="ShaderNodeOutputMaterial")

    links.new(wire.outputs["Fac"], mix.inputs["Fac"])
    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])

    material.blend_method = "BLEND"
    obj.data.materials.clear()
    obj.data.materials.append(material)
    print(f"Created wireframe mesh: {name}")
    return obj


def create_point_cloud(name, vertices, color, radius):
    """Create renderable point cloud using Geometry Nodes sphere instances."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], [])
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    material = make_material(f"{name}_Material", color)
    obj.data.materials.append(material)

    modifier = obj.modifiers.new(name="PointCloud", type="NODES")
    node_tree = bpy.data.node_groups.new(name=f"{name}_PointCloudNodes", type="GeometryNodeTree")
    modifier.node_group = node_tree
    node_tree.nodes.clear()

    try:
        node_tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        node_tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    except AttributeError:
        node_tree.inputs.new(name="Geometry", type="NodeSocketGeometry")
        node_tree.outputs.new(name="Geometry", type="NodeSocketGeometry")

    group_input = node_tree.nodes.new(type="NodeGroupInput")
    group_output = node_tree.nodes.new(type="NodeGroupOutput")
    ico = node_tree.nodes.new(type="GeometryNodeMeshIcoSphere")
    instance = node_tree.nodes.new(type="GeometryNodeInstanceOnPoints")
    set_material = node_tree.nodes.new(type="GeometryNodeSetMaterial")

    group_input.location = (-600, 0)
    ico.location = (-400, -140)
    instance.location = (-150, 0)
    set_material.location = (120, 0)
    group_output.location = (360, 0)

    ico.inputs["Radius"].default_value = radius
    ico.inputs["Subdivisions"].default_value = 1
    set_material.inputs["Material"].default_value = material

    links = node_tree.links
    links.new(group_input.outputs[0], instance.inputs["Points"])
    links.new(ico.outputs["Mesh"], instance.inputs["Instance"])
    links.new(instance.outputs["Instances"], set_material.inputs["Geometry"])
    links.new(set_material.outputs["Geometry"], group_output.inputs[0])

    print(f"Created point cloud: {name}")
    return obj


def create_object(name, vertices, faces, mode, color, point_radius):
    """Create object using selected display mode."""
    mode = mode.lower()
    if mode == "points":
        return create_point_cloud(name, vertices, color, point_radius)
    if mode == "solid":
        return create_solid_mesh(name, vertices, faces, color)
    if mode == "wireframe":
        return create_wireframe_mesh(name, vertices, faces, color)
    raise ValueError(f"Unknown display mode: {mode}")


def add_camera_and_light(objects):
    """Add camera and light framing all created objects."""
    all_vertices = []
    for obj in objects:
        if obj.type == "MESH" and len(obj.data.vertices) > 0:
            coords = np.array([list(obj.matrix_world @ v.co) for v in obj.data.vertices], dtype=np.float32)
            all_vertices.append(coords)
    if not all_vertices:
        return

    points = np.vstack(all_vertices)
    center = points.mean(axis=0)
    span = np.ptp(points, axis=0)
    scale = float(max(np.max(span), 1.0))

    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = (center[0], center[1] - 2.8 * scale, center[2] + 0.6 * scale)
    camera.rotation_euler = (np.radians(78), 0, 0)
    camera.data.lens = 45
    bpy.context.scene.camera = camera

    light_data = bpy.data.lights.new("Key_Light", type="AREA")
    light = bpy.data.objects.new("Key_Light", light_data)
    bpy.context.collection.objects.link(light)
    light.location = (center[0], center[1] - scale, center[2] + 2.0 * scale)
    light.data.energy = 400
    light.data.size = scale

    bpy.context.scene.world.color = BACKGROUND_COLOR


def setup_viewport():
    """Use material preview when run interactively."""
    try:
        for area in bpy.context.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.shading.use_scene_lights = False
                    space.shading.use_scene_world = False
    except Exception:
        pass


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    """Load result files and build Blender scene."""
    paths = resolve_paths()
    require_file(paths["scan"], "original scan")
    require_file(paths["registered_vertices"], "transformed_smpl_vertices.npy")

    print("=" * 72)
    print("BODIESReg Blender result visualizer")
    print(f"Original display mode:   {ORIGINAL_DISPLAY_MODE}")
    print(f"Registered display mode: {REGISTERED_DISPLAY_MODE}")
    print(f"Result folder:           {paths['result_dir']}")
    print("=" * 72)

    scan_vertices, scan_faces = load_original_scan(paths["scan"])
    registered_vertices = load_registered_vertices(paths["registered_vertices"])
    segmentation = load_segmentation(paths["segmentation"])
    registered_faces = load_registered_faces(paths["faces"], len(registered_vertices))

    scan_vertices, registered_vertices = normalize_vertices_for_view(
        scan_vertices,
        registered_vertices,
    )

    keep_mask = make_scan_keep_mask(
        scan_vertices,
        registered_vertices,
        segmentation,
        SCAN_PARTS_TO_HIDE,
        SCAN_PART_HIDE_MARGIN,
    )

    if not np.all(keep_mask):
        scan_vertices, scan_faces = filter_faces_by_mask(scan_vertices, scan_faces, keep_mask)

    if ORIGINAL_DISPLAY_MODE == "points" and DOWNSAMPLE_ORIGINAL:
        scan_vertices = downsample_points(scan_vertices, ORIGINAL_TARGET_POINTS)
        scan_faces = []
    elif DOWNSAMPLE_ORIGINAL and len(scan_vertices) > ORIGINAL_TARGET_POINTS:
        print("Original downsampling skipped because solid/wireframe mode needs faces.")

    clear_scene()
    objects = []

    original_obj = create_object(
        "Original_Scan",
        scan_vertices,
        scan_faces,
        ORIGINAL_DISPLAY_MODE,
        ORIGINAL_COLOR,
        ORIGINAL_POINT_RADIUS,
    )
    objects.append(original_obj)

    registered_mode = REGISTERED_DISPLAY_MODE
    if registered_mode in ("solid", "wireframe") and not registered_faces:
        registered_mode = "points"

    registered_obj = create_object(
        "Registered_SMPL",
        registered_vertices,
        registered_faces or [],
        registered_mode,
        REGISTERED_COLOR,
        REGISTERED_POINT_RADIUS,
    )
    objects.append(registered_obj)

    add_camera_and_light(objects)
    setup_viewport()

    print("=" * 72)
    print("Scene ready")
    print("Blue = original scan")
    print("Red  = registered SMPL in original frame")
    print("=" * 72)


if __name__ == "__main__":
    main()
