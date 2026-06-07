"""
blender_bodies_texture.py
=========================
Minimal Blender script:
  1. Load a BODIES-dataset OBJ scan (vertex-coloured, mm scale)
  2. Apply vertex colours from a cached JSON (or extract inline from OBJ)
  3. Scale to metres  (× 0.005)
  4. Origin → geometry centroid → move to world origin (0, 0, 0)

Run:
    blender background_CHI3D.blend -P scripts/blender_bodies_texture.py
"""

import bpy
import bmesh
import numpy as np
import json
import os
import glob
import sys
import traceback

# ── ──
INPUT_DIR           = '/home/vikash/Documents/FastReg/input/sit_pose/'
OUTPUT_DIR          = '/home/vikash/Documents/FastReg/results/'
PROCESSED_FILES_LOG = os.path.join(INPUT_DIR, 'processed_files.txt')
GENDER              = 'male'
MODEL_NAME          = 'smplh'
SCALE_FACTOR        = 0.005   # mm → m

LINE_NUMBER         = 1       # ← change this to pick a different subject
# ───


# ==============================================================================
# Minimal Config  (only the paths the visualiser needs)
# ==============================================================================
class Config:
    def __init__(self, obj_file_name, input_dir, output_dir, gender, model_name):
        self.subject_gender = gender
        self.model_name     = model_name
        self.file_name      = obj_file_name
        self.obj_file       = os.path.join(input_dir, obj_file_name)

        # Per-subject results directory
        base_name  = os.path.splitext(obj_file_name)[0]
        object_dir = os.path.join(output_dir, base_name)
        os.makedirs(object_dir, exist_ok=True)
        self.object_dir     = object_dir

        # Cached vertex-colour file (avoids re-parsing the huge OBJ every run)
        self.original_colors = os.path.join(object_dir, "original_colors.json")

    def __str__(self):
        return f"Config({self.file_name}, {self.subject_gender})"


# ==============================================================================
# Load config from the sorted list
# ==============================================================================
def load_config_from_line(line_number):
    if not os.path.exists(PROCESSED_FILES_LOG):
        print(f"ERROR: file list not found: {PROCESSED_FILES_LOG}")
        return None

    with open(PROCESSED_FILES_LOG) as f:
        for i, line in enumerate(f, start=1):
            if i == line_number:
                obj_file_name = line.strip()
                if not obj_file_name.endswith('.obj'):
                    obj_file_name += '.obj'
                print(f"Line {line_number}: {obj_file_name}")
                try:
                    return Config(obj_file_name, INPUT_DIR, OUTPUT_DIR, GENDER, MODEL_NAME)
                except Exception as e:
                    print(f"Error building config: {e}")
                    return None

    print(f"Line {line_number} not found in {PROCESSED_FILES_LOG}")
    return None


# ==============================================================================
# Vertex colour extraction  (parse OBJ inline  "v x y z r g b")
# ==============================================================================
def _parse_colors_from_obj(filepath):
    """Return list of [R, G, B] floats (0-1) from  'v x y z r g b'  lines."""
    colors = []
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if not line.startswith('v '):
                    continue
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
                        if r > 1.0 or g > 1.0 or b > 1.0:
                            r, g, b = r / 255.0, g / 255.0, b / 255.0
                        colors.append([r, g, b])
                    except (ValueError, IndexError):
                        continue
    except Exception as e:
        print(f"⚠ OBJ parse error: {e}")
    return colors


def extract_vertex_colors(obj_path, color_json_path):
    """
    Extract vertex colors from the OBJ and cache them as JSON.
    Skips extraction if the JSON already exists and is non-empty.
    """
    if os.path.exists(color_json_path) and os.path.getsize(color_json_path) > 100:
        print(f"✓ Colour cache already exists: {color_json_path}")
        return True

    print(f"Extracting vertex colours from OBJ (may take a moment)…")

    # Try Open3D first (handles more OBJ flavours)
    colors = []
    try:
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(obj_path)
        if mesh.has_vertex_colors():
            colors = np.asarray(mesh.vertex_colors).tolist()
            print(f"  Open3D: {len(colors)} vertex colours")
    except Exception as e:
        print(f"  Open3D unavailable ({e}) – using manual parse")

    if not colors:
        colors = _parse_colors_from_obj(obj_path)
        print(f"  Manual parse: {len(colors)} vertex colours")

    if not colors:
        print("⚠ No vertex colours found – OBJ may not contain colour data")
        return False

    with open(color_json_path, 'w') as f:
        json.dump({'num_vertices': len(colors), 'colors': colors}, f)
    print(f"✓ Saved {len(colors)} vertex colours → {color_json_path}")
    return True


# ==============================================================================
# Material: flat / unlit Emission so colours match MeshLab exactly
# ==============================================================================
def _setup_vertex_color_material(obj):
    """
    Principled BSDF material driven by vertex colours.

    Node graph:
        VertexColor → Gamma(2.2) → Principled BSDF (Base Color) → Output

    The Gamma node converts sRGB-stored vertex colours to linear space so the
    colours match what you see in MeshLab.  Principled BSDF means the mesh
    responds to scene lights normally – brighten/darken with the light strength.
    """
    color_layer_name = obj.data.vertex_colors[0].name if obj.data.vertex_colors else "Col"

    if obj.data.materials:
        mat = obj.data.materials[0]
    else:
        mat = bpy.data.materials.new(name=f"VCol_{obj.name}")
        obj.data.materials.append(mat)

    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out        = nodes.new('ShaderNodeOutputMaterial'); out.location        = ( 700,  0)
    bsdf       = nodes.new('ShaderNodeBsdfPrincipled'); bsdf.location       = ( 200,  0)
    gamma      = nodes.new('ShaderNodeGamma');          gamma.location      = (-150,  0)
    vert_color = nodes.new('ShaderNodeVertexColor');    vert_color.location = (-500,  0)

    vert_color.layer_name                   = color_layer_name
    gamma.inputs['Gamma'].default_value     = 2.2   # sRGB → linear
    bsdf.inputs['Roughness'].default_value  = 0.7
    # Metallic = 0, Specular = 0.1 — gives a matte skin-like appearance
    try:
        bsdf.inputs['Specular'].default_value   = 0.1
    except KeyError:
        pass  # Blender 4.x renamed Specular → IOR level; leave at default

    links.new(vert_color.outputs['Color'], gamma.inputs['Color'])
    links.new(gamma.outputs['Color'],      bsdf.inputs['Base Color'])
    links.new(bsdf.outputs['BSDF'],        out.inputs['Surface'])

    mat.blend_method = 'OPAQUE'
    print(f"✓ Principled BSDF material applied: {mat.name}")
    return mat


# ==============================================================================
# OBJ parser + Blender mesh builder  (bypasses Blender's OBJ importer)
# ==============================================================================
# Why bypass the importer?
#   Blender's wm.obj_import reindexes vertices internally (e.g. to split shared
#   vertices with different UVs, or for its own optimisation).  The resulting
#   Blender vertex indices no longer match the OBJ file line numbers, so any
#   colour array built in OBJ-file order gets assigned to the wrong vertices.
#
#   Parsing ourselves and calling mesh.from_pydata guarantees:
#       Blender vertex index  ==  OBJ 'v' line number  ==  colour array index
# ──────────────────────────────────────────────────────────────────────────────

def _parse_obj(filepath):
    """
    Stream-parse an OBJ file and return (vertices, colors, faces).

    vertices : list of (x, y, z) floats
    colors   : list of [r, g, b] floats in 0-1, same length as vertices
               (empty list if no inline colours found)
    faces    : list of index lists (0-based), triangles or quads

    Handles  'v x y z'  and  'v x y z r g b'  vertex lines.
    Face tokens may be  'v',  'v/vt',  'v/vt/vn',  or  'v//vn'.
    """
    import time
    t0 = time.time()
    print(f"  Parsing OBJ: {filepath}")

    vertices = []
    colors   = []
    faces    = []
    has_rgb  = False

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            c = line[0] if line else ''
            if c == 'v' and len(line) > 1 and line[1] == ' ':
                p = line.split()
                vertices.append((float(p[1]), float(p[2]), float(p[3])))
                if len(p) >= 7:
                    r, g, b = float(p[4]), float(p[5]), float(p[6])
                    if r > 1.0 or g > 1.0 or b > 1.0:
                        r, g, b = r / 255.0, g / 255.0, b / 255.0
                    colors.append([r, g, b])
                    has_rgb = True
                else:
                    colors.append([0.7, 0.7, 0.7])   # placeholder, keeps list aligned
            elif c == 'f' and len(line) > 1 and line[1] == ' ':
                p = line.split()
                # Each token: 'vi', 'vi/vti', 'vi/vti/vni', 'vi//vni'  (1-based)
                face = [int(tok.split('/')[0]) - 1 for tok in p[1:]]
                faces.append(face)

    print(f"  Parsed {len(vertices):,} vertices, {len(faces):,} faces "
          f"in {time.time()-t0:.1f}s  (inline colours: {has_rgb})")
    return vertices, (colors if has_rgb else []), faces


def _build_blender_mesh(name, vertices, faces):
    """Create a Blender mesh+object from Python lists and link to the scene."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.validate(verbose=False)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    print(f"  ✓ Blender mesh created: {len(mesh.vertices):,} verts, "
          f"{len(mesh.polygons):,} faces")
    return obj


def _apply_vertex_colors(obj, colors_list):
    """
    Assign per-vertex colours to every face-corner (loop) via numpy foreach.
    colors_list[i]  must be the colour for Blender vertex index i.
    Because we built the mesh with from_pydata, index i == OBJ 'v' line i.
    """
    mesh       = obj.data
    colors_arr = np.array(colors_list, dtype=np.float32)   # (N_verts, 3)

    # Remove any stale colour layers the importer may have left
    while mesh.vertex_colors:
        mesh.vertex_colors.remove(mesh.vertex_colors[0])
    color_layer = mesh.vertex_colors.new(name="Col")

    n_loops = len(mesh.loops)
    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', loop_vi)   # loop → vertex index

    rgba = np.ones((n_loops, 4), dtype=np.float32)
    rgba[:, :3] = colors_arr[loop_vi]                 # correct order guaranteed
    color_layer.data.foreach_set('color', rgba.flatten())
    mesh.update()
    print(f"  ✓ Vertex colours assigned ({len(colors_list):,} colours)")


# ==============================================================================
# Load OBJ and apply vertex colours
# ==============================================================================
def load_obj_with_colors(obj_path, color_json_path=None):
    """
    Parse the OBJ ourselves (guarantees vertex order), build a Blender mesh,
    and apply vertex colours.

    Colour source:
      1. Inline 'v x y z r g b' values from the OBJ  (preferred – same parse,
         zero index mismatch risk)
      2. Pre-saved JSON cache                          (fallback)
    """
    if not os.path.exists(obj_path):
        print(f"ERROR: OBJ not found: {obj_path}")
        return None

    name = os.path.splitext(os.path.basename(obj_path))[0]

    # Parse OBJ – vertices, inline colours, and faces all in one pass
    vertices, colors_inline, faces = _parse_obj(obj_path)

    if not vertices:
        print("ERROR: no vertices parsed from OBJ")
        return None

    # Build Blender mesh (vertex i == OBJ line i)
    obj = _build_blender_mesh(name, vertices, faces)

    # ── Choose colour source ───────────────────────────────────────────────────
    colors_list = colors_inline   # preferred: parsed in the same order

    if not colors_list and color_json_path and os.path.exists(color_json_path):
        # JSON was built by Open3D or manual parse – same OBJ order, safe to use
        try:
            with open(color_json_path) as f:
                colors_list = json.load(f).get('colors', [])
            print(f"  Loaded {len(colors_list):,} colours from JSON cache")
        except Exception as e:
            print(f"  ⚠ JSON load failed: {e}")

    if colors_list:
        _apply_vertex_colors(obj, colors_list)
        _setup_vertex_color_material(obj)
    else:
        print("  ⚠ No colour data – object will appear grey")

    return obj


def _apply_texture_image(obj, texture_path):
    try:
        image = bpy.data.images.load(texture_path)
        mat = obj.data.materials[0] if obj.data.materials \
              else bpy.data.materials.new(name=f"{obj.name}_Tex")
        if not obj.data.materials:
            obj.data.materials.append(mat)
        mat.use_nodes = True
        mat.node_tree.nodes.clear()
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        tex  = nodes.new('ShaderNodeTexImage');      tex.image = image
        bsdf = nodes.new('ShaderNodeBsdfPrincipled')
        out  = nodes.new('ShaderNodeOutputMaterial')
        links.new(tex.outputs['Color'],  bsdf.inputs['Base Color'])
        links.new(bsdf.outputs['BSDF'],  out.inputs['Surface'])
        print(f"  ✓ Texture image applied: {os.path.basename(texture_path)}")
    except Exception as e:
        print(f"  ⚠ Texture apply failed: {e}")


# ==============================================================================
# Scale + centre  (pure numpy – no operators, works reliably in script context)
# ==============================================================================
def scale_and_center(obj, factor):
    """
    1. Bake the OBJ importer's matrix_world into vertex coords (handles any
       rotation/scale the importer may have set, e.g. Y-up → Z-up).
    2. Multiply every vertex coordinate by `factor`  (mm → m for factor=0.005).
    3. Shift all vertices so the centroid is at (0,0,0).
    4. Reset obj.matrix_world to identity.

    No Blender operators are used, so this is guaranteed to work from a
    background script regardless of viewport/context state.
    """
    if obj is None:
        return

    from mathutils import Matrix

    mesh = obj.data
    n    = len(mesh.vertices)

    # ── Read local vertex coords ───────────────────────────────────────────────
    flat = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get('co', flat)
    coords = flat.reshape(n, 3)   # (N, 3) in local space

    # ── Bake current object transform (rotation from Y-up import, etc.) ───────
    mat = np.array(obj.matrix_world, dtype=np.float64)  # 4×4
    ones = np.ones((n, 1), dtype=np.float64)
    coords_h = np.hstack([coords, ones])                # (N, 4) homogeneous
    coords = (mat @ coords_h.T).T[:, :3]               # world-space (N, 3)

    # ── Scale ─────────────────────────────────────────────────────────────────
    coords *= factor

    # ── Centre ────────────────────────────────────────────────────────────────
    centroid = coords.mean(axis=0)
    coords  -= centroid

    # ── Write back ────────────────────────────────────────────────────────────
    mesh.vertices.foreach_set('co', coords.flatten())
    mesh.update()

    # ── Reset object transform to identity ────────────────────────────────────
    obj.matrix_world = Matrix.Identity(4)

    vmin = coords.min(axis=0)
    vmax = coords.max(axis=0)
    print(f"✓ '{obj.name}'  scaled × {factor} and centred at origin")
    print(f"   scale={tuple(obj.scale)}   location={tuple(obj.location)}")
    print(f"   vertex range  X:[{vmin[0]:.3f}, {vmax[0]:.3f}]  "
          f"Y:[{vmin[1]:.3f}, {vmax[1]:.3f}]  Z:[{vmin[2]:.3f}, {vmax[2]:.3f}]")


# ==============================================================================
# Viewport: Material Preview with flat lighting (matches MeshLab)
# ==============================================================================
def set_viewport_material_preview():
    try:
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.type            = 'MATERIAL'
                        space.shading.use_scene_lights = False
                        space.shading.use_scene_world  = False
                        print("✓ Viewport → Material Preview (flat/unlit)")
                        return
    except Exception as e:
        print(f"Note: viewport shading unchanged: {e}")


# ==============================================================================
# Clear scene
# ==============================================================================
def clear_scene():
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.data.objects:
        if obj.type not in ('CAMERA', 'LIGHT'):
            obj.select_set(True)
    if bpy.context.selected_objects:
        bpy.ops.object.delete()
    print("✓ Scene cleared")


# ==============================================================================
# MAIN
# ==============================================================================
print("\n" + "="*70)
print("BLENDER SCAN VIEWER – starting")
print("="*70)

clear_scene()

config = load_config_from_line(LINE_NUMBER)
if config is None:
    raise RuntimeError(f"Could not load config for line {LINE_NUMBER}")

print(f"Config: {config}")
print(f"OBJ   : {config.obj_file}")

if not os.path.exists(config.obj_file):
    raise FileNotFoundError(f"OBJ file not found: {config.obj_file}")

# Step 1 – cache vertex colours (no-op if JSON already exists)
extract_vertex_colors(config.obj_file, config.original_colors)

# Step 2 – import OBJ and apply colours
scan_obj = load_obj_with_colors(config.obj_file, color_json_path=config.original_colors)

if scan_obj is None:
    raise RuntimeError("OBJ import failed")

scan_obj.hide_viewport = False
scan_obj.hide_render   = False

# Step 3 – scale (mm → m) and centre at world origin (single numpy pass, no operators)
scale_and_center(scan_obj, SCALE_FACTOR)

# Step 5 – configure viewport
set_viewport_material_preview()

print("\n" + "="*70)
print(f"DONE  |  object: '{scan_obj.name}'")
print(f"      |  vertices : {len(scan_obj.data.vertices)}")
print(f"      |  scale    : {tuple(scan_obj.scale)}")
print(f"      |  location : {tuple(scan_obj.location)}")
print("="*70)
print("Press Z → Material Preview to see vertex colours.")
