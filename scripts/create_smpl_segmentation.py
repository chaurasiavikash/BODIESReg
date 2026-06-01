import bpy
import numpy as np
import json
import os
import os.path as osp
import sys

import torch
import trimesh

sys.path.append('/home/vikash/Documents/FastReg')
from utils_python.body_model import BodyModel

# ── ───────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/FastReg/input/MRI_data'
OUTPUT_DIR          = '/home/vikash/Documents/FastReg/results/MRI_data'
GENDER              = 'male'
MODEL_NAME          = 'smplh'
SUPPORT_DIR         = '/home/vikash/Documents/FastReg/support_data'
SEGMENTATION_JSON   = osp.join(SUPPORT_DIR, 'json_files/smpl_vert_segmentation.json')
SEGMENTATION_COLORS = osp.join(SUPPORT_DIR, 'json_files/smpl_part_colors.json')
AMASS_NPZ           = osp.join(SUPPORT_DIR, 'pretrained_models/dmpl_sample.npz')

comp_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Copied from utils_main (no heavy imports needed) ──────────────────────────

def c2c(tensor):
    if isinstance(tensor, np.ndarray):
        return tensor
    return tensor.detach().cpu().numpy()


def load_body_model(gender, model_name, num_betas=16, num_dmpls=16):
    bm_fname = osp.join(SUPPORT_DIR, f'body_models/{model_name}/{gender}/model.npz')
    if model_name == 'smplx':
        bm = BodyModel(bm_fname=bm_fname, num_betas=num_betas,
                       num_dmpls=None, dmpl_fname=None).to(comp_device)
    else:
        dmpl_fname = osp.join(SUPPORT_DIR, f'body_models/dmpls/{gender}/model.npz')
        bm = BodyModel(bm_fname=bm_fname, num_betas=num_betas,
                       num_dmpls=num_dmpls, dmpl_fname=dmpl_fname).to(comp_device)
    faces = c2c(bm.f)
    return bm, faces


def load_amass_parameters(bm, model_name='smplh', num_betas=16, num_dmpls=16):
    bdata = np.load(AMASS_NPZ)
    body_params = {
        'root_orient': torch.Tensor(bdata['poses'][0:1, :3]).to(comp_device),
        'pose_body':   torch.Tensor(bdata['poses'][0:1, 3:66]).to(comp_device),
        'pose_hand':   torch.Tensor(bdata['poses'][0:1, 66:]).to(comp_device),
        'trans':       torch.Tensor(bdata['trans'][0:1]).to(comp_device),
        'betas':       torch.Tensor(bdata['betas'][:num_betas]).unsqueeze(0).to(comp_device),
    }
    if model_name != 'smplx' and 'dmpls' in bdata:
        body_params['dmpls'] = torch.Tensor(
            bdata['dmpls'][0:1, :num_dmpls]).to(comp_device)
    return body_params

# ── Load SMPL mesh ───────────────────────────────
bm, faces = load_body_model(GENDER, MODEL_NAME)
body_params = load_amass_parameters(bm, MODEL_NAME)
body_output = bm(**body_params)
vertices    = c2c(body_output.v[0])          # (N, 3)
joints      = c2c(body_output.Jtr[0])        # (J, 3)  ← joint world positions
faces_list  = faces.tolist() if hasattr(faces, 'tolist') else list(faces)
print(f"✓ SMPL mesh loaded: {len(vertices)} vertices, {len(faces_list)} faces")
print(f"  body_output.Jtr[0] shape: {joints.shape}  → {joints.shape[0]} joints available")
print(f"  KINEMATIC_TREE uses first 22 joints; extras (hands etc.) are ignored")

# ── Build per-vertex colour array ───────────────────────────────────────────
with open(SEGMENTATION_JSON,   'r') as f:
    segmentation = json.load(f)
with open(SEGMENTATION_COLORS, 'r') as f:
    part_colors  = json.load(f)

n_verts = len(vertices)
vertex_colors = np.full((n_verts, 3), 0.6, dtype=np.float32)   # default grey

for part_name, vert_indices in segmentation.items():
    if part_name in part_colors:
        color = part_colors[part_name]      # [R, G, B]  0-1 floats
        for vi in vert_indices:
            if vi < n_verts:
                vertex_colors[vi] = color

print(f"✓ Segmentation colours assigned to {n_verts} vertices")

# ── Clear scene (keep cameras, lights, and named objects) ─────────────
KEEP_NAMES = {'Plane'}   # object names to preserve
bpy.ops.object.select_all(action='DESELECT')
for obj in bpy.data.objects:
    if obj.type not in ['CAMERA', 'LIGHT'] and obj.name not in KEEP_NAMES:
        obj.select_set(True)
if bpy.context.selected_objects:
    bpy.ops.object.delete()

# ── Create object mesh ────────
mesh_data = bpy.data.meshes.new("SMPL_Segmented")
mesh_data.from_pydata(vertices.tolist(), [], faces_list)
mesh_data.update()

obj = bpy.data.objects.new("SMPL_Segmented", mesh_data)
bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

# ── colours Per-vertex ────────────────────────────────────
color_layer = mesh_data.vertex_colors.new(name="SegmentColors")
for loop in mesh_data.loops:
    vi = loop.vertex_index
    r, g, b = vertex_colors[vi]
    color_layer.data[loop.index].color = (r, g, b, 1.0)

# ── Material: flat Emission so colours show without scene lighting ─
mat = bpy.data.materials.new(name="SegmentMat")
mat.use_nodes = True
mat.node_tree.nodes.clear()
nodes = mat.node_tree.nodes
links = mat.node_tree.links

TRANSPARENCY = 0.7   # 0.0 = fully transparent, 1.0 = fully opaque

n_vcol  = nodes.new('ShaderNodeVertexColor');    n_vcol.layer_name = "SegmentColors"
n_gamma = nodes.new('ShaderNodeGamma');          n_gamma.inputs['Gamma'].default_value = 2.2
n_emit  = nodes.new('ShaderNodeEmission');       n_emit.inputs['Strength'].default_value = 1.0
n_trans = nodes.new('ShaderNodeBsdfTransparent')
n_mix   = nodes.new('ShaderNodeMixShader');      n_mix.inputs['Fac'].default_value = TRANSPARENCY
n_out   = nodes.new('ShaderNodeOutputMaterial')

links.new(n_vcol.outputs['Color'],    n_gamma.inputs['Color'])
links.new(n_gamma.outputs['Color'],   n_emit.inputs['Color'])
links.new(n_trans.outputs['BSDF'],    n_mix.inputs[1])   # transparent on slot 1
links.new(n_emit.outputs['Emission'], n_mix.inputs[2])   # emission on slot 2
links.new(n_mix.outputs['Shader'],    n_out.inputs['Surface'])

mat.blend_method         = 'BLEND'
mat.use_backface_culling = False
# shadow_method was removed in Blender 4.x — skip it
obj.data.materials.append(mat)

# ── Viewport: Material Preview, no lights scene ─────────────
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        for space in area.spaces:
            if space.type == 'VIEW_3D':
                space.shading.type = 'MATERIAL'
                space.shading.use_scene_lights = False
                space.shading.use_scene_world  = False

# ── Origin to geometry, then move origin to world (0,0,0) ────────────────
bpy.context.view_layer.objects.active = obj
bpy.ops.object.select_all(action='DESELECT')
obj.select_set(True)
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
# After origin_set, obj.location == geometry centroid in world space.
# Record it BEFORE zeroing so we can apply the same shift to the skeleton.
mesh_centroid  = np.array(obj.location)       # (3,) world-space centroid
obj.location   = (0.0, 0.0, 0.0)
# Shift joints by the same vector: joints_world - centroid
joints = joints - mesh_centroid
print(f"  Mesh centroid (offset applied to skeleton): {mesh_centroid.round(4)}")

print("✓ SMPL segmentation mesh created and displayed in Blender")
print(f"  Origin set to geometry centre, then moved to world origin (0,0,0)")

# ── Skeleton ─────────────────────────────────────────────────────────────────
SHOW_SKELETON = True   # set False to hide

# Same 22-joint kinematic tree (standard SMPL body joints)
# body_output.Jtr[0] has 52 joints total; we use the first 22.
# Index = child joint,  value = parent joint index  (-1 = root, no bone drawn)
KINEMATIC_TREE = [
    -1,  # 0  pelvis       (root)
     0,  # 1  left_hip
     0,  # 2  right_hip
     0,  # 3  spine1
     1,  # 4  left_knee
     2,  # 5  right_knee
     3,  # 6  spine2
     4,  # 7  left_ankle
     5,  # 8  right_ankle
     6,  # 9  spine3
     7,  # 10 left_foot
     8,  # 11 right_foot
     9,  # 12 neck
    12,  # 13 left_collar
    12,  # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
]

# Per-bone colour groups (R, G, B) in linear 0-1
BONE_COLORS = {
    "torso":     (0.20, 0.65, 1.00),   # bright sky blue
    "left_leg":  (0.25, 0.90, 0.30),   # bright green
    "right_leg": (0.00, 0.85, 0.90),   # bright cyan
    "left_arm":  (1.00, 0.25, 0.25),   # bright red
    "right_arm": (0.75, 0.30, 1.00),   # bright purple
    "head":      (1.00, 0.65, 0.00),   # bright orange
}
BONE_GROUP = {
     0: "torso",      1: "left_leg",   2: "right_leg",  3: "torso",
     4: "left_leg",   5: "right_leg",  6: "torso",      7: "left_leg",
     8: "right_leg",  9: "torso",     10: "left_leg",  11: "right_leg",
    12: "torso",     13: "left_arm",  14: "right_arm", 15: "head",
    16: "left_arm",  17: "right_arm", 18: "left_arm",  19: "right_arm",
    20: "left_arm",  21: "right_arm",
}

JOINT_SPHERE_RADIUS = 0.0175   # metres – adjust to taste
BONE_THICKNESS      = 0.006   # cylinder radius

if SHOW_SKELETON:
    skel_col = bpy.data.collections.new("SMPL_Skeleton")
    bpy.context.scene.collection.children.link(skel_col)

    # ── helper: emission material ────────────────────────────────────────────
    def make_emit_mat(name, color_rgb):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.node_tree.nodes.clear()
        nd = m.node_tree.nodes
        lk = m.node_tree.links
        emit = nd.new('ShaderNodeEmission')
        emit.inputs['Color'].default_value   = (*color_rgb, 1.0)
        emit.inputs['Strength'].default_value = 2.0
        out = nd.new('ShaderNodeOutputMaterial')
        lk.new(emit.outputs['Emission'], out.inputs['Surface'])
        return m

    # ── joint spheres ────────────────────────────────────────────────────────
    for ji in range(min(len(KINEMATIC_TREE), len(joints))):
        pos   = joints[ji].tolist()
        color = BONE_COLORS[BONE_GROUP.get(ji, "torso")]
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=JOINT_SPHERE_RADIUS, location=pos, segments=12, ring_count=8)
        sphere = bpy.context.active_object
        sphere.name = f"Joint_{ji:02d}"
        skel_col.objects.link(sphere)
        bpy.context.scene.collection.objects.unlink(sphere)
        sphere.data.materials.append(make_emit_mat(f"JointMat_{ji:02d}", color))

    # ── bones (cylinders between parent and child joints) ────────────────────
    for child_i, parent_i in enumerate(KINEMATIC_TREE):
        if parent_i == -1 or child_i >= len(joints) or parent_i >= len(joints):
            continue

        p   = np.array(joints[parent_i])
        c   = np.array(joints[child_i])
        mid = ((p + c) / 2).tolist()
        vec = c - p
        length = np.linalg.norm(vec)
        if length < 1e-6:
            continue

        color = BONE_COLORS[BONE_GROUP.get(child_i, "torso")]

        bpy.ops.mesh.primitive_cylinder_add(
            radius=BONE_THICKNESS, depth=length, location=mid, vertices=10)
        cyl = bpy.context.active_object
        cyl.name = f"Bone_{parent_i:02d}_{child_i:02d}"

        # Rotate cylinder (default Z-axis) to align with bone direction
        z_axis = np.array([0.0, 0.0, 1.0])
        unit   = vec / length
        axis   = np.cross(z_axis, unit)
        ax_len = np.linalg.norm(axis)
        if ax_len > 1e-6:
            axis  /= ax_len
            angle  = float(np.arccos(np.clip(np.dot(z_axis, unit), -1, 1)))
            cyl.rotation_mode  = 'AXIS_ANGLE'
            cyl.rotation_axis_angle = (angle, *axis.tolist())
        # else: already aligned with Z, no rotation needed

        skel_col.objects.link(cyl)
        bpy.context.scene.collection.objects.unlink(cyl)
        cyl.data.materials.append(make_emit_mat(f"BoneMat_{child_i:02d}", color))

    print(f"✓ Skeleton drawn: {len(KINEMATIC_TREE)} joints, "
          f"{sum(1 for p in KINEMATIC_TREE if p != -1)} bones")
