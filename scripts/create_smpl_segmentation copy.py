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
faces_list  = faces.tolist() if hasattr(faces, 'tolist') else list(faces)
print(f"✓ SMPL mesh loaded: {len(vertices)} vertices, {len(faces_list)} faces")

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

# ── Clear scene (keep lights cameras /) ───────────────────────────────
bpy.ops.object.select_all(action='DESELECT')
for obj in bpy.data.objects:
    if obj.type not in ['CAMERA', 'LIGHT']:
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
obj.location = (0.0, 0.0, 0.0)

print("✓ SMPL segmentation mesh created and displayed in Blender")
print(f"  Origin set to geometry centre, then moved to world origin (0,0,0)")
