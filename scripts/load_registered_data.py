# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Load and visualize saved BODIESReg outputs.

Use this script to inspect registered vertices, SMPL vertices, and saved joints in SMPL and original scan frames.
"""

import os
import sys
import json
import time

# Add project root to path for imports when running as:
#     python scripts/load_registered_data.py
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Debug/visualization script: keep CPU to avoid MPS placeholder-storage issues.
os.environ.setdefault("BODIESREG_DEVICE", "cpu")
os.environ.setdefault("BODIESREG_DISABLE_MPS", "1")

import numpy as np
import trimesh

from utils_python.utils_config import Config
from utils_python.utils_mesh import c2c, colors, load_o3d_mesh_vertices_safe
from utils_python.utils_model import (
    load_body_model,
    load_body_parameters_pt,
    verify_body_parameters_match_model,
)
from utils_python.utils_runtime import comp_device
from utils_python.utils_visualization import (
    visualize_joints_and_point_cloud,
    visualize_two_point_clouds_stable,
)


# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Body model type
MODEL_NAME = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "colored_data.obj"  # Example OBJ file name (without path)
GENDER = "neutral"
SEGMENTATION_JSON   = './support_data/json_files/smpl_vert_segmentation.json'

# Visualization toggles.
SHOW_POINT_CLOUD_COMPARISONS = True
SHOW_JOINT_OVERLAYS = True

config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 
def main():
    """Load saved registration outputs and visualize mesh/joint alignment checks."""
    bm, faces = load_body_model(config)
    
    # Frame convention:
    # Registration is optimized in the SMPL frame. In that frame, the saved
    # aligned scan vertices and the recreated SMPL vertices can be compared
    # directly.
    smpl_parameters = load_body_parameters_pt(config.parameter_file, comp_device)
    
    print("################################")
    print("smpl parameters loaded from ", config.parameter_file)
    print("################################")
    verify_body_parameters_match_model(
        smpl_parameters,
        bm,
        config.model_name,
        config.parameter_file,
    )
    # Recreate registered SMPL mesh from saved parameters.
    body_output = bm(**smpl_parameters)

    faces = c2c(bm.f)
    
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    smpl_vertices = body_mesh.vertices
   
     
    # Compare aligned scan vertices with registered SMPL vertices in SMPL frame.
    aligned_input_vertices = np.load(config.aligned_vertices)

 
    if SHOW_POINT_CLOUD_COMPARISONS:
        print("################################")
        visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices)


    # Original-frame outputs:
    # 1. transformed_smpl_vertices.npy contains the complete registered SMPL
    #    mesh after applying the inverse original-to-SMPL transformation.
    # 2. registered_vertices_original_frame.npy is equivalent to
    #    original_vertices[correspondence]. Since correspondence indices may be
    #    non-unique, this matched scan subset can repeat or miss input points.
    #
    # Use transformed_smpl_vertices.npy when you need the intact registered
    # SMPL-family body in the original scan coordinate system.
    _, original_vertices, _, _ = load_o3d_mesh_vertices_safe(config.obj_file)

    correspondence_indices = np.load(config.correspondence_original_smpl)
    original_registered_vertices = original_vertices[correspondence_indices]

    # Compare transformed SMPL vertices with matched scan vertices in original frame.
    smpl_transformed_vertices = np.load(config.transformed_smpl_vertices)

    if SHOW_POINT_CLOUD_COMPARISONS:
        visualize_two_point_clouds_stable(original_registered_vertices, smpl_transformed_vertices)
    
    # Joint files:
    # joints_smpl.json stores registered joints in the SMPL frame.
    # joints_original.json stores those same joints after inverse
    # transformation into the original scan frame.
    with open(config.joints_smpl_path, 'r') as f:
        joints_smpl = json.load(f)

    with open(config.joints_original_path, 'r') as f:
        joints_original = json.load(f)

    if SHOW_JOINT_OVERLAYS:
        visualize_joints_and_point_cloud(
            smpl_vertices, joints_smpl, "SMPL vertices and SMPL joints in SMPL frame"
        )
        visualize_joints_and_point_cloud(
            original_registered_vertices, joints_original,
            "Matched scan vertices and original-frame joints"
        )
        visualize_joints_and_point_cloud(
            smpl_transformed_vertices, joints_original,
            "Transformed SMPL vertices and original-frame joints"
        )

if __name__ == "__main__":
    main()
