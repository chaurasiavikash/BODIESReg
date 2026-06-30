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

# Pipeline settings
VERBOSE = True  # Show intermediate steps
NUM_ITERATIONS = 1# Registration iterations
DOWNSAMPLING = None  # Point count (None = no downsampling)
 
config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 
def main():
    """Load saved registration outputs and visualize mesh/joint alignment checks."""
    # Load model
    bm, faces = load_body_model(config)
    

    # There are two versions of the registered mesh, one is in the smpl coordinate system and other one is in the original coordinate system. 
    
    # we first load the quantities in the smpl coordinate system, and then we will transform them to the original coordinate system using the transformation obtained from the UI.
    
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
    # now creating smpl mesh by feeding the registered smpl parameters to the smpl model.
     
    body_output = bm(**smpl_parameters)

    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    smpl_vertices = body_mesh.vertices
   
     
    ## now load the aligned input mesh in the smpl coordinate system and compare the registered smpl_version with the aligned input mesh in the smpl coordinate system. 
    aligned_input_vertices = np.load(config.aligned_vertices)

 
    print("################################")
    visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices)


    # next we want to verify the entities in the original coordinate system. For that we do two comparisons
    #. 1. we compare the original mesh with the saved original registered vertices
    #. 2. We want to verify the transformation which maps the smpl to original frame. For that, we will load the transformation, then apply it to the smpl_vertices
    #  and compare that with the orignam registered vertices (saved in the original frame) 

    # 1. compare the orignal mesh with the saved original registered vertices. Sinc ethe orignal mesh is too dense, we will load it and then extract only the low resolution 
    # original mesh by using correspondence indices that are also saved. 


    ##-- loading the original mesh

    _, original_vertices, _, _ = load_o3d_mesh_vertices_safe(config.obj_file)

    correspondence_indices = np.load(config.correspondence_original_smpl)
    original_registered_vertices = original_vertices[correspondence_indices]  # equivalent to np.load(config.registered_vertices) this is the original low resolution vertices

    original_registered_vertices2 = np.load(config.registered_vertices)  # this is the original low resolution vertices    
 
    # import json 
    # with open(config.transformation_path, 'r') as f:
    #     transformation = json.load(f)
    # smpl_transformed_vertices= apply_inverse_transformation(aligned_input_vertices, transformation,transform_UI= False)

  
    smpl_transformed_vertices = np.load(config.transformed_smpl_vertices)  ## this is the transformed smpl vertices in the original space. We will compare this with the original registered vertices in the original space to verify that they are aligned.

    visualize_two_point_clouds_stable(original_registered_vertices,smpl_transformed_vertices)
    
    ## load joints as well

    ## visualize original registered vertices and original joints 


    ## first visualize the smpl vertrices and joints in the smpl coordiantes 
    with open(config.joints_smpl_path, 'r') as f:
        joints_smpl = json.load(f)

    visualize_joints_and_point_cloud(
        smpl_vertices, joints_smpl, "SMPL vertices and SMPL joints in SMPL frame"
    )

    with open(config.joints_original_path, 'r') as f:
        joints_original = json.load(f)

    visualize_joints_and_point_cloud(
        original_registered_vertices, joints_original,
        "Original registered vertices and original joints"
    )

    # now visualize smpl_transformed vertices and original joints in the original space to verify that they are aligned.
    visualize_joints_and_point_cloud(
        smpl_transformed_vertices, joints_original,
        "SMPL transformed vertices and original joints"
    )

if __name__ == "__main__":
    main()
