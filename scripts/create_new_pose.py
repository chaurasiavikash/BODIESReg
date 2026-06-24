# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
BODIESReg custom pose creator.

Loads a default body model, opens the joint editor, optimizes SMPL parameters to
the edited joints, and saves the resulting parameters and mesh.

Run:
    python scripts/create_new_pose.py
"""

import os
import sys

import open3d as o3d
import torch


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils_python.utils_aligner import cleanup_gui_resources
from utils_python.utils_config import Config
from utils_python.utils_mesh import colors, make_o3d_triangle_mesh, open3d_mesh_vertices
from utils_python.utils_model import load_amass_parameters, load_body_model
from utils_python.utils_runtime import comp_device
from utils_python.utils_visualization import visualize_two_point_clouds_plain
from utils_python.utils_pose_correction import (
    estimate_pose_and_update_body_params_LBFGS,
    run_with_memory_cleanup,
)
from utils_python.utils_pose_editor import create_smpl_dictionary, edit_smpl_joints


# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

MODEL_NAME = 'smpl'  # Options: 'smpl', 'smplx', 'smplh'
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "s04_HoldingHands_3_person1_frame0.obj"
GENDER = "neutral"

SAVE_NAME = "custom_pose"


def run_custom_pose_creator(config, save_name=SAVE_NAME):
    """Open joint editor, fit SMPL to edited joints, and save custom pose assets."""
    print("################################")
    print("Step 1. Loading body model and default parameters")
    print("################################")

    bm, faces = load_body_model(config)
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)

    print("################################")
    print("Step 2. Editing joints")
    print("################################")

    body_output = bm(**body_params)
    smpl_landmarks = create_smpl_dictionary(body_output)

    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices=smpl_vertices0,
        smpl_landmarks=smpl_landmarks,
    )
    cleanup_gui_resources("pose editor", sleep_seconds=0.2)

    print("Edited joint positions:")
    for idx, point in edited_landmarks['points'].items():
        print(f"  Joint {idx}: {point}")

    print("################################")
    print("Step 3. Optimizing custom pose")
    print("################################")

    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        edited_landmarks,
        body_params,
        config,
        device=comp_device,
    )

    body_output = bm(**optimized_params)
    custom_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['red'])
    custom_vertices = open3d_mesh_vertices(custom_mesh)

    params_path = os.path.join(config.object_dir, f"{save_name}_params.pt")
    mesh_path = os.path.join(config.object_dir, f"{save_name}.obj")

    torch.save(optimized_params, params_path)
    o3d.io.write_triangle_mesh(mesh_path, custom_mesh)

    print(f"Saved custom pose parameters: {params_path}")
    print(f"Saved custom pose mesh: {mesh_path}")

    visualize_two_point_clouds_plain(smpl_vertices0, custom_vertices)

    return optimized_params, custom_vertices


def main():
    """Build Config from this script and run custom pose creation."""
    config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME,
    )
    run_custom_pose_creator(config)


if __name__ == "__main__":
    main()
