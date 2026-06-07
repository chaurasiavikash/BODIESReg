"""
Unified pipeline runner for FastReg.

Supports two modes:
- 'auto': Automatic pose estimation using projections (mediapoint)
- 'manual': Manual pose editing via GUI

Usage:
    from pipeline_runner import run_pipeline

    run_pipeline(
        mode='auto',           # or 'manual'
        verbose=True,          # Show intermediate steps
        config=config_obj,     # Config object
        num_iterations=3000,   # Registration iterations
        downsampling=None      # Point cloud downsampling
    )
"""

import os
import sys
import torch
import trimesh
import numpy as np

# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *


def run_pipeline(mode='auto', verbose=False, config=None, num_iterations=3000, downsampling=None):
    """
    Unified pipeline runner.

    Args:
        mode (str): 'auto' for projection-based pose estimation, 'manual' for GUI editing
        verbose (bool): Print progress statements
        config (Config): Configuration object with paths and model settings
        num_iterations (int): Number of optimization iterations
        downsampling (int or None): Target point count for downsampling (None = no downsampling)
    """
    if config is None:
        raise ValueError("config object required")

    if mode not in ('auto', 'manual'):
        raise ValueError(f"mode must be 'auto' or 'manual', got '{mode}'")

    # ─── Step 1: Load model and parameters ──────────────────────────────────
    if verbose:
        print("################################")
        print('Step 1. Loading body model and parameters')
        print("################################")

    bm, faces = load_body_model(config)
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)

    if verbose:
        print("Template prepared")

    # Handle downsampling
    if downsampling is not None:
        downsample_mesh(config.obj_file, downsampling, config.downsampled_file)
        config.obj_file = config.downsampled_file

    # ─── Step 2: Align input mesh to template ───────────────────────────────
    if verbose:
        print("################################")
        print('Step 2. Aligning input mesh to template mesh')
        print("################################")

    aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = \
        load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

    smpl_vertices = smpl_vertices0

    # ─── Step 3-5: Pose estimation (mode-specific) ──────────────────────────
    if mode == 'auto':
        _run_auto_pose_estimation(
            verbose, config, transformed_mesh, original_faces,
            aligned_input_vertices, body_params, bm, faces,
            smpl_vertices0
        )
        optimized_params = body_params  # Will be set in the function
    else:  # mode == 'manual'
        optimized_params, transformation_UI = _run_manual_pose_editing(
            verbose, config, transformed_mesh, aligned_input_vertices,
            smpl_vertices0, body_params, bm, faces
        )
        transformation = transformation_UI if transformation_UI else transformation

    # ─── Step 6: Optimize full body parameters ──────────────────────────────
    if verbose:
        print("################################")
        print('Step 6. Optimizing full body parameters')
        print("################################")

    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        num_iterations=num_iterations,
        learning_rate=0.005
    )

    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    if verbose:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

    # ─── Step 7: Establish correspondence ───────────────────────────────────
    if verbose:
        print("################################")
        print('Step 7. Establishing correspondence between meshes')
        print("################################")

    dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    correspondence = spatial_filter_correspondence(
        smpl_vertices,
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    target_vertices = dense_aligned_input_vertices[correspondence]

    # ─── Step 8: Fine-tune with correspondence ──────────────────────────────
    if verbose:
        print("################################")
        print('Step 8. Fine-tuning with correspondence')
        print("################################")

    optimized_params = finetune_optimized_body_parameters(
        target_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        num_iterations=1000,
        learning_rate=0.005
    )

    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    # Save parameters
    if verbose:
        print(f'Saving parameters to {config.parameter_file}')
    torch.save(optimized_params, config.parameter_file)

    if verbose:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,
                                        shift_distance=0, verbose=verbose)

    # ─── Step 9: Evaluate and save ──────────────────────────────────────────
    if verbose:
        print("################################")
        print('Step 9. Evaluating correspondence quality')
        print("################################")

    correspondence = spatial_filter_correspondence(
        smpl_vertices,
        dense_aligned_input_vertices,
        scale_factor=50.0
    )

    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(
        bm, optimized_params, smpl_vertices, aligned_input_vertices,
        original_target_vertices, correspondence, transformation, config,
        transformation_UI=False, verbose=verbose
    )

    if verbose:
        print("Correspondence saved")

    visualize_correspondence_quality(
        smpl_vertices,
        dense_aligned_input_vertices,
        correspondence,
        output_path=config.error_file,
        verbose=verbose
    )

    if verbose:
        print("Pipeline completed successfully")

    return optimized_params, correspondence


def _run_auto_pose_estimation(verbose, config, transformed_mesh, original_faces,
                               aligned_input_vertices, body_params, bm, faces,
                               smpl_vertices0):
    """
    Auto mode: Use projection-based pose estimation.
    """
    if verbose:
        print("################################")
        print('Step 3. Creating mesh projections')
        print("################################")

    projection_info = create_mesh_projections(
        transformed_mesh,
        original_faces,
        output_dir=config.object_dir,
        resolution=1200,
        add_calibration=True
    )

    if verbose:
        print("################################")
        print('Step 4. Estimating pose from projections')
        print("################################")

    smpl_landmarks = estimate_pose_from_point_cloud(
        config,
        aligned_input_vertices,
        projection_info,
        verbose=verbose
    )

    if verbose:
        print("################################")
        print('Step 5. Optimizing pose to landmarks')
        print("################################")

    optimized_params = optimize_pose_to_landmarks(
        smpl_landmarks,
        body_params,
        bm,
        ['root_orient'],
        num_iterations=500,
        learning_rate=0.01
    )

    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
        optimized_params,
        config,
        device=comp_device
    )

    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )

    return optimized_params


def _run_manual_pose_editing(verbose, config, transformed_mesh, aligned_input_vertices,
                              smpl_vertices0, body_params, bm, faces):
    """
    Manual mode: Use GUI for vertex and joint selection.
    """
    if verbose:
        print("################################")
        print('Step 3. Manual alignment with GUI')
        print("################################")

    aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0)
    aligned_input_vertices, transformation_UI = aligner.run()

    transformed_mesh, aligned_input_vertices = apply_transformation_to_mesh_UI(
        config, transformed_mesh, transformation_UI, target_count=10000
    )
    save_vertices_numpy(aligned_input_vertices, config.aligned_vertices)

    if verbose:
        print("################################")
        print('Step 4. Manual pose editing')
        print("################################")

    body_output = bm(**body_params)
    smpl_landmarks = create_smpl_dictionary(body_output)

    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices=aligned_input_vertices,
        smpl_landmarks=smpl_landmarks
    )

    if verbose:
        print("Edited joint positions:")
        for idx, point in edited_landmarks['points'].items():
            print(f"  Joint {idx}: {point}")

    if verbose:
        print("################################")
        print('Step 5. Optimizing with edited landmarks')
        print("################################")

    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        edited_landmarks,
        body_params,
        config,
        device=comp_device
    )

    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )

    return optimized_params, transformation_UI
