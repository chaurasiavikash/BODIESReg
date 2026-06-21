"""
FastReg Pipeline - Auto Mode

Automatic mesh registration with projection-based pose estimation.

Configure settings below, then run:
    python scripts/main.py
"""

import os
import sys

# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils_python.utils_main import *
  
# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Body model type
MODEL_NAME = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "s03_Kick_17_person0_frame0.obj"  # Example OBJ file name (without path)
GENDER = "neutral"
MODE = "auto"  # 'auto' for automatic registration, 'manual' for step-by-step control
# Pipeline settings
VERBOSE =  True  # Show intermediate steps
NUM_ITERATIONS = 200  # Step 6 total registration iterations
NUM_ADAM_ITERATIONS = 100  # Remaining Step 6 iterations use LBFGS
FINE_TUNE_ITERATIONS = 100  # Step 8 correspondence fine-tuning iterations

DOWNSAMPLING = None  # Point count (None = no downsampling)
CUSTOM_PARAMETERS =  "./results/s03_Kick_17_person0_frame0/parameters.pt"  # Set to True to run custom pose creation instead of full pipeline
CUSTOM_TRANSFORMATION = "./results/s03_Kick_17_person0_frame0/transformation.json"  # Set to True to run custom transformation instead of full pipeline
CUSTOM_TRANSFORMATION_UI = None  # "./results/s03_Kick_17_person0_frame0/transformation_UI.json"  # Set to True to run custom transformation UI instead of full pipeline
 
config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 
def main():
    # Load config
  
     
    # Run pipeline in manual mode
    run_pipeline(
        mode=MODE,
        verbose=VERBOSE,
        config=config,
        num_iterations=NUM_ITERATIONS,
        adam_iterations=NUM_ADAM_ITERATIONS,
        lbfgs_iterations=max(0, NUM_ITERATIONS - NUM_ADAM_ITERATIONS),
        fine_tune_iterations=FINE_TUNE_ITERATIONS,
        custom_parameters=CUSTOM_PARAMETERS,
        custom_transformation=CUSTOM_TRANSFORMATION,
        custom_transformation_UI=CUSTOM_TRANSFORMATION_UI
    )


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
import numpy as np

# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from utils_python.utils_main import *
from utils_python.utils_aligner import cleanup_gui_resources, run_vertex_aligner_subprocess
from utils_python.utils_pose_correction import (
    estimate_pose_and_update_body_params_LBFGS,
    run_with_memory_cleanup,
)
from utils_python.utils_pose_editor import create_smpl_dictionary, edit_smpl_joints
from utils_python.utils_vertex_selection import CorrespondenceSelector


def run_pipeline(mode='auto', verbose=False, config=None, num_iterations=3000, downsampling=None,
                 runtime_config=None, optimization_config=None, adam_iterations=None,
                 lbfgs_iterations=None, fine_tune_iterations=None, custom_parameters=None, custom_transformation=None, custom_transformation_UI=None):
    """
    Unified pipeline runner.

    Args:
        mode (str): 'auto' for projection-based pose estimation, 'manual' for GUI editing
        verbose (bool): Print progress statements
        config (Config): Configuration object with paths and model settings
        num_iterations (int): Number of optimization iterations
        downsampling (int or None): Target point count for downsampling (None = no downsampling)
        runtime_config (RuntimeConfig or None): Hardware-aware runtime settings
        optimization_config (OptimizationConfig or None): Opt-in optimizer/performance settings
        adam_iterations (int or None): Number of Adam iterations in Step 6
        lbfgs_iterations (int or None): Number of LBFGS iterations in Step 6
        fine_tune_iterations (int or None): Step 8 iteration override
        custom_transformation (any or None): Custom transformation parameters to apply before optimization (for testing/debugging)
        custom_transformation_UI (any or None): Custom UI transformation parameters to apply before optimization (for testing/debugging)
    """
    if config is None:
        raise ValueError("config object required")

    if mode not in ('auto', 'manual'):
        raise ValueError(f"mode must be 'auto' or 'manual', got '{mode}'")

    if runtime_config is None:
        runtime_config = make_runtime_config()
        apply_runtime_thread_settings(runtime_config)
    if optimization_config is None:
        optimization_config = make_optimization_config()
    if adam_iterations is not None:
        optimization_config.adam_iterations = adam_iterations
    if lbfgs_iterations is not None:
        optimization_config.lbfgs_iterations = lbfgs_iterations

    active_downsampling = runtime_config.downsampling if downsampling is None else downsampling
    active_fine_tune_iterations = (
        optimization_config.fine_tune_iterations
        if fine_tune_iterations is None
        else fine_tune_iterations
    )
    show_debug_plots = os.getenv("FASTREG_SHOW_DEBUG_PLOTS", "0") == "1"

    if verbose:
        print_runtime_config(runtime_config)
        print_optimization_config(optimization_config)

    # ─── Step 1: Load model and parameters ──────────────────────────────────

    print("################################")
    print('Step 1. Loading body model and parameters')
    print("################################")

    bm, faces = load_body_model(config)
    if custom_parameters is not None:
        print(f"Loading custom parameters from {custom_parameters}")
        body_params = load_body_parameters_pt(custom_parameters, comp_device)
        body_output = bm(**body_params)
        smpl_vertices  = body_output.v[0].cpu().numpy()
    else:    
        body_params, smpl_vertices = load_amass_parameters(config, bm)

    print("Template prepared")

    # ─── Step 2: Align input mesh to template ───────────────────────────────
    print("################################")
    print('Step 2. Aligning input mesh to template mesh')
    print("################################")
    

    if custom_transformation is not None or custom_transformation_UI is not None:
        print("Applying custom transformation to input mesh")
        transformation = load_transformation_json(custom_transformation)
        transformation_UI = load_transformation_json(custom_transformation_UI)
        aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = load_and_apply_transformation(config, smpl_vertices, transformation, transformation_UI, target_count=active_downsampling or 10000)
    else:
        aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation =  load_align_and_transform_mesh_with_mass_preservation(
            config,
            smpl_vertices,
            target_count=active_downsampling or 10000
        )
        transformation_UI = False
 
   
    visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)
    manual_correspondences = None

    # ─── Step 3-5: Pose estimation (mode-specific) ──────────────────────────
    if mode == 'auto':
        optimized_params = _run_auto_pose_estimation(
            verbose, config, transformed_mesh, original_faces,
            aligned_input_vertices, body_params, bm, faces,
            smpl_vertices
        )
    elif mode == 'manual':
        optimized_params, transformation_UI, transformed_mesh, aligned_input_vertices = _run_manual_pose_editing(
            verbose, config, transformed_mesh, aligned_input_vertices,
            smpl_vertices, body_params, bm, faces,
            target_count=active_downsampling or 10000
        )
        body_output = bm(**optimized_params)
        optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['red'])
        smpl_vertices = open3d_mesh_vertices(optimized_mesh)

        if verbose and show_debug_plots:
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)
        print("################################")
        print('Step 5. Establishing manual correspondence groups')
        print("################################")

        selector = CorrespondenceSelector(aligned_input_vertices, smpl_vertices)
        manual_correspondences = selector.run()
        cleanup_gui_resources("correspondence selector", sleep_seconds=0.2)
    else:
        raise ValueError(f"Invalid mode '{mode}'")
    # ─── Step 6: Optimize full body parameters ──────────────────────────────
    print("################################")
    print('Step 6. Optimizing full body parameters')
    print("################################")

    optimize_kwargs = {}
    if mode == 'manual':
        optimize_kwargs = {
            'segmentation_indices': None,
            'register': 'full',
            'correspondences': manual_correspondences,
            'param_weights': config.param_weights,
        }

    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        num_iterations=num_iterations,
        learning_rate=0.005,
        runtime_config=runtime_config,
        optimization_config=optimization_config,
        **optimize_kwargs
    )

    body_output = bm(**optimized_params)
    optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['red'])
    smpl_vertices = open3d_mesh_vertices(optimized_mesh)

    if verbose and show_debug_plots:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

    # ─── Step 7: Establish correspondence ───────────────────────────────────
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
    print("################################")
    print(f'Step 8. Fine-tuning with correspondence ({active_fine_tune_iterations} iterations)')
    print("################################")

    optimized_params = finetune_optimized_body_parameters(
        target_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        num_iterations=active_fine_tune_iterations,
        learning_rate=0.005,
        optimization_config=optimization_config
    )

    body_output = bm(**optimized_params)
    optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['red'])
    smpl_vertices = open3d_mesh_vertices(optimized_mesh)

    # Save parameters
    print(f'Saving parameters to {config.parameter_file}')
    torch.save(optimized_params, config.parameter_file)

    if verbose and show_debug_plots:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,
                                        shift_distance=0, verbose=verbose)

    # ─── Step 9: Evaluate and save ──────────────────────────────────────────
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
        transformation_UI=transformation_UI, verbose=verbose
    )

    print("Correspondence saved")

    visualize_correspondence_quality(
        smpl_vertices,
        dense_aligned_input_vertices,
        correspondence,
        output_path=config.error_file,
        verbose=verbose
    )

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

    return optimized_params


def _run_manual_pose_editing(verbose, config, transformed_mesh, aligned_input_vertices,
                              smpl_vertices0, body_params, bm, faces, target_count=10000):
    """
    Manual mode: Use GUI for vertex and joint selection.
    """
    if verbose:
        print("################################")
        print('Step 3. Manual alignment with GUI')
        print("################################")

    aligned_input_vertices, transformation_UI = run_vertex_aligner_subprocess(
        aligned_input_vertices,
        smpl_vertices0
    )
    cleanup_gui_resources("vertex aligner", sleep_seconds=0.2)

    if transformation_UI:
        transformed_mesh, aligned_input_vertices = apply_transformation_to_mesh_UI(
            config, transformed_mesh, transformation_UI, target_count=target_count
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
    cleanup_gui_resources("pose editor", sleep_seconds=0.2)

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

    return optimized_params, transformation_UI, transformed_mesh, aligned_input_vertices




if __name__ == "__main__":
    main()
