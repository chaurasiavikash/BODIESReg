# -*- coding: utf-8 -*-
"""
BODIESReg: 3D human scan registration using SMPL-family body models.

Author: Vikash Chaurasia

If you use this code in research, please cite the associated manuscript.
"""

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

from utils_python.utils_aligner import run_vertex_aligner_subprocess
from utils_python.utils_correspondence import spatial_filter_correspondence
from utils_python.utils_io import save_vertices_numpy
from utils_python.utils_mesh import colors, make_o3d_triangle_mesh, open3d_mesh_vertices
from utils_python.utils_model import load_amass_parameters, load_body_model, load_body_parameters_pt
from utils_python.utils_optimization import finetune_optimized_body_parameters, optimize_body_parameters
from utils_python.utils_output import smpl_to_original
from utils_python.utils_pose_correction import (
    estimate_pose_and_update_body_params_LBFGS,
    run_with_memory_cleanup,
)
from utils_python.utils_pose_detection import (
    create_mesh_projections,
    estimate_pose_from_point_cloud,
)
from utils_python.utils_gui_subprocess import (
    run_correspondence_selector_subprocess,
    run_pose_editor_subprocess,
)
from utils_python.utils_runtime import (
    apply_runtime_thread_settings,
    comp_device,
    make_optimization_config,
    make_runtime_config,
    print_optimization_config,
    print_runtime_config,
)
from utils_python.utils_transform import (
    apply_transformation_to_mesh_UI,
    load_align_and_transform_mesh_with_mass_preservation,
    load_and_apply_transformation,
    load_transformation_json,
)
from utils_python.utils_visualization import (
    visualize_two_point_clouds_plain,
    visualize_correspondence_quality,
)
from utils_python.body_model import resolve_body_model_file


_PREFLIGHT_SHARED_CACHE = set()


def _create_smpl_dictionary(body_output):
    """Build editable SMPL landmark dictionary from body-model joints."""
    num_joints = 22
    joints = body_output.Jtr[0, :num_joints].cpu().detach().numpy()
    smpl_landmarks = {
        'points': {},
        'indices': [],
        'confidences': {},
        'detection_status': {},
    }
    for index, joint in enumerate(joints):
        smpl_landmarks['points'][index] = joint
        smpl_landmarks['indices'].append(index)
        smpl_landmarks['confidences'][index] = 1
        smpl_landmarks['detection_status'][index] = 'direct'
    return smpl_landmarks


def _format_preflight_errors(errors):
    """Format configuration errors so users can fix all issues in one pass."""
    message = ["Configuration check failed. Fix these before running pipeline:"]
    message.extend(f"  - {error}" for error in errors)
    return "\n".join(message)


def _check_path_exists(errors, path, label):
    """Append a readable missing-path error without failing immediately."""
    if path is None:
        return
    if not isinstance(path, (str, os.PathLike)):
        return
    if not os.path.exists(path):
        errors.append(f"{label} not found: {path}")


def verify_pipeline_inputs(config, mode, custom_parameters=None,
                           custom_transformation=None, custom_transformation_UI=None):
    """
    Check user-facing paths and settings before heavy pipeline work.
    Shared checks are cached so batch mode does not repeat model/custom-file checks.
    """
    errors = []

    if mode not in ('auto', 'manual'):
        errors.append(f"MODE must be 'auto' or 'manual', got: {mode}")

    _check_path_exists(errors, config.input_dir, "INPUT_DIR")
    _check_path_exists(errors, config.obj_file, "input mesh")

    shared_key = (
        config.support_dir,
        config.model_name,
        config.subject_gender,
        custom_parameters,
        custom_transformation,
        custom_transformation_UI,
    )

    if shared_key not in _PREFLIGHT_SHARED_CACHE:
        if config.model_name not in ('smpl', 'smplh', 'smplx'):
            errors.append(f"MODEL_NAME must be 'smpl', 'smplh', or 'smplx', got: {config.model_name}")

        try:
            resolve_body_model_file(config.support_dir, config.model_name, config.subject_gender)
        except Exception as exc:
            errors.append(str(exc))

        if config.model_name != 'smplx':
            dmpl_path = os.path.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
            _check_path_exists(errors, dmpl_path, "DMPL model")

        if custom_parameters is None:
            _check_path_exists(errors, config.amass_npz_fname, "AMASS/default parameter file")
        else:
            _check_path_exists(errors, custom_parameters, "CUSTOM_PARAMETERS")

        if custom_transformation_UI is not None and custom_transformation is None:
            errors.append("CUSTOM_TRANSFORMATION_UI was provided but CUSTOM_TRANSFORMATION is None")

        if custom_transformation is not None:
            _check_path_exists(errors, custom_transformation, "CUSTOM_TRANSFORMATION")
            try:
                load_transformation_json(custom_transformation)
            except Exception as exc:
                errors.append(f"CUSTOM_TRANSFORMATION could not be loaded: {exc}")

        if custom_transformation_UI is not None:
            _check_path_exists(errors, custom_transformation_UI, "CUSTOM_TRANSFORMATION_UI")
            try:
                load_transformation_json(custom_transformation_UI)
            except Exception as exc:
                errors.append(f"CUSTOM_TRANSFORMATION_UI could not be loaded: {exc}")

    if errors:
        raise ValueError(_format_preflight_errors(errors))

    _PREFLIGHT_SHARED_CACHE.add(shared_key)
    print("Configuration check passed.")


def verify_body_parameters_match_model(body_params, bm, model_name, parameter_path):
    """Check saved body parameter tensor shapes before calling BodyModel."""
    expected = {
        'root_orient': (1, 3),
        'pose_body': (1, 63),
        'trans': (1, 3),
        'betas': (1, int(bm.num_betas)),
    }

    pose_hand_dim = int(getattr(bm, 'init_pose_hand', torch.zeros(1, 0)).shape[1])
    if pose_hand_dim > 0:
        expected['pose_hand'] = (1, pose_hand_dim)

    if model_name != 'smplx' and bm.num_dmpls is not None:
        expected['dmpls'] = (1, int(bm.num_dmpls))

    errors = []
    for key, shape in expected.items():
        if key not in body_params:
            errors.append(f"{parameter_path}: missing parameter '{key}', expected shape {shape}")
            continue
        value = body_params[key]
        if not torch.is_tensor(value):
            errors.append(f"{parameter_path}: parameter '{key}' is not a torch tensor")
            continue
        if tuple(value.shape) != shape:
            errors.append(
                f"{parameter_path}: parameter '{key}' has shape {tuple(value.shape)}, expected {shape}"
            )

    if errors:
        raise ValueError(_format_preflight_errors(errors))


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
        custom_transformation (str or dict or None): Saved original-to-SMPL transform, or already loaded transform.
        custom_transformation_UI (str or dict or None): Optional saved UI transform applied after custom_transformation.
    """
    if config is None:
        raise ValueError("config object required")

    if mode not in ('auto', 'manual'):
        raise ValueError(f"mode must be 'auto' or 'manual', got '{mode}'")

    verify_pipeline_inputs(
        config,
        mode,
        custom_parameters=custom_parameters,
        custom_transformation=custom_transformation,
        custom_transformation_UI=custom_transformation_UI,
    )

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
        # the parameter loaded and the model choosen should match otherwise, there will be a shape mismatch error when the parameters are fed to the model.
        body_params = load_body_parameters_pt(custom_parameters, comp_device)
        verify_body_parameters_match_model(body_params, bm, config.model_name, custom_parameters)
        body_output = bm(**body_params)
        smpl_vertices  = body_output.v[0].cpu().numpy()
    else:
        body_params, smpl_vertices = load_amass_parameters(config, bm) # loads a default parameter file from the support_data folder. 
    print("Template prepared")
     
    # ─── Step 2: Align input mesh to template ───────────────────────────────
    print("################################")
    print('Step 2. Aligning input mesh to template mesh')
    print("################################")

    if custom_transformation is not None or custom_transformation_UI is not None:
        print("Applying custom transformation to input mesh")
        transformation = load_transformation_json(custom_transformation)
        transformation_UI = load_transformation_json(custom_transformation_UI)
        # Forward order is original-to-SMPL transform first, then optional UI correction.
        aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = load_and_apply_transformation(config, smpl_vertices, transformation, transformation_UI, target_count=active_downsampling or 10000)
    else:
        aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation =  load_align_and_transform_mesh_with_mass_preservation(
            config,
            smpl_vertices,
            target_count=active_downsampling or 10000
        )
        transformation_UI = False

    #visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)
    manual_correspondences = None

    # ─── Step 3-5: Pose estimation (mode-specific) ──────────────────────────
    if mode == 'auto':
        optimized_params = _run_auto_pose_estimation(
            verbose, config, transformed_mesh, original_faces,
            aligned_input_vertices, body_params, bm, faces,
            smpl_vertices
        )
        body_output = bm(**optimized_params)
        optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['red'])
        smpl_vertices = open3d_mesh_vertices(optimized_mesh)
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)
    else:  # mode == 'manual'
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

        manual_correspondences = run_correspondence_selector_subprocess(aligned_input_vertices, smpl_vertices)

    # ─── Step 6: Optimize full body parameters ──────────────────────────────
    print("################################")
    print('Step 6. Optimizing full body parameters')
    print("################################")

    optimize_kwargs = {}
    if mode == 'manual':
        # Manual correspondences add local anchors before global Chamfer optimization.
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
    Estimate initial pose from rendered projections, then fit SMPL joints.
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

    # body_params = optimize_pose_to_landmarks(
    #     smpl_landmarks,
    #     body_params,
    #     bm,
    #     ['root_orient'],
    #     num_iterations=500,
    #     learning_rate=0.01
    # )

    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
        body_params,
        config,
        device=comp_device
    )

    return optimized_params


def _run_manual_pose_editing(verbose, config, transformed_mesh, aligned_input_vertices,
                              smpl_vertices0, body_params, bm, faces, target_count=10000):
    """
    Run manual alignment and joint editing before full-body optimization.
    """
    if verbose:
        print("################################")
        print('Step 3. Manual alignment with GUI')
        print("################################")

    aligned_input_vertices, transformation_UI = run_vertex_aligner_subprocess(
        aligned_input_vertices,
        smpl_vertices0
    )

    if transformation_UI:
        # UI transform is stored separately so inverse mapping can undo it after Step 2 transform.
        transformed_mesh, aligned_input_vertices = apply_transformation_to_mesh_UI(
            config, transformed_mesh, transformation_UI, target_count=target_count
        )
    save_vertices_numpy(aligned_input_vertices, config.aligned_vertices)

    if verbose:
        print("################################")
        print('Step 4. Manual pose editing')
        print("################################")

    body_output = bm(**body_params)
    smpl_landmarks = _create_smpl_dictionary(body_output)

    edited_landmarks = run_pose_editor_subprocess(aligned_input_vertices, smpl_landmarks)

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
