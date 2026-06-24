# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Compatibility re-export module.

New code should import from focused modules such as utils_config,
utils_model, utils_transform, utils_optimization, and utils_output.
This file keeps older scripts using `from utils_python.utils_main import *`
working during cleanup.
"""

import numpy as np

from utils_python.body_model import BodyModel, resolve_body_model_file
from utils_python.utils_config import Config
from utils_python.utils_mesh import (
    c2c,
    colors,
    make_o3d_triangle_mesh,
    open3d_mesh_vertices,
    downsample_mesh,
)
from utils_python.utils_model import (
    load_body_model,
    load_body_parameters_pt,
    load_amass_parameters,
)
from utils_python.utils_optimization import (
    _chunk_min_distances,
    _directed_chamfer_distance,
    _chunked_chamfer_distance,
    chamfer_distance,
    optimize_body_parameters,
    finetune_optimized_body_parameters,
    optimize_pose_to_landmarks,
)
from utils_python.utils_output import smpl_to_original
from utils_python.utils_runtime import (
    OptimizationConfig,
    RuntimeConfig,
    apply_runtime_thread_settings,
    comp_device,
    make_optimization_config,
    make_runtime_config,
    print_gpu_memory,
    print_optimization_config,
    print_runtime_config,
    setup_device,
)
from utils_python.utils_correspondence import (
    spatial_filter_correspondence,
    spatial_filter_correspondence_dense,
    spatial_filter_correspondence_sparse,
    map_smpl_indices_with_correspondence,
)
from utils_python.utils_io import (
    save_vertices_numpy,
    save_joints_to_json,
    save_transformation_json,
)
from utils_python.utils_transform import (
    apply_inverse_transformation,
    apply_transformation_to_mesh_UI,
    detect_mesh_unit_and_scale_to_meters,
    load_align_and_transform_mesh_with_mass_preservation,
    load_transformation_json,
    load_and_apply_transformation,
    apply_transformation_to_vertices,
    apply_full_transformation,
    copy_mesh_properties,
    downsample_original_vertices,
    align_and_get_transform,
)
from utils_python.utils_visualization import (
    visualize_two_point_clouds_stable,
    visualize_two_point_clouds_plain,
    visualize_point_cloud_plain,
    visualize_correspondence_quality,
    visualize_sparse_to_dense_correspondence,
    create_focused_correspondence_view,
    visualize_high_error_regions,
    visualize_error_distribution_with_highlights,
    analyze_and_visualize_errors,
    classify_body_region,
    visualize_3d_landmarks_and_pointcloud,
    visualize_smpl_landmarks_and_pointcloud,
)

from utils_python.utils_pose_detection import (
    create_mesh_projections,
    create_projection_image,
    detect_pose_from_projection,
    combine_projections_to_3d_with_report,
    draw_landmarks_on_image,
    convert_mediapipe_to_smpl_landmarks,
    smpl_to_mediapipe_map,
    conditionally_swap_left_right_landmarks,
    estimate_pose_from_point_cloud,
)

np.set_printoptions(precision=7)  # Set to 4 decimal places
