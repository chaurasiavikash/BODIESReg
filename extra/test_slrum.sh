#!/bin/bash

# Exit on any error
set -e

# Print commands as they are executed for debugging
set -x

echo "Running Python pipeline..."
 

# Run the Python code using a heredoc
python -c "$(cat << 'EOF'
import sys
import os
import numpy as np
import torch
import trimesh 
from utils_python.utils_main import *
from utils_python.utils_pose_correction import *

# Setup paths
person_id = '002'
pose_id = '01'

print(f'Setting up paths for person_id={person_id}, pose_id={pose_id}')

def main_for_slrum(config):
    num_iterations = 6000
    verbose = 0
    downsampling = None

    # Load model
    bm, faces = load_body_model(config)

    # Step 1: Load parameters
    print("################################")
    print('Step 1. loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)

    print("template prepared")
    if downsampling is not None:
        downsample_mesh(config.obj_file, downsampling, config.downsampled_file)
        config.obj_file = config.downsampled_file

    # Step 2: Align the input mesh to the template mesh
    print("################################")
    print('Step 2. Aligning the input mesh to the template mesh')
    print("################################")
    aligned_input_vertices, original_vertices, _, transformed_mesh, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

    save_vertices_numpy(aligned_input_vertices, config.aligned_vertices)

    # Correct translation
    body_params = optimize_body_parameters(
        aligned_input_vertices,
        body_params,
        bm,
        ['trans'],
        num_iterations=300,
        learning_rate=0.1
    )

    # Generate mesh with optimized parameters
    body_output = bm(**body_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    # Step 4: Create mesh projections for pose detection using MediaPipe
    print("################################")
    print('Step 4. Create mesh projections for pose detection using MediaPipe')
    print("################################")
    projection_info = create_mesh_projections(
        transformed_mesh,
        config.obj_file_name,
        output_dir=config.object_dir,
        resolution=1200,
        add_calibration=True
    )

    smpl_landmarks = estimate_pose_from_point_cloud(
        config,
        aligned_input_vertices,
        projection_info,
        verbose=verbose
    )

    # Step 5: Optimize SMPL key joints to landmarks detected
    print("################################")
    print('Step 5. Optimize SMPL key joints to landmarks detected in step 4')
    print("################################")
    optimized_params = optimize_pose_to_landmarks(
        smpl_landmarks,
        body_params,
        bm,
        ['root_orient'],
        num_iterations=500,
        learning_rate=0.01
    )

    # Use VPoser for pose detection
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
        optimized_params,
        config,
        device=comp_device
    )

    # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    if verbose:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

    # Step 6: Optimize full body parameters
    print("################################")
    print('Step 6. Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################")
    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        num_iterations=num_iterations,
        learning_rate=0.005
    )

    # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    # Step 7: Establish index correspondence
    print("################################")
    print('Step 7. Establish index correspondence between the input mesh and the template mesh')
    print("################################")
    dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    correspondence = spatial_filter_correspondence(
        smpl_vertices,
        dense_aligned_input_vertices,
        scale_factor=50.0
    )

    target_vertices = dense_aligned_input_vertices[correspondence]

    # Step 8: Optimize using correspondence
    print("################################")
    print('Step 8. Optimize the full body parameters to align the input mesh to the template mesh using the correspondence')
    print("################################")
    optimized_params = finetune_optimized_body_parameters(
        target_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        num_iterations=1000,
        learning_rate=0.005
    )

    # Generate final mesh
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )

    print('path of the parameter file', config.parameter_file)
    torch.save(optimized_params, config.parameter_file)

    if verbose:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, shift_distance=0, verbose=verbose)

    # Step 9: Evaluate correspondence quality
    print("################################")
    print('Step 9. Evaluate the quality of the correspondence')
    print("################################")
    correspondence = spatial_filter_correspondence(
        smpl_vertices,
        dense_aligned_input_vertices,
        scale_factor=50.0
    )

    # Step 10: Save registered mesh and joints
    print("################################")
    print('Step 10. Saving registered mesh and joints')
    print("################################")
    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(bm, optimized_params, smpl_vertices, original_target_vertices, correspondence, transformation, config, verbose=verbose)

    print("Correspondence saved as correspondence.npy")
    visualize_correspondence_quality(
        smpl_vertices,
        dense_aligned_input_vertices,
        correspondence,
        output_path=config.error_file,
        verbose=verbose
    )

try:
    paths = setup_paths(person_id, pose_id)
    obj_file_name = paths['obj_file_name']
    input_dir = paths['input_dir']
    output_dir = paths['output_dir']
    gender = paths['gender']
    model_name = 'smplh'

    print(f'Configuration:')
    print(f'  obj_file_name: {obj_file_name}')
    print(f'  input_dir: {input_dir}')
    print(f'  output_dir: {output_dir}')
    print(f'  gender: {gender}')
    print(f'  model_name: {model_name}')

    config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir=output_dir, gender=gender, model_name=model_name)

    print('Starting main_for_slrum...')
    main_for_slrum(config)
    print('Pipeline completed successfully!')
except Exception as e:
    print(f'ERROR: Pipeline failed with exception: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF
)"

# Check the exit status of the Python command
if [ $? -eq 0 ]; then
    echo "Python pipeline completed successfully."
else
    echo "Python pipeline failed."
    exit 1
fi