"""
SMPL Model Registration and Fitting Tool

This script performs registration of 3D scans to SMPL body models through:
1. Mesh loading and preprocessing
2. Initial alignment and transformation
3. Interactive refinement via GUI
4. Pose estimation and parameter optimization
5. Correspondence establishment
6. Registration quality evaluation

Author: Vikash
"""

import os
import json
import numpy as np
from utils_python.utils_partial_scan import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *

# ----------------------
# User Inputs
# ----------------------
# # model to use 
obj_list = ['3DScan_118_03_mesh_open_legs.obj', "3DScan_107_03_mesh_open_legs.obj",
            "3DScan_010_03_mesh_open_legs.obj", "3DScan_009_03_mesh_open_legs.obj"]

gender_list = ["male", "male", "female", "female"] 

segmentation_indices = None
## available segmentation keys
#available_segmentation_keys = ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot', 'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightArm', 'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 'rightForeArm', 'neck', 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips']

segmentation_keys = ['leftLeg', 
                    'leftToeBase',
                    'leftFoot',
                    'leftUpLeg',
                    'rightLeg',  
                    'rightToeBase',
                    'rightFoot',
                    'rightUpLeg',
                    'hips'] 
def get_segmentation_indices(config, segmentation_keys=None):
    """
    Load segmentation indices based on specified body parts and determine registration mode.
    
    Args:
        config (Config): Configuration object containing file paths
        segmentation_keys (list, optional): List of body part keys to include in segmentation
                                          Default is None (no segmentation)
        desired_resolution (int, optional): Desired resolution parameter. Default is 10000
        
    Returns:
        tuple: (segmentation_indices, register, select_correspondence)
            - segmentation_indices: Array of vertex indices for the specified body parts or None
            - register: Registration mode ('full' or 'partial')
            - select_correspondence: Boolean indicating if correspondence selection is needed
    """
    segmentation_indices = None
    
    # Default segmentation keys if none provided
    if segmentation_keys is None:
        segmentation_keys = [
            'leftLeg', 
            'leftToeBase',
            'leftFoot',
            'leftUpLeg',
            'rightLeg',  
            'rightToeBase',
            'rightFoot',
            'rightUpLeg',
            'hips'
        ]
    
    # Load segmentation indices from file if keys are specified
    if segmentation_keys:
        try:
            with open(config.segmentation, 'r') as f:
                segmentation_dict = json.load(f)
                
                # Initialize an empty list to store all indices
                segmentation_indices = []
                
                # Loop through each key and collect indices
                for key in segmentation_keys:
                    if key in segmentation_dict:
                        segmentation_indices.extend(segmentation_dict[key])
                    else:
                        print(f"Warning: Key '{key}' not found in segmentation dictionary")
                
                # Remove duplicates if any vertices appear in multiple body parts
                segmentation_indices = np.unique(segmentation_indices)
                
                print(f"Loaded {len(segmentation_indices)} vertices for segmentation")
                
        except Exception as e:
            print(f"Failed to load segmentation indices: {e}")
            segmentation_indices = None
    
    # Set correspondence selection and registration mode based on segmentation
    if segmentation_indices is not None and len(segmentation_indices) > 0:
        select_correspondence = False
        register = 'full'
        print(f"Using full registration with {len(segmentation_indices)} segmented vertices")
    else:
        select_correspondence = True
        register = 'partial'
        print("Using partial registration with correspondence selection")
    
    return segmentation_indices, register, select_correspondence



# Specify the input OBJ file located in the support_data directory
obj_file_name = '3DScan_118_01_mesh_open_hands.obj'
input_dir = "input/partial_scan/" 
gender = 'male'  # Options: 'male', 'female', 'neutral'
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Debug and optimization settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 3000  # Number of registration iterations
desired_resolution = 10000
downsampling = None  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)



segmentation_indices, register, select_correspondence = get_segmentation_indices(config,segmentation_keys)


def main(segmentation_indices):
    """
    Main function that runs the entire registration pipeline
    
    Args:
        segmentation_indices: Numpy array of indices to use for segmentation or None
    """
    # -----------------------------------------------------------------------------
    # Step 1: Load SMPL model and parameters
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 1: Loading SMPL model and parameters")
    print("="*80)
    
    # Load model
    bm, faces = load_body_model(config)
    
    # Load parameters
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    # Use all vertices if no segmentation indices provided
    if segmentation_indices is None:
        segmentation_indices = np.array(range(len(smpl_vertices0)))

    # Downsample the original mesh if requested
    if downsampling is not None:
        downsample_mesh(config.obj_file, downsampling, config.downsampled_file)
        config.obj_file = config.downsampled_file
        print(f"Downsampled mesh to approximately {downsampling} vertices")

    # -----------------------------------------------------------------------------
    # Step 2: Align input mesh to the template mesh
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 2: Aligning input mesh to the template mesh")
    print("="*80)
    
    # Check if transformation file exists
    transformation_file = "./transformations.json"
    if os.path.exists(transformation_file):
        print("Transformation information found - loading saved transformations")
        # Load vertices and mesh
        aligned_input_vertices, original_vertices, _, transformed_mesh = load_vertices_and_mesh(
            config, 
            smpl_vertices0[segmentation_indices], 
            desired_resolution=desired_resolution
        )
        # Apply saved transformations
        aligned_input_vertices, transformed_mesh, transformation_params, transformation_UI = apply_saved_transformations_to_data(
            transformation_file, 
            aligned_input_vertices, 
            transformed_mesh
        )
    else:
        print("No saved transformations found - performing new alignment")
        # Perform alignment and transformation from scratch
        aligned_input_vertices, original_vertices, _, transformed_mesh, transformation_params = load_align_and_transform_mesh_with_mass_preservation(
            config, 
            smpl_vertices0[segmentation_indices], 
            desired_resolution=desired_resolution
        )
        
        # -----------------------------------------------------------------------------
        # Step 3: Interactive alignment refinement
        # -----------------------------------------------------------------------------
        print("\n" + "="*80)
        print("STEP 3: Apply the transformation to the mesh using the UI")
        print("="*80)
        
        # Create and run the alignment GUI
        aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0)
        aligned_input_vertices, transformation_UI = aligner.run()
        transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh, transformation_UI)

    # -----------------------------------------------------------------------------
    # Step 4: Initial translation optimization
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 4: Initial translation optimization")
    print("="*80)
    
    # Optimize translation parameters
    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        body_params,
        bm,
        ['trans'],
        segmentation_indices=segmentation_indices,
        num_iterations=300,
        learning_rate=0.1
    )

    # Generate mesh with optimized parameters for visualization
    body_output = bm(**body_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    # -----------------------------------------------------------------------------
    # Step 5: Pose editing and optimization
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 5: Pose editing")
    print("="*80)
    
    # Create SMPL landmarks dictionary
    smpl_landmarks = create_smpl_dictionary(body_output)
    
    # Edit SMPL joints
    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices=aligned_input_vertices,
        smpl_landmarks=smpl_landmarks
    )
    
    # Print edited landmarks
    print("Edited joint positions:")
    for idx, point in edited_landmarks['points'].items():
        print(f"Joint {idx}: {point}")

    # Use VPoser for pose estimation
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        edited_landmarks,
        optimized_params,
        config,
        device=comp_device
    )
    
    # Generate mesh with optimized pose
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

    # Visualize results if verbose mode is on
    if verbose:
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

    # -----------------------------------------------------------------------------
    # Step 6: Establish correspondence for registration
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 6: Establish index correspondence between input mesh and template mesh")
    print("="*80)
    
    # Select correspondence manually if needed
    correspondences = None
    if select_correspondence:
        selector = CorrespondenceSelector(aligned_input_vertices, smpl_vertices)
        correspondences = selector.run()
        print(f"Created {len(correspondences)} manual correspondence pairs")
    
    # -----------------------------------------------------------------------------
    # Step 7: Full body parameter optimization
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 7: Optimize full body parameters to align input mesh to template mesh")
    print("="*80)
    
    # Optimize body parameters with correspondence or segmentation
    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        segmentation_indices=segmentation_indices,
        register=register,
        correspondences=correspondences,
        num_iterations=num_iterations,
        learning_rate=0.05
    )
    
    # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    
    # Get part indices (either from segmentation or correspondence)
    part_indices = segmentation_indices
    if select_correspondence and correspondences:
        part_indices = correspondence_to_segmentation_indices(correspondences)
    
    # Extract vertices for visualization
    smpl_vertices = optimized_mesh.vertices[part_indices]
    
    # Visualize results after optimization
    print('Shapes after full optimization')
    visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

    # -----------------------------------------------------------------------------
    # Step 8: Establish final correspondence between meshes
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 8: Establish final correspondence between input mesh and template mesh")
    print("="*80)
    
    # Get dense aligned input vertices from transformed mesh
    dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    
    # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices,
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    
    # Extract corresponding vertices
    target_vertices = dense_aligned_input_vertices[correspondence]

    # -----------------------------------------------------------------------------
    # Step 9: Evaluate correspondence quality
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 9: Evaluate the quality of the correspondence")
    print("="*80)
    
    # Recalculate correspondence to ensure accuracy
    correspondence = spatial_filter_correspondence(
        smpl_vertices,
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    
    # -----------------------------------------------------------------------------
    # Step 10: Save registration results
    # -----------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 10: Saving registered mesh and joints")
    print("="*80)
    
    # Get original target vertices
    original_target_vertices = original_vertices[correspondence]
    
    # Save SMPL to original space mapping
    smpl_to_original(
        bm,
        optimized_params,
        smpl_vertices,
        original_target_vertices,
        correspondence,
        transformation_params,
        config,
        transformation_UI=transformation_UI,
        verbose=verbose
    )
    
    print("Correspondence saved as correspondence.npy")
    
    # Visualize correspondence quality
    visualize_correspondence_quality(
        smpl_vertices,
        dense_aligned_input_vertices,
        correspondence,
        output_path=config.error_file,
        verbose=verbose
    )

# Run the main function
if __name__ == "__main__":
    main(segmentation_indices)