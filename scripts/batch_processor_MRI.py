from utils_mri import *
from utils_pose_correction import *
from utils_pose_editor import *
from utils_vertex_selection import *

# ----------------------
# User Inputs
# ----------------------
 
# Specify the input OBJ file (without extension) located in the support_data directory
obj_file_name ='test.ply'  # Example: '3DScan_009_03_mesh_open_high_clean'

input_dir = "../support_data/MRI_data/" # Directory containing the input OBJ file
# Specify the gender for the body model
gender = 'male'  # Options: 'male', 'female', 'neutral'

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 3000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling =None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)

# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    

    bm, body_params, smpl_vertices0 = load_MRI_parameters(config)
     
    
    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    
    # Check if transformation file exists
    transformation_file = "../support_data/transformations_MRI.json"
    if os.path.exists(transformation_file):
        print("Transformation information found - loading saved transformations")
        # Load vertices and mesh
        aligned_input_vertices, original_vertices, _, transformed_mesh = load_vertices_and_mesh(
            config, 
            smpl_vertices0 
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
            smpl_vertices0 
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

    #visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Pose editing ')
    print("################################") 
    
    edit_joints = False

    if edit_joints:
        smpl_vertices = optimized_mesh.vertices
        smpl_landmarks = create_smpl_dictionary(body_output)

        edited_landmarks = edit_smpl_joints(
            point_cloud_vertices= aligned_input_vertices,
            smpl_landmarks=smpl_landmarks 
        )
    

        # Now edited_landmarks contains the updated joint positions
        print("Edited joint positions:")
        for idx, point in edited_landmarks['points'].items():
            print(f"Joint {idx}: {point}")



        ### now using vposer for pose detection 
        optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        edited_landmarks,
        optimized_params,
        config,
        device=comp_device
        )


        # # Generate mesh with optimized parameters
        body_output = bm(**optimized_params)
        optimized_mesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[0]), 
            faces=faces, 
            vertex_colors=np.tile(colors['red'], (6890, 1))
        )
    
        smpl_vertices = optimized_mesh.vertices



        if(verbose):

            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)



         # establish correspondence manually 

    print("################################")
    print('Step  5.  Establish index correspondence between the input mesh and the template mesh ')
    print("################################") 
    
    select_correspondence = False

    if select_correspondence:

        selector = CorrespondenceSelector(aligned_input_vertices, smpl_vertices)
        correspondences = selector.run()
    else:
        correspondences =None

    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    
    # register key for partial or full registration 
    register = "full"
    # Define parameter weights (higher values mean more penalization)
    param_weights = {
        'pose_body': 5.0,   # Heavily penalize body pose changes
        'pose_hand': 5.0,    # Moderately penalize hand pose changes
        'betas': 1.0,        # Normal penalty for shape parameters
        'trans': 0.1,        # Low penalty for translation
        'root_orient': 0.5,   # Low-moderate penalty for root orientation
        'dmpls': 0.1,        # Low penalty for dmpls
    }
 
    # Call with parameter weights
    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        optimized_params,
        bm,
        config.to_optimize['first_stage'],
        segmentation_indices=None,
        register=register,
        correspondences=correspondences,
        num_iterations=num_iterations,
        learning_rate=0.05,
        param_weights=param_weights  # Pass the weights
    )


    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
    
 
    #torch.save(optimized_params, config.optimized_params_file)
    # shapes after full optimization 
    print('shapes after full optimization')
    visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

  

    ### 7. Establish index correspondence between the input mesh and the template mesh 
    print("################################")
    print('Step  7.  Establish index correspondence between the input mesh and the template mesh ')
    print("################################") 
    dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    ### post processing
    # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    
    
    ## extracting the corresponding vertices on the original mesh
    target_vertices = dense_aligned_input_vertices[correspondence]


    ## 8. Optimize the full body parameters to align the input mesh to the template mesh using the correspondence
    print("################################")
    print('Step  8.  Optimize the full body parameters to align the input mesh to the template mesh using the correspondence')
    print("################################") 
    optimized_params = finetune_optimized_body_parameters(target_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= 1000  ,#config.iterations['first_stage'], 
        learning_rate=0.005
    )

    
   # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    #smpl_vertices = optimized_mesh.vertices
  
    if(verbose):
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0.3, verbose=verbose)





    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  9.  Evaluate the quality of the correspondence')
    print("################################") 
     # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(bm,optimized_params,smpl_vertices, original_target_vertices, correspondence,transformation_params,config, transformation_UI=transformation_UI,verbose=verbose)
  
 

    print("Correspondence saved as correspondence.npy")
    # Evaluate quality
    # distances = evaluate_correspondence_quality(
    #     smpl_vertices, 
    #     aligned_input_vertices, 
    #     correspondence
    # )
    
    # Visualize quality
    visualize_correspondence_quality(
        smpl_vertices, 
        dense_aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )

    ## visualize registration 


    # Visualize the correspondence
    # visualize_sparse_to_dense_correspondence(
    #     smpl_vertices0,
    #     dense_aligned_input_vertices,
    #     correspondence,
    #     m=15,  # Number of points to highlight
    #     shift_distance=1.0, verbose = verbose  # Distance to separate the point clouds
    # )
  
 

   
if __name__ == "__main__":
    main()