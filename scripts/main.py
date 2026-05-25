
import os
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
#from utils_python.utils_slrum import *
 

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'
 

 
input_dir = "/scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_01/"
output_dir = "/scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_01_registered/"
obj_file_name = "3DScan_002_01_mesh_open.obj"




gender = "female"
 


# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 3000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling = None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir=output_dir, gender=gender, model_name=model_name)


# Function to load config from job list by line number
def load_config_from_line(line_number):
    """
    Load config from a specific line in the job list.
    
    Args:
        line_number: Line number (1-indexed) in job_list_sorted_by_error.txt
        
    Returns:
        config: Config object for that job
    """
    with open("./scripts/job_list_sorted_by_error.txt", "r") as file:
        for i, line in enumerate(file, start=1):
            if i == line_number:
                person_id, pose_id = line.strip().split(",")
                job_key = f"{person_id},{pose_id}"
                
                print(f"Loading job from line {line_number}: person_id = {person_id}, pose_id = {pose_id}")
                
                try:
                    paths = setup_paths(person_id, pose_id)
                    obj_file_name = paths['obj_file_name']
                    config = Config(
                        obj_file_name=obj_file_name,
                        input_dir=paths['input_dir'],
                        output_dir=paths['output_dir'],
                        gender=paths['gender'],
                        model_name='smplh'
                    )
                    return config
                except Exception as e:
                    print(f"Error processing {job_key}: {e}")
                    return None
    
    print(f"Line {line_number} not found in job list")
    return None

# Example usage: Load config from line number (change this to desired line)
LINE_NUMBER = 1  # Change this to the line number you want to process
config = load_config_from_line(LINE_NUMBER)








# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    #vertices = np.load(config.smpl_vertices)
    #visualize_point_cloud_plain(vertices) ## for presentation
    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')

    print("template prepared")
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh,original_faces, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

 
    

    ## correcting translation
    # body_params = optimize_body_parameters(aligned_input_vertices,
    #     body_params,
    #     bm,
    #     ['trans' ],
    #     num_iterations= 300  ,#config.iterations['first_stage'],
    #     learning_rate=0.1
    # )

    # ## establishing correspondence for rotation after pose estimation 
    # # # Generate mesh with optimized parameters
    # body_output = bm(**body_params)
    # optimized_mesh = trimesh.Trimesh(
    #     vertices=c2c(body_output.v[0]), 
    #     faces=faces, 
    #     vertex_colors=np.tile(colors['red'], (6890, 1))
    # )
    # smpl_vertices = optimized_mesh.vertices
   
    smpl_vertices = smpl_vertices0
     


    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    # aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # # Run the GUI and get the aligned vertices
    # aligned_input_vertices, transformation = aligner.run()

     
    # transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation)

 
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Create mesh projections for pose detection using media pipe ')
    print("################################") 
    projection_info = create_mesh_projections(
        transformed_mesh, 
        original_faces,
        output_dir= config.object_dir,
        resolution=1200, 
       add_calibration=True
    )
 
 
    # # Estimate pose using projection info
    
    
    smpl_landmarks = estimate_pose_from_point_cloud(config,
        aligned_input_vertices, 
        projection_info, 
       verbose=verbose
    )
    



    
    ### first optimzing pose  
    
    #### 5. Optimize smpl keyjoints  to landmarks detected in step 4
    print("################################")
    print('Step   5.  Optimize smpl keyjoints  to landmarks detected in step 4')
    print("################################") 
    # optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
    #     body_params, 
    #     bm, 
    #    [ 'root_orient','trans', 'pose_body'],#config.to_optimize['first_stage'], # 
    #     num_iterations= num_iterations,#config.iterations['first_stage'], 
    #     learning_rate=0.01
    # )
    

    optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
       body_params, 
        bm, 
       [  'root_orient'],#
        num_iterations= 500,#config.iterations['first_stage'], 
        learning_rate=0.01
    )
 
 
    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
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

        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,verbose=verbose)

    


    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
        learning_rate=0.005
    )
    
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
  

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
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0, verbose=verbose)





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
    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True)
                    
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