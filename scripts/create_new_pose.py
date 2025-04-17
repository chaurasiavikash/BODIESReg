from utils_main import *
from utils_pose_correction import *
from utils_pose_editor import *
## inputs 
obj_file_name = "3DScan_010_01_mesh_open"# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'female'  ## choose between "male", "female", and "neutral"

# model to use 

 
model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"

## debug mode true or false
debug = True
num_iterations = 3000

num_iterations_correspondence = 1000
num_iterations_pose = 1000
downsampling = None    
#downsampling = 100000


## registration process beings
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 


obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_03_mesh_open",
            "3DScan_010_03_mesh_open","3DScan_009_03_mesh_open"]

gender_list = ["male", "male","female","female"] 

import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(1,2):
    # Start timing this iteration
    iter_start_time = time.time()
    
    i = 1
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender =  gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.sit_pose_dir}{obj_file_name}.obj"


def create_smpl_dictionary(body_output):
    """
    Create a dictionary mapping joint names to their corresponding indices.
    """
    # Create a dictionary to store SMPL landmarks
    # # Create a dictionary for smpl_landmarks
    num_joints = 22
    joints = body_output.Jtr[0, :num_joints]
    joints = joints.cpu().detach().numpy()
    smpl_landmarks = {
        'points': {},  # Will contain 3D coordinates for each detected SMPL keypoint
        'indices': [],  # Will contain the indices of detected SMPL keypoints
        'confidences': {},  # Will contain confidence values for each SMPL keypoint
        'detection_status': {}  # Will record which keypoints were detected/derived
    }
    for i in range(len(joints)):
        smpl_landmarks['points'][i] = joints[i]
        smpl_landmarks['indices'].append(i)
        smpl_landmarks['confidences'][i] = 1
        smpl_landmarks['detection_status'][i] = 'direct'
             
    return smpl_landmarks


def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    optimized_params = body_params.copy()

    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )


    smpl_vertices = optimized_mesh.vertices
     
      
    

    smpl_landmarks = create_smpl_dictionary(body_output)


    # # Visualize the SMPL skeleton and point cloud
    # visualize_smpl_landmarks_and_pointcloud_projections(
    #         smpl_vertices, 
    #         smpl_landmarks,
    #         confidence_threshold=0.1,
    #         save_path="smpl_skeleton.png"
    #     )    

    
   # Launch the interactive editor
    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices=smpl_vertices,  # Can be None if not needed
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
    config.vposer_expr_dir,
    bm,#config.vposer_body_model_dir,
    device=comp_device
    )
    

    torch.save(optimized_params, 'MRI_optimized_params.pth')
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
    
    smpl_landmarks = create_smpl_dictionary(body_output)


    # Visualize the SMPL skeleton and point cloud
    visualize_smpl_landmarks_and_pointcloud_projections(
            smpl_vertices, 
            smpl_landmarks,
            confidence_threshold=0.1,
            save_path="smpl_skeleton.png"
        )    

    # shapes after full optimization 
    print('shapes after pose correction')
    #visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices  ,output_path=f'../results/{obj_file_name}.png')
    
     
    #visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=.0)
    
    #  # # Generate mesh with optimized parameters
    # body_output = bm(**optimized_params)
    # optimized_mesh = trimesh.Trimesh(
    #     vertices=c2c(body_output.v[0]), 
    #     faces=faces, 
    #     vertex_colors=np.tile(colors['red'], (6890, 1))
    # )

    # smpl_vertices = optimized_mesh.vertices
    # visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices  ,output_path=f'../results/{obj_file_name}.png')



    
    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
        learning_rate=0.05
    )
    
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
    

    # shapes after full optimization 
    print('shapes after full optimization')
    visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices  ,output_path=f'../results/{obj_file_name}.png')

    ## establishing correspondence and fintuning and refitting 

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
    

    smpl_vertices = optimized_mesh.vertices

 



    if(debug):
        visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices,shift_distance=0.3)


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
    # Assuming 'correspondence' is your correspondence array
    
    ## saving files for the next steps 
    np.save(config.correspondence_file, correspondence)
    
     
     
    
 

    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(bm,optimized_params,smpl_vertices, original_target_vertices, correspondence,transformation,config,debug)
  
    if(debug):
        visualize_two_point_clouds_plain(original_target_vertices, smpl_vertices,shift_distance=0)
 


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
        output_path=config.error_file, debug = debug
    )

    ## visualize registration 


    # Visualize the correspondence
    visualize_sparse_to_dense_correspondence(
        smpl_vertices0,
        dense_aligned_input_vertices,
        correspondence,
        m=15,  # Number of points to highlight
        shift_distance=1.0, debug = debug  # Distance to separate the point clouds
    )
if __name__ == "__main__":
    main()
 

 