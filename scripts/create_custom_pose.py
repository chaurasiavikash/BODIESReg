from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *




## inputs 
obj_file_name = "3DScan_010_01_mesh_open.obj"# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
input_dir = 'input/A_pose/'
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

 
# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 


obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_03_mesh_open",
            "3DScan_010_03_mesh_open","3DScan_009_03_mesh_open"]

gender_list = ["male", "male","female","female"] 

import time



### mri scan 
obj_file_name ='test.ply'
input_dir = "/home/vikash/Documents/FastReg/input/MRI_data/"
output_dir = '/home/vikash/Desktop'

custom_pose_file = '/home/vikash/Desktop/custom_parameters.pt'  # Path to the 


## path of the data from which psoe is to be copied 

obj_pose_file = "/home/vikash/Documents/FastReg/input/MRI_data/test.ply"

gender = 'male'


# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 10  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling =None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir=output_dir,gender=gender, model_name=model_name)

config.custom_params = custom_pose_file
## 


def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    ## loading input mesh
     
    ## loading the vertices from a given file 
    target_vertex_count = 6000
    aligned_input_vertices, original_faces, original_colors, mesh_info = downsample_mesh_complete(
        config.obj_file, 
        target_vertex_count
    )


    ## translating mesh to aligned input mesh 
     
 
    ##
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        body_params, 
        bm, 
         ['trans' ], 
        num_iterations= 500  ,#config.iterations['first_stage'], 
        learning_rate=0.1
    )
    
     
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )


    smpl_vertices = optimized_mesh.vertices
    
    #save_vertices_numpy(smpl_vertices, 'smpl_test_vertices.npy')
       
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
        point_cloud_vertices=aligned_input_vertices, 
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
     
    #torch.save(optimized_params, 'MRI_optimized_params.pth')
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
    

    ## savign the parameters
    torch.save(optimized_params, config.custom_params)

    #save_vertices_numpy(smpl_vertices,"./for_figure3.npy")

    ## visualize the pose corrected mesh 
    visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices ) 
if __name__ == "__main__":
    main()
 

 