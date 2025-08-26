
from utils_python.utils_main import *
from utils_python.utils_pose_correction import *

from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *


 

# ----------------------
# User Inputs
# ----------------------
# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 

# Specify the input OBJ file (without extension) located in the support_data directory
obj_file_name ='mri_freev.ply'  # Example: '3DScan_009_03_mesh_open_high_clean'


input_dir = 'input/sit_pose'  # Directory containing the input OBJ file# Specify the gender for the body model


gender = 'male'  # Options: 'male', 'female', 'neutral'

obj_list = ['3DScan_118_03_mesh_open.obj',"3DScan_107_03_x2_mesh_open.obj",
            "3DScan_010_03_mesh_open.obj","3DScan_009_03_mesh_open.obj"]

gender_list = ["male", "male","female","female"] 

obj_file_name = obj_list[3]  # Select the first object from the list
gender = gender_list[3]  # Select the corresponding

#obj_file_name = "pilot_3DScan.obj"
#input_dir = "input/pilot_3DScan"
# gender = 'female'

# obj_file_name = '3DScan_118_01_mesh_open.obj'
# input_dir = 'input/A_pose/'  # Directory containing the input OBJ file

input_dir = "/home/vikash/Documents/FastReg/input/sit_pose/"


output_dir = None#'/home/vikash/Desktop'
obj_file_name = "s02_Grab_3_person0_frame0.ply"
obj_file_name  = "s04_Grab_5_person0_frame0.ply"

obj_file_name = '3DScan_150_01_mesh_open.obj'
obj_file_name = '3DScan_034_03_mesh_open_cleaned.obj'
gender = 'male'

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'



# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 2000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling =None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir = output_dir,gender=gender, model_name=model_name)

# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)

    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file

    sit_pose = 1
    gender = 'female'
    if sit_pose:
       
       if gender=='male':
            
            # Load the custom parameters for the male sit pose
            custom_parameter_path = "/home/vikash/Documents/FastReg/support_data/pretrained_models/male_sit_parameters.pt"
       else:
           # Load the custom parameters for the female sit pose
           custom_parameter_path = "/home/vikash/Documents/FastReg/support_data/pretrained_models/female_sit_parameters.pt"
  
           
       body_params = torch.load(custom_parameter_path)  # loaded the torch variable parameters

    
    optimized_params = body_params
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices
    smpl_vertices0 = smpl_vertices.copy()
    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = \
            load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)
    
    


     


    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0, )
    
    # Run the GUI and get the aligned vertices
    aligned_input_vertices, transformation_UI = aligner.run()

     
    transformed_mesh, aligned_input_vertices = apply_transformation_to_mesh_UI(config,transformed_mesh,transformation_UI,target_count = 10000)

    save_vertices_numpy(aligned_input_vertices ,config.aligned_vertices)
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Pose editing ')
    print("################################") 
 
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
    

    selector = CorrespondenceSelector(aligned_input_vertices, smpl_vertices)
    correspondences = selector.run()
    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    
    # register key for partial or full registration 
    register = "full"
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        segmentation_indices=None,
        register=register,
        correspondences=correspondences, 
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
        learning_rate=0.005,
         param_weights=config.param_weights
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

    #visualize_two_point_clouds_plain(dense_aligned_input_vertices,smpl_vertices, verbose=verbose)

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

    smpl_vertices = optimized_mesh.vertices
  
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

     

    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config,  transformation_UI=transformation_UI, verbose=verbose)
  
 

    print("Correspondence saved as correspondence.npy")
   
    visualize_correspondence_quality(
        smpl_vertices, 
        dense_aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )
 
   
if __name__ == "__main__":
    main()