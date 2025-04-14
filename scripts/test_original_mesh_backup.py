from utils_main import *
from utils_pose_correction import *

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
    
    i = 0
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender =  gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.sit_pose_dir}{obj_file_name}.obj"

 

def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    


    print("shape parameters", body_params['betas'])

    print("trans parameters", body_params['trans'])
      #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file
  
    
     ## loading mesh
     

    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 

    aligned_input_vertices, original_vertices, transformed_mesh, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

    
     

    
    ### load saved data 

    ## saving files for the next steps 
    correspondence = np.load(config.correspondence_file)
    optimized_params = torch.load(config.parameter_file)
    
    smpl_vertices = np.load(os.path.join('../results/', f'{obj_file_name}_smpl_vertices.npy'))
    input_vertices = np.load(os.path.join('../results/', f'{obj_file_name}_input_vertices.npy'))
  
     
    print("################################")
    print('Step  10.  smpl body for the original body')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    # Calculate the centroid of the original target vertices
    # Calculate the centroid of the original target vertices
    centroid = np.mean(original_target_vertices, axis=0)

     
    def smpl_to_original(bm,optimized_params,original_target_vertices, correspondence,transformation,config):

        body_output = bm(**optimized_params)
        ## extracting and saving joints 
     
        num_joints = 22

        joints = body_output.Jtr[0, :num_joints]

        print('joints in smpl', joints)
        print('shape of joints', joints.shape )
        print()

        joints_json_path = 'joints.json'

        save_joints_to_json(joints, joints_json_path)


    
    body_output = bm(**optimized_params)
    ## extracting and saving joints 

    num_joints = 22
     
    joints = body_output.Jtr[0, :num_joints]
    
    print('joints in smpl', joints)
    print('shape of joints', joints.shape )
    print()

    joints_json_path = 'joints.json'
    
    save_joints_to_json(joints, joints_json_path)
    
    
    transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation)
    

    #transformed_smpl_vertices, transformed_smpl_vertices  = translate_to_match_centroid(transformed_smpl_vertices, transformed_smpl_vertices, original_target_vertices)
    

    ## transforming joints 
    joints = joints.cpu().detach().numpy()
    transformed_joints = apply_inverse_transformation(joints, transformation)
    

    transformed_smpl_vertices, transformed_joints = translate_to_match_centroid(transformed_smpl_vertices,transformed_joints, original_target_vertices)
    

    save_joints_to_json(transformed_joints, joints_json_path)

    print("shape parameters", optimized_params['betas'])


    if(debug):

         
        visualize_smpl_json_and_pointcloud(transformed_smpl_vertices,  joints_json_path)
        visualize_two_point_clouds_plain(original_target_vertices, transformed_smpl_vertices,shift_distance=0)




if __name__ == "__main__":
    main()
 

 