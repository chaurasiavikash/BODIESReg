from utils_test import *
from utils_pose_correction import *

## inputs 
obj_file_name = "3DScan_010_01_mesh_open"# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'female'  ## choose between "male", "female", and "neutral"

# model to use 

 
model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"

## debug mode true or false
debug = False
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


import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(1,2):
    # Start timing this iteration
    iter_start_time = time.time()
    
    i =0
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender = gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.A_pose_dir}{obj_file_name}.obj"



# Part 1: Save the SMPL landmarks to a file
import numpy as np
import pickle

def save_smpl_landmarks(smpl_landmarks, output_file):
    """
    Save SMPL landmarks dictionary to a file
    
    Args:
        smpl_landmarks: Dictionary containing points, indices, confidences, and detection_status
        output_file: Path to save the landmarks (either .pkl or .npz)
    """
    if output_file.endswith('.pkl'):
        # Save as pickle (preserves the exact dictionary structure)
        with open(output_file, 'wb') as f:
            pickle.dump(smpl_landmarks, f)
        print(f"Landmarks saved to {output_file}")
    
    elif output_file.endswith('.npz'):
        # Save as npz (numpy compressed format)
        # Convert points dictionary to a structured array
        points_array = np.zeros((len(smpl_landmarks['indices']), 3))
        confidences_array = np.zeros(len(smpl_landmarks['indices']))
        
        for i, idx in enumerate(smpl_landmarks['indices']):
            if idx in smpl_landmarks['points']:
                points_array[i] = smpl_landmarks['points'][idx]
            
            if idx in smpl_landmarks['confidences']:
                confidences_array[i] = smpl_landmarks['confidences'][idx]
        
        np.savez(
            output_file,
            points=points_array,
            indices=np.array(smpl_landmarks['indices']),
            confidences=confidences_array,
            detection_status={str(k): v for k, v in smpl_landmarks['detection_status'].items()}  # Convert keys to strings for npz
        )
        print(f"Landmarks saved to {output_file}")
    
    else:
        raise ValueError(f"Unsupported file format: {output_file}. Use .pkl or .npz")

 
import numpy as np
import torch

def update_body_params_with_estimated_pose(estimated_pose_file, body_params, frame_idx=0, device=torch.device('cuda')):
    """
    Updates body_params dictionary with estimated pose parameters from NPZ file.
    Only updates 'trans', 'pose_body', and 'root_orient' parameters.
    
    Args:
        estimated_pose_file (str): Path to the NPZ file with estimated pose parameters
        body_params (dict): Original body parameters dictionary to update
        frame_idx (int): Which frame to use from the estimated poses (default: 0)
        device (torch.device): Device to place tensors on
        
    Returns:
        dict: Updated body parameters dictionary
    """
    # Create a copy of the original body_params to avoid modifying the input
    updated_params = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in body_params.items()}
    
    # Load the estimated pose parameters
    estimated_data = np.load(estimated_pose_file)
    print(f"Estimated data contains keys: {list(estimated_data.keys())}")
    
    # Extract shape information for debugging
    for key in estimated_data.keys():
        print(f"{key} shape: {estimated_data[key].shape}")
    
    # Get the specific frame data
    if frame_idx >= estimated_data['pose_body'].shape[0]:
        raise ValueError(f"Frame index {frame_idx} out of bounds. File contains {estimated_data['pose_body'].shape[0]} frames.")
    
    # Update root orientation
    if 'root_orient' in estimated_data:
        root_orient = torch.tensor(estimated_data['root_orient'][frame_idx:frame_idx+1]).to(device)
        updated_params['root_orient'] = root_orient
        print(f"Updated root_orient with shape {root_orient.shape}")
    
    # Update body pose
    if 'pose_body' in estimated_data:
        pose_body = torch.tensor(estimated_data['pose_body'][frame_idx:frame_idx+1]).to(device)
        updated_params['pose_body'] = pose_body
        print(f"Updated pose_body with shape {pose_body.shape}")
    
    # Update global translation if available
    if 'trans' in estimated_data:
        trans = torch.tensor(estimated_data['trans'][frame_idx:frame_idx+1]).to(device)
        updated_params['trans'] = trans
        print(f"Updated trans with shape {trans.shape}")
    
    # Note: We're deliberately not updating 'betas' as requested
    
    return updated_params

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


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_data =load_and_align_mesh(config, smpl_vertices0, input_file=config.obj_file,   return_transform=True) 
    
    aligned_input_vertices = aligned_data[0]
    transform_params = aligned_data[1]
    
 
    # Transform the original mesh (skip visualization)
    transformed_mesh = transform_obj_without_visualization(
        config.obj_file, 
        transform_params 
    )


    aligned_input_vertices,transformation = mass_preserving_scale(aligned_input_vertices, smpl_vertices0)
    transformed_mesh = apply_transformation_to_mesh(transformed_mesh,transformation)


    #aligned_input_vertices, centroid = center_vertices_to_smpl(smpl_vertices0, aligned_input_vertices)
    #transformed_mesh = translate_mesh_to_centroid(transformed_mesh, centroid)
    
    
    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 



    ## using optimization for translation 
    ##
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        body_params, 
        bm, 
         ['trans' ], 
        num_iterations= 500  ,#config.iterations['first_stage'], 
        learning_rate=0.1
    )
    
    ## using optimization for rotation
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
         ['root_orient' ], 
        num_iterations= 500  ,#config.iterations['first_stage'], 
        learning_rate=0.1
    )
    

    optimized_params['root_orient'] = rotate_root_orient_180_z( optimized_params['root_orient'] )

    ## generating smpl body corresponding to the optimized parameters
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
   

    smpl_vertices = optimized_mesh.vertices

    visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices  ,output_path=f'../results/{obj_file_name}.png')


 
if __name__ == "__main__":
    main()
 

 