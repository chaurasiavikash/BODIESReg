from utils_test import *
from utils_pose_correction import *

## inputs 
obj_file_name = 'test_obj'# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'male'  ## choose between "male", "female", and "neutral"

# model to use 

 
model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"

## debug mode true or false
debug = False
num_iterations = 600
downsampling = None    
#downsampling = 100000


## registration process beings
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


# Part 1: Save the SMPL landmarks to a file
import numpy as np
import pickle


def print_dict_memory_usage(param_dict, dict_name="Dictionary"):
    total_elements = 0
    total_bytes = 0
    
    print(f"\n--- Memory usage for {dict_name} ---")
    
    for key, value in param_dict.items():
        if isinstance(value, torch.Tensor):
            # Get tensor details
            shape = list(value.shape)
            num_elements = value.numel()
            element_size = value.element_size()  # Size in bytes
            memory_bytes = num_elements * element_size
            device = value.device
            dtype = value.dtype
            
            # Add to totals
            total_elements += num_elements
            total_bytes += memory_bytes
            
            # Print info
            print(f"{key}: shape={shape}, elements={num_elements}, "
                  f"memory={memory_bytes/1024:.2f} KB, device={device}, dtype={dtype}")
        else:
            print(f"{key}: Not a tensor, type={type(value)}")
    
    # Print summary
    print(f"\nTotal elements: {total_elements}")
    print(f"Total memory: {total_bytes/1024/1024:.2f} MB")
    print(f"Total memory (GB): {total_bytes/1024/1024/1024:.4f} GB")
    print("-" * 40)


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

    if(gender=="male"):
        axis = np.array([0,1,0])
        angle_degrees =  180

        transformed_mesh,_ = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
        aligned_input_vertices  = rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)

        axis = np.array([0,0,1])
        angle_degrees =  180

        transformed_mesh,_ = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
        aligned_input_vertices  = rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)

    if(gender=="female"):
        axis = np.array([0,1,0])
        angle_degrees =  180

        transformed_mesh,_ = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
        aligned_input_vertices  = rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)

    with open('smpl_landmarks.pkl', 'rb') as f:
                smpl_landmarks = pickle.load(f)

    
    optimized_params = run_with_memory_cleanup(
    estimate_pose_and_update_body_params_LBFGS,
    smpl_landmarks,
    body_params,
    config.vposer_expr_dir,
    bm,
    device=comp_device
)
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    
    # Example usage
     
    smpl_vertices = optimized_mesh.vertices

    visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices,output_path=f'../results/{obj_file_name}.png')

    
   
if __name__ == "__main__":
    main()
 

 