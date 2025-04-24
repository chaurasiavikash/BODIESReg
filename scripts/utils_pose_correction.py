import numpy as np
import torch
from human_body_prior.models.ik_engine import IK_Engine
from human_body_prior.body_model.body_model import BodyModel
from colour import Color
from torch import nn

## pose estimation using l-bfgs optimization
# def estimate_pose_and_update_body_params_LBFGS(smpl_landmarks, body_params, vposer_expr_dir, bm_fname, device=torch.device('cuda')):
#     """
#     Takes SMPL landmarks dictionary directly, runs IK optimization, and updates body parameters.
#     Includes memory cleanup to prevent GPU memory issues.
    
#     Args:
#         smpl_landmarks (dict): Dictionary containing landmarks in the format:
#             {'points': {}, 'indices': [], 'confidences': {}, 'detection_status': {}}
#         body_params (dict): Original body parameters dictionary to update
#         vposer_expr_dir (str): Path to VPoser directory
#         bm_fname (str): Path to body model file
#         device (torch.device): Device to place tensors on
        
#     Returns:
#         dict: Updated body parameters dictionary with estimated pose
#     """
#     import gc
    
#     # Print initial memory usage
#     print(f"Initial GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
#     # ------ 1. Convert SMPL landmarks to the format needed by IK engine ------
#     max_idx = max(smpl_landmarks['indices'])
#     n_joints = max_idx + 1
    
#     # Extract points into numpy arrays (batch size of 1)
#     points_array = np.zeros((1, n_joints, 3))  # Shape: (1, n_joints, 3)
#     confidence_array = np.zeros((1, n_joints))  # Shape: (1, n_joints)
    
#     for idx in smpl_landmarks['indices']:
#         if idx in smpl_landmarks['points']:
#             points_array[0, idx] = smpl_landmarks['points'][idx]
        
#         if idx in smpl_landmarks['confidences']:
#             confidence_array[0, idx] = smpl_landmarks['confidences'][idx]
    
#     # Convert to torch tensors
#     target_pts = torch.tensor(points_array).float().to(device)
#     confidence = torch.tensor(confidence_array).float().to(device)
    
#     # ------ 2. Define SourceKeyPoints class for the IK engine ------
#     class SourceKeyPoints(nn.Module):
#         def __init__(self, bm, n_joints, kpts_colors=None):
#             super(SourceKeyPoints, self).__init__()
#             self.bm = BodyModel(bm, persistant_buffer=False) if isinstance(bm, str) else bm
#             self.bm_f = []
#             self.n_joints = n_joints
#             self.kpts_colors = np.array([Color('grey').rgb for _ in range(n_joints)]) if kpts_colors is None else kpts_colors

#         def forward(self, body_parms):
#             new_body = self.bm(**body_parms)
#             return {'source_kpts': new_body.Jtr[:, :self.n_joints], 'body': new_body}
    
#     # ------ 3. Create gradient colors for joints visualization ------
#     red = Color("red")
#     blue = Color("blue")
#     kpts_colors = [c.rgb for c in list(red.range_to(blue, n_joints))]
    
#     # ------ 4. Set up the IK engine with the correct number of betas ------
#     # Check the body model's properties
#     temp_bm = bm_fname  # Already a BodyModel instance
#     num_betas = temp_bm.shapedirs.shape[-1]
#     print(f"Model requires {num_betas} shape parameters (betas)")
    
#     # Create the IK engine with minimal history storage
#     data_loss = torch.nn.MSELoss(reduction='sum')
    
#     # Adjust weights to emphasize data matching and translation
#     # Add this to your stepwise_weights
#     stepwise_weights = [
#         {'data': 10.0, 'poZ_body': 0.1, 'betas': 0.05, 'trans': 0.01,  'root_orient': .01},
#     ]

#     optimizer_args = {
#         'type': 'LBFGS', 
#         'max_iter': 300,
#        #      'max_eval': 1,  # Add this to limit function evaluations
#         'lr': 1, 
#         'tolerance_change': 1e-5,  # Slightly tighter tolerance
#         'history_size': 200  # Reduced history size for memory efficiency
#     }

# #     optimizer_args = {
# #     'type': 'ADAM',  # Change this from 'LBFGS' to 'ADAM'
# #     'max_iter': 1,   # This will limit to a single iteration
# #     'lr': 0.01       # Lower learning rate suitable for Adam
# # }
#     print(f"Memory before creating IK engine: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
#     ik_engine = IK_Engine(
#         vposer_expr_dir=vposer_expr_dir,
#         verbosity=1,  # Reduced verbosity
#         display_rc=(2, 2),
#         data_loss=data_loss,
#         stepwise_weights=stepwise_weights,
#         optimizer_args=optimizer_args,
#         num_betas=num_betas
#     ).to(device)
#     print(f"Memory after creating IK engine: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
#     # ------ 5. Run IK optimization ------
#     # Create source keypoints model
#     source_pts = SourceKeyPoints(bm=bm_fname, n_joints=n_joints, kpts_colors=kpts_colors).to(device)
    
#     # Store only the necessary results
#     try:
#         print(f"Memory before optimization: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
#         with torch.cuda.amp.autocast(enabled=False):  # Disable mixed precision to avoid memory issues
#             # Run the IK engine
#             # Extract parameters from the body model to use as initialization
#             initial_params = {}
#             for key in ['root_orient', 'pose_body', 'trans', 'betas']:
#                 if hasattr(bm_fname, key):
#                     initial_params[key] = getattr(bm_fname, key)
#                 elif key in body_params:
#                     initial_params[key] = body_params[key]
            
#                 # Print the keys in initial_params
#             print("Initial parameters keys:", list(initial_params.keys()))

#             # Print shape information for each parameter
#             for key, value in initial_params.items():
#                 if isinstance(value, torch.Tensor):
#                     print(f"  {key}: shape={value.shape}, device={value.device}")
#                 else:
#                     print(f"  {key}: type={type(value)}")
            
#             ik_res = ik_engine(source_pts, target_pts,initial_params)  ## passing initial parameters for correct orign
        
#         print(f"Memory after optimization: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
#         # Extract and detach only the needed tensors immediately
#         result_tensors = {}
#         for key in ['root_orient', 'pose_body', 'trans']:
#             if key in ik_res:
#                 # Clone and detach to break computational history, move to CPU temporarily
#                 result_tensors[key] = ik_res[key].clone().detach().cpu()
        
#         # Clear CUDA cache right after extracting results
#         del ik_res, ik_engine, source_pts, target_pts, confidence
#         gc.collect()
#         torch.cuda.empty_cache()
        
#         print(f"Memory after first cleanup: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
#         # Move only necessary tensors back to GPU and update params
#         updated_params = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in body_params.items()}
        
#         # Update from the saved tensors
#         for key, tensor in result_tensors.items():
#             updated_params[key] = tensor.to(device)
#             print(f"Updated {key} with shape {updated_params[key].shape}")
        
#         # Clear intermediate results
#         del result_tensors
        
#     except Exception as e:
#         # Clean up on error
#         print(f"Error during optimization: {e}")
#         gc.collect()
#         torch.cuda.empty_cache()
#         raise e
    
#     # Final memory cleanup
#     gc.collect()
#     torch.cuda.empty_cache()
#     print(f"Final GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
#     return updated_params
import os.path as osp
def c2c(tensor):
    if isinstance(tensor, np.ndarray): return tensor
    return tensor.detach().cpu().numpy()
def load_body_model_for_vposer(config, comp_device):
    """
    Load the SMPL+H body model with DMPL parameters.
    
    Args:
        config: Configuration object with paths and parameters
        
    Returns:
        body_model: The loaded body model
        faces: Face indices for the model mesh
    """
    # Construct paths to model files
    bm_fname = osp.join(config.support_dir, f'body_models/{config.model_name}/{config.subject_gender}/model.npz')
    dmpl_fname = osp.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
    
    # Load body model
    body_model = BodyModel(
        bm_fname=bm_fname, 
        num_betas=10, 
        num_dmpls=8, 
        dmpl_fname=dmpl_fname
    ).to(comp_device)
    
     
    
    return body_model 

def load_amass_parameters_for_vposer(config,  comp_device):
    """
    Load motion parameters from AMASS dataset for a single frame (index 0).
    
    Args:
        config: Configuration object
        bm: Body model
        
    Returns:
        body_params: Dictionary of body parameters for frame 0
        body_mesh: Mesh for frame 0
        vertices: Vertices of frame 0
    """
    # Load AMASS motion data
    bdata = np.load(config.amass_npz_fname)
    print(f"AMASS data keys: {list(bdata.keys())}")
    
    # Extract parameters for frame 0 only
    body_params = {
        'root_orient': torch.Tensor(bdata['poses'][0:1, :3]).to(comp_device),          # Global root orientation
        'pose_body': torch.Tensor(bdata['poses'][0:1, 3:66]).to(comp_device),          # Body joint rotations
        'pose_hand': torch.Tensor(bdata['poses'][0:1, 66:]).to(comp_device),           # Hand joint rotations
        'trans': torch.Tensor(bdata['trans'][0:1]).to(comp_device),                    # Global body translation
        'betas': torch.Tensor(bdata['betas'][:10]).unsqueeze(0).to(comp_device),  # Body shape parameters
        'dmpls': torch.Tensor(bdata['dmpls'][0:1, :16]).to(comp_device)  # Soft tissue dynamics
    }
    
     
    
    return body_params 

def copy_dict_except_key(source_dict, target_dict, exclude_key='betas'):
    """
    Copy values from source_dict to target_dict for all keys except the excluded key.
    
    Args:
        source_dict: Dictionary to copy values from
        target_dict: Dictionary to copy values to
        exclude_key: Key to exclude from copying (default: 'betas')
        
    Returns:
        Updated target dictionary
    """
    # Create a new dictionary or update the existing one
    result_dict = target_dict.copy()
    
    # Copy all keys except the excluded one
    for key, value in source_dict.items():
        if key != exclude_key:
            result_dict[key] = value
    
    return result_dict

def estimate_pose_and_update_body_params_LBFGS(smpl_landmarks, input_params, config, device=torch.device('cuda')):
    """
    Takes SMPL landmarks dictionary directly, runs IK optimization, and updates body parameters.
    Includes memory cleanup to prevent GPU memory issues.
    
    Args:
        smpl_landmarks (dict): Dictionary containing landmarks in the format:
            {'points': {}, 'indices': [], 'confidences': {}, 'detection_status': {}}
        body_params (dict): Original body parameters dictionary to update
        vposer_expr_dir (str): Path to VPoser directory
        bm_fname (str): Path to body model file
        device (torch.device): Device to place tensors on
        
    Returns:
        dict: Updated body parameters dictionary with estimated pose
    """
    import gc
    

    ## loading vpose dire
    vposer_expr_dir = config.vposer_expr_dir
    ## loading body model
    bm_fname = load_body_model_for_vposer(config,device)
    
    ## loading default parameters 
    body_params =load_amass_parameters_for_vposer(config,   device)

    # modifying the pose parameters of body_params
    #body_params['pose_body'] = input_params['pose_body'].to(device)
    body_params = copy_dict_except_key(input_params, body_params, exclude_key='betas')
    # Print initial memory usage
    print(f"Initial GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
    # ------ 1. Convert SMPL landmarks to the format needed by IK engine ------
    max_idx = max(smpl_landmarks['indices'])
    n_joints = max_idx + 1
    
    # Extract points into numpy arrays (batch size of 1)
    points_array = np.zeros((1, n_joints, 3))  # Shape: (1, n_joints, 3)
    confidence_array = np.zeros((1, n_joints))  # Shape: (1, n_joints)
    
    for idx in smpl_landmarks['indices']:
        if idx in smpl_landmarks['points']:
            points_array[0, idx] = smpl_landmarks['points'][idx]
        
        if idx in smpl_landmarks['confidences']:
            confidence_array[0, idx] = smpl_landmarks['confidences'][idx]
    
    # Convert to torch tensors
    target_pts = torch.tensor(points_array).float().to(device)
    confidence = torch.tensor(confidence_array).float().to(device)
    
    # ------ 2. Define SourceKeyPoints class for the IK engine ------
    class SourceKeyPoints(nn.Module):
        def __init__(self, bm, n_joints, kpts_colors=None):
            super(SourceKeyPoints, self).__init__()
            self.bm = BodyModel(bm, persistant_buffer=False) if isinstance(bm, str) else bm
            self.bm_f = []
            self.n_joints = n_joints
            self.kpts_colors = np.array([Color('grey').rgb for _ in range(n_joints)]) if kpts_colors is None else kpts_colors

        def forward(self, body_parms):
            new_body = self.bm(**body_parms)
            return {'source_kpts': new_body.Jtr[:, :self.n_joints], 'body': new_body}
    
    # ------ 3. Create gradient colors for joints visualization ------
    red = Color("red")
    blue = Color("blue")
    kpts_colors = [c.rgb for c in list(red.range_to(blue, n_joints))]
    
    # ------ 4. Set up the IK engine with the correct number of betas ------
    # Check the body model's properties
    temp_bm = bm_fname  # Already a BodyModel instance
    num_betas = temp_bm.shapedirs.shape[-1]

    # fixing the body parameters in body_pararms for compatibility

    body_params['betas'] = body_params['betas'][:num_betas]
    print(f"Model requires {num_betas} shape parameters (betas)")
    
    # Create the IK engine with minimal history storage
    data_loss = torch.nn.MSELoss(reduction='sum')
    
    # Adjust weights to emphasize data matching and translation
    # Add this to your stepwise_weights
    stepwise_weights = [
        {'data': 20.0, 'poZ_body': .001, 'betas': .001 },
    ]

    optimizer_args = {
        'type': 'LBFGS', 
        'max_iter': 300,
       #      'max_eval': 1,  # Add this to limit function evaluations
        'lr': 1, 
        'tolerance_change': 1e-5,  # Slightly tighter tolerance
        'history_size': 200  # Reduced history size for memory efficiency
    }

#     optimizer_args = {
#     'type': 'ADAM',  # Change this from 'LBFGS' to 'ADAM'
#     'max_iter': 1,   # This will limit to a single iteration
#     'lr': 0.01       # Lower learning rate suitable for Adam
# }
    print(f"Memory before creating IK engine: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    ik_engine = IK_Engine(
        vposer_expr_dir=vposer_expr_dir,
        verbosity=1,  # Reduced verbosity
        display_rc=(2, 2),
        data_loss=data_loss,
        stepwise_weights=stepwise_weights,
        optimizer_args=optimizer_args,
        num_betas=num_betas
    ).to(device)
    print(f"Memory after creating IK engine: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
    # ------ 5. Run IK optimization ------
    # Create source keypoints model
    source_pts = SourceKeyPoints(bm=bm_fname, n_joints=n_joints, kpts_colors=kpts_colors).to(device)
    
    # Store only the necessary results
    try:
        print(f"Memory before optimization: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        with torch.cuda.amp.autocast(enabled=False):  # Disable mixed precision to avoid memory issues
            # Run the IK engine
            # Extract parameters from the body model to use as initialization
            initial_params = {}
            for key in ['root_orient', 'pose_body', 'trans', 'betas']:
                if hasattr(bm_fname, key):
                    initial_params[key] = getattr(bm_fname, key)
                elif key in body_params:
                    initial_params[key] = body_params[key]
            
                # Print the keys in initial_params
            print("Initial parameters keys:", list(initial_params.keys()))

            # Print shape information for each parameter
            for key, value in initial_params.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: shape={value.shape}, device={value.device}")
                else:
                    print(f"  {key}: type={type(value)}")
            
            ik_res = ik_engine(source_pts, target_pts,initial_params)  ## passing initial parameters for correct orign
        
        print(f"Memory after optimization: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # Extract and detach only the needed tensors immediately
        result_tensors = {}
        for key in ['root_orient', 'pose_body', 'trans']:
            if key in ik_res:
                # Clone and detach to break computational history, move to CPU temporarily
                result_tensors[key] = ik_res[key].clone().detach().cpu()
        
        # Clear CUDA cache right after extracting results
        del ik_res, ik_engine, source_pts, target_pts, confidence
        gc.collect()
        torch.cuda.empty_cache()
        
        print(f"Memory after first cleanup: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # Move only necessary tensors back to GPU and update params
        updated_params = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in body_params.items()}
        
        # Update from the saved tensors
        for key, tensor in result_tensors.items():
            updated_params[key] = tensor.to(device)
            print(f"Updated {key} with shape {updated_params[key].shape}")
        
        # Clear intermediate results
        del result_tensors
        
    except Exception as e:
        # Clean up on error
        print(f"Error during optimization: {e}")
        gc.collect()
        torch.cuda.empty_cache()
        raise e
    
    # Final memory cleanup
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Final GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
    updated_params  = copy_dict_except_key(updated_params, input_params, exclude_key='betas')

    return updated_params 

def run_with_memory_cleanup(func, *args, **kwargs):
    """
    Run a function and clean up memory afterward. Prints memory usage before and after.
    
    Args:
        func: Function to run
        *args, **kwargs: Arguments to pass to the function
        
    Returns:
        The result of func(*args, **kwargs)
    """
    import gc
    import torch
    
    # Print initial memory usage
    print(f"\n=== Memory Usage Statistics ===")
    print(f"Initial GPU memory allocated: {torch.cuda.memory_allocated() / (1024**3):.3f} GB")
    print(f"Initial GPU memory reserved: {torch.cuda.memory_reserved() / (1024**3):.3f} GB")
    
    # First, clear any existing cache
    gc.collect()
    torch.cuda.empty_cache()
    
    # Run the function
    result = func(*args, **kwargs)
    
    # Print memory usage right after function execution
    print(f"\nGPU memory after function execution: {torch.cuda.memory_allocated() / (1024**3):.3f} GB")
    print(f"GPU memory reserved after execution: {torch.cuda.memory_reserved() / (1024**3):.3f} GB")
    
    # If result is a dictionary of tensors, copy them to CPU
    is_dict_result = isinstance(result, dict)
    if is_dict_result:
        cpu_result = {}
        for key, value in result.items():
            if isinstance(value, torch.Tensor):
                cpu_result[key] = value.clone().detach().cpu()
            else:
                cpu_result[key] = value
    else:
        cpu_result = result
    
    # Aggressive cleanup
    # Delete the original result now that we have a CPU copy
    del result
    
    # Force garbage collection multiple times
    for i in range(3):
        gc.collect()
        torch.cuda.empty_cache()
        print(f"GPU memory after cleanup #{i+1}: {torch.cuda.memory_allocated() / (1024**3):.3f} GB")
    
    # Look for any remaining tensors and delete them
    tensor_count = 0
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj):
                tensor_count += 1
                del obj
            elif hasattr(obj, 'data') and torch.is_tensor(obj.data):
                tensor_count += 1
                del obj.data
                del obj
        except Exception:
            pass
    print(f"Found and deleted {tensor_count} additional tensor objects")
    
    # Final cleanup
    gc.collect()
    torch.cuda.empty_cache()
    
    # Print final memory usage
    print(f"\nFinal GPU memory allocated: {torch.cuda.memory_allocated() / (1024**3):.3f} GB")
    print(f"Final GPU memory reserved: {torch.cuda.memory_reserved() / (1024**3):.3f} GB")
    print(f"=== End of Memory Statistics ===\n")
    
    # If we saved to CPU, now move back to GPU
    if is_dict_result:
        gpu_result = {}
        for key, value in cpu_result.items():
            if isinstance(value, torch.Tensor):
                gpu_result[key] = value.cuda()
            else:
                gpu_result[key] = value
        return gpu_result
    
    return cpu_result






## translatiions 
def center_vertices_to_smpl(smpl_vertices, aligned_input_vertices):
    """
    Translates aligned input vertices to the centroid of the SMPL vertices.
    
    Args:
        smpl_vertices: Vertices of the SMPL mesh (Nx3 numpy array)
        aligned_input_vertices: Vertices to be translated (Mx3 numpy array)
        
    Returns:
        translated_vertices: The translated input vertices
        centroid: The centroid of the SMPL vertices
    """
    import numpy as np
    
    # Calculate the centroid of the SMPL vertices
    smpl_centroid = np.mean(smpl_vertices, axis=0)
    
    # Calculate the centroid of the aligned input vertices
    input_centroid = np.mean(aligned_input_vertices, axis=0)
    
    # Calculate the translation vector
    translation_vector = smpl_centroid - input_centroid
    
    # Apply the translation to the aligned input vertices
    translated_vertices = aligned_input_vertices + translation_vector
    
    return translated_vertices, smpl_centroid


def translate_mesh_to_centroid(mesh, centroid):
    """
    Translates an Open3D mesh to the specified centroid.
    
    Args:
        mesh: An open3d.geometry.TriangleMesh object
        centroid: The target centroid position (3D numpy array)
        
    Returns:
        translated_mesh: The translated mesh
    """
    import numpy as np
    import open3d as o3d
    import copy
    
    # Create a deep copy of the mesh to avoid modifying the original
    translated_mesh = copy.deepcopy(mesh)
    
    # Get the vertices as a numpy array
    vertices = np.asarray(translated_mesh.vertices)
    
    # Calculate the current centroid of the mesh
    current_centroid = np.mean(vertices, axis=0)
    
    # Calculate the translation vector
    translation_vector = centroid - current_centroid
    
    # Apply translation to the mesh using Open3D's translate method
    translated_mesh.translate(translation_vector, relative=True)
    
    return translated_mesh



## checking root orientation
def print_axis_angle(root_orient_tensor, name="Orientation"):
    """
    Takes an axis-angle tensor and prints the angle and axis of rotation.
    
    Args:
        root_orient_tensor: A tensor of shape [1, 3] containing axis-angle representation
        name: Name to display in the output
    """
    # Ensure tensor is on CPU for numpy operations
    if root_orient_tensor.is_cuda:
        tensor = root_orient_tensor.detach().cpu().numpy()
    else:
        tensor = root_orient_tensor.detach().numpy()
    
    # Get the first (and only) row
    axis_angle = tensor[0]
    
    # Calculate the angle (magnitude of the vector)
    angle = np.linalg.norm(axis_angle)
    angle_degrees = np.degrees(angle)
    
    # If angle is close to zero, axis is undefined
    if angle < 1e-6:
        axis = np.array([0, 0, 0])
        print(f"{name}:")
        print(f"  Angle: {angle_degrees:.2f} degrees (approximately zero rotation)")
        print(f"  Axis: undefined (zero rotation)")
    else:
        # Calculate the axis (normalized vector)
        axis = axis_angle / angle
        
        # Print the results
        print(f"{name}:")
        print(f"  Angle: {angle_degrees:.2f} degrees")
        print(f"  Axis: [{axis[0]:.4f}, {axis[1]:.4f}, {axis[2]:.4f}]")
        
        # Determine primary rotation axis
        abs_axis = np.abs(axis)
        max_component = np.argmax(abs_axis)
        axes = ['X', 'Y', 'Z']
        direction = '+' if axis[max_component] > 0 else '-'
        
        # Print primary rotation axis if one component is dominant
        if abs_axis[max_component] > 0.8:
            print(f"  Primary rotation: around {direction}{axes[max_component]} axis")



def get_hand_correspondence(smpl_vertices, aligned_input_vertices, json_file_path, part_name='rightHand', device='cuda'):
    """
    Extract indices for a specific body part from SMPL vertices and find corresponding
    indices in the aligned input vertices.
    
    Args:
        smpl_vertices: Numpy array or torch tensor of SMPL vertices (N, 3)
        aligned_input_vertices: Numpy array or torch tensor of aligned input vertices (M, 3)
        json_file_path: Path to JSON file containing body part indices
        part_name: Name of the body part to extract (e.g., 'right_hand')
        device: Device to run computations on ('cuda' or 'cpu')
        
    Returns:
        smpl_part_indices: Indices of the body part in SMPL vertices
        input_part_indices: Corresponding indices in aligned input vertices
    """
    import json
    import numpy as np
    import torch
    from scipy.spatial import KDTree
    import time
    
    # Start timing
    start_time = time.time()
    
    # Load the body part indices from JSON file
    with open(json_file_path, 'r') as f:
        body_parts = json.load(f)
    
    print('Loaded body parts from JSON file:')
    print(f" JSON file. Available parts: {list(body_parts.keys())}")

    if part_name not in body_parts:
        raise ValueError(f"Body part '{part_name}' not found in JSON file. Available parts: {list(body_parts.keys())}")
    
    # Extract indices for the specified body part
    smpl_part_indices = np.array(body_parts[part_name], dtype=int)
    print(f"Extracted {len(smpl_part_indices)} vertices for {part_name}")
    
    # Extract the part vertices from SMPL
    if isinstance(smpl_vertices, torch.Tensor):
        smpl_part_vertices = smpl_vertices[smpl_part_indices].detach().cpu().numpy()
    else:
        smpl_part_vertices = smpl_vertices[smpl_part_indices]
    
    # Convert aligned input vertices to numpy if needed
    if isinstance(aligned_input_vertices, torch.Tensor):
        input_vertices_np = aligned_input_vertices.detach().cpu().numpy()
    else:
        input_vertices_np = aligned_input_vertices
    
    print(f"Building KDTree for {len(input_vertices_np)} input vertices...")
    kdtree = KDTree(input_vertices_np)
    
    # For each SMPL part vertex, find the nearest vertex in aligned input
    print(f"Finding nearest neighbors for {len(smpl_part_vertices)} part vertices...")
    distances, input_part_indices = kdtree.query(smpl_part_vertices, k=1)
    
    # Print statistics about the matching
    mean_distance = np.mean(distances)
    max_distance = np.max(distances)
    print(f"Mean distance to nearest neighbor: {mean_distance:.6f}")
    print(f"Max distance to nearest neighbor: {max_distance:.6f}")
    print(f"Completed in {time.time() - start_time:.2f} seconds")
    
    # Optional: Calculate a more accurate correspondence using chamfer distance
    # for small regions, if needed
    if len(smpl_part_indices) < 500:  # Only for reasonably small parts
        print("Refining correspondence with Chamfer distance...")
        
        # Convert to torch tensors
        if not isinstance(smpl_vertices, torch.Tensor):
            smpl_part_tensor = torch.tensor(smpl_part_vertices, dtype=torch.float32).to(device)
        else:
            smpl_part_tensor = smpl_vertices[smpl_part_indices].to(device)
        
        # Create a subset of input vertices to search (use the KNN results as a starting point)
        # Expand the search to nearby vertices as well
        expanded_indices = set()
        
        # Get indices of vertices near the initial matches
        for idx in input_part_indices:
            # Find vertices close to each matched vertex
            dists = np.sum((input_vertices_np - input_vertices_np[idx])**2, axis=1)
            nearby_indices = np.where(dists < 0.01)[0]  # Adjust threshold as needed
            expanded_indices.update(nearby_indices)
        
        expanded_indices = list(expanded_indices)
        print(f"Expanded search to {len(expanded_indices)} nearby vertices")
        
        if not isinstance(aligned_input_vertices, torch.Tensor):
            input_subset_tensor = torch.tensor(input_vertices_np[expanded_indices], dtype=torch.float32).to(device)
        else:
            input_subset_tensor = aligned_input_vertices[expanded_indices].to(device)
        
        # Compute pairwise distances for fine-grained matching
        smpl_expanded = smpl_part_tensor.unsqueeze(1)  # Shape: (P, 1, 3)
        input_expanded = input_subset_tensor.unsqueeze(0)  # Shape: (1, S, 3)
        
        # Calculate pairwise distances
        distances = torch.norm(smpl_expanded - input_expanded, dim=2)  # Shape: (P, S)
        
        # For each SMPL part vertex, find the closest input vertex
        _, closest_indices = torch.min(distances, dim=1)
        
        # Convert back to original indices
        refined_input_indices = [expanded_indices[idx.item()] for idx in closest_indices]
        input_part_indices = np.array(refined_input_indices)
    
    return smpl_part_indices, input_part_indices


def get_all_combined_correspondence(smpl_vertices, aligned_input_vertices, representative_json_path, device='cuda'):
    """
    Takes a JSON file with representative indices, reads the "all_combined" key,
    and finds corresponding indices in the aligned input vertices.
    
    Args:
        smpl_vertices: Numpy array or torch tensor of SMPL vertices (N, 3)
        aligned_input_vertices: Numpy array or torch tensor of aligned input vertices (M, 3)
        representative_json_path: Path to JSON file containing representative indices
        device: Device to run computations on ('cuda' or 'cpu')
        
    Returns:
        smpl_indices: Array of representative SMPL indices
        input_indices: Array of corresponding input mesh indices
    """
    import json
    import numpy as np
    import torch
    from scipy.spatial import KDTree
    import time
    
    # Start timing
    start_time = time.time()
    
    # Load the representative indices from JSON file
    with open(representative_json_path, 'r') as f:
        representative_indices = json.load(f)
    
    # Check if "all_combined" key exists
    if 'all_combined' not in representative_indices:
        raise ValueError("The 'all_combined' key is not present in the JSON file.")
    
    # Get the smpl indices from the "all_combined" key
    smpl_indices = np.array(representative_indices['all_combined'], dtype=int)
    print(f"Loaded {len(smpl_indices)} representative SMPL indices from 'all_combined'")
    
    # Extract the vertices at these indices from SMPL
    if isinstance(smpl_vertices, torch.Tensor):
        smpl_part_vertices = smpl_vertices[smpl_indices].detach().cpu().numpy()
    else:
        smpl_part_vertices = smpl_vertices[smpl_indices]
    
    # Convert aligned input vertices to numpy if needed
    if isinstance(aligned_input_vertices, torch.Tensor):
        input_vertices_np = aligned_input_vertices.detach().cpu().numpy()
    else:
        input_vertices_np = aligned_input_vertices
    
    # Build KDTree for efficient nearest neighbor search
    print(f"Building KDTree for {len(input_vertices_np)} input vertices...")
    kdtree = KDTree(input_vertices_np)
    
    # For each SMPL representative vertex, find the nearest vertex in aligned input
    print(f"Finding nearest neighbors for {len(smpl_part_vertices)} vertices...")
    distances, input_indices = kdtree.query(smpl_part_vertices, k=1)
    
    # Print statistics about the matching
    mean_distance = np.mean(distances)
    max_distance = np.max(distances)
    print(f"Mean distance to nearest neighbor: {mean_distance:.6f}")
    print(f"Max distance to nearest neighbor: {max_distance:.6f}")
    print(f"Completed in {time.time() - start_time:.2f} seconds")
    
    return smpl_indices, input_indices

def get_specific_parts_correspondence(smpl_vertices, aligned_input_vertices, representative_json_path, device='cuda'):
    """
    Takes a JSON file with representative indices, reads specific keys for hands and feet,
    and finds corresponding indices in the aligned input vertices.
    
    Args:
        smpl_vertices: Numpy array or torch tensor of SMPL vertices (N, 3)
        aligned_input_vertices: Numpy array or torch tensor of aligned input vertices (M, 3)
        representative_json_path: Path to JSON file containing representative indices
        device: Device to run computations on ('cuda' or 'cpu')
        
    Returns:
        smpl_indices: Array of representative SMPL indices
        input_indices: Array of corresponding input mesh indices
    """
    import json
    import numpy as np
    import torch
    from scipy.spatial import KDTree
    import time
    
    # Start timing
    start_time = time.time()
    
    # Load the representative indices from JSON file
    with open(representative_json_path, 'r') as f:
        representative_indices = json.load(f)
    
    # Target parts to extract
    target_parts = ["rightHand", "leftHand", "leftFoot", "rightFoot"]
    target_parts = ["rightHand",  "leftFoot",  ]
    # Collect indices from target parts
    all_smpl_indices = []
    for part in target_parts:
        if part in representative_indices:
            all_smpl_indices.extend(representative_indices[part])
            print(f"Added {len(representative_indices[part])} indices from {part}")
        else:
            print(f"Warning: '{part}' not found in the JSON file")
    
    # Convert to numpy array
    smpl_indices = np.array(all_smpl_indices, dtype=int)
    print(f"Collected {len(smpl_indices)} total SMPL indices from hands and feet")
    
    # Extract the vertices at these indices from SMPL
    if isinstance(smpl_vertices, torch.Tensor):
        smpl_part_vertices = smpl_vertices[smpl_indices].detach().cpu().numpy()
    else:
        smpl_part_vertices = smpl_vertices[smpl_indices]
    
    # Convert aligned input vertices to numpy if needed
    if isinstance(aligned_input_vertices, torch.Tensor):
        input_vertices_np = aligned_input_vertices.detach().cpu().numpy()
    else:
        input_vertices_np = aligned_input_vertices
    
    # Build KDTree for efficient nearest neighbor search
    print(f"Building KDTree for {len(input_vertices_np)} input vertices...")
    kdtree = KDTree(input_vertices_np)
    
    # For each SMPL representative vertex, find the nearest vertex in aligned input
    print(f"Finding nearest neighbors for {len(smpl_part_vertices)} vertices...")
    distances, input_indices = kdtree.query(smpl_part_vertices, k=1)
    
    # Print statistics about the matching
    mean_distance = np.mean(distances)
    max_distance = np.max(distances)
    print(f"Mean distance to nearest neighbor: {mean_distance:.6f}")
    print(f"Max distance to nearest neighbor: {max_distance:.6f}")
    print(f"Completed in {time.time() - start_time:.2f} seconds")
    
    return smpl_indices, input_indices


def rotate_root_orient_180_z(original_root_orient,angle_z=np.pi):
    """
    Modify the root orientation to apply an additional 180-degree rotation around the z-axis,
    preserving the original tensor dtype.
    """
    import torch
    from scipy.spatial.transform import Rotation as R
    import numpy as np
    
    # Store the original dtype
    if isinstance(original_root_orient, torch.Tensor):
        is_torch = True
        device = original_root_orient.device
        original_dtype = original_root_orient.dtype
        root_orient_np = original_root_orient.detach().cpu().numpy()[0]
    else:
        is_torch = False
        root_orient_np = original_root_orient[0]
    
    # Convert axis-angle to rotation matrix
    r_original = R.from_rotvec(root_orient_np)
    rot_matrix_original = r_original.as_matrix()
    
    # Create a rotation matrix for 180 degrees around z
    #angle_z = np.pi  # 180 degrees in radians

    # convert angle z to radians
    angle_z = np.deg2rad(angle_z)
    r_z = R.from_rotvec([0, 0, angle_z])
    rot_matrix_z = r_z.as_matrix()
    
    # Combine rotations
    combined_matrix = rot_matrix_z @ rot_matrix_original
    
    # Convert back to axis-angle
    r_combined = R.from_matrix(combined_matrix)
    new_rotvec = r_combined.as_rotvec()
    
    # Convert back to original format with the same dtype
    if is_torch:
        new_root_orient = torch.tensor(new_rotvec, device=device, dtype=original_dtype).unsqueeze(0)
    else:
        new_root_orient = np.expand_dims(new_rotvec, axis=0)
    
    return new_root_orient