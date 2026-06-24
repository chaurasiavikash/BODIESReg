# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Pose-correction and inverse-kinematics utilities used by manual and automatic fitting.
"""

import numpy as np
import torch

from utils_python.ik_engine import IK_Engine
from utils_python.body_model import BodyModel, resolve_body_model_file
from colour import Color
from torch import nn
 
#     return updated_params
import os.path as osp
def load_body_model_for_vposer(config, comp_device):
    """
    Load the SMPL+H body model with DMPL parameters.
    
    Args:
        config: Configuration object with paths and parameters
        
    Returns:
        body_model: The loaded body model
        faces: Face indices for the model mesh
    """
    bm_fname = resolve_body_model_file(config.support_dir, config.model_name, config.subject_gender)

    # DMPLs are only supported by SMPL/SMPLH – skip for smplx
    if config.model_name == 'smplx':
        body_model = BodyModel(
            bm_fname=bm_fname,
            num_betas=16,
            num_dmpls=None,
            dmpl_fname=None
        ).to(comp_device)
    else:
        dmpl_fname = osp.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
        body_model = BodyModel(
            bm_fname=bm_fname, 
            num_betas=10, 
            num_dmpls=8, 
            dmpl_fname=dmpl_fname
        ).to(comp_device)
    
     
    
    return body_model 

def load_amass_parameters_for_vposer(config, comp_device, bm=None):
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

    if bm is None:
        bm = load_body_model_for_vposer(config, comp_device)

    pose_hand_dim = int(getattr(bm, 'init_pose_hand', torch.zeros(1, 0)).shape[1])
    pose_hand_values = np.zeros((1, pose_hand_dim), dtype=np.float32)
    if pose_hand_dim > 0 and bdata['poses'].shape[1] > 66:
        available_pose_hand = bdata['poses'][0:1, 66:66 + pose_hand_dim]
        pose_hand_values[:, :available_pose_hand.shape[1]] = available_pose_hand

    betas = np.zeros((1, bm.num_betas), dtype=np.float32)
    available_betas = bdata['betas'][:bm.num_betas]
    betas[:, :available_betas.shape[0]] = available_betas
    
    # Extract parameters for frame 0 only
    body_params = {
        'root_orient': torch.Tensor(bdata['poses'][0:1, :3]).to(comp_device),          # Global root orientation
        'pose_body': torch.Tensor(bdata['poses'][0:1, 3:66]).to(comp_device),          # Body joint rotations
        'pose_hand': torch.Tensor(pose_hand_values).to(comp_device),                   # Hand joint rotations
        'trans': torch.Tensor(bdata['trans'][0:1]).to(comp_device),                    # Global body translation
        'betas': torch.Tensor(betas).to(comp_device),                                  # Body shape parameters
    }
    # DMPLs only for SMPL/SMPLH – smplx doesn't support them
    if config.model_name != 'smplx' and 'dmpls' in bdata and bm.num_dmpls is not None:
        dmpls = np.zeros((1, bm.num_dmpls), dtype=np.float32)
        available_dmpls = bdata['dmpls'][0:1, :bm.num_dmpls]
        dmpls[:, :available_dmpls.shape[1]] = available_dmpls
        body_params['dmpls'] = torch.Tensor(dmpls).to(comp_device)  # Soft tissue dynamics
    
     
    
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
    from contextlib import nullcontext

    device = torch.device(device)
    cuda_available = torch.cuda.is_available() and device.type == 'cuda'

    def cuda_memory_gb():
        return torch.cuda.memory_allocated() / 1e9 if cuda_available else 0.0

    def clear_cuda_cache():
        if cuda_available:
            torch.cuda.empty_cache()
    

    ## loading vpose dire
    vposer_expr_dir = config.vposer_expr_dir
    ## loading body model
    bm_fname = load_body_model_for_vposer(config,device)
    
    ## loading default parameters 
    body_params = load_amass_parameters_for_vposer(config, device, bm_fname)

    # modifying the pose parameters of body_params
    #body_params['pose_body'] = input_params['pose_body'].to(device)
    body_params = copy_dict_except_key(input_params, body_params, exclude_key='betas')
    # Print initial memory usage
    print(f"Initial GPU memory: {cuda_memory_gb():.2f} GB")
    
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
    num_betas = temp_bm.shapedirs.shape[-1]   # shape betas only (dmpls stored in dmpldirs separately)

    # Truncate betas to the number the body model actually uses.
    # NOTE: must slice dim=1 (feature dim), NOT dim=0 (batch dim).
    # Using [:num_betas] on a [1, N] tensor would slice the batch axis and do nothing!
    body_params['betas'] = body_params['betas'][:, :num_betas]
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
    print(f"Memory before creating IK engine: {cuda_memory_gb():.2f} GB")
    ik_engine = IK_Engine(
        vposer_expr_dir=vposer_expr_dir,
        verbosity=1,  # Reduced verbosity
        display_rc=(2, 2),
        data_loss=data_loss,
        stepwise_weights=stepwise_weights,
        optimizer_args=optimizer_args,
        num_betas=num_betas
    ).to(device)
    print(f"Memory after creating IK engine: {cuda_memory_gb():.2f} GB")
    
    # ------ 5. Run IK optimization ------
    # Create source keypoints model
    source_pts = SourceKeyPoints(bm=bm_fname, n_joints=n_joints, kpts_colors=kpts_colors).to(device)
    
    # Store only the necessary results
    try:
        print(f"Memory before optimization: {cuda_memory_gb():.2f} GB")
        autocast_context = torch.cuda.amp.autocast(enabled=False) if cuda_available else nullcontext()
        with autocast_context:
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
        
        print(f"Memory after optimization: {cuda_memory_gb():.2f} GB")
        
        # Extract and detach only the needed tensors immediately
        result_tensors = {}
        for key in ['root_orient', 'pose_body', 'trans']:
            if key in ik_res:
                # Clone and detach to break computational history, move to CPU temporarily
                result_tensors[key] = ik_res[key].clone().detach().cpu()
        
        # Clear CUDA cache right after extracting results
        del ik_res, ik_engine, source_pts, target_pts, confidence
        gc.collect()
        clear_cuda_cache()
        
        print(f"Memory after first cleanup: {cuda_memory_gb():.2f} GB")
        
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
        clear_cuda_cache()
        raise e
    
    # Final memory cleanup
    gc.collect()
    clear_cuda_cache()
    print(f"Final GPU memory: {cuda_memory_gb():.2f} GB")
    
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

    requested_device = kwargs.get('device', None)
    return_device = torch.device(requested_device) if requested_device is not None else None
    cuda_available = torch.cuda.is_available()

    def cuda_memory_allocated():
        return torch.cuda.memory_allocated() / (1024**3) if cuda_available else 0.0

    def cuda_memory_reserved():
        return torch.cuda.memory_reserved() / (1024**3) if cuda_available else 0.0

    def clear_cuda_cache():
        if cuda_available:
            torch.cuda.empty_cache()
    
    # Print initial memory usage
    print(f"\n=== Memory Usage Statistics ===")
    print(f"Initial GPU memory allocated: {cuda_memory_allocated():.3f} GB")
    print(f"Initial GPU memory reserved: {cuda_memory_reserved():.3f} GB")
    
    # First, clear any existing cache
    gc.collect()
    clear_cuda_cache()
    
    # Run the function
    result = func(*args, **kwargs)
    
    # Print memory usage right after function execution
    print(f"\nGPU memory after function execution: {cuda_memory_allocated():.3f} GB")
    print(f"GPU memory reserved after execution: {cuda_memory_reserved():.3f} GB")
    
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
        clear_cuda_cache()
        print(f"GPU memory after cleanup #{i+1}: {cuda_memory_allocated():.3f} GB")
    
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
    clear_cuda_cache()
    
    # Print final memory usage
    print(f"\nFinal GPU memory allocated: {cuda_memory_allocated():.3f} GB")
    print(f"Final GPU memory reserved: {cuda_memory_reserved():.3f} GB")
    print(f"=== End of Memory Statistics ===\n")
    
    # If we saved to CPU, now move back to the requested compute device.
    if is_dict_result:
        restored_result = {}
        for key, value in cpu_result.items():
            if isinstance(value, torch.Tensor):
                restored_result[key] = value.to(return_device) if return_device is not None else value
            else:
                restored_result[key] = value
        return restored_result
    
    return cpu_result
