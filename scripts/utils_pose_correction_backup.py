import numpy as np
import torch
from human_body_prior.models.ik_engine import IK_Engine
from human_body_prior.body_model.body_model import BodyModel
from colour import Color
from torch import nn

## pose estimation using l-bfgs optimization
def estimate_pose_and_update_body_params_LBFGS(smpl_landmarks, body_params, vposer_expr_dir, bm_fname, device=torch.device('cuda')):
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
    temp_bm =BodyModel(bm_fname)# bm_fname  # Already a BodyModel instance
    num_betas = temp_bm.shapedirs.shape[-1]
    print(f"Model requires {num_betas} shape parameters (betas)")
    
    # Create the IK engine with minimal history storage
    data_loss = torch.nn.MSELoss(reduction='sum')
     
    stepwise_weights = [{'data': 10., 'poZ_body': .01, 'betas': .5}]
    optimizer_args = {
        'type': 'LBFGS', 
        'max_iter': 300, 
        'lr': 1, 
        'tolerance_change': 1e-4, 
        'history_size': 200
    }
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
            ik_res = ik_engine(source_pts, target_pts)
        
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