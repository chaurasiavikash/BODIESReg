

import os 
import cv2
import numpy as np
import pymeshlab
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


from scipy.ndimage import gaussian_filter
from scipy.ndimage import binary_fill_holes
import cv2
 

## mediapipe imports 
import mediapipe as mp
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision

import mediapipe.framework.formats.landmark_pb2 as landmark_pb2

 

# utils functions 

import gc
import os
import os.path as osp
import time
import numpy as np
import torch
import torch.optim as optim
import trimesh
import open3d as o3d
import tempfile
import sys
#BodyModel, c2c, colors, compute_loss, save_vertices_for_visualization, optimized_mesh_params, save_point_clouds, align_point_cloud

# Force garbage collection to free memory
gc.collect()

# GPU setup and memory monitoring
def c2c(tensor):
    if isinstance(tensor, np.ndarray): return tensor
    return tensor.detach().cpu().numpy()

# Device setup with MPS support for macOS M1
if torch.cuda.is_available():
    comp_device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    comp_device = torch.device("mps")
else:
    comp_device = torch.device("cpu")

#from body_visualizer.tools.vis_tools import colors
 

colors = {
    'pink': [.6, .0, .4],
    'purple': [.9, .7, .7],
    'cyan': [.7, .75, .5],
    'red': [1.0, 0.0, 0.0],

    'green': [.0, 1., .0],
    'yellow': [1., 1., 0],
    'brown': [.5, .2, .1],
    'brown-light': [0.654, 0.396, 0.164],
    'blue': [.0, .0, 1.],

    'offwhite': [.8, .9, .9],
    'white': [1., 1., 1.],
    'orange': [1., .2, 0],

    'grey': [.7, .7, .7],
    'grey-blue': [0.345, 0.580, 0.713],
    'black': np.zeros(3),
    'white': np.ones(3),

    'yellowg': [0.83, 1, 0],
}
# Configuration parameters
import os
 
class Config:
    """Configuration class to hold all parameters."""
    
    def __init__(self, obj_file_name, input_dir, output_dir, gender, model_name):
        # Base path setup
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        
        # Key directories
        self.support_dir = os.path.join(project_root, 'support_data')

        self.input_dir = input_dir#os.path.join(project_root, input_dir)
        self.results_dir = os.path.join(project_root, 'results')

        if output_dir is not None:
            self.results_dir = output_dir
         

        self.html_folder = os.path.join(project_root, 'utils_html')
        
        # Data and model files
        self.amass_npz_fname = os.path.join(self.support_dir,  'pretrained_models', 'dmpl_sample.npz')
        self.vposer_expr_dir = os.path.join(self.support_dir,    'vposer_v2_05')
        self.vposer_body_model_dir = os.path.join(self.support_dir, 'body_models', model_name, gender, 'model.npz')
        self.pose_detection_model = os.path.join(self.support_dir,  'pretrained_models', 'pose_landmarker_heavy.task')
        self.template_segmentation =os.path.join(self.support_dir,  'json_files',  'smpl_vert_segmentation.json')
        self.body_parts_joints_path  = os.path.join(self.support_dir,  'json_files', 'body_parts_to_joints.json')
        # Model and optimization settings
        self.colors_file = os.path.join(self.support_dir,  'json_files',  'smpl_part_colors.json')
        self.smpl_faces = os.path.join(self.support_dir, 'pretrained_models',  'smpl_faces.npy')

        self.num_betas = 16  # AMASS stores 16 betas; use as-is (no padding)
        # DMPLs are only supported by SMPL/SMPLH – disable for smplx
        self.num_dmpls = None if model_name == 'smplx' else 16
        self.subject_gender = gender
        self.model_name = model_name
        self.learning_rate = 0.01
        self.iterations = {
            'first_stage': 3000,
            'second_stage': 10000
        }
        # Build the optimisation parameter list: exclude 'dmpls' for smplx
        _first_stage_params = ['root_orient', 'pose_body', 'betas', 'trans', 'pose_hand']
        if model_name != 'smplx':
            _first_stage_params.append('dmpls')
        self.to_optimize = {
            'first_stage': _first_stage_params,
            'second_stage': ['betas']  # Focus on shape parameters in second stage
        }
        self.param_weights = {
        'pose_body': 5.0,   # Heavily penalize body pose changes
        'pose_hand': 5.0,    # Moderately penalize hand pose changes
        'betas': 1.0,        # Normal penalty for shape parameters
        'trans': 0.1,        # Low penalty for translation
        'root_orient': 0.5,  # Low-moderate penalty for root orientation
        }
 

        self.file_name = obj_file_name
        self.obj_file = os.path.join(self.input_dir, obj_file_name)
        self.downsampled_file = f"{self.support_dir}{obj_file_name}_downsample.obj"

        # Set up result paths
        os.makedirs(self.results_dir, exist_ok=True)
        self.setup_result_paths(obj_file_name, self.results_dir)
        
        # Set up additional model paths
        self._setup_model_paths()
        
        # Set up visualization parameters
        self._setup_visualization_params()
        
    def setup_result_paths(self, obj_file_name, results_dir):
        """
        Set up organized file paths for saving results.
        Args:
            obj_file_name: Name of the object file
            results_dir: Base directory for results
        """
        # Extract base name without extension
        base_name = os.path.splitext(obj_file_name)[0]
        # Create a dedicated folder for this object
        object_dir = os.path.join(results_dir, base_name)
        os.makedirs(object_dir, exist_ok=True)
        # Store the object directory for reference
        self.object_dir = object_dir
        # Set up all file paths within this directory
        self.parameter_file = os.path.join(object_dir, "parameters.pt")

        ## saving transformation from original to smpl so that we can apply inverse of it to the smpl vertices and joints to get them in the original space
        self.transformation_path = os.path.join(object_dir, "transformation.json")    # transformation from original to smpl space , we will apply inverse of this transformation to the smpl vertices and joints to get them in the original space
        ## correspondence between smpl and original vertices
        self.correspondence_original_smpl = os.path.join(object_dir, "correspondence_original_smpl.npy")  # correspondence between original vertices and smpl vertices (index of smpl vertex for each original target vertex)
        ## correspondence between smpl and aligned vertices
        self.correspondence_aligned_smpl = os.path.join(object_dir, "correspondence_aligned_smpl.npy")    # correspondence between aligned input vertices and smpl vertices (index of aligned input vertex for each smpl vertex)
        self.error_file = os.path.join(object_dir, "error.png")                # visualization of the error between the aligned input vertices and smpl vertices
        self.joints_original_path = os.path.join(object_dir, "joints_original.json") # registered smpl joints in the original coordinate system (after applying inverse transformation to the smpl joints)
        self.joints_smpl_path = os.path.join(object_dir, "joints_smpl.json")   # registered smpl joints in the smpl coordinate system
        self.registered_vertices = os.path.join(object_dir, "registered_vertices_original_frame.npy")  # registered vertices in the original space obtained by original_vertices[correspondence]
        self.transformed_smpl_vertices = os.path.join(object_dir, "transformed_smpl_vertices.npy")  # transformed smpl vertices in the original space obtained by applying inverse transformation to the smpl vertices
        self.smpl_vertices = os.path.join(object_dir, "smpl_vertices.npy")                             # smpl vertices in smpl frame
        self.aligned_vertices = os.path.join(object_dir, "aligned_vertices.npy")                       # aligned input vertices in smpl frame
        self.smpl_object = os.path.join(object_dir, "smpl_object.obj")                                 # smpl mesh in the smpl coordinate system
        self.segmentation = os.path.join(object_dir, "segmentation.json")                              # segmentation of registered vertices
        self.segmentation_reduced = os.path.join(object_dir, "segmentation_reduced.json")              # segmentation of registered vertices into 6 parts (head, torso, left arm, right arm, left leg, right leg)
        self.processed_data = os.path.join(object_dir, "processed_data.json")                          # all the data (vertices, joints, segmentation, etc) saved in a json file for easy loading in the future
        self.final_registration = os.path.join(object_dir, "original_registration_cloud.png")            # visualization of the final registration result
        # error files
        self.chamfer_distance_file = os.path.join(object_dir, "chamfer_distance.txt")
        self.hausdroff_distance_file = os.path.join(object_dir, "hausdroff_distance.txt")
        self.rms_error_file = os.path.join(object_dir, "rms_error.txt")
        self.v2v_error_path = os.path.join(object_dir, "v2v_error.txt")
        self.v2v_error_path_original = os.path.join(object_dir, "v2v_error_original.txt")
        self.volume_error_file = os.path.join(object_dir, "volume_error.txt")
          
    def _setup_model_paths(self):
        """Set up paths for model files and weights."""
        # Model checkpoint and weights
        self.checkpoint_dir = os.path.join(self.support_dir, 'checkpoints')
        self.smplx_model_dir = os.path.join(self.support_dir, 'models', 'smplx')
        self.smpl_model_dir = os.path.join(self.support_dir, 'models', 'smpl')
        
        # Additional model resources
        self.template_mesh = os.path.join(self.support_dir, 'templates', f'{self.model_name}_{self.subject_gender}.obj')
        self.joint_regressor = os.path.join(self.support_dir, 'regressors', f'{self.model_name}_joint_regressor.npy')
        self.skinning_weights = os.path.join(self.support_dir, 'weights', f'{self.model_name}_skinning_weights.npy')
        
        # Segmentation data
        self.segmentation_template = os.path.join(self.support_dir, 'segmentation', f'{self.model_name}_segments.json')
        
    def _setup_visualization_params(self):
        """Set up parameters for visualization."""
        # Visualization settings
        self.vis_settings = {
            'point_size': 2.0,
            'line_width': 1.0,
            'joint_radius': 3.0,
            'colors': {
                'original': [0.7, 0.7, 1.0],  # Light blue
                'registered': [1.0, 0.7, 0.7],  # Light red
                'joints': [0.2, 0.8, 0.2],  # Green
                'skeleton': [0.8, 0.8, 0.2],  # Yellow
                'error_min': [0.0, 1.0, 0.0],  # Green
                'error_max': [1.0, 0.0, 0.0]   # Red
            }
        }
        
        # HTML template settings
        self.html_template = os.path.join(self.html_folder, 'template.html')
        self.html_output = os.path.join(self.object_dir, 'visualization.html')
        
    def get_optimization_params(self, stage='first_stage'):
        """
        Get optimization parameters based on the stage.
        
        Args:
            stage: Optimization stage ('first_stage' or 'second_stage')
            
        Returns:
            Dictionary of optimization parameters
        """
        if stage not in self.iterations:
            raise ValueError(f"Stage {stage} not recognized. Use 'first_stage' or 'second_stage'")
        
        return {
            'learning_rate': self.learning_rate,
            'iterations': self.iterations[stage],
            'beta_loss_weight': 0.1 if stage == 'first_stage' else 1.0,
            'pose_loss_weight': 0.1 if stage == 'first_stage' else 10.0,
            'joint_loss_weight': 10.0,
            'shape_loss_weight': 1.0,
            'smooth_loss_weight': 0.1 if stage == 'first_stage' else 1.0
        }
        
    def save_config(self):
        """Save configuration parameters to a JSON file."""
        import json
        
        # Prepare a dictionary with all parameters
        config_dict = {
            'model_settings': {
                'gender': self.subject_gender,
                'model_name': self.model_name,
                'num_betas': self.num_betas,
                'num_dmpls': self.num_dmpls
            },
            'optimization': {
                'learning_rate': self.learning_rate,
                'iterations': self.iterations
            },
            'paths': {
                'object_file': self.obj_file,
                'results_dir': self.object_dir,
                'model_dir': self.vposer_body_model_dir
            }
        }
        
        # Save to file
        config_file = os.path.join(self.object_dir, 'config.json')
        with open(config_file, 'w') as f:
            json.dump(config_dict, f, indent=4)
        
        return config_file
    
    def __str__(self):
        """String representation of the configuration."""
        return f"Config(model={self.model_name}, gender={self.subject_gender}, file={self.file_name})"
    
    def __repr__(self):
        """Representation of the configuration."""
        return self.__str__()


def load_body_model(config):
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

    # DMPLs are only supported by SMPL/SMPLH – skip entirely for smplx
    if config.model_name == 'smplx':
        body_model = BodyModel(
            bm_fname=bm_fname,
            num_betas=config.num_betas,
            num_dmpls=None,
            dmpl_fname=None
        ).to(comp_device)
    else:
        dmpl_fname = osp.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
        body_model = BodyModel(
            bm_fname=bm_fname,
            num_betas=config.num_betas,
            num_dmpls=config.num_dmpls,
            dmpl_fname=dmpl_fname
        ).to(comp_device)
    
    # Extract face indices for mesh creation
    faces = c2c(body_model.f)
    
    return body_model, faces

def load_amass_parameters(config, bm):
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
        'betas': torch.Tensor(bdata['betas'][:config.num_betas]).unsqueeze(0).to(comp_device),  # Body shape parameters
    }
    # DMPLs only for SMPL/SMPLH – smplx doesn't support them
    if config.model_name != 'smplx' and 'dmpls' in bdata:
        body_params['dmpls'] = torch.Tensor(bdata['dmpls'][0:1, :config.num_dmpls]).to(comp_device)
    
    # Generate the body model output
    body_output = bm(**body_params)
    
    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    vertices = body_mesh.vertices
    
    return body_params, body_mesh, vertices


def optimize_body_parameters(input_vertices, body_params, bm, params_to_optimize, segmentation_indices=None, register="full", correspondences=None,
                           num_iterations=3000, learning_rate=0.01, param_weights=None):
    """
    Optimizes the SMPL parameters to fit the input point cloud with parameter-specific penalties.
    
    Args:
        input_vertices: Target input vertices for matching (numpy array)
        body_params: Initial body parameters dictionary
        bm: The BodyModel instance
        params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
        segmentation_indices: Indices of vertices to use for optimization (None for all)
        register: Registration mode ('full' or 'partial')
        correspondences: Optional correspondences between input and model
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for the optimizer
        param_weights: Dictionary mapping parameter names to their regularization weights
                       e.g., {'pose_body': 10.0, 'pose_hand': 5.0} (higher = more penalized)
    
    Returns:
        optimized_params: Dictionary of optimized parameters
    """
    import time
    import torch
    import torch.optim as optim
    
    # Start timing
    start_time = time.time()
    
    # Set default parameter weights if not provided
    if param_weights is None:
        param_weights = {param: 1.0 for param in params_to_optimize}
    else:
        # Fill in missing weights with default value 1.0
        for param in params_to_optimize:
            if param not in param_weights:
                param_weights[param] = 1.0
    
    print("Parameter weights:")
    for param, weight in param_weights.items():
        if param in params_to_optimize:
            print(f"  {param}: {weight}")
    
    # When segmentation is not provided
    if segmentation_indices is None:
        body_output = bm(**body_params)
        # Extract vertices
        model_vertices = body_output.v[0]  # Shape: [num_vertices, 3]
        segmentation_indices = np.array(range(len(model_vertices)))
    
    # Convert input vertices to a PyTorch tensor if not already
    if not isinstance(input_vertices, torch.Tensor):
        input_vertices = torch.tensor(input_vertices, dtype=torch.float32, device=comp_device)
    
    # Create a working copy of the parameters
    params_copy = {k: v.clone() for k, v in body_params.items()}
    
    # Store initial parameter values for regularization reference
    initial_params = {param_name: params_copy[param_name].clone().detach() 
                     for param_name in params_to_optimize if param_name in params_copy}
    
    # Prepare parameters for optimization
    parameters = []
    param_names = []  # Keep track of parameter names in the same order
    for param_name in params_to_optimize:
        if param_name in params_copy:
            # Make parameter requires gradient
            param = params_copy[param_name].clone().detach().requires_grad_(True)
            params_copy[param_name] = param
            parameters.append(param)
            param_names.append(param_name)
        else:
            print(f"Warning: Parameter '{param_name}' not found in body parameters.")
    
    # Set up the optimizer
    optimizer = optim.Adam(parameters, lr=learning_rate)
    
    # Optimization loop
    losses = []
    for iteration in range(num_iterations):
        optimizer.zero_grad()
        
        # Update the parameters dictionary with current values
        for param_name, param in zip(param_names, parameters):
            params_copy[param_name] = param
        
        # Forward pass through the body model
        body_output = bm(**params_copy)
        
        # Extract vertices
        model_vertices = body_output.v[0]  # Shape: [num_vertices, 3]
        
        # Compute the base loss (chamfer distance between model and target vertices)
        base_loss = chamfer_distance(model_vertices[segmentation_indices], input_vertices, register, correspondences)
        
        # Add parameter-specific regularization terms
        reg_loss = 0.0
        for i, (param_name, param) in enumerate(zip(param_names, parameters)):
            # Calculate deviation from initial parameter value
            if param_name in initial_params:
                # Apply parameter-specific weight
                weight = param_weights.get(param_name, 1.0)
                param_deviation = torch.norm(param - initial_params[param_name]) * weight
                reg_loss += param_deviation
        
        # Combine losses
        loss = base_loss + reg_loss * 0.001  # Scale regularization to be comparable to base loss
        losses.append(loss.item())
        
        # Print the loss at regular intervals
        if iteration % 100 == 0:
            print(f"Iteration {iteration}: Base Loss = {base_loss.item():.6f}, Reg Loss = {reg_loss.item():.6f}, Total = {loss.item():.6f}")
        
        # Backpropagation and optimization step
        loss.backward()
        optimizer.step()
    
    # End timing
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds")
    
    # Create the final optimized parameters dictionary
    optimized_params = {k: v.clone() for k, v in body_params.items()}
    for param_name, param in zip(param_names, parameters):
        optimized_params[param_name] = param.detach()
    
    return optimized_params



def finetune_optimized_body_parameters(input_vertices, body_params, bm, params_to_optimize, 
                            num_iterations=3000, learning_rate=0.01):
    """
    Optimizes the SMPL parameters to fit the input point cloud.
    
    Args:
        input_vertices: Target input vertices for matching (numpy array)
        body_params: Initial body parameters dictionary
        bm: The BodyModel instance
        params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for the optimizer
    
    Returns:
        optimized_params: Dictionary of optimized parameters
    """
    import time
    import torch
    import torch.optim as optim
    
    # Start timing
    start_time = time.time()
    
    # Convert input vertices to a PyTorch tensor if not already
    if not isinstance(input_vertices, torch.Tensor):
        input_vertices = torch.tensor(input_vertices, dtype=torch.float32, device=comp_device)
    
    # Create a working copy of the parameters
    params_copy = {k: v.clone() for k, v in body_params.items()}
    
    # Prepare parameters for optimization
    parameters = []
    for param_name in params_to_optimize:
        if param_name in params_copy:
            # Make parameter requires gradient
            param = params_copy[param_name].clone().detach().requires_grad_(True)
            params_copy[param_name] = param
            parameters.append(param)
        else:
            print(f"Warning: Parameter '{param_name}' not found in body parameters.")
    
    # Set up the optimizer
    optimizer = optim.Adam(parameters, lr=learning_rate)
    
    # Optimization loop
    losses = []
    for iteration in range(num_iterations):
        optimizer.zero_grad()
        
        # Update the parameters dictionary with current values
        for param_name, param in zip(params_to_optimize, parameters):
            params_copy[param_name] = param
        
        # Forward pass through the body model
        body_output = bm(**params_copy)
        
        # Extract vertices
        model_vertices = body_output.v[0]  # Shape: [num_vertices, 3]
        
        # Compute the loss (chamfer distance between model and target vertices)
        loss = torch.mean((model_vertices - input_vertices) ** 2)
        losses.append(loss.item())
        
        # Print the loss at regular intervals
        if iteration % 100 == 0:
            print(f"Iteration {iteration}: Loss = {loss.item():.6f}")
        
        # Backpropagation and optimization step
        loss.backward()
        optimizer.step()
    
    # End timing
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds")
    
    # Create the final optimized parameters dictionary
    optimized_params = {k: v.clone() for k, v in body_params.items()}
    for param_name, param in zip(params_to_optimize, parameters):
        optimized_params[param_name] = param.detach()
    
    return optimized_params
# def optimize_pose_to_landmarks(smpl_landmarks, body_params, bm, params_to_optimize,
#                                num_iterations=3000, learning_rate=0.01, comp_device=None,
#                                exclude_indices=[0]):  # Added exclude_indices parameter
#     """
#     Optimizes the SMPL parameters to fit the detected landmarks, excluding specific indices.
    
#     Args:
#         smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks
#         body_params: Initial body parameters dictionary
#         bm: The BodyModel instance
#         params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
#         num_iterations: Number of optimization iterations
#         learning_rate: Learning rate for the optimizer
#         comp_device: Computation device (cuda or cpu)
#         exclude_indices: List of landmark indices to exclude from optimization (default: [0])
        
#     Returns:
#         optimized_params: Dictionary of optimized parameters
#     """
#     import time
#     import torch
#     import torch.optim as optim
#     import numpy as np
    
#     # Ensure we have a computation device
#     if comp_device is None:
#         comp_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # Helper function to compute loss between model joints and target landmarks
#     def compute_joint_landmark_loss(model_joints, target_landmarks, joint_indices, target_indices):
#         # Extract only the relevant joints using the indices
#         relevant_model_joints = model_joints[joint_indices]
        
#         # Convert target landmarks to tensor if it's not already
#         if isinstance(target_landmarks, np.ndarray):
#             target_landmarks = torch.tensor(target_landmarks, dtype=torch.float32).to(comp_device)
            
#         # Compute MSE loss
#         loss = torch.mean((relevant_model_joints - target_landmarks) ** 2)
#         return loss
    
#     # Start timing
#     start_time = time.time()
    
#     # Get the indices of detected landmarks, filtering out excluded indices
#     all_indices = smpl_landmarks['indices']
#     relevant_indices = [idx for idx in all_indices if idx not in exclude_indices and 1 <= idx <= 21]
    
#     print(f"Optimizing for {len(relevant_indices)} detected landmarks (indices 1-21, excluding {exclude_indices})")
#     print(f"Using landmarks: {relevant_indices}")
    
#     # Create target landmarks tensor and corresponding indices for model joints
#     target_points = []
#     joint_indices = []  # Corresponding indices in the model joints
    
#     for idx in relevant_indices:
#         target_points.append(smpl_landmarks['points'][idx])
#         joint_indices.append(idx)  # The index in the model joints is the same as the landmark index
        
#     target_landmarks = torch.tensor(target_points, dtype=torch.float32).to(comp_device)
#     joint_indices = torch.tensor(joint_indices, dtype=torch.long).to(comp_device)
    
#     # Create mapping for visualization and reporting
#     landmark_mapping = {i: idx for i, idx in enumerate(relevant_indices)}
    
#     # Create a working copy of the parameters
#     params_copy = {k: v.clone() for k, v in body_params.items()}
    
#     # Prepare parameters for optimization
#     parameters = []
#     for param_name in params_to_optimize:
#         if param_name in params_copy:
#             # Make parameter requires gradient
#             param = params_copy[param_name].clone().detach().requires_grad_(True)
#             params_copy[param_name] = param
#             parameters.append(param)
#         else:
#             print(f"Warning: Parameter '{param_name}' not found in body parameters.")
    
#     # Set up the optimizer
#     optimizer = optim.Adam(parameters, lr=learning_rate)
    
#     # Optional: learning rate scheduler
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer, mode='min', factor=0.5, patience=200, verbose=True, min_lr=1e-6
#     )
    
#     # Optimization loop
#     losses = []
#     best_loss = float('inf')
#     best_params = None
    
#     for iteration in range(num_iterations):
#         optimizer.zero_grad()
        
#         # Update the parameters dictionary with current values
#         for param_name, param in zip(params_to_optimize, parameters):
#             params_copy[param_name] = param
        
#         # Forward pass through the body model
#         body_output = bm(**params_copy)
        
#         # Extract the joint positions (first 22 joints for SMPL)
#         num_joints = 22
#         joints = body_output.Jtr[0, :num_joints]  # Shape: [22, 3]
        
#         # Compute the loss between model joints and target landmarks
#         # Using indices 1-21 for both model joints and landmarks
#         loss = compute_joint_landmark_loss(joints, target_landmarks, joint_indices, relevant_indices)
#         losses.append(loss.item())
        
#         # Save best parameters
#         if loss.item() < best_loss:
#             best_loss = loss.item()
#             best_params = {k: v.clone().detach() for k, v in params_copy.items()}
            
#             # Print more detailed loss info when we find a better solution
#             if iteration % 100 == 0 or iteration == num_iterations - 1:
#                 # Calculate per-joint errors for reporting
#                 with torch.no_grad():
#                     joint_errors = torch.sqrt(torch.sum((joints[joint_indices] - target_landmarks)**2, dim=1))
#                     avg_error = torch.mean(joint_errors).item()
#                     max_error = torch.max(joint_errors).item()
#                     max_error_idx = torch.argmax(joint_errors).item()
#                     max_error_joint = relevant_indices[max_error_idx]
                    
#                     print(f"  Avg error: {avg_error:.4f}, Max error: {max_error:.4f} at joint {max_error_joint}")
        
#         # Print the loss at regular intervals
#         if iteration % 100 == 0:
#             print(f"Iteration {iteration}: Loss = {loss.item():.6f}")
        
#         # Backpropagation and optimization step
#         loss.backward()
#         optimizer.step()
        
#         # Update learning rate
#         scheduler.step(loss)
    
#     # End timing
#     # End timing
#     end_time = time.time()
#     print(f"Optimization completed in {end_time - start_time:.2f} seconds")
#     print(f"Best loss achieved: {best_loss:.6f}")
    
#     # Use the best parameters if we found a better solution
#     if best_params is not None:
#         optimized_params = best_params
#     else:
#         # Create the final optimized parameters dictionary
#         optimized_params = {k: v.clone() for k, v in body_params.items()}
#         for param_name, param in zip(params_to_optimize, parameters):
#             optimized_params[param_name] = param.detach()
    
#     return optimized_params


def optimize_pose_to_landmarks(smpl_landmarks, body_params, bm, params_to_optimize,
                               num_iterations=3000, learning_rate=0.01, comp_device=None):
    """
    Optimizes the SMPL parameters to fit the detected landmarks.
    
    Args:
        smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks
        body_params: Initial body parameters dictionary
        bm: The BodyModel instance
        params_to_optimize: List of parameters to optimize (e.g., ['pose_body', 'betas'])
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for the optimizer
        comp_device: Computation device (cuda or cpu)
        
    Returns:
        optimized_params: Dictionary of optimized parameters
    """
    import time
    import torch
    import torch.optim as optim
    import numpy as np
    
    # Ensure we have a computation device
    if comp_device is None:
        if torch.cuda.is_available():
            comp_device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            comp_device = torch.device("mps")
        else:
            comp_device = torch.device("cpu")
    
    # Helper function to compute loss between model joints and target landmarks
    def compute_joint_landmark_loss(model_joints, target_landmarks, relevant_indices):
        # Extract only the relevant joints using the indices
        relevant_model_joints = model_joints[relevant_indices]
        
        # Convert target landmarks to tensor if it's not already
        if isinstance(target_landmarks, np.ndarray):
            target_landmarks = torch.tensor(target_landmarks, dtype=torch.float32).to(comp_device)
            
        # Compute MSE loss
        loss = torch.mean((relevant_model_joints - target_landmarks) ** 2)
        return loss
    
    # Start timing
    start_time = time.time()
    
    # Get the indices of detected landmarks
    relevant_indices = smpl_landmarks['indices']
    print(f"Optimizing for {len(relevant_indices)} detected landmarks: {relevant_indices}")
    
    # Create target landmarks tensor
    target_points = []
    for idx in relevant_indices:
        target_points.append(smpl_landmarks['points'][idx])
    target_landmarks = torch.tensor(target_points, dtype=torch.float32).to(comp_device)
    
    # Create a working copy of the parameters
    params_copy = {k: v.clone() for k, v in body_params.items()}
    
    # Prepare parameters for optimization
    parameters = []
    for param_name in params_to_optimize:
        if param_name in params_copy:
            # Make parameter requires gradient
            param = params_copy[param_name].clone().detach().requires_grad_(True)
            params_copy[param_name] = param
            parameters.append(param)
        else:
            print(f"Warning: Parameter '{param_name}' not found in body parameters.")
    
    # Set up the optimizer
    optimizer = optim.Adam(parameters, lr=learning_rate)
    
    # Optional: learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=200,   min_lr=1e-6
    )
    
    # Optimization loop
    losses = []
    best_loss = float('inf')
    best_params = None
    
    for iteration in range(num_iterations):
        optimizer.zero_grad()
        
        # Update the parameters dictionary with current values
        for param_name, param in zip(params_to_optimize, parameters):
            params_copy[param_name] = param
        
        # Forward pass through the body model
        body_output = bm(**params_copy)
        
        # Extract the joint positions (first 22 joints for SMPL)
        num_joints = 22
        joints = body_output.Jtr[0, :num_joints]  # Shape: [22, 3]
        
        # Compute the loss between model joints and target landmarks
        loss = compute_joint_landmark_loss(joints, target_landmarks, relevant_indices)
        losses.append(loss.item())
        
        # Save best parameters
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_params = {k: v.clone().detach() for k, v in params_copy.items()}
        
        # Print the loss at regular intervals
        if iteration % 100 == 0:
            print(f"Iteration {iteration}: Loss = {loss.item():.6f}")
        
        # Backpropagation and optimization step
        loss.backward()
        optimizer.step()
        
        # Update learning rate
        scheduler.step(loss)
    
    # End timing
    end_time = time.time()
    print(f"Optimization completed in {end_time - start_time:.2f} seconds")
    print(f"Best loss achieved: {best_loss:.6f}")
    
    # Use the best parameters if we found a better solution
    if best_params is not None:
        optimized_params = best_params
    else:
        # Create the final optimized parameters dictionary
        optimized_params = {k: v.clone() for k, v in body_params.items()}
        for param_name, param in zip(params_to_optimize, parameters):
            optimized_params[param_name] = param.detach()
    
    return optimized_params
### mesh preprocessing code 
# def downsample_original_vertices(transformed_mesh, config, input_count, target_count):
#     # Step 1: Downsample if needed
#     if input_count > target_count:
#         try:
#             # Use PyMeshLab for decimation
#             ms = pymeshlab.MeshSet()
            
#             # CHANGE: Create a PyMeshLab mesh from Open3D mesh
#             if hasattr(transformed_mesh, 'vertices'):  # It's an Open3D mesh
#                 vertices = np.asarray(transformed_mesh.vertices)
#                 faces = np.asarray(transformed_mesh.triangles)
#             else:  # It's a numpy array of vertices
#                 vertices = transformed_mesh
#                 # Load original mesh to get faces
#                 original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
#                 faces = np.asarray(original_mesh.triangles)
            
#             # Create mesh in PyMeshLab
#             m = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces)
#             ms.add_mesh(m)
            
#             # Apply decimation
#             ms.apply_filter(
#                 'meshing_decimation_quadric_edge_collapse',
#                 targetfacenum=target_count,
#                 qualitythr=0.2,
#                 preserveboundary=False,
#                 preservetopology=False,
#                 optimalplacement=True
#             )
            
#             # Extract vertices directly
#             mesh = ms.current_mesh()
#             decimated_vertices = mesh.vertex_matrix()
#             print(f"After PyMeshLab decimation: {len(decimated_vertices)} vertices")
            
#         except Exception as e:
#             print(f"PyMeshLab decimation failed: {e}")
#             print("Using Open3D voxel downsampling instead")
            
#             # Create a point cloud for voxel downsampling
#             temp_pcd = o3d.geometry.PointCloud()
            
#             # CHANGE: Handle both mesh and vertices input
#             if hasattr(transformed_mesh, 'vertices'):  # It's an Open3D mesh
#                 temp_pcd.points = transformed_mesh.vertices
#             else:  # It's a numpy array
#                 temp_pcd.points = o3d.utility.Vector3dVector(transformed_mesh)
            
#             # Fallback to voxel downsampling
#             voxel_size = 0.01 * (input_count / target_count)**(1/3)
#             downsampled_pcd = temp_pcd.voxel_down_sample(voxel_size=voxel_size)
#             decimated_vertices = np.asarray(downsampled_pcd.points)
#             print(f"After voxel downsampling: {len(decimated_vertices)} vertices")
#     else:
#         # CHANGE: Handle both mesh and vertices input
#         if hasattr(transformed_mesh, 'vertices'):  # It's an Open3D mesh
#             decimated_vertices = np.asarray(transformed_mesh.vertices)
#         else:  # It's a numpy array
#             decimated_vertices = transformed_mesh
    
#     # Step 2: Exact point count matching
#     current_count = len(decimated_vertices)
    
#     if current_count > target_count:
#         # Downsample to exact count
#         indices = np.linspace(0, current_count-1, target_count, dtype=int)
#         matched_vertices = decimated_vertices[indices]
#     elif current_count < target_count:
#         # Upsample to exact count
#         to_add = target_count - current_count
#         indices = np.random.choice(current_count, to_add, replace=True)
#         noise = np.random.normal(0, 0.001, (to_add, 3))
#         extra_points = decimated_vertices[indices] + noise
#         matched_vertices = np.vstack([decimated_vertices, extra_points])
#     else:
#         matched_vertices = decimated_vertices
    
#     return matched_vertices

def load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices):
    """
    Optimized version that eliminates redundant downsampling operations.
    
    Pipeline:
    1. Load original mesh (high resolution)
    2. Downsample once for alignment calculation 
    3. Calculate alignment parameters using downsampled data
    4. Apply transformation to original high-res mesh
    5. Downsample the transformed mesh to get final aligned vertices
    
    Args:
        config: Configuration object
        smpl_vertices: Vertices of the SMPL mesh for alignment
        
    Returns:
        aligned_input_vertices: Final downsampled aligned vertices
        original_vertices: Original untransformed vertices
        transformed_mesh: Open3D mesh object with all transformations applied
        transformation_params: Combined transformation parameters
    """
    import open3d as o3d
    import numpy as np
    from scipy.spatial import ConvexHull
    
    print(f"Loading mesh file: {config.obj_file}")
    
    # Step 1: Load original mesh (high resolution)
    extension = config.obj_file.split('.')[-1].lower()
    
    if extension in ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']:
        original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
        original_vertices = np.asarray(original_mesh.vertices)
        original_faces = np.asarray(original_mesh.triangles)
        
        # Handle colors
        has_colors = original_mesh.has_vertex_colors()
        if has_colors:
            print(f"Original {extension} mesh has vertex colors - these will be preserved")
            original_colors = np.asarray(original_mesh.vertex_colors)
        else:
            print(f"Original {extension} mesh does not have vertex colors")
            original_colors = None
    else:
        raise ValueError(f"Unsupported file format: {extension}")

    input_count = len(original_vertices)
    target_count = 10000  ## we register against downsampled version first for a faster optimization. So instead of working with the 1 million vertices, we will work with 10k vertices for the alignment and transformation calculation. After we get the transformation parameters, we will apply it to the original high resolution mesh and then downsample it to get the final aligned vertices.

    print(f"Loaded mesh with {input_count} vertices, target: {target_count}")
    
    # Step 2: Downsample ONCE for alignment calculation (if needed)
    # Only downsample if the mesh is significantly larger than the target count (>15000 vertices).
    # Meshes close to the target count (e.g. ~10k-15k) are used as-is to preserve resolution.
    if input_count > target_count and input_count > 15000:
        print("Downsampling for alignment calculation...")
        downsampled_for_alignment = downsample_original_vertices(
            original_vertices, config, input_count, target_count
        )
    else:
        print(f"Skipping downsampling (input_count={input_count} not significantly above target={target_count})")
        downsampled_for_alignment = original_vertices.copy()
    
    # Step 3: Calculate alignment parameters using downsampled data
    print("Calculating alignment parameters...")
    aligned_vertices_temp, transform_params = align_and_get_transform(
        downsampled_for_alignment, smpl_vertices
    )
    
    # Step 4: Apply mass-preserving scaling calculation
    print("Calculating mass-preserving scaling...")
    try:
        input_hull = ConvexHull(aligned_vertices_temp)
        target_hull = ConvexHull(smpl_vertices)
        
        volume_ratio = target_hull.volume / input_hull.volume
        mass_scale_factor = volume_ratio ** (1/3)
        print(f"Volume-preserving scale factor: {mass_scale_factor:.4f}")
        
        # Store mass-preserving parameters
        transform_params['mass_scale_factor'] = mass_scale_factor
        transform_params['mass_volume_ratio'] = volume_ratio
        
    except Exception as e:
        print(f"Convex hull calculation failed: {e}, using bounding box method")
        
        # Fallback to bounding box method
        input_volume = np.prod(np.max(aligned_vertices_temp, axis=0) - np.min(aligned_vertices_temp, axis=0))
        target_volume = np.prod(np.max(smpl_vertices, axis=0) - np.min(smpl_vertices, axis=0))
        
        volume_ratio = target_volume / input_volume
        mass_scale_factor = volume_ratio ** (1/3)
        
        transform_params['mass_scale_factor'] = mass_scale_factor
        transform_params['mass_volume_ratio'] = volume_ratio
        transform_params['mass_method'] = 'bounding_box'
    
    # Step 5: Apply ALL transformations to original high-resolution mesh
    print("Applying complete transformation to high-resolution mesh...")
    transformed_vertices = apply_full_transformation(original_vertices, transform_params, smpl_vertices)
    
    # Step 6: Create transformed mesh with high resolution
    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    
    # Copy all mesh properties
    copy_mesh_properties(original_mesh, transformed_mesh, original_colors)
    
    # Step 7: Final downsample of transformed mesh to get aligned vertices
    # Only downsample if the mesh is significantly larger than the target count (>15000 vertices).
    print("Final downsampling of transformed mesh...")

    num_original_vertices = len(transformed_vertices)   ## number of vertices in the original mesh

    if num_original_vertices > target_count and num_original_vertices > 15000:
        aligned_vertices = downsample_original_vertices(
            transformed_mesh, config, num_original_vertices, target_count
        )
    else:
        print(f"Skipping final downsampling (input_count={num_original_vertices} not significantly above target={target_count})")
        aligned_vertices = np.asarray(transformed_mesh.vertices)
    
    ## if the original mesh is too dense, we dont need faces for creating solid images. so we will pass none in that case 
    if  num_original_vertices > 30000:
        original_faces = None
     

    # recalculating source centroid 
    transform_params ['source_centroid']=  np.mean(original_vertices,axis=0)

    print("Pipeline completed successfully!")
    return aligned_vertices, original_vertices, original_colors, transformed_mesh, original_faces, transform_params


def downsample_mesh(file_path, target_num_vertices, output_path=None):
    """
    Downsample a mesh using PyMeshLab to approximately the target number of vertices.
    
    Parameters:
    -----------
    file_path : str
        Path to the input .obj mesh file
    target_num_vertices : int
        Target number of vertices after downsampling
    output_path : str, optional
        Path to save the downsampled mesh. If None, saves in the same directory as input file
    
    Returns:
    --------
    str
        Path to the saved downsampled mesh file
    """
    # Validate input file
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")
    
    # Calculate target face number (approximation)
    # Assuming an average of 3 vertices per face
    target_count = int(target_num_vertices * 3 / 3)
    
    # Create MeshLab mesh set
    ms = pymeshlab.MeshSet()
    
    # Load the mesh
    ms.load_new_mesh(file_path)
    
    # Get original mesh info
    original_mesh = ms.current_mesh()
    original_vertices = len(original_mesh.vertex_matrix())
    print(f"Original mesh vertices: {original_vertices}")
    
    # Apply decimation
    ms.apply_filter(
        'meshing_decimation_quadric_edge_collapse',
        targetfacenum=target_count,
        qualitythr=0.2,
        preserveboundary=False,
        preservetopology=False,
        optimalplacement=True
    )
    
    # Get decimated mesh
    decimated_mesh = ms.current_mesh()
    decimated_vertices = len(decimated_mesh.vertex_matrix())
    print(f"After PyMeshLab decimation: {decimated_vertices} vertices")
    
    # Determine output path
    if output_path is None:
        # Create output filename
        base_name = os.path.splitext(file_path)[0]
        output_path = f"{base_name}_decimated_{decimated_vertices}verts.obj"
    
    # Save the decimated mesh
    ms.save_current_mesh(output_path)
    
    print(f"Downsampled mesh saved to: {output_path}")
    
    return output_path

# Example usage
# downsampled_mesh = downsample_mesh('/path/to/input/mesh.obj', 1000)


def visualize_two_point_clouds_plain(input_1, input_2, shift_distance=0, verbose=True, output_path=None, special_indices=None):
    """
    Create a visualization of two point clouds and save to file.
    
    Args:
        input_1: First point cloud as numpy array (N, 3)
        input_2: Second point cloud as numpy array (N, 3)
        shift_distance: Distance to shift point clouds apart for visualization
        output_path: Path to save the output image
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Ensure inputs are proper numpy arrays with correct shape
    input_1 = np.asarray(input_1)
    input_2 = np.asarray(input_2)
    
    # Check shapes and fix if needed
    if len(input_1.shape) != 2 or input_1.shape[1] != 3:
        print(f"Warning: Reshaping input_1 from {input_1.shape}")
        input_1 = np.reshape(input_1, (-1, 3))
        
    if len(input_2.shape) != 2 or input_2.shape[1] != 3:
        print(f"Warning: Reshaping input_2 from {input_2.shape}")
        input_2 = np.reshape(input_2, (-1, 3))
    
    print(f"Point cloud shapes: input_1 {input_1.shape}, input_2 {input_2.shape}")
    
    # Create figure with 3D subplot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    
    # Plot first point cloud (blue)
    points1 = input_1.copy()
    points1[:, 0] = points1[:, 0] - shift_distance
    ax.scatter(points1[:, 0], points1[:, 1], points1[:, 2], 
               c='blue', s=1, alpha=0.5, label='Point Cloud 1')
    
    # Plot second point cloud (red)
    points2 = input_2.copy()
    points2[:, 0] = points2[:, 0] + shift_distance
    ax.scatter(points2[:, 0], points2[:, 1], points2[:, 2], 
               c='red', s=1, alpha=0.5, label='Point Cloud 2')
    
    # Calculate centroids and plot them
    centroid_1 = np.mean(input_1, axis=0)
    centroid_2 = np.mean(input_2, axis=0)
    
    # Adjust centroid x-coordinates for shifted visualization
    centroid_1_shifted = centroid_1.copy()
    centroid_2_shifted = centroid_2.copy()
    centroid_1_shifted[0] -= shift_distance
    centroid_2_shifted[0] += shift_distance
    
    # # Plot centroids
    # ax.scatter(centroid_1_shifted[0], centroid_1_shifted[1], centroid_1_shifted[2], 
    #            c='black', s=30, label='Centroid 1')
    # ax.scatter(centroid_2_shifted[0], centroid_2_shifted[1], centroid_2_shifted[2], 
    #            c='black', s=30, label='Centroid 2')
    
    if special_indices is not None:
        print("plotting special points", special_indices)
        i = special_indices
        ax.scatter(points1[i, 0], points1[i, 1], points1[i, 2],  c='black', s=30, label='special1')
        ax.scatter(points2[i, 0], points2[i, 1], points2[i, 2],  c='black', s=30, label='special2')


    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Point Cloud Comparison')
    
    # Make axis limits the same for all views
    all_points = np.vstack([points1, points2])
    max_range = np.max(np.ptp(all_points, axis=0)) / 2
    mid = np.mean(all_points, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    # Add legend
    ax.legend()
    
    # Save figure
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")
    
    # After creating your plot and before plt.show()
    ax.set_facecolor('none')  # Transparent background
    ax.grid(False)  # Remove grid
    ax.set_xticks([])  # Remove x-axis ticks
    ax.set_yticks([])  # Remove y-axis ticks
    ax.set_zticks([])  # Remove z-axis ticks (for 3D plots)
    ax.set_xlabel('')  # Remove x-axis label
    ax.set_ylabel('')  # Remove y-axis label
    ax.set_zlabel('')  # Remove z-axis label (for 3D plots)
    ax.axis('off')  # Turn off axis lines and labels

    # For 3D plots, you may also want:
    ax.xaxis.pane.fill = False  # Remove x-pane fill
    ax.yaxis.pane.fill = False  # Remove y-pane fill 
    ax.zaxis.pane.fill = False  # Remove z-pane fill
    ax.xaxis.pane.set_edgecolor('w')  # White edges for panes
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')
    # Try to display, but don't fail if it doesn't work
    if verbose:
        try:
            plt.show()
        except Exception as e:
            print(f"Could not display interactive plot: {e}")
    
    return output_path

def create_mesh_projections(mesh, faces, output_dir='.', resolution=800, add_calibration=True):
    """
    Create front and side view projections from a mesh and return coordinate mapping info.
    
    Args:
        mesh: Open3D mesh
        output_dir: Directory to save projection images
        resolution: Image resolution (width and height in pixels)
        add_calibration: Whether to add calibration markers
        
    Returns:
        projection_info: Dictionary containing image paths and coordinate mapping information
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import os
    import matplotlib.colors as mcolors
    
     
    # Get mesh vertices
    vertices = np.asarray(mesh.vertices)
    
    # Get mesh colors if available, otherwise use default
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
        print("Using original mesh colors for projections")
    else:
        # Use a height-based gradient
        min_y = np.min(vertices[:, 1])
        max_y = np.max(vertices[:, 1])
        normalized_height = (vertices[:, 1] - min_y) / (max_y - min_y)
        
        colors = np.zeros((len(vertices), 3))
        colors[:, 0] = normalized_height  # Red increases with height
        colors[:, 2] = 1 - normalized_height  # Blue decreases with height
        print("Using height-based coloring for projections")
    
    # Get mesh bounds for each dimension
    x_min, x_max = np.min(vertices[:, 0]), np.max(vertices[:, 0])
    y_min, y_max = np.min(vertices[:, 1]), np.max(vertices[:, 1])
    z_min, z_max = np.min(vertices[:, 2]), np.max(vertices[:, 2])
    
    # Calculate center of mesh for consistent scaling
    center = np.array([
        (x_max + x_min) / 2,
        (y_max + y_min) / 2,
        (z_max + z_min) / 2
    ])
    
    # Calculate the largest dimension for consistent scaling across views
    max_dim = max(x_max - x_min, y_max - y_min, z_max - z_min)
    
    # Store mesh bounds and scaling information
    mesh_bounds = {
        'x_min': x_min, 'x_max': x_max,
        'y_min': y_min, 'y_max': y_max,
        'z_min': z_min, 'z_max': z_max,
        'center': center,
        'max_dim': max_dim
    }
    
    print(f"Mesh bounds: X [{x_min:.4f}, {x_max:.4f}], Y [{y_min:.4f}, {y_max:.4f}], Z [{z_min:.4f}, {z_max:.4f}]")
    print(f"Mesh center: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
    print(f"Max dimension: {max_dim:.4f}")
    
    # Create front view (XZ projection)
    front_image_path = os.path.join(output_dir,'front_view.png')

    print(f"front_image_path: {front_image_path}")
    print(f"Creating front view projection (XZ plane)...")
    front_info = create_projection_image(
        vertices,  colors, 'xz', front_image_path, resolution, 
        mesh_bounds=mesh_bounds, add_calibration=add_calibration, faces = faces
    )
    
    # Create side view (YZ projection)
    side_image_path = os.path.join(output_dir,'side_view.png')
    print(f"Creating side view projection (YZ plane)...")
    side_info = create_projection_image(
        vertices,   colors, 'yz', side_image_path, resolution, 
        mesh_bounds=mesh_bounds, add_calibration=add_calibration, faces = faces
    )
    
    # Define more accurate conversion functions using the direct mapping from normalized to world coordinates
    # For the front view (XZ projection)
    front_info['pixel_to_coord'] = lambda px, py: (
        front_info['x_min'] + (px / front_info['image_width_px']) * (front_info['x_max'] - front_info['x_min']),
        front_info['y_max'] - (py / front_info['image_height_px']) * (front_info['y_max'] - front_info['y_min'])
    )
    
    # For the side view (YZ projection)
    side_info['pixel_to_coord'] = lambda px, py: (
        side_info['x_min'] + (px / side_info['image_width_px']) * (side_info['x_max'] - side_info['x_min']),
        side_info['y_max'] - (py / side_info['image_height_px']) * (side_info['y_max'] - side_info['y_min'])
    )
    
    # Add norm-to-coord direct mapping for MediaPipe
    # For the front view (XZ projection)
    front_info['norm_to_coord'] = lambda norm_x, norm_y: (
        front_info['x_min'] + norm_x * (front_info['x_max'] - front_info['x_min']),
        front_info['y_max'] - norm_y * (front_info['y_max'] - front_info['y_min'])
    )
    
    # For the side view (YZ projection)
    side_info['norm_to_coord'] = lambda norm_x, norm_y: (
        side_info['x_min'] + norm_x * (side_info['x_max'] - side_info['x_min']),
        side_info['y_max'] - norm_y * (side_info['y_max'] - side_info['y_min'])
    )
    
    # Test conversion functions with key points
    test_points = [
        (0.0, 0.0),  # Top-left 
        (0.5, 0.5),  # Center
        (1.0, 1.0)   # Bottom-right
    ]
    
    print("\nCoordinate conversion test for front view (XZ):")
    for norm_x, norm_y in test_points:
        world_x, world_z = front_info['norm_to_coord'](norm_x, norm_y)
        print(f"Normalized ({norm_x:.1f}, {norm_y:.1f}) -> World ({world_x:.4f}, {world_z:.4f})")
    
    print("\nCoordinate conversion test for side view (YZ):")
    for norm_x, norm_y in test_points:
        world_y, world_z = side_info['norm_to_coord'](norm_x, norm_y)
        print(f"Normalized ({norm_x:.1f}, {norm_y:.1f}) -> World ({world_y:.4f}, {world_z:.4f})")
    
    # Compile all projection information
    projection_info = {
        'front_image_path': front_image_path,
        'side_image_path': side_image_path,
        'front_info': front_info,
        'side_info': side_info,
        'mesh_bounds': mesh_bounds,
        'resolution': resolution
    }
    
    return projection_info
def estimate_pose_from_point_cloud(config, aligned_points,  projection_info,verbose=True):
    """
    Main function to estimate SMPL pose parameters from aligned point cloud.
    
    Args:
        aligned_points: Aligned point cloud
        body_params_fID: Initial body parameters
        projection_info: Dictionary of projection information for coordinate mapping
        output_dir: Directory to save intermediate results
        
    Returns:
        pose_params: Dictionary with SMPL pose parameters
    """
    # Create output directory
    import os
    import numpy as np
    import torch

    output_dir = config.object_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Get the front and side image paths from projection_info
    front_path = projection_info['front_image_path']
    side_path = projection_info['side_image_path']
    
    print(f"Processing front view from: {front_path}")
    print(f"Processing side view from: {side_path}")
  
    # Detect poses in both projections, specifying the view type
    front_landmarks, front_detection = detect_pose_from_projection(config,
        front_path, 
        projection_info=projection_info, 
        view_type='front',
        verbose=verbose
    )
    
    side_landmarks, side_detection = detect_pose_from_projection(config,
        side_path, 
        projection_info=projection_info, 
        view_type='side',
        verbose=verbose
    )


    ## front and side landmark reports 
    #print_landmark_report(front_landmarks,side_landmarks)

    
    # Combine the two projections to get complete 3D landmarks
    # Combine the two projections and get the report
    combined_landmarks, landmark_report = combine_projections_to_3d_with_report(
        front_landmarks, 
        side_landmarks, 
        visibility_threshold=0.1
    )


    combined_landmarks = conditionally_swap_left_right_landmarks(combined_landmarks)

    # Now you can use the SMPL keypoints
    # Printing method for when combined_landmarks is a list of dictionaries
    for landmark in combined_landmarks:
        idx = landmark['landmark_index']
        point_3d = landmark['point_3d']
        combined_vis = landmark['combined_visibility']
        keypoint_name = landmark['name']
        print(f"Mediapipe Keypoint {idx} ({keypoint_name}): {point_3d}, Confidence: {combined_vis:.2f}")
    ## translate to the point cloud 
    #combined_landmarks = translate_landmarks_to_pointcloud_centroid_with_z_align(combined_landmarks, aligned_points)
    

    ## saving mediapipe output
     

    # You can now access detailed information about which landmarks were detected
    print(f"Landmarks detected in both views: {[landmark_report['visibility_stats'][idx]['name'] for idx in landmark_report['detected_in_both']]}")
    


    # Then convert to SMPL landmarks
    smpl_landmarks = convert_mediapipe_to_smpl_landmarks(combined_landmarks, landmark_report)

    #smpl_landmarks  =translate_smpl_landmarks_to_pointcloud(smpl_landmarks, aligned_points)

    # Now you can use the SMPL keypoints
    for idx in smpl_landmarks['indices']:
        point = smpl_landmarks['points'][idx]
        confidence = smpl_landmarks['confidences'][idx]
        detection_type = smpl_landmarks['detection_status'][idx]
        keypoint_name = smpl_to_mediapipe_map[idx][1]

        print(f"SMPL Keypoint {idx} ({keypoint_name}): {point}, Confidence: {confidence:.2f}, Type: {detection_type}")
    
    
     

    ## visualizing mediapipe landmarks
    if verbose:
        # Visualize the 3D landmarks in mediapipe
        visualize_3d_landmarks_and_pointcloud(aligned_points, combined_landmarks, confidence_threshold=0.1) 
        ## visualizing SMPL landmarks
        # Visualize the SMPL skeleton and point cloud
        visualize_smpl_landmarks_and_pointcloud(
            aligned_points, 
            smpl_landmarks,
            confidence_threshold=0.1,
            save_path="smpl_skeleton.png"
        )    
     
    
    return smpl_landmarks   # Return the combined landmarks for now

def spatial_filter_correspondence(smpl_vertices, input_vertices, scale_factor=50.0, density_threshold=30000 ):
    num_vertices = len(input_vertices)
    
    # for speed and accuracy, we deploy two different spatial filtering methods
    # 1. spatial filtering with a fixed search radius (spatial_filter_correspondence_sparse)
    # 2. spatial filtering with a variable search radius (spatial_filter_correspondence_dense)
    # We use the first method for now since it is faster and more accurate
    if num_vertices > density_threshold:
        correspondence = spatial_filter_correspondence_dense(smpl_vertices, input_vertices, scale_factor)
    else:
        correspondence = spatial_filter_correspondence_sparse(smpl_vertices, input_vertices, scale_factor)
    
    return correspondence



def visualize_correspondence_quality(smpl_vertices, aligned_input_vertices, correspondence, output_path="correspondence_quality.png",verbose=False):
    """
    Visualize the quality of correspondence by coloring SMPL vertices based on distance to corresponding input vertices.
    
    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices
        correspondence: numpy array of shape (N,) giving the correspondence mapping
        output_path: Path to save the visualization
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # Calculate distances
    distances = np.linalg.norm(smpl_vertices - aligned_input_vertices[correspondence], axis=1)
    
    # Create figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Normalize distances for coloring (using percentile to handle outliers)
    max_dist = np.percentile(distances, 95)  # Use 95th percentile instead of max
    normalized_distances = np.clip(distances / max_dist, 0, 1)
    
    # Plot SMPL vertices colored by distance
    scatter = ax.scatter(
        smpl_vertices[:, 0],
        smpl_vertices[:, 1],
        smpl_vertices[:, 2],
        c=distances,
        cmap='coolwarm',
        s=10,
        alpha=0.7
    )
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Distance to corresponding input vertex')
    
    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Correspondence Quality Visualization')
    
    # Set equal aspect ratio for all axes
    # First get the limits of each axis
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    
    # Calculate the range of each axis
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    
    # Find the greatest range for normalization
    max_range = max(x_range, y_range, z_range)
    
    # Calculate the midpoints of each axis
    x_mid = (x_limits[1] + x_limits[0]) / 2
    y_mid = (y_limits[1] + y_limits[0]) / 2
    z_mid = (z_limits[1] + z_limits[0]) / 2
    
    # Set new limits with equal ranges centered on the original midpoints
    ax.set_xlim3d([x_mid - max_range / 2, x_mid + max_range / 2])
    ax.set_ylim3d([y_mid - max_range / 2, y_mid + max_range / 2])
    ax.set_zlim3d([z_mid - max_range / 2, z_mid + max_range / 2])
    
    # Set equal aspect ratio (alternative method, sometimes works better)
    ax.set_box_aspect([1.0, 1.0, 1.0])
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")
    
    # # Create a histogram of distances
    # plt.figure(figsize=(10, 6))
    # plt.hist(distances, bins=50, alpha=0.7, color='skyblue')
    # plt.axvline(np.mean(distances), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {np.mean(distances):.4f}')
    # plt.axvline(np.median(distances), color='green', linestyle='dashed', linewidth=2, label=f'Median: {np.median(distances):.4f}')
    # plt.xlabel('Distance Between Corresponding Vertices')
    # plt.ylabel('Frequency')
    # plt.title('Distribution of Vertex Distances')
    # plt.legend()
    # plt.grid(alpha=0.3)
    
    # # Save histogram
    # histogram_path = output_path.replace('.png', '_histogram.png')
    # plt.savefig(histogram_path, dpi=300, bbox_inches='tight')
    # print(f"Histogram saved to {histogram_path}")
    
    if(verbose):
        plt.show()
     




import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.colors as mcolors

def save_vertices_numpy(vertices, filename):
    """
    Save vertices as a NumPy file (.npy)
    
    Parameters:
    vertices: numpy array of shape (N, 3)
    filename: output filename (will add .npy if not present)
    """
    if not filename.endswith('.npy'):
        filename += '.npy'
    np.save(filename, vertices)
    print(f"Vertices saved to {filename}")



def smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True):
        
        body_output = bm(**optimized_params)
        ## extracting and saving joints 
        num_joints = 22

        joints = body_output.Jtr[0, :num_joints]
        joints = joints.cpu().detach().numpy()


        ## Step 1. Saving optimized parameters
        torch.save(optimized_params, config.parameter_file)

        ## Step 2. Saving segmented correspondences 
        

        map_smpl_indices_with_correspondence(config.template_segmentation, config.segmentation, correspondence)  
        
        ## Step3. Saving registered vertices and smpl joints 
        #  
        save_vertices_numpy(smpl_vertices, config.smpl_vertices)                     ## registered smpl vertices in the smpl coordinate system 
        save_joints_to_json(joints, config.joints_smpl_path)                         ## registered smpl joints in the smpl coordinate system
        save_vertices_numpy(original_target_vertices, config.registered_vertices)    ## original target vertices is the registered vertices in the original space  
        


        #===== saving vertices correspondences 
        save_vertices_numpy(correspondence,config.correspondence_original_smpl)      ## correspondence between original vertices and smpl vertices (index of smpl vertex for each original target vertex) in smpl frame
        ## 

        ## Step 4. Saving aligned input vertices and correspondence between aligned input vertices and smpl vertices
        print("saving correspondence between aligned input and smpl")
        correspondence_aligned = spatial_filter_correspondence(
        smpl_vertices, 
        aligned_input_vertices,
        scale_factor=10.0
                )
        save_vertices_numpy(correspondence_aligned,config.correspondence_aligned_smpl)   ## correspondence between aligned input vertices and smpl vertices (index of aligned input vertex for each smpl vertex)
        

        ## rearranging aligned input vertices according to smpl vertices using the correspondence
        aligned_input_vertices = aligned_input_vertices[correspondence_aligned]
        ## saving aligned input vertices in the order of smpl vertices
        save_vertices_numpy(aligned_input_vertices ,config.aligned_vertices)  # saving aligned vertices for later use in pose estimation and correspondence evaluation

        ## saving vertex error between aligned input vertices and smpl vertices   in the smpl frame
        v2v_error = 1000*np.linalg.norm(smpl_vertices - aligned_input_vertices, axis=1) # error in mm
        ## smpl mesh height is 2 meters 
        with open(config.v2v_error_path, "w") as f:
            for error in v2v_error: 
                    f.write(f"{error}\n")




        

        # Step 5. Creating and saving original joints 
         
        ## mapping smpl to original joints 
        transformed_joints = apply_inverse_transformation(joints, transformation, transformation_UI)
        transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation,transformation_UI)
        transformed_smpl_vertices, transformed_joints = translate_to_match_centroid(transformed_smpl_vertices,transformed_joints, original_target_vertices)
       
        # final adjustment to match the original target vertices since they have different centroids
        # Explanation: Due to different distribution of vertices in the original target and the smpl mesh, even after applying the inverse transformation, there can still be a noticeable offset between the two. This is because the original target vertices may have a different centroid (center of mass) compared to the smpl vertices. To address this, we calculate the centroid of both the transformed smpl vertices and the original target vertices, and then translate the transformed smpl vertices and joints so that their centroid matches that of the original target. This final adjustment helps to ensure that the registered smpl mesh is properly aligned with the original target in terms of position, which can improve the accuracy of any subsequent analysis or visualization.
        # since matching the centroid does not necessarily mean that the smpl vertices will be perfectly aligned with the original target vertices.
        transformed_smpl_vertices = transformed_smpl_vertices - transformed_smpl_vertices[0] + original_target_vertices[0]

        save_vertices_numpy(transformed_smpl_vertices, config.transformed_smpl_vertices)  ## transformed smpl vertices in the original space
        save_joints_to_json(transformed_joints, config.joints_original_path)

        ## saving transformation from original to smpl so that we can apply inverse of it to the smpl vertices and joints to get them in the original space
        save_transformation_json(transformation, config.transformation_path)


        # error calculation in the original frame
        v2v_error_original =  np.linalg.norm(original_target_vertices - transformed_smpl_vertices, axis=1) # error in mm
        ## smpl mesh height is 2 meters
        with open(config.v2v_error_path_original, "w") as f:
            for error in v2v_error_original:
                f.write(f"{error}\n")
        
        visualize_two_point_clouds_plain(original_target_vertices, transformed_smpl_vertices,shift_distance=0,verbose=verbose, output_path=config.final_registration)

        


from scipy.spatial.distance import directed_hausdorff
from scipy.spatial import cKDTree

#### error calculations 
