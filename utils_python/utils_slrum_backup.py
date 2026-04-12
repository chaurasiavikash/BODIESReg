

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
def setup_device():
    """Configure and return the computation device (GPU if available, else CPU)."""
    if torch.cuda.is_available():
        print(f"GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        return torch.device('cuda')
    else:
        print("No GPU available, using CPU.")
        return torch.device('cpu')

def print_gpu_memory():
    """Print current GPU memory usage statistics."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} memory allocated: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB")
            print(f"GPU {i} memory cached: {torch.cuda.memory_reserved(i) / 1024**2:.2f} MB")
    else:
        print("No GPU available to monitor memory.")

# Set up computation device
comp_device = setup_device()





# Get the current working directory
 

from utils_python.body_model import BodyModel  # ✅ Also works


# Import the modules globally
def c2c(tensor):
    if isinstance(tensor, np.ndarray): return tensor
    return tensor.detach().cpu().numpy()

 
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
        self.input_dir = input_dir # os.path.join(project_root, input_dir)
        self.results_dir = output_dir# os.path.join(project_root, 'results')
        self.html_folder = os.path.join(project_root, 'utils_html')
        self.obj_file_name = obj_file_name
        # Data and model files
        self.amass_npz_fname = os.path.join(self.support_dir,  'pretrained_models', 'dmpl_sample.npz')
        self.vposer_expr_dir = os.path.join(self.support_dir,    'vposer_v2_05')
        self.vposer_body_model_dir = os.path.join(self.support_dir, 'body_models', model_name, gender, 'model.npz')
        self.pose_detection_model = os.path.join(self.support_dir,  'pretrained_models', 'pose_landmarker_heavy.task')
        self.template_segmentation =os.path.join(self.support_dir,  'json_files',  'smpl_vert_segmentation.json')
        self.body_parts_joints_path  = os.path.join(self.support_dir,  'json_files', 'body_parts_to_joints.json')
        # Model and optimization settings
        self.num_betas = 300
        self.num_dmpls = 16
        self.subject_gender = gender
        self.model_name = model_name
        self.learning_rate = 0.01
        self.iterations = {
            'first_stage': 3000,
            'second_stage': 10000
        }
        self.to_optimize = {
            'first_stage': ['root_orient', 'pose_body', 'betas', 'trans', 'pose_hand', 'dmpls'],
            'second_stage': ['betas']  # Focus on shape parameters in second stage
        }
        # self.param_weights = {
        # 'pose_body': 5.0,   # Heavily penalize body pose changes
        # 'pose_hand': 5.0,    # Moderately penalize hand pose changes
        # 'betas': 1.0,        # Normal penalty for shape parameters
        # 'trans': 0.1,        # Low penalty for translation
        # 'root_orient': 0.5,   # Low-moderate penalty for root orientation
        # 'dmpls': 0.1,        # Low penalty for dmpls
        # }
        
        self.param_weights = {
        'pose_body': 1.0,   # Heavily penalize body pose changes
        'pose_hand': 1.0,    # Moderately penalize hand pose changes
        'betas': 1.0,        # Normal penalty for shape parameters
        'trans': 0.1,        # Low penalty for translation
        'root_orient': 0.5,   # Low-moderate penalty for root orientation
        'dmpls': 1,        # Low penalty for dmpls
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
        object_dir = results_dir#os.path.join(results_dir, base_name)
        os.makedirs(object_dir, exist_ok=True)
        # Store the object directory for reference
        self.object_dir = object_dir
        # Set up all file paths within this directory
        self.parameter_file = os.path.join(object_dir, "parameters.pt")
        
        self.correspondence_original_smpl = os.path.join(object_dir, "correspondence_original_smpl.npy")
        ## correspondence between smpl and aligned vertices
        self.correspondence_aligned_smpl = os.path.join(object_dir, "correspondence_aligned_smpl.npy")

        self.error_file = os.path.join(object_dir, "error.png")
        self.joints_original_path = os.path.join(object_dir, "joints_original.json")
        self.joints_smpl_path = os.path.join(object_dir, "joints_smpl.json")
        self.registered_vertices = os.path.join(object_dir, "vertices.npy")
        self.smpl_vertices = os.path.join(object_dir, "smpl_vertices.npy")
        self.aligned_vertices = os.path.join(object_dir, "aligned_vertices.npy")
        self.smpl_object = os.path.join(object_dir, "smpl_object.obj")
        self.segmentation = os.path.join(object_dir, "segmentation.json")
        self.segmentation_reduced = os.path.join(object_dir, "segmentation_reduced.json")
        self.processed_data = os.path.join(object_dir, "processed_data.json")
        self.final_registration = os.path.join(object_dir, "original_registration_cloud.png")
        # error files 
        self.v2v_error_path = os.path.join(object_dir, "v2v_error.txt")
       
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

print_gpu_memory()



def setup_paths(person_id, pose_id, root_folder="/scratch/vchaurasia/SkinMeshes/"):
    # ... (keep the docstring the same)
    
    # Check which folder variant exists (prioritize non-x2)
    base_scan_dir = os.path.join(root_folder, person_id, f"3DScan_{person_id}")
    
    # Option 1: Regular folder (prioritized)
    regular_folder = f"3DScan_{person_id}_{pose_id}"
    regular_input_dir = os.path.join(base_scan_dir, regular_folder)
    
    # Option 2: x2 folder (fallback)
    x2_folder = f"3DScan_{person_id}_{pose_id}_x2"
    x2_input_dir = os.path.join(base_scan_dir, x2_folder)
    
    # Determine which folder exists
    if os.path.exists(regular_input_dir):
        input_dir = regular_input_dir
        use_x2 = False
        print(f"Using regular folder: {regular_folder}")
    elif os.path.exists(x2_input_dir):
        input_dir = x2_input_dir
        use_x2 = True
        print(f"Using x2 folder: {x2_folder}")
    else:
        raise FileNotFoundError(f"Neither {regular_input_dir} nor {x2_input_dir} exists")
    
    # Create output directory path
    output_dir = input_dir + "_registered"
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    else:
        print(f"Output directory already exists: {output_dir}")
    
    # Construct obj file name based on pose_id and x2 variant
    if use_x2:
        if pose_id == "01":
            obj_file_name = f"3DScan_{person_id}_{pose_id}_x2_mesh_open.obj"
        elif pose_id == "03":
            obj_file_name = f"3DScan_{person_id}_{pose_id}_x2_mesh_open_cleaned.obj"
        else:
            raise ValueError(f"Unexpected pose_id: {pose_id}. Expected '01' or '03'")
    else:
        if pose_id == "01":
            obj_file_name = f"3DScan_{person_id}_{pose_id}_mesh_open.obj"
        elif pose_id == "03":
            obj_file_name = f"3DScan_{person_id}_{pose_id}_mesh_open_cleaned.obj"
        else:
            raise ValueError(f"Unexpected pose_id: {pose_id}. Expected '01' or '03'")
    
    # Full path to the obj file
    obj_file_path = os.path.join(input_dir, obj_file_name)
    
    # Check if input file exists
    if os.path.exists(obj_file_path):
        print(f"✅ Input file found: {obj_file_path}")
    else:
        print(f"❌ Input file NOT found: {obj_file_path}")
    
    # Extract gender (keep your existing logic)
    first_digit = person_id[0]
    if first_digit == '0':
        gender = "female"
    elif first_digit == '1':
        gender = "male"
    else:
        gender = "unknown"
        print(f"⚠️  Warning: Unexpected first digit '{first_digit}' in person_id '{person_id}'. Expected '0' or '1'.")
    
    # Return all paths
    paths = {
        'root_folder': root_folder,
        'person_id': person_id,
        'pose_id': pose_id,
        'input_dir': input_dir,
        'output_dir': output_dir,
        'obj_file_name': obj_file_name,
        'obj_file_path': obj_file_path,
        'gender': gender,
        'use_x2': use_x2  # Added this in case you need to know which variant was used
    }
    
    return paths

### codes for error analysis
# Method 2: Save as text file with one distance per line
def save_error_txt(errors, filename):
    """
    Robust save function that handles both scalar values and arrays
    Works for: float, int, numpy scalars, arrays, lists
    """
    with open(filename, 'w') as f:
        # Check if it's a scalar value (single number)
        if np.isscalar(errors) or (hasattr(errors, 'shape') and errors.shape == ()):
            # Single value - write it directly
            f.write(f"{errors}\n")
        else:
            # Array/list of values - iterate through them
            try:
                for i, dist in enumerate(errors):
                    f.write(f"{dist}\n")
            except TypeError:
                # Fallback: if enumerate fails, treat as single value
                f.write(f"{errors}\n")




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
    dmpl_fname = osp.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
    
    # Load body model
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
        'dmpls': torch.Tensor(bdata['dmpls'][0:1, :config.num_dmpls]).to(comp_device)  # Soft tissue dynamics
    }
    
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


def load_MRI_parameters(config):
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
    # Construct paths to model files
    bm_fname = osp.join(config.support_dir, f'body_models/{config.model_name}/{config.subject_gender}/model.npz')
    dmpl_fname = osp.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
    
    ## load the MRI pose 
    body_params = torch.load('../support_data/MRI_pose.pt')
    config.num_betas = body_params['betas'].shape[1]
    config.num_dmpls = body_params['dmpls'].shape[1]

    print("number of betas", config.num_betas)
    print("number of dmpls", config.num_dmpls)

    # Load body model
    bm = BodyModel(
        bm_fname=bm_fname, 
        num_betas=config.num_betas, 
        num_dmpls=config.num_dmpls, 
        dmpl_fname=dmpl_fname
    ).to(comp_device)
    bdata = np.load(config.amass_npz_fname)
    print(f"AMASS data keys: {list(bdata.keys())}")
    
   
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
    
    return bm, body_params, vertices

def update_body_mesh(bm, body_params, faces, param_updates=None):
    """
    Update body parameters and generate a new mesh.
    
    Args:
        bm: Body model
        body_params: Current body parameters
        faces: Face indices for mesh creation
        param_updates: Dictionary of parameter updates (e.g., {'root_orient': new_tensor})
        
    Returns:
        updated_params: Updated parameters
        updated_mesh: Updated mesh
        updated_vertices: Updated vertices
    """
    # Create a copy of the parameters
    updated_params = {k: v.clone() for k, v in body_params.items()}
    
    # Apply parameter updates if provided
    if param_updates:
        for param_name, new_value in param_updates.items():
            if param_name in updated_params:
                print(f"Updating {param_name} from {updated_params[param_name]} to {new_value}")
                updated_params[param_name] = new_value
            else:
                print(f"Warning: Parameter {param_name} not found in body parameters")
    
    # Generate new body model output
    body_output = bm(**updated_params)
    
    # Create the updated mesh
    updated_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    updated_vertices = updated_mesh.vertices
    
    return updated_params, updated_mesh, updated_vertices

 


def test_parameter_update(bm, body_params, faces):
    """
    Test updating a parameter and visualize the difference.
    
    Args:
        bm: Body model
        body_params: Current body parameters
        faces: Face indices for mesh creation
    """
    # Create original mesh
    _, original_mesh, _ = update_body_mesh(bm, body_params, faces)
    
    # Create modified mesh with 90 degree rotation around Y axis
    param_updates = {
        'root_orient': torch.tensor([[1,0,0]], device=body_params['root_orient'].device)
    }
    _, rotated_mesh, _ = update_body_mesh(bm, body_params, faces, param_updates)
    smpl_vertices = rotated_mesh.vertices

    return smpl_vertices
    
  
def get_joint_parameters(bm, body_params):
    """
    Extract joint positions and calculate pose parameters from body model.
    
    Args:
        bm: SMPL body model
        body_params: Current body parameters
        
    Returns:
        joints: 3D joint positions (22 joints)
        kinematic_tree: Parent indices for each joint
        pose_parameters: Calculated pose parameters from joint positions
    """
    # Generate body with current parameters
    body_output = bm(**body_params)
    
    # Extract the joint positions
    num_joints = 22
    joints = c2c(body_output.Jtr[0])[:num_joints]
    
    # Define SMPL-H kinematic tree (parent-child relationships)
    kinematic_tree = [
        -1,    # 0: pelvis (root, no parent)
        0,     # 1: left_hip
        0,     # 2: right_hip
        0,     # 3: spine1
        1,     # 4: left_knee
        2,     # 5: right_knee
        3,     # 6: spine2
        4,     # 7: left_ankle
        5,     # 8: right_ankle
        6,     # 9: spine3
        7,     # 10: left_foot
        8,     # 11: right_foot
        9,     # 12: neck
        12,    # 13: left_collar
        12,    # 14: right_collar
        12,    # 15: head
        13,    # 16: left_shoulder
        14,    # 17: right_shoulder
        16,    # 18: left_elbow
        17,    # 19: right_elbow
        18,    # 20: left_wrist
        19     # 21: right_wrist
    ]
    
    # Joint names for reference
    joint_names = [
        "pelvis", "left_hip", "right_hip", "spine1",
        "left_knee", "right_knee", "spine2", "left_ankle",
        "right_ankle", "spine3", "left_foot", "right_foot", "neck",
        "left_collar", "right_collar", "head", "left_shoulder",
        "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"
    ]
    
    # Calculate pose parameters from joint positions

    # Extract root orientation as a reference direction
    # The root_orient tensor has shape [1, 3], need to extract just the 3D vector
    root_orient = body_params['root_orient'][0].cpu().numpy()
    print("Root orientation tensor shape:", body_params['root_orient'].shape)
    print("Root orientation:", root_orient)
    
    # Calculate pose parameters from joint positions
    #pose_parameters = calculate_pose_body(joints, kinematic_tree, root_orient)
   # Properly formatted rest_joints numpy array
    rest_joints =  np.array([
    [-7.6151586e-01, -6.2376100e-01, 9.4870490e-01],
    [-6.8267328e-01, -6.1198711e-01, 8.5343909e-01],
    [-8.3997786e-01, -5.9932578e-01, 8.6024636e-01],
    [-7.5750643e-01, -6.1385280e-01, 1.0600830e+00],
    [-6.5898156e-01, -5.3583813e-01, 4.7709954e-01],
    [-8.8611197e-01, -5.1469231e-01, 4.7930446e-01],
    [-7.5273526e-01, -6.3263881e-01, 1.1848955e+00],
    [-6.7523414e-01, -4.1449469e-01, 7.7089667e-02],
    [-8.7483680e-01, -3.9776313e-01, 7.6743543e-02],
    [-7.5440449e-01, -6.7417395e-01, 1.2325276e+00],
    [-6.6509885e-01, -5.2444649e-01, -1.3756752e-03],
    [-9.1462845e-01, -5.0858450e-01, 6.9355965e-03],
    [-7.4239123e-01, -6.4238048e-01, 1.4855304e+00],
    [-6.6768563e-01, -6.5348864e-01, 1.3710783e+00],
    [-8.2527000e-01, -6.3306224e-01, 1.3771052e+00],
    [-7.4104697e-01, -7.0643079e-01, 1.5411401e+00],
    [-5.7997859e-01, -6.6109395e-01, 1.4015325e+00],
    [-9.1456205e-01, -6.2384999e-01, 1.4217271e+00],
    [-3.1438881e-01, -6.6259444e-01, 1.3847879e+00],
    [-1.1742108e+00, -5.7179236e-01, 1.4177388e+00],
    [-6.4548910e-02, -6.8904513e-01, 1.3852841e+00],
    [-1.4333677e+00, -5.4106575e-01, 1.4415958e+00]
    ])
    #get_smpl_rest_pose(bm,body_params)
    pose_parameters = calculate_smpl_pose_parameters(joints, kinematic_tree, rest_joints ) 
    
    return joints, kinematic_tree, pose_parameters

# Get rest pose joints from SMPL model
def get_smpl_rest_pose(bm, body_params):
    """Get the rest pose joint positions from the SMPL model."""
    # Create a copy of parameters with zero pose
    rest_params = {k: v.clone() for k, v in body_params.items()}
    
    # Set all pose parameters to zero
    if 'pose_body' in rest_params:
        rest_params['pose_body'][:] = 0.0
    if 'root_orient' in rest_params:
        rest_params['root_orient'][:] = 0.0
    
    # Generate body with zero pose
    with torch.no_grad():
        rest_output = bm(**rest_params)
    
    # Extract joint positions
    rest_joints = c2c(rest_output.Jtr[0])
    
    return rest_joints
 

def pose_correction( bm , body_params):
 # After aligning the point cloud
     
    #body_parms_fID = estimate_pose_from_point_cloud(aligned_input_vertices,  body_parms_fID, output_dir)
    

    joints, kinematic_tree, pose_parameters =get_joint_parameters(bm, body_params)
    # Create tensor on the same device as the original tensor
    pose_body_tensor = torch.tensor(pose_parameters, dtype=torch.float32, device= comp_device).unsqueeze(0)  # Shape becomes [1, 63]
    
    print("pose parameters before modification", body_params['pose_body'])
    print("calculated pose parameters", pose_body_tensor)
    
    print("differnce between estimated and default pose parameters", compute_loss(body_params['pose_body'], pose_body_tensor))
    # # First extract your calculated values for the joint
    joint_idx = 1
    start_idx = joint_idx * 3
    corrected_values = pose_body_tensor[0, start_idx:start_idx+3].cpu().numpy()

    
    # Update your tensor with the corrected values
    temp_pose = body_params['pose_body'].clone()
    temp_pose[0, start_idx:start_idx+3] = torch.tensor(corrected_values, device=temp_pose.device)
    body_params['pose_body'] = pose_body_tensor
   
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
    

    # Generate body with current parameters
    body_output = bm(**body_params)
    
    # Extract the joint positions
    num_joints = 22
    new_joints = c2c(body_output.Jtr[0])[:num_joints]
    print("new joints", new_joints)
    # Extract vertices
    smpl_vertices = body_mesh.vertices
     
    return smpl_vertices, body_params 


def chamfer_distance(smpl_vertices, input_vertices, register = "full",correspondences=None):
    """
    Compute the Chamfer Distance between two point clouds: `smpl_vertices` and `input_vertices`.
    Can optionally use manually selected correspondences.
    
    Args:
        smpl_vertices: tensor of SMPL vertices [N, 3]
        input_vertices: tensor of input vertices [M, 3]
        correspondences: optional list of tuples [(cloud1_indices, cloud2_indices), ...] where:
                         - cloud1_indices are indices in input_vertices
                         - cloud2_indices are indices in smpl_vertices
                         If None, standard Chamfer distance is computed for all points.
    
    Returns:
        Chamfer distance loss
    """
    # If no correspondences provided, use standard Chamfer distance
    if correspondences is None or len(correspondences) == 0:
        # Expand and reshape for nearest neighbor calculation
        smpl_vertices_expanded = smpl_vertices.unsqueeze(1)  # Shape: (N, 1, 3)
        input_vertices_expanded = input_vertices.unsqueeze(0)  # Shape: (1, M, 3)
        # Calculate pairwise distances
        distances = torch.norm(smpl_vertices_expanded - input_vertices_expanded, dim=2)  # Shape: (N, M)
        # Chamfer Distance: mean of nearest neighbor distances
        min_smpl_to_input = torch.min(distances, dim=1)[0]  # Distance from each smpl vertex to closest input vertex
        min_input_to_smpl = torch.min(distances, dim=0)[0]  # Distance from each input vertex to closest smpl vertex
        
        return torch.mean(min_smpl_to_input) + torch.mean(min_input_to_smpl)
    
    # With correspondences, process each group separately
    total_loss = 0.0
    correspondence_count = 0
    
    # Keep track of which vertices have been assigned correspondence
    input_used_indices = set()
    smpl_used_indices = set()
    
    # Process each correspondence group
    for i, (input_indices, smpl_indices) in enumerate(correspondences):
        # Convert to tensors if they're lists
        input_indices = torch.tensor(input_indices, dtype=torch.long)
        smpl_indices = torch.tensor(smpl_indices, dtype=torch.long)
        
        # Get the corresponding vertices from each cloud
        input_correspondence = input_vertices[input_indices]
        smpl_correspondence = smpl_vertices[smpl_indices]
        
        # Track used indices
        input_used_indices.update(input_indices.tolist())
        smpl_used_indices.update(smpl_indices.tolist())
        
        # Calculate loss for this correspondence group
        # Expand for pairwise distance calculation
        input_expanded = input_correspondence.unsqueeze(1)  # Shape: [len(input_indices), 1, 3]
        smpl_expanded = smpl_correspondence.unsqueeze(0)    # Shape: [1, len(smpl_indices), 3]
        
        # Calculate pairwise distances for this correspondence group
        group_distances = torch.norm(input_expanded - smpl_expanded, dim=2)
        
        # Compute bidirectional distance within this group
        min_input_to_smpl = torch.min(group_distances, dim=1)[0]
        min_smpl_to_input = torch.min(group_distances, dim=0)[0]
        
        # Add to total loss (weighted by number of points)
        group_loss = torch.mean(min_input_to_smpl) + torch.mean(min_smpl_to_input)
        total_loss += group_loss
        correspondence_count += 1
    
    ## if register is not full then we return loss only from the correspondence indices 
    if register!="full":
        return total_loss / correspondence_count
            
    # Find unused indices
    all_input_indices = set(range(len(input_vertices)))
    all_smpl_indices = set(range(len(smpl_vertices)))
    
    remaining_input_indices = list(all_input_indices - input_used_indices)
    remaining_smpl_indices = list(all_smpl_indices - smpl_used_indices)
    
    # If there are remaining points, compute standard Chamfer distance for them
    if remaining_input_indices and remaining_smpl_indices:
        remaining_input = input_vertices[remaining_input_indices]
        remaining_smpl = smpl_vertices[remaining_smpl_indices]
        
        # Expand for nearest neighbor calculation
        remaining_input_expanded = remaining_input.unsqueeze(1)
        remaining_smpl_expanded = remaining_smpl.unsqueeze(0)
        
        # Calculate distances between remaining points
        remaining_distances = torch.norm(remaining_input_expanded - remaining_smpl_expanded, dim=2)
        
        # Compute bidirectional distance for remaining points
        min_remaining_input_to_smpl = torch.min(remaining_distances, dim=1)[0]
        min_remaining_smpl_to_input = torch.min(remaining_distances, dim=0)[0]
        
        # Add to total loss
        remaining_loss = torch.mean(min_remaining_input_to_smpl) + torch.mean(min_remaining_smpl_to_input)
        total_loss += remaining_loss
        correspondence_count += 1
        
    # Return average loss
    return total_loss / correspondence_count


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



def optimize_body_parameters_hand(input_vertices, body_params, bm, params_to_optimize,  smpl_indices, 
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
        model_vertices = body_output.v[0][smpl_indices]  # segmented indices
        
        # Compute the loss (chamfer distance between model and target vertices)
        
        loss =   torch.mean((model_vertices - input_vertices) ** 2)
        #chamfer_distance_hand(model_vertices, input_vertices,right_hand_smpl_indices, right_hand_input_indices)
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
        comp_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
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
 

def load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices):
    """
    Load a mesh file, align it with SMPL mesh, and create a transformed mesh
    with mass preservation scaling.
    
    Args:
        config: Configuration object
        smpl_vertices: Vertices of the SMPL mesh for alignment
        
    Returns:
        aligned_input_vertices: Aligned input vertices (point-to-point with SMPL)
        original_vertices: Original untransformed vertices
        transformed_mesh: Open3D mesh object with all transformations applied
        transformation_params: Combined transformation parameters
    """
    import open3d as o3d
    import numpy as np
    import pymeshlab
    import copy
    from scipy.spatial import ConvexHull
    
    print(f"Loading mesh file: {config.obj_file}")
    


    # Get file extension to determine file type
    extension = config.obj_file.split('.')[-1].lower()  # Convert to lowercase for consistency
    
    
    # Load the mesh based on file extension
    if extension in ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']:
        # Open3D supports these formats natively

         
        original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
        input_vertices = np.asarray(original_mesh.vertices)
        original_vertices = input_vertices.copy()  # Save original vertices
        

        input_count = len(input_vertices)
        target_count = 10000# len(smpl_vertices)
    
        # Check if the mesh has vertex colors
        # Note: Not all formats support vertex colors (e.g., STL doesn't)
        has_colors = original_mesh.has_vertex_colors()
        if has_colors:
            print(f"Original {extension} mesh has vertex colors - these will be preserved")
            original_colors = np.asarray(original_mesh.vertex_colors)
        else:
            print(f"Original {extension} mesh does not have vertex colors")
            # If you need colors for your pipeline, you could set default ones here
            # original_mesh.paint_uniform_color([0.5, 0.5, 0.5])  # Gray default
            # original_colors = np.asarray(original_mesh.vertex_colors)
    else:
        print(f"Unsupported file format: {extension}")

    
    print(f"Loaded mesh with {input_count} vertices, target: {target_count}")
    
    # Step 1: Downsample if needed
    if input_count > target_count:
        try:
            # Use PyMeshLab for decimation
            ms = pymeshlab.MeshSet()
            ms.load_new_mesh(config.obj_file)
            
            # Apply decimation
            ms.apply_filter(
                'meshing_decimation_quadric_edge_collapse',
                targetfacenum=target_count,
                qualitythr=0.2,
                preserveboundary=False,
                preservetopology=False,
                optimalplacement=True
            )
            
            # Extract vertices directly
            mesh = ms.current_mesh()
            decimated_vertices = mesh.vertex_matrix()
            print(f"After PyMeshLab decimation: {len(decimated_vertices)} vertices")
            
        except Exception as e:
            print(f"PyMeshLab decimation failed: {e}")
            print("Using Open3D voxel downsampling instead")
            
            # Create a point cloud for voxel downsampling
            temp_pcd = o3d.geometry.PointCloud()
            temp_pcd.points = o3d.utility.Vector3dVector(input_vertices)
            
            # Fallback to voxel downsampling
            voxel_size = 0.01 * (input_count / target_count)**(1/3)
            downsampled_pcd = temp_pcd.voxel_down_sample(voxel_size=voxel_size)
            decimated_vertices = np.asarray(downsampled_pcd.points)
            print(f"After voxel downsampling: {len(decimated_vertices)} vertices")
    else:
        decimated_vertices = input_vertices
    
    # Step 2: Exact point count matching
    current_count = len(decimated_vertices)
    
    if current_count > target_count:
        # Downsample to exact count
        indices = np.linspace(0, current_count-1, target_count, dtype=int)
        matched_vertices = decimated_vertices[indices]
    elif current_count < target_count:
        # Upsample to exact count
        to_add = target_count - current_count
        indices = np.random.choice(current_count, to_add, replace=True)
        noise = np.random.normal(0, 0.001, (to_add, 3))
        extra_points = decimated_vertices[indices] + noise
        matched_vertices = np.vstack([decimated_vertices, extra_points])
    else:
        matched_vertices = decimated_vertices
    
    print(f"Matched point cloud has {len(matched_vertices)} vertices")
    
    # Step 3: Alignment and get transformation parameters
    aligned_vertices, transform_params = align_and_get_transform(matched_vertices, smpl_vertices)
    
    print(f"Aligned input to match SMPL orientation")
    
    # Step 4: Apply mass-preserving scaling to aligned vertices
    print("Applying mass-preserving scaling...")
    
    # Calculate mass-preserving scale
    try:
        input_hull = ConvexHull(aligned_vertices)
        target_hull = ConvexHull(smpl_vertices)
        
        # Get the volume ratio
        volume_ratio = target_hull.volume / input_hull.volume
        
        # Scale factor is cube root of volume ratio (to convert 3D volume to 1D scale)
        mass_scale_factor = volume_ratio ** (1/3)
        print(f"Volume-preserving scale factor: {mass_scale_factor:.4f}")
        
        # Get original centroids
        input_centroid = np.mean(aligned_vertices, axis=0)
        target_centroid = np.mean(smpl_vertices, axis=0)
        
        # Apply the scaling (but not translation yet)
        centered = aligned_vertices - input_centroid
        scaled_aligned = centered * mass_scale_factor
        
        # Calculate final translation to match centroids
        final_aligned = scaled_aligned + target_centroid
        
        # Verify alignment of centroids
        final_centroid = np.mean(final_aligned, axis=0)
        centroid_error = np.linalg.norm(final_centroid - target_centroid)
        print(f"Centroid alignment error: {centroid_error:.9f}")
        
        # Store mass-preserving parameters in the transformation dict
        transform_params['mass_scale_factor'] = mass_scale_factor
        transform_params['mass_volume_ratio'] = volume_ratio
        transform_params['mass_centroid_error'] = centroid_error
        
    except Exception as e:
        print(f"Convex hull calculation failed: {e}")
        print("Falling back to bounding box method")
        
        # Fallback to bounding box method
        input_min = np.min(aligned_vertices, axis=0)
        input_max = np.max(aligned_vertices, axis=0)
        input_volume = np.prod(input_max - input_min)
        
        target_min = np.min(smpl_vertices, axis=0)
        target_max = np.max(smpl_vertices, axis=0)
        target_volume = np.prod(target_max - target_min)
        
        volume_ratio = target_volume / input_volume
        mass_scale_factor = volume_ratio ** (1/3)
        
        input_centroid = (input_max + input_min) / 2
        target_centroid = (target_max + target_min) / 2
        
        # Apply scaling
        centered = aligned_vertices - input_centroid
        scaled_aligned = centered * mass_scale_factor
        
        # Apply final translation
        final_aligned = scaled_aligned + target_centroid
        
        # Store mass-preserving parameters in the transformation dict
        transform_params['mass_scale_factor'] = mass_scale_factor
        transform_params['mass_volume_ratio'] = volume_ratio
        transform_params['mass_method'] = 'bounding_box'
    
    # Update aligned vertices with the mass-preserved version
    aligned_vertices = final_aligned
    
    # Step 5: Update scale factor to include both alignment and mass-preservation
    total_scale_factor = transform_params['scale_factor'] * mass_scale_factor
    transform_params['total_scale_factor'] = total_scale_factor
    
    # Step 6: Apply all transformations to original mesh to create transformed mesh
    print("Applying complete transformation to create transformed mesh...")
    
    # Extract transformation parameters
    source_centroid = transform_params['source_centroid']
    rotation_matrix1 = transform_params['rotation_matrix1']
    rotation_matrix2 = transform_params['rotation_matrix2']
    rotation_matrix3 = transform_params['rotation_matrix3']
    scale_factor = transform_params['scale_factor']
    
    # Apply transformation steps to original vertices
    # 1. Center vertices
    centered_vertices = original_vertices - source_centroid
    
    # 2. Apply rotations
    rotated_vertices = centered_vertices @ rotation_matrix1.T
    twice_rotated_vertices = rotated_vertices @ rotation_matrix2.T
    thrice_rotated_vertices = twice_rotated_vertices @ rotation_matrix3.T
    
    # 3. Apply original scaling
    scaled_vertices = thrice_rotated_vertices * scale_factor
    
    # 4. Apply final translation based on alignment method
    if 'minmax_translation' in transform_params:
        # Using min-max centroid alignment
        minmax_translation = transform_params['minmax_translation']
        intermediate_vertices = scaled_vertices + minmax_translation
        print(f"Using min-max centroid alignment with translation: {minmax_translation}")
    elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
        # Using min values alignment
        min_values_offset = transform_params['min_values_offset']
        intermediate_vertices = scaled_vertices + min_values_offset
        print("Using min values alignment")
    else:
        # Using central axis alignment
        if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
            central_axis = transform_params['central_axis']
            alignment_offset = transform_params['alignment_offset']
            offset_vector = alignment_offset * central_axis
            intermediate_aligned = scaled_vertices + offset_vector
        else:
            # If using simplified alignment (just matching centroids)
            intermediate_aligned = scaled_vertices
            print("Using simplified centroid alignment")
        
        # Apply target centroid translation
        target_centroid = transform_params['target_centroid']
        intermediate_vertices = intermediate_aligned + target_centroid
    
    # 5. Apply any additional translations
    if 'translations' in transform_params and transform_params['translations']:
        print(f"Applying {len(transform_params['translations'])} additional translations")
        
        # Apply all translations in order
        for i, translation in enumerate(transform_params['translations']):
            translation_vector = translation['vector']
            print(f"  Translation {i+1}: {translation_vector} (direction: {translation['direction']}, amount: {translation['amount']})")
            intermediate_vertices = intermediate_vertices + translation_vector
    
    # 6. Apply mass-preserving scale transformation
    intermediate_centroid = np.mean(intermediate_vertices, axis=0)
    mass_centered = intermediate_vertices - intermediate_centroid
    mass_scaled = mass_centered * mass_scale_factor
    transformed_vertices = mass_scaled + target_centroid
    
    # Create transformed mesh
    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    
    # Copy texture information if available
    if hasattr(original_mesh, 'triangle_uvs') and len(original_mesh.triangle_uvs) > 0:
        transformed_mesh.triangle_uvs = original_mesh.triangle_uvs
    if hasattr(original_mesh, 'triangle_material_ids') and len(original_mesh.triangle_material_ids) > 0:
        transformed_mesh.triangle_material_ids = original_mesh.triangle_material_ids
    if hasattr(original_mesh, 'textures') and len(original_mesh.textures) > 0:
        transformed_mesh.textures = original_mesh.textures
    
    # Apply colors
    if has_colors:
        # Use original colors
        transformed_mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
    
    # Compute normals
    transformed_mesh.compute_vertex_normals()
    
    if has_colors == False:
        # If no colors, set to gray
        original_colors = transformed_mesh.paint_uniform_color([0.5, 0.5, 0.5])
        
    return aligned_vertices, original_vertices, original_colors,transformed_mesh, transform_params



def apply_inverse_transformation(vertices, transform_params, transform_UI = False):
    """
    Apply the inverse of all transformations to get back to the original vertices.
    
    Args:
        vertices: Numpy array of vertices to inverse transform
        transform_params: Transformation parameters dictionary from load_align_and_transform_mesh_with_mass_preservation
        
    Returns:
        inverse_transformed_vertices: Vertices after applying inverse transformations
    """
    import numpy as np
    

     
    if isinstance(vertices, torch.Tensor):
        is_tensor = True
        device = vertices.device
        transformed_vertices = vertices.clone()
    else:
        is_tensor = False
        transformed_vertices = vertices.copy()

    

    print("Applying inverse transformations...")
    transformed_vertices = vertices.copy()
    

    # Step 1: Check if transformation from UI is present 
    # Step 1: Check if transformation from UI is present 
    if transform_UI is not False:
        # Extract transformation parameters
        ui_params = transform_UI

        # Get the centroid for rotation/scaling operations
        centroid = np.mean(transformed_vertices, axis=0)

        # 1. Inverse of translation (subtract instead of add)
        if 'translation' in ui_params and any(t != 0 for t in ui_params['translation']):
            transformed_vertices -= np.array(ui_params['translation'])

        # 2. Inverse of rotation
        if 'rotation' in ui_params and any(r != 0 for r in ui_params['rotation']):
            rotation = ui_params['rotation']

            # Create rotation matrices for X, Y, and Z axes (same as forward transformation)
            rx = np.array([
                [1, 0, 0],
                [0, np.cos(rotation[0]), -np.sin(rotation[0])],
                [0, np.sin(rotation[0]), np.cos(rotation[0])]
            ])

            ry = np.array([
                [np.cos(rotation[1]), 0, np.sin(rotation[1])],
                [0, 1, 0],
                [-np.sin(rotation[1]), 0, np.cos(rotation[1])]
            ])

            rz = np.array([
                [np.cos(rotation[2]), -np.sin(rotation[2]), 0],
                [np.sin(rotation[2]), np.cos(rotation[2]), 0],
                [0, 0, 1]
            ])

            # Combine the rotations in REVERSE order (rz @ ry @ rx becomes rx.T @ ry.T @ rz.T)
            # Note: The inverse of a rotation matrix is its transpose
            R_inverse = rx.T @ ry.T @ rz.T

            # Apply inverse rotation around centroid
            transformed_vertices = (transformed_vertices - centroid) @ R_inverse.T + centroid

        # 3. Inverse of scale (divide instead of multiply)
        if 'scale' in ui_params and ui_params['scale'] != 1.0:
            scale_factor = ui_params['scale']
            transformed_vertices = (transformed_vertices - centroid) / scale_factor + centroid

        print("UI transformation inversions applied.")
















    ### Step 2: Inverse of transformation due to automatic alignment
    # Extract transformation parameters
    target_centroid  = transform_params['target_centroid']
    source_centroid  = transform_params['source_centroid']
    rotation_matrix1 = transform_params['rotation_matrix1']
    rotation_matrix2 = transform_params['rotation_matrix2']
    rotation_matrix3 = transform_params['rotation_matrix3']
    scale_factor     = transform_params['scale_factor']
    mass_scale_factor = transform_params.get('mass_scale_factor', 1.0)
    
    # Calculate current centroid
    current_centroid = np.mean(transformed_vertices, axis=0)
    
    # 1. First, undo the mass-preserving scale which is centered on target_centroid
    if 'mass_scale_factor' in transform_params:
        # Center vertices on target centroid
        centered = transformed_vertices - target_centroid
        # Apply inverse scaling
        inverse_mass_scaled = centered / mass_scale_factor
        # Move back to target centroid
        transformed_vertices = inverse_mass_scaled + target_centroid
    
    # 2. Undo additional translations (in reverse order)
    if 'translations' in transform_params and transform_params['translations']:
        for translation in reversed(transform_params['translations']):
            translation_vector = translation['vector']
            transformed_vertices = transformed_vertices - translation_vector
    
    # 3. Determine and undo final alignment translation
    if 'minmax_translation' in transform_params:
        # Remove min-max translation
        minmax_translation = transform_params['minmax_translation']
        transformed_vertices = transformed_vertices - minmax_translation
    elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
        # Remove min values offset
        min_values_offset = transform_params['min_values_offset']
        transformed_vertices = transformed_vertices - min_values_offset
    else:
        # For centroid-based alignment:
        
        # First remove the target_centroid translation
        intermediate_vertices = transformed_vertices - target_centroid
        
        # Remove central axis alignment if present
        if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
            central_axis = transform_params['central_axis']
            alignment_offset = transform_params['alignment_offset']
            offset_vector = alignment_offset * central_axis
            transformed_vertices = intermediate_vertices - offset_vector
        else:
            transformed_vertices = intermediate_vertices
    
    # 4. Inverse of original scaling
    transformed_vertices = transformed_vertices / scale_factor
    
    # 5. Inverse of three rotations (in reverse order)
    transformed_vertices = transformed_vertices @ rotation_matrix3
    transformed_vertices = transformed_vertices @ rotation_matrix2
    transformed_vertices = transformed_vertices @ rotation_matrix1
    
    # 6. Add back the source centroid
    inverse_transformed_vertices = transformed_vertices + source_centroid
    
    # Calculate and print centroid error for verification
    reconstructed_centroid = np.mean(inverse_transformed_vertices, axis=0)
    original_centroid = source_centroid
    centroid_error = np.linalg.norm(reconstructed_centroid - original_centroid)
    print(f"Centroid error after inverse transformation: {centroid_error:.9f}")
    
    # At the end of the function
    if is_tensor:
        return torch.tensor(inverse_transformed_vertices, device=device)
    else:
        return inverse_transformed_vertices
    
     

def translate_to_match_centroid(input1, input2, original):
    """
    Translates two point clouds to match the centroid of an original point cloud.
    Supports both NumPy arrays and PyTorch tensors.
    
    Args:
        input1: First point cloud as numpy array or PyTorch tensor (N, 3)
        input2: Second point cloud as numpy array or PyTorch tensor (M, 3)
        original: Original point cloud as numpy array or PyTorch tensor (K, 3)
        
    Returns:
        translated_input1: Input1 translated to match original's centroid
        translated_input2: Input2 translated to match original's centroid
    """
    import numpy as np
    import torch
    
    # Check types and convert as needed
    input1_is_tensor = isinstance(input1, torch.Tensor)
    input2_is_tensor = isinstance(input2, torch.Tensor)
    original_is_tensor = isinstance(original, torch.Tensor)
    
    # Store original device if tensors
    device1 = input1.device if input1_is_tensor else None
    device2 = input2.device if input2_is_tensor else None
    
    # Convert tensors to numpy for calculation if needed
    input1_np = input1.detach().cpu().numpy() if input1_is_tensor else input1
    input2_np = input2.detach().cpu().numpy() if input2_is_tensor else input2
    original_np = original.detach().cpu().numpy() if original_is_tensor else original
    
    # Calculate centroids
    input1_centroid = np.mean(input1_np, axis=0)
    input2_centroid = np.mean(input2_np, axis=0)
    original_centroid = np.mean(original_np, axis=0)
    
    # Calculate translation vectors
    translation1 = original_centroid - input1_centroid
    translation2 = translation1
    
    # Apply translations
    translated_input1_np = input1_np + translation1
    translated_input2_np = input2_np + translation2
    
    # Verify results
    final_centroid1 = np.mean(translated_input1_np, axis=0)
    final_centroid2 = np.mean(translated_input2_np, axis=0)
    
    error1 = np.linalg.norm(final_centroid1 - original_centroid)
    error2 = np.linalg.norm(final_centroid2 - original_centroid)
    
    print(f"Centroid translation errors: input1={error1:.9f}, input2={error2:.9f}")
    
    # Convert back to tensors if input was tensors
    if input1_is_tensor:
        translated_input1 = torch.tensor(translated_input1_np, device=device1)
    else:
        translated_input1 = translated_input1_np
        
    if input2_is_tensor:
        translated_input2 = torch.tensor(translated_input2_np, device=device2)
    else:
        translated_input2 = translated_input2_np
    
    return translated_input1, translated_input2
def apply_transformation_to_mesh_UI(mesh, transformation):
    """
    Apply a transformation to a mesh using parameters from VertexAlignerGUI.
    
    Args:
        mesh: Open3D mesh object to transform
        transformation: Dictionary containing transformation parameters
            'translation': [tx, ty, tz] - optional
            'rotation': [rx, ry, rz] in radians - optional
            'scale': scale factor - optional
        
    Returns:
        transformed_mesh: Transformed Open3D mesh
    """
    import numpy as np
    import copy
    import open3d as o3d
    
    # Create a deep copy of the mesh to avoid modifying the original
    transformed_mesh = copy.deepcopy(mesh)
    
    # Get mesh vertices as numpy array
    vertices = np.asarray(transformed_mesh.vertices)
    
    # Calculate centroid once for use in rotation and scaling
    centroid = np.mean(vertices, axis=0)
    
    # Initialize transformed vertices with original
    transformed_vertices = vertices.copy()
    
    # Apply scale if present
    if 'scale' in transformation and transformation['scale'] != 1.0:
        scale_factor = transformation['scale']
        transformed_vertices = (transformed_vertices - centroid) * scale_factor + centroid
    
    # Apply rotation if present
    if 'rotation' in transformation and any(r != 0 for r in transformation['rotation']):
        rotation = transformation['rotation']
        
        # Create rotation matrices for X, Y, and Z axes
        rx = np.array([
            [1, 0, 0],
            [0, np.cos(rotation[0]), -np.sin(rotation[0])],
            [0, np.sin(rotation[0]), np.cos(rotation[0])]
        ])
        
        ry = np.array([
            [np.cos(rotation[1]), 0, np.sin(rotation[1])],
            [0, 1, 0],
            [-np.sin(rotation[1]), 0, np.cos(rotation[1])]
        ])
        
        rz = np.array([
            [np.cos(rotation[2]), -np.sin(rotation[2]), 0],
            [np.sin(rotation[2]), np.cos(rotation[2]), 0],
            [0, 0, 1]
        ])
        
        # Combine the rotations (order: XYZ)
        R = rz @ ry @ rx
        
        # Apply rotation around centroid
        transformed_vertices = (transformed_vertices - centroid) @ R.T + centroid
    
    # Apply translation if present
    if 'translation' in transformation and any(t != 0 for t in transformation['translation']):
        transformed_vertices += np.array(transformation['translation'])
    
    # Update the mesh with transformed vertices
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    
    # Recalculate normals
    transformed_mesh.compute_vertex_normals()
    
    return transformed_mesh

def scale_vertices_using_bounding_box(input_vertices, target_vertices):
    """
    Scale input vertices to match the bounding box dimensions of target vertices.
    Both sets of vertices should already be roughly aligned in terms of position.
    
    Args:
        input_vertices: Numpy array of shape (N, 3) containing the input vertices to scale
        target_vertices: Numpy array of shape (M, 3) containing the target vertices
        
    Returns:
        scaled_vertices: Numpy array of shape (N, 3) containing the scaled input vertices
    """
    import numpy as np
    import copy
    
    # Make a copy of the input vertices to avoid modifying the original
    scaled_vertices = copy.deepcopy(input_vertices)
    
    # Compute bounding boxes
    input_min = np.min(input_vertices, axis=0)
    input_max = np.max(input_vertices, axis=0)
    input_bbox_size = input_max - input_min
    input_centroid = (input_max + input_min) / 2
    
    target_min = np.min(target_vertices, axis=0)
    target_max = np.max(target_vertices, axis=0)
    target_bbox_size = target_max - target_min
    target_centroid = (target_max + target_min) / 2
    
    # Compute scale factors for each dimension
    scale_factors = target_bbox_size / input_bbox_size
    
    # Option 1: Use different scale factors for each dimension
    # This might distort the shape but ensures tight fit on all axes
    
    # Option 2: Use the average scale factor for all dimensions
    # This preserves the shape but might not fit as tightly
    avg_scale = np.mean(scale_factors)
    
    # Option 3: Use the minimum scale factor to ensure the input fits within target
    min_scale = np.min(scale_factors)
    
    # Option 4: Use the scale factor for the primary dimension (usually height/Y)
    height_scale = scale_factors[1]  # Y-axis scale factor
    
    # Print information about different scaling options
    print(f"Bounding box scaling options:")
    print(f"  Per-axis scale factors: {scale_factors}")
    print(f"  Average scale factor: {avg_scale:.4f}")
    print(f"  Minimum scale factor: {min_scale:.4f}")
    print(f"  Height scale factor: {height_scale:.4f}")
    
    # Choose the scaling method (can be changed based on your requirements)
    # For human bodies, using the height (Y-axis) scale often works well
    chosen_scale = height_scale
    print(f"Using scale factor: {chosen_scale:.4f}")
    
    # Center the input vertices on their centroid
    centered_vertices = input_vertices - input_centroid
    
    # Scale the centered vertices
    scaled_centered_vertices = centered_vertices * chosen_scale
    
    # Recenter on the target centroid
    scaled_vertices = scaled_centered_vertices + target_centroid
    
    # Compute and print the scaling results
    result_min = np.min(scaled_vertices, axis=0)
    result_max = np.max(scaled_vertices, axis=0)
    result_size = result_max - result_min
    
    print(f"\nScaling results:")
    print(f"  Input size: {input_bbox_size}")
    print(f"  Target size: {target_bbox_size}")
    print(f"  Result size: {result_size}")
    print(f"  Size ratio (result/target): {result_size/target_bbox_size}")
    
    return scaled_vertices

import pymeshlab
 
    
def load_align_and_transform_mesh(config, smpl_vertices):
    """
    Load a mesh file, align it with SMPL mesh, and create a transformed mesh.
    Combines the functionality of load_and_align_mesh and transform_obj_without_visualization.
    
    Args:
        config: Configuration object
        smpl_vertices: Vertices of the SMPL mesh for alignment
        
    Returns:
        aligned_input_vertices: Aligned input vertices (point-to-point with SMPL)
        original_vertices: Original untransformed vertices
        transformed_mesh: Open3D mesh object with transformations applied
    """
    import open3d as o3d
    import numpy as np
    import pymeshlab
    
    print(f"Loading mesh file: {config.obj_file}")
    
    # Load the original mesh
    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    input_vertices = np.asarray(original_mesh.vertices)
    original_vertices = input_vertices.copy()  # Save original vertices
    
    # Check if the mesh has vertex colors
    has_colors = original_mesh.has_vertex_colors()
    if has_colors:
        print("Original mesh has vertex colors - these will be preserved")
        original_colors = np.asarray(original_mesh.vertex_colors)
    
    input_count = len(input_vertices)
    target_count = len(smpl_vertices)
    
    print(f"Loaded mesh with {input_count} vertices, target: {target_count}")
    
    # Step 1: Downsample if needed
    if input_count > target_count:
        try:
            # Use PyMeshLab for decimation
            ms = pymeshlab.MeshSet()
            ms.load_new_mesh(config.obj_file)
            
            # Apply decimation
            ms.apply_filter(
                'meshing_decimation_quadric_edge_collapse',
                targetfacenum=target_count,
                qualitythr=0.2,
                preserveboundary=False,
                preservetopology=False,
                optimalplacement=True
            )
            
            # Extract vertices directly
            mesh = ms.current_mesh()
            decimated_vertices = mesh.vertex_matrix()
            print(f"After PyMeshLab decimation: {len(decimated_vertices)} vertices")
            
        except Exception as e:
            print(f"PyMeshLab decimation failed: {e}")
            print("Using Open3D voxel downsampling instead")
            
            # Create a point cloud for voxel downsampling
            temp_pcd = o3d.geometry.PointCloud()
            temp_pcd.points = o3d.utility.Vector3dVector(input_vertices)
            
            # Fallback to voxel downsampling
            voxel_size = 0.01 * (input_count / target_count)**(1/3)
            downsampled_pcd = temp_pcd.voxel_down_sample(voxel_size=voxel_size)
            decimated_vertices = np.asarray(downsampled_pcd.points)
            print(f"After voxel downsampling: {len(decimated_vertices)} vertices")
    else:
        decimated_vertices = input_vertices
    
    # Step 2: Exact point count matching
    current_count = len(decimated_vertices)
    
    if current_count > target_count:
        # Downsample to exact count
        indices = np.linspace(0, current_count-1, target_count, dtype=int)
        matched_vertices = decimated_vertices[indices]
    elif current_count < target_count:
        # Upsample to exact count
        to_add = target_count - current_count
        indices = np.random.choice(current_count, to_add, replace=True)
        noise = np.random.normal(0, 0.001, (to_add, 3))
        extra_points = decimated_vertices[indices] + noise
        matched_vertices = np.vstack([decimated_vertices, extra_points])
    else:
        matched_vertices = decimated_vertices
    
    print(f"Matched point cloud has {len(matched_vertices)} vertices")
    
    # Step 3: Alignment and get transformation parameters
    aligned_vertices, transform_params = align_and_get_transform(matched_vertices, smpl_vertices)
    
    print(f"Aligned input to match SMPL orientation")
    
    # Now apply transformation to the original mesh (without loading it again)
    print("Applying transformation to create transformed mesh...")
    
    # Extract transformation parameters
    source_centroid = transform_params['source_centroid']
    rotation_matrix1 = transform_params['rotation_matrix1']
    rotation_matrix2 = transform_params['rotation_matrix2']
    rotation_matrix3 = transform_params['rotation_matrix3']
    scale_factor = transform_params['scale_factor']
    
    # Apply transformation steps to original vertices
    # 1. Center vertices
    centered_vertices = original_vertices - source_centroid
    
    # 2. Apply rotations
    rotated_vertices = centered_vertices @ rotation_matrix1.T
    twice_rotated_vertices = rotated_vertices @ rotation_matrix2.T
    thrice_rotated_vertices = twice_rotated_vertices @ rotation_matrix3.T
    
    # 3. Apply scaling
    scaled_vertices = thrice_rotated_vertices * scale_factor
    
    # 4. Apply final translation based on alignment method
    if 'minmax_translation' in transform_params:
        # Using min-max centroid alignment
        minmax_translation = transform_params['minmax_translation']
        transformed_vertices = scaled_vertices + minmax_translation
        print(f"Using min-max centroid alignment with translation: {minmax_translation}")
    elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
        # Using min values alignment
        min_values_offset = transform_params['min_values_offset']
        transformed_vertices = scaled_vertices + min_values_offset
        print("Using min values alignment")
    else:
        # Using central axis alignment
        if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
            central_axis = transform_params['central_axis']
            alignment_offset = transform_params['alignment_offset']
            offset_vector = alignment_offset * central_axis
            aligned_vertices = scaled_vertices + offset_vector
        else:
            # If using simplified alignment (just matching centroids)
            aligned_vertices = scaled_vertices
            print("Using simplified centroid alignment")
        
        # Apply target centroid translation
        target_centroid = transform_params['target_centroid']
        transformed_vertices = aligned_vertices + target_centroid
    
    # 5. Apply any additional translations
    if 'translations' in transform_params and transform_params['translations']:
        print(f"Applying {len(transform_params['translations'])} additional translations")
        
        # Apply all translations in order
        for i, translation in enumerate(transform_params['translations']):
            translation_vector = translation['vector']
            print(f"  Translation {i+1}: {translation_vector} (direction: {translation['direction']}, amount: {translation['amount']})")
            transformed_vertices = transformed_vertices + translation_vector
    
    # Create transformed mesh
    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    
    # Copy texture information if available
    if hasattr(original_mesh, 'triangle_uvs') and len(original_mesh.triangle_uvs) > 0:
        transformed_mesh.triangle_uvs = original_mesh.triangle_uvs
    if hasattr(original_mesh, 'triangle_material_ids') and len(original_mesh.triangle_material_ids) > 0:
        transformed_mesh.triangle_material_ids = original_mesh.triangle_material_ids
    if hasattr(original_mesh, 'textures') and len(original_mesh.textures) > 0:
        transformed_mesh.textures = original_mesh.textures
    
    # Apply colors
    if has_colors:
        # Use original colors
        transformed_mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
    
    # Compute normals
    transformed_mesh.compute_vertex_normals()
    
    return np.asarray(aligned_vertices), original_vertices, transformed_mesh,transform_params
    
def align_and_get_transform(source_points, target_points):
    """
    Align point clouds and return transformation parameters.
    Uses min-max centroids for final alignment.
    
    Args:
        source_points: Source point cloud vertices to align
        target_points: Target mesh vertices (reference)
        
    Returns:
        aligned_points: Aligned source points
        transform_params: Dictionary with transformation parameters
    """
    # Convert inputs to numpy arrays if they aren't already
    source_points = np.asarray(source_points)
    target_points = np.asarray(target_points)
    
    # 1. Center both point clouds using mean centroids for initial alignment
    source_centroid = np.mean(source_points, axis=0)
    target_centroid = np.mean(target_points, axis=0)
    
    source_centered = source_points - source_centroid
    target_centered = target_points - target_centroid
    
    # 2. Compute principal axes using PCA
    source_cov = np.cov(source_centered, rowvar=False)
    target_cov = np.cov(target_centered, rowvar=False)
    
    source_eigenvalues, source_eigenvectors = np.linalg.eigh(source_cov)
    target_eigenvalues, target_eigenvectors = np.linalg.eigh(target_cov)
    
    # Sort eigenvectors by eigenvalues in descending order
    source_idx = np.argsort(source_eigenvalues)[::-1]
    source_eigenvectors = source_eigenvectors[:, source_idx]
    
    target_idx = np.argsort(target_eigenvalues)[::-1]
    target_eigenvectors = target_eigenvectors[:, target_idx]
    
    # Extract the three dominant axes for both point clouds
    source_axes = source_eigenvectors.T  # Each row is a principal axis
    target_axes = target_eigenvectors.T
    
    # 3. First alignment: align most dominant axes
    # Normalize axes to unit vectors
    source_axis1 = source_axes[0] / np.linalg.norm(source_axes[0])
    target_axis1 = target_axes[0] / np.linalg.norm(target_axes[0])
    
    # Compute rotation axis and angle
    rotation_axis1 = np.cross(source_axis1, target_axis1)
    if np.linalg.norm(rotation_axis1) < 1e-10:
        # Vectors are parallel or anti-parallel
        if np.dot(source_axis1, target_axis1) < 0:
            # Anti-parallel - rotate 180 degrees around an arbitrary perpendicular axis
            # Find a vector perpendicular to source_axis1
            if abs(source_axis1[0]) < abs(source_axis1[1]):
                perp = np.array([0, source_axis1[2], -source_axis1[1]])
            else:
                perp = np.array([source_axis1[2], 0, -source_axis1[0]])
            rotation_axis1 = perp / np.linalg.norm(perp)
            angle1 = np.pi  # 180 degrees
        else:
            # Parallel - no rotation needed
            rotation_axis1 = np.array([1, 0, 0])  # Dummy axis
            angle1 = 0
    else:
        # Normalize rotation axis
        rotation_axis1 = rotation_axis1 / np.linalg.norm(rotation_axis1)
        # Compute angle between vectors
        cos_angle = np.dot(source_axis1, target_axis1)
        angle1 = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    
    # Apply Rodrigues' rotation formula to get rotation matrix 1
    K1 = np.array([
        [0, -rotation_axis1[2], rotation_axis1[1]],
        [rotation_axis1[2], 0, -rotation_axis1[0]],
        [-rotation_axis1[1], rotation_axis1[0], 0]
    ])
    rotation_matrix1 = np.eye(3) + np.sin(angle1) * K1 + (1 - np.cos(angle1)) * (K1 @ K1)
    
    # Rotate source points to align first dominant direction
    rotated_source = source_centered @ rotation_matrix1.T
    
    # 4. Second alignment: align second dominant axes while preserving first alignment
    # Recompute source axes after first rotation
    temp_cov = np.cov(rotated_source, rowvar=False)
    temp_eigenvalues, temp_eigenvectors = np.linalg.eigh(temp_cov)
    temp_idx = np.argsort(temp_eigenvalues)[::-1]
    temp_eigenvectors = temp_eigenvectors[:, temp_idx]
    rotated_source_axes = temp_eigenvectors.T
    
    # Extract second axes
    source_axis2 = rotated_source_axes[1] / np.linalg.norm(rotated_source_axes[1])
    target_axis2 = target_axes[1] / np.linalg.norm(target_axes[1])
    
    # Project source_axis2 to the plane perpendicular to target_axis1
    # to ensure we're only rotating around the first principal axis
    source_axis2 = source_axis2 - np.dot(source_axis2, target_axis1) * target_axis1
    source_axis2 = source_axis2 / np.linalg.norm(source_axis2)
    
    # Project target_axis2 similarly
    target_axis2 = target_axis2 - np.dot(target_axis2, target_axis1) * target_axis1
    target_axis2 = target_axis2 / np.linalg.norm(target_axis2)
    
    # Compute rotation around the first aligned axis
    cos_angle2 = np.dot(source_axis2, target_axis2)
    angle2 = np.arccos(np.clip(cos_angle2, -1.0, 1.0))
    
    # Determine direction of rotation
    cross_prod = np.cross(source_axis2, target_axis2)
    if np.dot(cross_prod, target_axis1) < 0:
        angle2 = -angle2
    
    # Apply second rotation around first principal axis
    # Create rotation matrix 2
    K2 = np.array([
        [0, -target_axis1[2], target_axis1[1]],
        [target_axis1[2], 0, -target_axis1[0]],
        [-target_axis1[1], target_axis1[0], 0]
    ])
    rotation_matrix2 = np.eye(3) + np.sin(angle2) * K2 + (1 - np.cos(angle2)) * (K2 @ K2)
    
    # Apply to rotated source
    twice_rotated_source = rotated_source @ rotation_matrix2.T
    
    # 5. Resolve third axis degeneracy
    third_axis = np.cross(target_axis1, target_axis2)
    third_axis = third_axis / np.linalg.norm(third_axis)
    
    # Check if we need to flip around third axis
    # Project points onto third axis
    proj_twice_rotated = np.dot(twice_rotated_source, third_axis)
    proj_target = np.dot(target_centered, third_axis)
    
    # Compare distributions
    sign_dist_target = np.sum(proj_target > 0) / len(proj_target)
    sign_dist_rotated = np.sum(proj_twice_rotated > 0) / len(proj_twice_rotated)
    
    # Decide if we need to flip
    flip_needed = abs(sign_dist_rotated - sign_dist_target) > 0.2
    angle3 = np.pi if flip_needed else 0
    
    # Create rotation matrix 3 (if needed)
    if flip_needed:
        K3 = np.array([
            [0, -third_axis[2], third_axis[1]],
            [third_axis[2], 0, -third_axis[0]],
            [-third_axis[1], third_axis[0], 0]
        ])
        rotation_matrix3 = np.eye(3) + np.sin(angle3) * K3 + (1 - np.cos(angle3)) * (K3 @ K3)
        thrice_rotated_source = twice_rotated_source @ rotation_matrix3.T
        print("Flipping around third axis (180° rotation)")
    else:
        rotation_matrix3 = np.eye(3)  # Identity - no rotation
        thrice_rotated_source = twice_rotated_source
        print("Using original orientation (no flip around third axis)")
    
    # 6. Human-specific scaling
    # Find the central axis of the body (primary axis)
    central_axis = target_eigenvectors[:, 0]
    
    # Project points onto the central axis
    target_proj = np.dot(target_centered, central_axis)
    source_proj = np.dot(thrice_rotated_source, central_axis)
    
    # Calculate heights
    target_min = np.min(target_proj)
    target_max = np.max(target_proj)
    source_min = np.min(source_proj)
    source_max = np.max(source_proj)
    
    target_height = target_max - target_min
    source_height = source_max - source_min
    
    # Calculate scale factor
    scale_factor = target_height / source_height
    print(f"Height scaling factor: {scale_factor:.4f}")
    
    # Apply scaling
    scaled_source = thrice_rotated_source * scale_factor
    
    # 7. Calculate min-max centroids for final alignment
    # For target points in original space
    target_original = target_centered + target_centroid
    
    # Calculate min and max for each coordinate
    source_min = np.min(scaled_source, axis=0)
    source_max = np.max(scaled_source, axis=0)
    target_min = np.min(target_original, axis=0)
    target_max = np.max(target_original, axis=0)
    
    # Calculate min-max centroids
    source_minmax_centroid = (source_min + source_max) / 2
    target_minmax_centroid = (target_min + target_max) / 2
    
    print(f"Source min-max centroid: {source_minmax_centroid}")
    print(f"Target min-max centroid: {target_minmax_centroid}")
    
    # Calculate translation to align min-max centroids
    minmax_translation = target_minmax_centroid - source_minmax_centroid
    print(f"Min-max centroid translation: {minmax_translation}")
    
    # Apply min-max centroid translation
    final_aligned_points = scaled_source + minmax_translation
    
    # Store all transformation parameters
    transform_params = {
        'source_centroid': source_centroid,
        'target_centroid': target_centroid,
        'rotation_matrix1': rotation_matrix1,
        'rotation_matrix2': rotation_matrix2,
        'rotation_matrix3': rotation_matrix3,
        'scale_factor': scale_factor,
        'central_axis': central_axis,
        'source_minmax_centroid': source_minmax_centroid,
        'target_minmax_centroid': target_minmax_centroid,
        'minmax_translation': minmax_translation
    }
    
    return np.asarray(final_aligned_points), transform_params

import numpy as np
from scipy.spatial.transform import Rotation as R

def rotate_vertices_around_centroid(vertices, axis, angle_degrees):
    """
    Rotate vertices around their centroid using a specified axis and angle.
    
    Args:
        vertices: Numpy array of shape (N, 3) containing the 3D vertices
        axis: Numpy array of shape (3,) specifying the rotation axis
        angle_degrees: Rotation angle in degrees
        
    Returns:
        Rotated vertices as a numpy array of shape (N, 3)
    """
    # Calculate the centroid
    centroid = np.mean(vertices, axis=0)
    
    # Normalize the rotation axis
    axis = np.array(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    
    # Convert angle to radians
    angle_radians = np.radians(angle_degrees)
    
    # Create rotation object
    rotation = R.from_rotvec(axis * angle_radians)
    
    # Step 1: Move vertices to origin by subtracting centroid
    vertices_centered = vertices - centroid
    
    # Step 2: Rotate vertices around origin
    vertices_rotated = rotation.apply(vertices_centered)
    
    # Step 3: Move vertices back to original position by adding centroid
    vertices_transformed = vertices_rotated + centroid
    
    return vertices_transformed


def rotate_mesh_around_centroid(mesh, axis, angle_degrees):
    """
    Rotate a mesh around its centroid using a specified axis and angle.
    
    Args:
        mesh: Open3D mesh object containing vertices and triangles
        axis: List or numpy array of shape (3,) specifying the rotation axis
        angle_degrees: Rotation angle in degrees
        
    Returns:
        transformed_mesh: Rotated Open3D mesh
        transformed_vertices: Numpy array of shape (N, 3) containing the rotated vertices
    """
    import numpy as np
    import copy
    from scipy.spatial.transform import Rotation as R
    
    # Create a deep copy of the mesh to avoid modifying the original
    transformed_mesh = copy.deepcopy(mesh)
    
    # Get the vertices from the mesh
    vertices = np.asarray(transformed_mesh.vertices)
    
    # Calculate the centroid
    centroid = np.mean(vertices, axis=0)
    
    # Normalize the rotation axis
    axis = np.array(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    
    # Convert angle to radians
    angle_radians = np.radians(angle_degrees)
    
    # Create rotation object
    rotation = R.from_rotvec(axis * angle_radians)
    
    # Step 1: Move vertices to origin by subtracting centroid
    vertices_centered = vertices - centroid
    
    # Step 2: Rotate vertices around origin
    transformed_vertices = rotation.apply(vertices_centered)
    
    # Step 3: Move vertices back to original position by adding centroid
    transformed_vertices = transformed_vertices + centroid
    
    # Update the mesh with the transformed vertices
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    
    # Recompute normals for the transformed mesh
    transformed_mesh.compute_vertex_normals()
    
    return transformed_mesh, transformed_vertices

def translate_aligned_points(aligned_points, transform_params, direction, amount):
    """
    Translate aligned points along a specified direction and update transformation parameters.
    
    Args:
        aligned_points: Previously aligned point cloud vertices
        transform_params: Dictionary containing transformation parameters from previous alignment
        direction: Direction vector for translation (will be normalized)
        amount: Magnitude of translation along the direction vector
        
    Returns:
        translated_points: Translated point cloud
        updated_transform_params: Updated transformation parameters dictionary
    """
    # Convert inputs to numpy arrays if they aren't already
    aligned_points = np.asarray(aligned_points)
    direction = np.asarray(direction)
    
    # Normalize direction vector
    direction_norm = np.linalg.norm(direction)
    if direction_norm < 1e-10:
        print("Warning: Direction vector is near zero. Using [1,0,0] instead.")
        normalized_direction = np.array([1.0, 0.0, 0.0])
    else:
        normalized_direction = direction / direction_norm
    
    # Calculate translation vector
    translation_vector = normalized_direction * amount
    print(f"Translating by {amount:.4f} units along direction {normalized_direction}")
    
    # Apply translation to aligned points
    translated_points = aligned_points + translation_vector
    
    # Create a copy of the transform parameters to avoid modifying the original
    updated_transform_params = transform_params.copy()
    
    # Add or update translation parameters in the transform_params dictionary
    if 'translations' not in updated_transform_params:
        updated_transform_params['translations'] = []
    
    # Append new translation to the list
    updated_transform_params['translations'].append({
        'direction': normalized_direction,
        'amount': amount,
        'vector': translation_vector
    })
    
    # If there's a target_centroid in the params, update it
    if 'target_centroid' in updated_transform_params:
        # The effective target centroid is now shifted
        updated_transform_params['effective_target_centroid'] = (
            updated_transform_params.get('effective_target_centroid', 
                                       updated_transform_params['target_centroid']) + 
            translation_vector
        )
    
    return translated_points, updated_transform_params


def load_mesh_and_vertices(obj_file_path):
    # Load the original mesh
    original_mesh = o3d.io.read_triangle_mesh(obj_file_path)
    original_vertices = np.asarray(original_mesh.vertices)

    return original_mesh, original_vertices 


import pymeshlab
import os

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


def downsample_vertices(config, target_count, input_file=None ):
    """
    Load either a point cloud or mesh file, decimate it, align with SMPL mesh,
    and optionally return transformation parameters.
    
    Args:
        config: Configuration object
        smpl_vertices: Vertices of the SMPL mesh for alignment
        input_file: Path to input file (PLY or OBJ). If None, uses config.ply_file
        return_transform: Whether to return transformation parameters
        
    Returns:
        aligned_input_vertices: Aligned input point cloud/mesh vertices
        transform_params: Dict with transformation parameters (if return_transform=True)
    """
    # Determine input file
    file_path = input_file if input_file else config.ply_file
    file_extension = os.path.splitext(file_path)[1].lower()
    
    # Load vertices based on file type
    if file_extension == '.ply':
        # Load as point cloud
        input_pcd = o3d.io.read_point_cloud(file_path)
        input_vertices = np.asarray(input_pcd.points)
    elif file_extension == '.obj':
        # Load as mesh
        mesh = o3d.io.read_triangle_mesh(file_path)
        input_vertices = np.asarray(mesh.vertices)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}. Use .ply or .obj")
    
    input_count = len(input_vertices)
       
    print(f"Loaded {file_extension} with {input_count} vertices, target: {target_count}")
    
    # Step 1: Downsample if needed
    if input_count > target_count:
        try:
            # Use PyMeshLab for decimation
            ms = pymeshlab.MeshSet()
            ms.load_new_mesh(file_path)
            
            # Apply decimation
            ms.apply_filter(
                'meshing_decimation_quadric_edge_collapse',
                targetfacenum=target_count,
                qualitythr=0.2,
                preserveboundary=False,
                preservetopology=False,
                optimalplacement=True
            )
            
            # Extract vertices directly
            mesh = ms.current_mesh()
            decimated_vertices = mesh.vertex_matrix()
            print(f"After PyMeshLab decimation: {len(decimated_vertices)} vertices")
            
        except Exception as e:
            print(f"PyMeshLab decimation failed: {e}")
            print("Using Open3D voxel downsampling instead")
            
            # Create a point cloud for voxel downsampling
            temp_pcd = o3d.geometry.PointCloud()
            temp_pcd.points = o3d.utility.Vector3dVector(input_vertices)
            
            # Fallback to voxel downsampling
            voxel_size = 0.01 * (input_count / target_count)**(1/3)
            downsampled_pcd = temp_pcd.voxel_down_sample(voxel_size=voxel_size)
            decimated_vertices = np.asarray(downsampled_pcd.points)
            print(f"After voxel downsampling: {len(decimated_vertices)} vertices")
    else:
        decimated_vertices = input_vertices
    
    # Step 2: Exact point count matching
    current_count = len(decimated_vertices)
    
    if current_count > target_count:
        # Downsample to exact count
        indices = np.linspace(0, current_count-1, target_count, dtype=int)
        matched_vertices = decimated_vertices[indices]
    elif current_count < target_count:
        # Upsample to exact count
        to_add = target_count - current_count
        indices = np.random.choice(current_count, to_add, replace=True)
        noise = np.random.normal(0, 0.001, (to_add, 3))
        extra_points = decimated_vertices[indices] + noise
        matched_vertices = np.vstack([decimated_vertices, extra_points])
    else:
        matched_vertices = decimated_vertices
    
    return matched_vertices




def visualize_two_point_clouds_stable(input_1, input_2, m=10, shift_distance = 0,output_path="point_clouds.png"):
    """
    Create a non-interactive visualization of two point clouds and save to file.
    
    Args:
        input_1: First point cloud as numpy array (N, 3)
        input_2: Second point cloud as numpy array (N, 3)
        m: Number of corresponding points to highlight
        output_path: Path to save the output image
    """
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
    
    # Create figure with multiple 3D subplots for different angles
    fig = plt.figure(figsize=(15, 10))
    
    # Create different views
    views = [
        {"elevation": 30, "azimuth": 0, "title": "Front View"},
    ]
    
    # Shift distance for separation
    
    
    # Process each view
    for i, view in enumerate(views):
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        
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
        
        # Highlight corresponding points
        m = min(m, len(input_1), len(input_2))
        indices = np.random.choice(min(len(input_1), len(input_2)), size=m, replace=False)
        
        for j, idx in enumerate(indices[:5]):  # Limit to 5 points for clarity
            p1 = points1[idx]
            p2 = points2[idx]
            
            # Highlight points
            ax.scatter(p1[0], p1[1], p1[2], c='yellow', s=30, label=f'Point {j}' if j==0 else "")
            ax.scatter(p2[0], p2[1], p2[2], c='green', s=30)
            
            # Draw connecting line
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'k--', alpha=0.3)
        

        ## plotting centroid of the two clouds
        centroid_1 = np.mean(input_1,axis=0)
        centroid_2 = np.mean(input_2,axis=0)

        # Highlight points
        ax.scatter(centroid_1[0], centroid_1[1], centroid_1[2], c='black', s=30, label= 'o1')
        ax.scatter(centroid_2[0], centroid_2[1], centroid_2[2], c='black', s=30, label= 'o2')



        # Set view angle
        ax.view_init(elev=view["elevation"], azim=view["azimuth"])
        
        # Set title and labels
        ax.set_title(view["title"])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # Make axis limits the same for all views
        all_points = np.vstack([points1, points2])
        max_range = np.max(np.ptp(all_points, axis=0)) / 2
        mid = np.mean(all_points, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    # Add legend to the first subplot only
    handles, labels = fig.axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc='lower center', ncol=3)
    
    # Add overall title
    plt.suptitle("Point Cloud Comparison", fontsize=16)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")
    
    # Try to display, but don't fail if it doesn't work
    try:
        plt.show()
    except Exception as e:
        print(f"Could not display interactive plot: {e}")
    
    return output_path

 
#####
def visualize_two_point_clouds_plain(input_1, input_2, shift_distance=0, verbose=True, output_path=None):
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
    
    # Plot centroids
    ax.scatter(centroid_1_shifted[0], centroid_1_shifted[1], centroid_1_shifted[2], 
               c='black', s=30, label='Centroid 1')
    ax.scatter(centroid_2_shifted[0], centroid_2_shifted[1], centroid_2_shifted[2], 
               c='black', s=30, label='Centroid 2')
    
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

def visualize_point_cloud_plain(input_1, verbose=True, output_path=None):
    """
    Create a visualization of a point cloud and save to file.
    
    Args:
        input_1: Point cloud as numpy array (N, 3)
        verbose: Whether to display the plot interactively
        output_path: Path to save the output image
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Ensure input is a proper numpy array with correct shape
    input_1 = np.asarray(input_1)
    
    # Check shape and fix if needed
    if len(input_1.shape) != 2 or input_1.shape[1] != 3:
        print(f"Warning: Reshaping input_1 from {input_1.shape}")
        input_1 = np.reshape(input_1, (-1, 3))
    
    print(f"Point cloud shape: {input_1.shape}")
    
    # Create figure with 3D subplot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    
    # Plot point cloud (gray)
    ax.scatter(input_1[:, 0], input_1[:, 1], input_1[:, 2], 
               c='gray', s=1, alpha=0.5, label='Point Cloud')
    
    # Set labels and title
    ax.set_title('Point Cloud Visualization')
    
    # Make axis limits appropriate
    max_range = np.max(np.ptp(input_1, axis=0)) / 2
    mid = np.mean(input_1, axis=0)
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



import open3d as o3d
import numpy as np
import open3d as o3d
import numpy as np

def visualize_and_analyze_mesh_pointcloud(mesh, vertices, point_size=2.0, mesh_color=[0, 0.7, 0], point_color=[1, 0, 0]):
    """
    Visualize a mesh and point cloud together and analyze their alignment.
    
    Parameters:
    -----------
    mesh : o3d.geometry.TriangleMesh or trimesh.Trimesh
        The mesh object
    vertices : numpy.ndarray or o3d.geometry.PointCloud
        The point cloud vertices as array of shape (N, 3) or as an Open3D PointCloud
    point_size : float, optional
        Size of points for visualization
    mesh_color : list, optional
        RGB color for the mesh
    point_color : list, optional
        RGB color for the point cloud
    
    Returns:
    --------
    dict
        Statistics about the alignment between mesh and point cloud
    """
    # Convert mesh to Open3D format if it's not already
    if not isinstance(mesh, o3d.geometry.TriangleMesh):
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices))
        o3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces))
        mesh = o3d_mesh
    
    # Convert vertices to Open3D point cloud if it's not already
    if not isinstance(vertices, o3d.geometry.PointCloud):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices)
    else:
        pcd = vertices
    
    # Color the geometries for better visualization
    mesh.paint_uniform_color(mesh_color)
    pcd.paint_uniform_color(point_color)
    
    # Analyze alignment using Open3D legacy API for distance computation
    # This is more reliable than the newer tensor API which might have different output formats
    
    # First, compute the mesh vertex normals
    mesh.compute_vertex_normals()
    
    # Compute point-to-mesh distances using a KD tree approach
    points = np.asarray(pcd.points)
    mesh_vertices = np.asarray(mesh.vertices)
    
    # Create a KD tree for the mesh vertices
    mesh_kdtree = o3d.geometry.KDTreeFlann(mesh)
    
    # Compute distances from each point to the nearest vertex in the mesh
    unsigned_distances = []
    for point in points:
        _, idx, dist = mesh_kdtree.search_knn_vector_3d(point, 1)
        unsigned_distances.append(np.sqrt(dist[0]))
    
    unsigned_distances = np.array(unsigned_distances)
    
    # Compute statistics
    avg_distance = np.mean(unsigned_distances)
    max_distance = np.max(unsigned_distances)
    std_distance = np.std(unsigned_distances)
    
    # Create a visualization
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    
    # Add both geometries
    vis.add_geometry(mesh)
    vis.add_geometry(pcd)
    
    # Set rendering options
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])  # Dark gray background
    opt.point_size = point_size
    
    # Set a reasonable viewpoint
    vis.get_view_control().set_zoom(0.8)
    
    # Color point cloud by distance to show misalignment
    distances_normalized = unsigned_distances / np.max(unsigned_distances) if np.max(unsigned_distances) > 0 else unsigned_distances
    colors = np.zeros((len(distances_normalized), 3))
    
    # Color mapping: blue (small distance) to red (large distance)
    colors[:, 0] = distances_normalized  # Red channel
    colors[:, 2] = 1 - distances_normalized  # Blue channel
    
    # Update the point cloud colors
    pcd_colored = o3d.geometry.PointCloud()
    pcd_colored.points = pcd.points
    pcd_colored.colors = o3d.utility.Vector3dVector(colors)
    
    # Remove original point cloud and add colored version
    vis.remove_geometry(pcd)
    vis.add_geometry(pcd_colored)
    
    # Run the visualization
    print(f"Visualizing mesh and point cloud...")
    print(f"Average distance: {avg_distance:.6f}")
    print(f"Maximum distance: {max_distance:.6f}")
    print(f"Standard deviation: {std_distance:.6f}")
    print("Close the window to continue...")
    
    vis.run()
    vis.destroy_window()
    
    # Return statistics for further analysis
    stats = {
        "average_distance": avg_distance,
        "max_distance": max_distance,
        "std_deviation": std_distance,
        "distances": unsigned_distances
    }
    
    return stats

# Example usage:
# stats = visualize_and_analyze_mesh_pointcloud(your_mesh, your_vertices)
#### code for projections and keypoint detections 
def create_mesh_projections(mesh, obj_file_name,output_dir='.', resolution=800, add_calibration=True):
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
    print(f"Creating front view projection (XZ plane)...")
    front_info = create_projection_image(
        vertices, colors, 'xz', front_image_path, resolution, 
        mesh_bounds=mesh_bounds, add_calibration=add_calibration
    )
    
    # Create side view (YZ projection)
    side_image_path = os.path.join(output_dir,'side_view.png')
    print(f"Creating side view projection (YZ plane)...")
    side_info = create_projection_image(
        vertices, colors, 'yz', side_image_path, resolution, 
        mesh_bounds=mesh_bounds, add_calibration=add_calibration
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
def create_projection_image(vertices, colors, plane, output_path, resolution=800, 
                            dot_size=0.5, mesh_bounds=None, add_calibration=True):
    """
    Create a 2D projection image of a mesh on a specified plane without any labels or axes.
    
    Args:
        vertices: Mesh vertices (Nx3 array)
        colors: Vertex colors (Nx3 array)
        plane: Projection plane ('xy', 'yz', 'xz')
        output_path: Path to save the image
        resolution: Image resolution in pixels
        dot_size: Size of points in the scatter plot
        mesh_bounds: Dictionary with mesh min/max values for each dimension
        add_calibration: Whether to add calibration markers
        
    Returns:
        info: Dictionary with projection information for coordinate mapping
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    # Define axis indices based on plane
    if plane == 'xy':
        x_idx, y_idx = 0, 1
        axis_labels = ['X', 'Y']
        view_title = 'Top View'
    elif plane == 'yz':
        x_idx, y_idx = 1, 2
        axis_labels = ['Y', 'Z']
        view_title = 'Side View'
    elif plane == 'zy':
        x_idx, y_idx = 2, 1
        axis_labels = ['Z', 'Y']
        view_title = 'Side View'
    elif plane == 'xz':
        x_idx, y_idx = 0, 2
        axis_labels = ['X', 'Z']
        view_title = 'Front View'
    else:
        raise ValueError(f"Invalid plane: {plane}")
    
    # Extract coordinates for this projection
    x_coords = vertices[:, x_idx]
    y_coords = vertices[:, y_idx]
    
    # Create figure with specified resolution and no padding
    dpi = 100  # Standard dpi
    figsize = (resolution / dpi, resolution / dpi)
    
    # Create figure with zero padding
    fig = plt.figure(figsize=figsize, dpi=dpi, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])  # Set axes to fill the entire figure
    
    # Remove all axis elements
    ax.set_axis_off()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    # Create scatter plot with vertex colors
    scatter = ax.scatter(x_coords, y_coords, c=colors, s=dot_size)
    
    # Set aspect ratio to be equal
    ax.set_aspect('equal')
    
    # Use consistent scaling across all projections based on the largest dimension
    if mesh_bounds:
        center = mesh_bounds['center']
        max_dim = mesh_bounds['max_dim']
        padding = 0.05  # 5% padding (reduced from 10%)
        
        # Get center points for this projection
        center_x = center[x_idx]
        center_y = center[y_idx]
        
        # Set limits centered on the mesh center with consistent scale
        half_size = max_dim / 2 * (1 + padding)
        ax.set_xlim(center_x - half_size, center_x + half_size)
        ax.set_ylim(center_y - half_size, center_y + half_size)
        
        # Store the actual bounds used for the image
        x_min, x_max = center_x - half_size, center_x + half_size
        y_min, y_max = center_y - half_size, center_y + half_size
    else:
        # Fallback to using data limits
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        
        # Add minimal padding
        padding = 0.02  # 2% padding (reduced from 5%)
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        ax.set_xlim(x_min - padding * x_range, x_max + padding * x_range)
        ax.set_ylim(y_min - padding * y_range, y_max + padding * y_range)
        
        # Update bounds with padding
        x_min = x_min - padding * x_range
        x_max = x_max + padding * x_range
        y_min = y_min - padding * y_range
        y_max = y_max + padding * y_range
    
    # Add calibration markers if requested, but make them less intrusive
    if add_calibration:
        # Get mesh bounds
        mb = mesh_bounds
        
        # Add a thin border to indicate the image bounds
        rect = patches.Rectangle((x_min, y_min), x_max-x_min, y_max-y_min, 
                                linewidth=0.5, edgecolor='lightgray', facecolor='none', alpha=0.3)
        ax.add_patch(rect)
        
        # Add minimal reference grid lines
        if True:  # Set to False if you don't want grid lines
            # Add center lines
            ax.axhline(y=center[y_idx], color='lightgray', linestyle='--', alpha=0.2)
            ax.axvline(x=center[x_idx], color='lightgray', linestyle='--', alpha=0.2)
        
        # Skip the calibration points with labels to avoid clutter
    
    # Save high-resolution image without any borders
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
    
    # Get the exact dimension of the saved image
    img = plt.imread(output_path)
    img_height, img_width = img.shape[:2]
    
    # Store information about this projection for coordinate mapping
    projection_info = {
        'plane': plane,
        'x_axis': axis_labels[0],
        'y_axis': axis_labels[1],
        'x_idx': x_idx,
        'y_idx': y_idx,
        'x_min': x_min,
        'x_max': x_max,
        'y_min': y_min,
        'y_max': y_max,
        'image_width_px': img_width,
        'image_height_px': img_height,
        'scale_factor_x': (x_max - x_min) / img_width,  # Units per pixel in X direction
        'scale_factor_y': (y_max - y_min) / img_height,  # Units per pixel in Y direction
        'center_coord': [center[x_idx], center[y_idx]]
    }
    
    # Print key mapping information for verboseging
    print(f"\nProjection info for {plane}:")
    print(f"Image dimensions: {img_width}px × {img_height}px")
    print(f"Coordinate range: X[{x_min:.4f}, {x_max:.4f}], Y[{y_min:.4f}, {y_max:.4f}]")
    print(f"Scale factor X: {projection_info['scale_factor_x']:.6f} units/pixel")
    print(f"Scale factor Y: {projection_info['scale_factor_y']:.6f} units/pixel")
    
    plt.close()
    
    print(f"Saved clean projection to {output_path}")
    return projection_info

def detect_pose_from_projection(config, image_path, projection_info=None, view_type=None,verbose=True):
    """
    Detect pose landmarks from a projection image and convert to actual 2D coordinates
    
    Args:
        image_path: Path to the input projection image
        projection_info: Complete projection information dictionary
        view_type: Either 'front' or 'side' to specify which view is being processed
    
    Returns:
        landmarks_2d: 2D landmarks with proper world coordinates
        detection_result: Original detection result
    """
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    # Validate inputs
    if view_type not in ['front', 'side']:
        print(f"ERROR: view_type must be 'front' or 'side', got {view_type}")
        return None, None
        
    if projection_info is None:
        print("ERROR: projection_info is required")
        return None, None
    
    # Get the specific projection info based on view type
    view_info = projection_info['front_info'] if view_type == 'front' else projection_info['side_info']
    
    # Detailed image diagnostics
    print(f"\nProcessing {view_type} projection image: {image_path}")
    
    # Read image and check details
    try:
        image_bgr = cv2.imread(image_path)
        
        if image_bgr is None:
            print(f"ERROR: Could not read image at {image_path}")
            return None, None
        
        print(f"Image shape: {image_bgr.shape}")
        
        # Check if image is blank or nearly blank
        if np.mean(image_bgr) < 10:  # Very low average pixel value
            print("WARNING: Image appears to be nearly blank")
            return None, None
    except Exception as e:
        print(f"Error reading image: {e}")
        return None, None
    
    # Convert to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_height, img_width = image_rgb.shape[:2]
    
    # Create MediaPipe image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    # Create PoseLandmarker object with more lenient settings
    base_options = python.BaseOptions(model_asset_path= config.pose_detection_model)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        num_poses=1,
        min_pose_detection_confidence=0.001,  # Lowered confidence threshold
        min_pose_presence_confidence=0.001,
        min_tracking_confidence=0.001
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    
    # Detect pose landmarks
    detection_result = detector.detect(mp_image)
    
    # Get coordinate bounds from the projection
    x_min, x_max = view_info['x_min'], view_info['x_max']
    y_min, y_max = view_info['y_min'], view_info['y_max']
    
    print(f"Projection bounds: X[{x_min:.4f}, {x_max:.4f}], Y[{y_min:.4f}, {y_max:.4f}]")
    print(f"Image dimensions: {img_width}px × {img_height}px")
    
    # Process landmarks and convert to world coordinates
    landmarks_2d = []
    if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
        for i, landmark in enumerate(detection_result.pose_landmarks[0]):
            # Get normalized coordinates (0-1 range)
            norm_x = landmark.x
            norm_y = landmark.y
            
            # Convert normalized coordinates to pixel coordinates (for visualization)
            pixel_x = norm_x * img_width
            pixel_y = norm_y * img_height
            
            # Convert directly from normalized coordinates to world coordinates
            world_coords = view_info['norm_to_coord'](norm_x, norm_y)
            
            landmarks_2d.append({
                'landmark_index': i,
                'normalized': (norm_x, norm_y),
                'pixel': (pixel_x, pixel_y),
                'world': world_coords,
                'visibility': landmark.visibility
            })
            
            # Print details for key points
            if i in [23, 24, 25, 26, 27, 28]:  # Hips, knees, ankles
                print(f"Landmark {i}:")
                print(f"  Normalized: ({norm_x:.4f}, {norm_y:.4f})")
                print(f"  Pixel: ({pixel_x:.1f}, {pixel_y:.1f})")
                print(f"  World: ({world_coords[0]:.4f}, {world_coords[1]:.4f})")
                print(f"  Visibility: {landmark.visibility:.4f}")
    
    # Visualize landmarks
    if landmarks_2d:
        if verbose:
            # Create a figure with two subplots
            plt.figure(figsize=(15, 6))

            # Original Image with pose detection
            plt.subplot(1, 2, 1)
            annotated_image = draw_landmarks_on_image(image_rgb.copy(), detection_result)
            plt.imshow(annotated_image)
            plt.title(f'{view_type.title()} View Pose Detection')
            plt.axis('off')

            # Image with world coordinates
            plt.subplot(1, 2, 2)
            plt.imshow(image_rgb)

            for lm in landmarks_2d:
                if lm['visibility'] > 0.2:  # Only show reasonably visible landmarks
                    pixel_x, pixel_y = lm['pixel']
                    world_x, world_y = lm['world']
                    idx = lm['landmark_index']

                    # Plot the landmark
                    plt.scatter(pixel_x, pixel_y, c='red', s=30)

                    # Add the landmark index and world coordinates
                    plt.annotate(f"{idx}: ({world_x:.2f}, {world_y:.2f})", 
                                 (pixel_x+5, pixel_y+5), fontsize=8)

            plt.title(f"{view_type.title()} View with World Coordinates")
            plt.tight_layout()
            plt.show()

            # Print overall landmark summary
            print(f"Total landmarks detected: {len(landmarks_2d)}")
    else:
        print("No pose landmarks detected in the image.")
        plt.figure(figsize=(10, 6))
        plt.imshow(image_rgb)
        plt.title(f'No Landmarks Detected - {view_type.title()} View')
        plt.axis('off')
        plt.show()
    
    return landmarks_2d, detection_result


# MediaPipe landmark names for better reporting
landmark_names = {
        0: "nose",
        1: "left_eye_inner",
        2: "left_eye",
        3: "left_eye_outer",
        4: "right_eye_inner",
        5: "right_eye",
        6: "right_eye_outer",
        7: "left_ear",
        8: "right_ear",
        9: "mouth_left",
        10: "mouth_right",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        17: "left_pinky",
        18: "right_pinky",
        19: "left_index",
        20: "right_index",
        21: "left_thumb",
        22: "right_thumb",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
        29: "left_heel",
        30: "right_heel",
        31: "left_foot_index",
        32: "right_foot_index",
        33: "forehead"  # Sometimes detected
    }
def combine_projections_to_3d_with_report(front_landmarks, side_landmarks, visibility_threshold=0.0):
    """
    Combine front (XZ) and side (YZ) view landmarks to create full 3D landmarks
    and provide a detailed report of detected and missing landmarks.
    
    Args:
        front_landmarks: List of landmarks from front view (XZ projection)
        side_landmarks: List of landmarks from side view (YZ projection)
        visibility_threshold: Minimum visibility score to consider a landmark
        
    Returns:
        combined_landmarks: List of full 3D landmarks
        landmark_report: Dictionary with information about detected and missing landmarks
    """
    import numpy as np
    
    # Dictionary mapping landmark indices to their names
    landmark_names = {
        0: "nose",
        1: "left_eye_inner",
        2: "left_eye",
        3: "left_eye_outer",
        4: "right_eye_inner",
        5: "right_eye",
        6: "right_eye_outer",
        7: "left_ear",
        8: "right_ear",
        9: "mouth_left",
        10: "mouth_right",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        17: "left_pinky",
        18: "right_pinky",
        19: "left_index",
        20: "right_index",
        21: "left_thumb",
        22: "right_thumb",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
        29: "left_heel",
        30: "right_heel",
        31: "left_foot_index",
        32: "right_foot_index"
    }
    
    # Initialize landmark report
    landmark_report = {
        "total_possible_landmarks": len(landmark_names),
        "detected_in_front": [],
        "detected_in_side": [],
        "detected_in_both": [],
        "missing_in_front": [],
        "missing_in_side": [],
        "missing_completely": [],
        "complete_3d_landmarks": [],
        "incomplete_landmarks": [],
        "visibility_stats": {}
    }
    
    if not front_landmarks or not side_landmarks:
        print("Error: Missing landmarks from one or both projections")
        landmark_report["error"] = "Missing landmarks from one or both projections"
        return None, landmark_report
    
    # Create dictionaries to store landmarks from each view
    front_dict = {}
    side_dict = {}
    
    # Process front view landmarks (XZ coordinates)
    print("Processing front view landmarks...")
    for landmark in front_landmarks:
        idx = landmark['landmark_index']
        world_coords = landmark['world']
        visibility = landmark['visibility']
        
        # Store in report
        landmark_report["detected_in_front"].append(idx)
        
        # Store X and Z coordinates - front view gives XZ
        if idx not in front_dict:
            front_dict[idx] = {
                'x': world_coords[0],  # X coordinate
                'z': world_coords[1],  # Z coordinate (Y in the image is actually Z in 3D)
                'visibility': visibility
            }
    
    # Process side view landmarks (YZ coordinates)
    print("Processing side view landmarks...")
    for landmark in side_landmarks:
        idx = landmark['landmark_index']
        world_coords = landmark['world']
        visibility = landmark['visibility']
        
        # Store in report
        landmark_report["detected_in_side"].append(idx)
        
        # Store Y and Z coordinates - side view gives YZ
        if idx not in side_dict:
            side_dict[idx] = {
                'y': world_coords[0],  # Y coordinate
                'z': world_coords[1],  # Z coordinate (Y in the image is actually Z in 3D)
                'visibility': visibility
            }
    
    # Compute intersections and differences for the report
    front_indices = set(front_dict.keys())
    side_indices = set(side_dict.keys())
    all_indices = front_indices.union(side_indices)
    
    landmark_report["detected_in_both"] = list(front_indices.intersection(side_indices))
    landmark_report["missing_in_front"] = list(side_indices - front_indices)
    landmark_report["missing_in_side"] = list(front_indices - side_indices)
    
    # Find landmarks missing from both views
    all_possible_indices = set(range(max(landmark_names.keys()) + 1))
    landmark_report["missing_completely"] = list(all_possible_indices - all_indices)
    
    # Combine landmarks
    combined_landmarks = []
    
    for idx in all_indices:
        x, y, z = None, None, None
        front_vis, side_vis = 0.0, 0.0
        
        # Get X from front view if available
        if idx in front_dict:
            x = front_dict[idx]['x']
            front_vis = front_dict[idx]['visibility']
        
        # Get Y from side view if available
        if idx in side_dict:
            y = side_dict[idx]['y']
            side_vis = side_dict[idx]['visibility']
        
        # Decide Z coordinate
        front_z = front_dict.get(idx, {}).get('z')
        side_z = side_dict.get(idx, {}).get('z')
        
        z_source = None
        if front_z is not None and side_z is not None:
            # Weight Z values by visibility
            front_weight = front_vis
            side_weight = side_vis
            total_weight = front_weight + side_weight
            
            if total_weight > 0:
                z = (front_z * front_weight + side_z * side_weight) / total_weight
                z_source = "weighted_average"
            else:
                # If both visibilities are zero, take simple average
                z = (front_z + side_z) / 2
                z_source = "simple_average"
                
            # Print Z comparison for verboseging
            if abs(front_z - side_z) > 0.1:  # Significant difference in Z values
                print(f"Z-coordinate difference for landmark {idx} ({landmark_names.get(idx, 'unknown')}): "
                      f"front_z={front_z:.4f}, side_z={side_z:.4f}, diff={abs(front_z-side_z):.4f}, "
                      f"using {z_source} z={z:.4f}")
        elif front_z is not None:
            z = front_z
            z_source = "front"
        elif side_z is not None:
            z = side_z
            z_source = "side"
        
        # Create combined 3D point
        point_3d = [x, y, z]
        combined_vis = (front_vis + side_vis) / 2 if (idx in front_dict and idx in side_dict) else (front_vis if idx in front_dict else side_vis)
        
        # Store visibility stats
        landmark_report["visibility_stats"][idx] = {
            "front": front_vis if idx in front_dict else 0.0,
            "side": side_vis if idx in side_dict else 0.0,
            "combined": combined_vis,
            "name": landmark_names.get(idx, f"unknown_{idx}")
        }
        
        # Check if point is complete
        if all(coord is not None for coord in point_3d):
            landmark_report["complete_3d_landmarks"].append(idx)
            
            if combined_vis >= visibility_threshold:
                combined_landmarks.append({
                    'landmark_index': idx,
                    'point_3d': point_3d,
                    'combined_visibility': combined_vis,
                    'front_visibility': front_vis,
                    'side_visibility': side_vis,
                    'z_source': z_source,
                    'name': landmark_names.get(idx, f"unknown_{idx}")
                })
        else:
            landmark_report["incomplete_landmarks"].append(idx)
            missing = []
            if x is None: missing.append('X')
            if y is None: missing.append('Y')
            if z is None: missing.append('Z')
            print(f"Incomplete landmark {idx} ({landmark_names.get(idx, 'unknown')}): Missing {', '.join(missing)}")
    
    # Sort landmarks by index
    combined_landmarks.sort(key=lambda x: x['landmark_index'])
    
    # Add summary statistics to report
    landmark_report["total_detected"] = len(all_indices)
    landmark_report["total_complete"] = len(landmark_report["complete_3d_landmarks"])
    landmark_report["total_incomplete"] = len(landmark_report["incomplete_landmarks"])
    landmark_report["detection_rate"] = landmark_report["total_detected"] / landmark_report["total_possible_landmarks"]
    landmark_report["completion_rate"] = landmark_report["total_complete"] / landmark_report["total_detected"] if landmark_report["total_detected"] > 0 else 0
    
    print(f"\nLandmark Detection Summary:")
    print(f"  Total possible landmarks: {landmark_report['total_possible_landmarks']}")
    print(f"  Detected in front view: {len(landmark_report['detected_in_front'])}")
    print(f"  Detected in side view: {len(landmark_report['detected_in_side'])}")
    print(f"  Detected in both views: {len(landmark_report['detected_in_both'])}")
    print(f"  Complete 3D landmarks: {landmark_report['total_complete']}")
    print(f"  Incomplete landmarks: {landmark_report['total_incomplete']}")
    print(f"  Detection rate: {landmark_report['detection_rate']*100:.1f}%")
    print(f"  Completion rate: {landmark_report['completion_rate']*100:.1f}%")
    
     
    
    return combined_landmarks, landmark_report



def draw_landmarks_on_image(image, detection_result):
    """
    Draw the landmarks on the image
    
    Args:
        image: The image to draw on
        detection_result: The detection result containing landmarks
    
    Returns:
        Annotated image
    """
    import cv2
    import numpy as np
    from mediapipe.framework.formats import landmark_pb2
    import mediapipe as mp
    
    annotated_image = image.copy()
    
    # Draw the pose landmarks.
    pose_landmarks_list = detection_result.pose_landmarks
    
    # Loop through the detected poses to draw the landmarks
    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]
        
        # Draw the connections if the pose was detected
        connections = mp.solutions.pose.POSE_CONNECTIONS
        landmark_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(
            color=(0, 255, 0), thickness=2, circle_radius=2)
        connection_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(
            color=(0, 0, 255), thickness=2)
        
        # Convert the landmarks to the proper format
        # Creates a proper landmark_pb2.NormalizedLandmarkList from the detection result
        landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        for landmark in pose_landmarks:
            landmarks_proto.landmark.add(
                x=landmark.x,
                y=landmark.y,
                z=0.0,  # Use zero for depth
                visibility=landmark.visibility
            )
        
        # Calculate image dimensions
        image_height, image_width, _ = annotated_image.shape
        
        # Draw the landmarks
        mp.solutions.drawing_utils.draw_landmarks(
            annotated_image,
            landmarks_proto,
            connections,
            landmark_drawing_spec,
            connection_drawing_spec)
        
        # Additionally, draw more visible numbered points at each landmark
        for i, landmark in enumerate(pose_landmarks):
            # Convert normalized coordinates to pixel coordinates
            x = int(landmark.x * image_width)
            y = int(landmark.y * image_height)
            
            # Draw a circle at each landmark
            cv2.circle(annotated_image, (x, y), 5, (255, 0, 0), -1)
            
            # Add landmark index text
            cv2.putText(annotated_image, str(i), (x+5, y+5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    return annotated_image

def convert_mediapipe_to_smpl_landmarks(combined_landmarks, landmark_report):
    """
    Convert MediaPipe landmarks to SMPL keypoints, using the landmark_report to
    verify which keypoints were properly detected.
    
    Args:
        combined_landmarks: List of combined 3D landmarks from MediaPipe
        landmark_report: Dictionary with information about detected landmarks
        
    Returns:
        smpl_landmarks: Dictionary containing SMPL keypoints with their 3D coordinates
    """
    # Define the mapping between MediaPipe landmarks and SMPL keypoints
    # Format: {smpl_index: (mediapipe_index, description)}
    smpl_to_mediapipe_map = {
        0: (None, 'pelvis'),  # No direct MediaPipe equivalent, can be derived from hips
        1: (23, 'left_hip'),
        2: (24, 'right_hip'),
        3: (None, 'spine1'),  # No direct MediaPipe equivalent
        4: (25, 'left_knee'),
        5: (26, 'right_knee'),
        6: (None, 'spine2'),  # No direct MediaPipe equivalent
        7: (27, 'left_ankle'),
        8: (28, 'right_ankle'),
        9: (None, 'spine3'),  # No direct MediaPipe equivalent
        10: (31, 'left_foot'),  # MediaPipe left_foot_index
        11: (32, 'right_foot'),  # MediaPipe right_foot_index
        12: (None, 'neck'),  # Could be derived from shoulders
        13: (None, 'left_collar'),  # No direct MediaPipe equivalent
        14: (None, 'right_collar'),  # No direct MediaPipe equivalent
        15: (0, 'head'),  # MediaPipe nose, approximate for head
        16: (11, 'left_shoulder'),
        17: (12, 'right_shoulder'),
        18: (13, 'left_elbow'),
        19: (14, 'right_elbow'),
        20: (15, 'left_wrist'),
        21: (16, 'right_wrist')
    }
    
    # Create a dictionary to store SMPL landmarks
    smpl_landmarks = {
        'points': {},  # Will contain 3D coordinates for each detected SMPL keypoint
        'indices': [],  # Will contain the indices of detected SMPL keypoints
        'confidences': {},  # Will contain confidence values for each SMPL keypoint
        'detection_status': {}  # Will record which keypoints were detected/derived
    }
    
    # Create a lookup for the MediaPipe landmarks
    mediapipe_lookup = {landmark['landmark_index']: landmark for landmark in combined_landmarks}
    
    # Verify which MediaPipe keypoints were detected in both views
    detected_in_both = set(landmark_report['detected_in_both'])
    complete_3d_landmarks = set(landmark_report['complete_3d_landmarks'])
    
    # Process direct mappings first
    for smpl_idx, (mediapipe_idx, description) in smpl_to_mediapipe_map.items():
        if mediapipe_idx is not None:
            if mediapipe_idx in mediapipe_lookup:
                # Check if this landmark was detected in both views or has a complete 3D point
                quality = "high" if mediapipe_idx in detected_in_both else "partial"
                
                # We have a direct mapping to a detected MediaPipe landmark
                landmark = mediapipe_lookup[mediapipe_idx]
                smpl_landmarks['points'][smpl_idx] = landmark['point_3d']
                smpl_landmarks['indices'].append(smpl_idx)
                smpl_landmarks['confidences'][smpl_idx] = landmark['combined_visibility']
                smpl_landmarks['detection_status'][smpl_idx] = f'direct_{quality}'
            else:
                # This MediaPipe keypoint was not properly detected
                print(f"MediaPipe keypoint {mediapipe_idx} needed for SMPL '{description}' was not detected")
    
    # Handle special cases that require derived calculations
    
    # Pelvis (midpoint of left and right hip)
    if 1 in smpl_landmarks['points'] and 2 in smpl_landmarks['points']:
        hip_quality = smpl_landmarks['detection_status'][1].split('_')[1] + "_" + smpl_landmarks['detection_status'][2].split('_')[1]
        
        left_hip = smpl_landmarks['points'][1]
        right_hip = smpl_landmarks['points'][2]
        pelvis = [(left_hip[0] + right_hip[0])/2, 
                 (left_hip[1] + right_hip[1])/2, 
                 (left_hip[2] + right_hip[2])/2]
        smpl_landmarks['points'][0] = pelvis
        smpl_landmarks['indices'].append(0)
        smpl_landmarks['confidences'][0] = (smpl_landmarks['confidences'][1] + 
                                           smpl_landmarks['confidences'][2]) / 2
        smpl_landmarks['detection_status'][0] = f'derived_from_hips_{hip_quality}'
    
    # *** IMPROVED HEAD CALCULATION ***
    # MediaPipe landmark indices for head-related points
    NOSE = 0
    LEFT_EYE = 2
    RIGHT_EYE = 5
    LEFT_EAR = 7
    RIGHT_EAR = 8
    
    # Calculate anatomically accurate head position
    head_calculated = False
    head_quality = "fallback"
    head_confidence = 0.0
    
    # Best case: both ears and eyes are detected
    if all(idx in mediapipe_lookup for idx in [LEFT_EAR, RIGHT_EAR, LEFT_EYE, RIGHT_EYE]):
        left_ear = mediapipe_lookup[LEFT_EAR]['point_3d']
        right_ear = mediapipe_lookup[RIGHT_EAR]['point_3d']
        left_eye = mediapipe_lookup[LEFT_EYE]['point_3d']
        right_eye = mediapipe_lookup[RIGHT_EYE]['point_3d']
        
        # Calculate midpoints
        mid_ears = [(left_ear[0] + right_ear[0])/2, 
                    (left_ear[1] + right_ear[1])/2, 
                    (left_ear[2] + right_ear[2])/2]
        
        mid_eyes = [(left_eye[0] + right_eye[0])/2, 
                    (left_eye[1] + right_eye[1])/2, 
                    (left_eye[2] + right_eye[2])/2]
        
        # Vector from mid eyes to mid ears represents direction toward back of head
        eye_to_ear_x = mid_ears[0] - mid_eyes[0]
        eye_to_ear_y = mid_ears[1] - mid_eyes[1]
        eye_to_ear_z = mid_ears[2] - mid_eyes[2]
        
        # Normalize the vector
        vec_length = (eye_to_ear_x**2 + eye_to_ear_y**2 + eye_to_ear_z**2)**0.5
        if vec_length > 0:
            eye_to_ear_x /= vec_length
            eye_to_ear_y /= vec_length
            eye_to_ear_z /= vec_length
        
        # Calculate head size (distance between ears)
        head_width = ((left_ear[0] - right_ear[0])**2 + 
                      (left_ear[1] - right_ear[1])**2 + 
                      (left_ear[2] - right_ear[2])**2)**0.5
        
        # Head joint: move slightly back from mid-ears
        backward_offset = 0.1 * head_width  # 10% of head width
        
        head = [
            mid_ears[0] + eye_to_ear_x * backward_offset,
            mid_ears[1] + eye_to_ear_y * backward_offset,
            mid_ears[2] + eye_to_ear_z * backward_offset
        ]
        
        head_calculated = True
        head_quality = "anatomical_ears_eyes"
        head_confidence = (mediapipe_lookup[LEFT_EAR]['combined_visibility'] + 
                          mediapipe_lookup[RIGHT_EAR]['combined_visibility'] + 
                          mediapipe_lookup[LEFT_EYE]['combined_visibility'] + 
                          mediapipe_lookup[RIGHT_EYE]['combined_visibility']) / 4
        
    # Second option: both ears detected, no eyes
    elif all(idx in mediapipe_lookup for idx in [LEFT_EAR, RIGHT_EAR]):
        left_ear = mediapipe_lookup[LEFT_EAR]['point_3d']
        right_ear = mediapipe_lookup[RIGHT_EAR]['point_3d']
        
        # Calculate midpoint between ears
        mid_ears = [(left_ear[0] + right_ear[0])/2, 
                    (left_ear[1] + right_ear[1])/2, 
                    (left_ear[2] + right_ear[2])/2]
        
        # If nose is available, use it to determine backward direction
        if NOSE in mediapipe_lookup:
            nose = mediapipe_lookup[NOSE]['point_3d']
            
            # Vector from nose to mid-ears gives approximate forward-back direction
            nose_to_ear_x = mid_ears[0] - nose[0]
            nose_to_ear_y = mid_ears[1] - nose[1]
            nose_to_ear_z = mid_ears[2] - nose[2]
            
            # Normalize the vector
            vec_length = (nose_to_ear_x**2 + nose_to_ear_y**2 + nose_to_ear_z**2)**0.5
            if vec_length > 0:
                nose_to_ear_x /= vec_length
                nose_to_ear_y /= vec_length
                nose_to_ear_z /= vec_length
                
            # Calculate head size (distance between ears)
            head_width = ((left_ear[0] - right_ear[0])**2 + 
                         (left_ear[1] - right_ear[1])**2 + 
                         (left_ear[2] - right_ear[2])**2)**0.5
            
            # Head joint: move slightly back from mid-ears
            backward_offset = 0.2 * head_width  # 10% of head width
            
            head = [
                mid_ears[0] + nose_to_ear_x * backward_offset,
                mid_ears[1] + nose_to_ear_y * backward_offset,
                mid_ears[2] + nose_to_ear_z * backward_offset
            ]
            
            head_calculated = True
            head_quality = "anatomical_ears_nose"
            head_confidence = (mediapipe_lookup[LEFT_EAR]['combined_visibility'] + 
                              mediapipe_lookup[RIGHT_EAR]['combined_visibility'] + 
                              mediapipe_lookup[NOSE]['combined_visibility']) / 3
        else:
            # Just use mid-ears
            head = mid_ears
            head_calculated = True
            head_quality = "anatomical_ears_only"
            head_confidence = (mediapipe_lookup[LEFT_EAR]['combined_visibility'] + 
                              mediapipe_lookup[RIGHT_EAR]['combined_visibility']) / 2
    
    # Last resort: just use nose if available
    elif NOSE in mediapipe_lookup:
        # Use nose as a fallback
        head = mediapipe_lookup[NOSE]['point_3d']
        head_calculated = True
        head_quality = "fallback_nose"
        head_confidence = mediapipe_lookup[NOSE]['combined_visibility']
    
    # Update SMPL head with our improved calculation
    if head_calculated:
        # Store head position
        smpl_landmarks['points'][15] = head
        
        # Ensure head is in indices if not already
        if 15 not in smpl_landmarks['indices']:
            smpl_landmarks['indices'].append(15)
        
        # Update confidence and status
        smpl_landmarks['confidences'][15] = head_confidence
        smpl_landmarks['detection_status'][15] = f'derived_{head_quality}'
    
    # Neck (midpoint between shoulders, slightly elevated)
    if 16 in smpl_landmarks['points'] and 17 in smpl_landmarks['points']:
        shoulder_quality = smpl_landmarks['detection_status'][16].split('_')[1] + "_" + smpl_landmarks['detection_status'][17].split('_')[1]
        
        left_shoulder = smpl_landmarks['points'][16]
        right_shoulder = smpl_landmarks['points'][17]
        # Calculate midpoint of shoulders
        mid_shoulders = [(left_shoulder[0] + right_shoulder[0])/2,
                        (left_shoulder[1] + right_shoulder[1])/2,
                        (left_shoulder[2] + right_shoulder[2])/2]
        # Elevate slightly for neck position
        if 15 in smpl_landmarks['points']:  # If head is present
            head = smpl_landmarks['points'][15]
            # Place neck 1/4 of the distance from mid_shoulders to head
            neck = [mid_shoulders[0] + (head[0] - mid_shoulders[0]) * 0.25,
                   mid_shoulders[1] + (head[1] - mid_shoulders[1]) * 0.25,
                   mid_shoulders[2] + (head[2] - mid_shoulders[2]) * 0.25]
            
            head_quality = smpl_landmarks['detection_status'][15].split('_')[1]
            neck_quality = f"shoulder_head_{shoulder_quality}_{head_quality}"
        else:
            # Simple elevation without head reference
            neck_elevation = 0.1  # Adjust based on your model scale
            neck = [mid_shoulders[0], 
                    mid_shoulders[1] + neck_elevation,
                    mid_shoulders[2]]
            neck_quality = f"shoulders_only_{shoulder_quality}"
        
        smpl_landmarks['points'][12] = neck
        smpl_landmarks['indices'].append(12)
        smpl_landmarks['confidences'][12] = (smpl_landmarks['confidences'][16] + 
                                            smpl_landmarks['confidences'][17]) / 2
        smpl_landmarks['detection_status'][12] = f'derived_{neck_quality}'
    
    # Left and right collar (derived from shoulder and neck)
    if 12 in smpl_landmarks['points']:
        if 16 in smpl_landmarks['points']:  # Left collar
            neck = smpl_landmarks['points'][12]
            left_shoulder = smpl_landmarks['points'][16]
            left_collar = [(neck[0] + left_shoulder[0])/2,
                          (neck[1] + left_shoulder[1])/2,
                          (neck[2] + left_shoulder[2])/2]
            
            smpl_landmarks['points'][13] = left_collar
            smpl_landmarks['indices'].append(13)
            smpl_landmarks['confidences'][13] = smpl_landmarks['confidences'][16] * 0.9  # Slightly lower confidence
            smpl_landmarks['detection_status'][13] = f'derived_from_neck_shoulder_{smpl_landmarks["detection_status"][16].split("_")[1]}'
        
        if 17 in smpl_landmarks['points']:  # Right collar
            neck = smpl_landmarks['points'][12]
            right_shoulder = smpl_landmarks['points'][17]
            right_collar = [(neck[0] + right_shoulder[0])/2,
                           (neck[1] + right_shoulder[1])/2,
                           (neck[2] + right_shoulder[2])/2]
            
             
            smpl_landmarks['points'][14] = right_collar
            smpl_landmarks['indices'].append(14)
            smpl_landmarks['confidences'][14] = smpl_landmarks['confidences'][17] * 0.9  # Slightly lower confidence
            smpl_landmarks['detection_status'][14] = f'derived_from_neck_shoulder_{smpl_landmarks["detection_status"][17].split("_")[1]}'
    
    # Spine points (derived from pelvis, mid-back, and neck)
    if 0 in smpl_landmarks['points'] and 12 in smpl_landmarks['points']:
        pelvis = smpl_landmarks['points'][0]
        neck = smpl_landmarks['points'][12]
        
        # Calculate spine points by dividing the space between pelvis and neck
        spine1 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.35,
                 pelvis[1] + (neck[1] - pelvis[1]) * 0.35,
                 pelvis[2] + (neck[2] - pelvis[2]) * 0.35]
        
        spine2 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.5,
                 pelvis[1] + (neck[1] - pelvis[1]) * 0.5,
                 pelvis[2] + (neck[2] - pelvis[2]) * 0.5]
        
        spine3 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.75,
                 pelvis[1] + (neck[1] - pelvis[1]) * 0.75,
                 pelvis[2] + (neck[2] - pelvis[2]) * 0.75]
        
        new_pelvis = [(pelvis[0] + spine1[0])/2.0, 
                      (pelvis[1] + spine1[1])/2.0,
                      (pelvis[2] + spine1[2])/2.0]
        # Store spine points
        smpl_landmarks['points'][3] = spine1
        smpl_landmarks['points'][6] = spine2
        smpl_landmarks['points'][9] = spine3

        # recalculating pelvis 
        smpl_landmarks['points'][0] = new_pelvis


        ## recalculating collars
        # modified left_collar z coordinate 
        left_collar[2] = (neck[2] +  spine3[2])/2.0
        right_collar[2] = (neck[2] +  spine3[2])/2.0
        smpl_landmarks['points'][13] = left_collar
        smpl_landmarks['points'][14] = right_collar


        
        smpl_landmarks['indices'].extend([3, 6, 9])
        
        # Decreasing confidence as we move up the spine
        spine_conf = (smpl_landmarks['confidences'][0] + smpl_landmarks['confidences'][12]) / 2
        smpl_landmarks['confidences'][3] = spine_conf * 0.9
        smpl_landmarks['confidences'][6] = spine_conf * 0.85
        smpl_landmarks['confidences'][9] = spine_conf * 0.8
        
        spine_quality = f"pelvis_neck_{smpl_landmarks['detection_status'][0].split('_')[1]}_{smpl_landmarks['detection_status'][12].split('_')[1]}"
        smpl_landmarks['detection_status'][3] = f'derived_spine1_{spine_quality}'
        smpl_landmarks['detection_status'][6] = f'derived_spine2_{spine_quality}'
        smpl_landmarks['detection_status'][9] = f'derived_spine3_{spine_quality}'
    
    # Sort the indices for consistent ordering
    smpl_landmarks['indices'] = sorted(smpl_landmarks['indices'])
    
    # Organize detection information by category
    detection_info = {
        'direct_from_both_views': [],
        'direct_from_partial_view': [],
        'derived_from_high_quality': [],
        'derived_from_partial': []
    }
    
    for idx, status in smpl_landmarks['detection_status'].items():
        if status.startswith('direct'):
            if 'high' in status:
                detection_info['direct_from_both_views'].append(idx)
            else:
                detection_info['direct_from_partial_view'].append(idx)
        elif status.startswith('derived'):
            if 'high' in status:
                detection_info['derived_from_high_quality'].append(idx)
            else:
                detection_info['derived_from_partial'].append(idx)
    
    # Create a summary of detected keypoints
    detection_summary = {
        'direct_detections': [idx for idx, status in smpl_landmarks['detection_status'].items() 
                             if status.startswith('direct')],
        'derived_detections': [idx for idx, status in smpl_landmarks['detection_status'].items() 
                              if status.startswith('derived')],
        'high_quality_detections': detection_info['direct_from_both_views'] + detection_info['derived_from_high_quality'],
        'partial_quality_detections': detection_info['direct_from_partial_view'] + detection_info['derived_from_partial'],
        'missing_keypoints': [idx for idx in range(22) if idx not in smpl_landmarks['indices']]
    }
    
    # Add summary statistics
    detection_summary['total_detected'] = len(smpl_landmarks['indices'])
    detection_summary['direct_detected'] = len(detection_summary['direct_detections'])
    detection_summary['derived_detected'] = len(detection_summary['derived_detections'])
    detection_summary['high_quality_count'] = len(detection_summary['high_quality_detections'])
    detection_summary['partial_quality_count'] = len(detection_summary['partial_quality_detections'])
    detection_summary['missing_count'] = len(detection_summary['missing_keypoints'])
    detection_summary['detection_rate'] = detection_summary['total_detected'] / 22  # 22 SMPL keypoints total
    
    smpl_landmarks['detection_info'] = detection_info
    smpl_landmarks['detection_summary'] = detection_summary
    
    # Print summary report
    print("\nSMPL Keypoint Detection Summary:")
    print(f"  Total keypoints detected: {detection_summary['total_detected']}/22 ({detection_summary['detection_rate']*100:.1f}%)")
    print(f"  Direct detections: {detection_summary['direct_detected']} ({len(detection_info['direct_from_both_views'])} high quality)")
    print(f"  Derived detections: {detection_summary['derived_detected']} ({len(detection_info['derived_from_high_quality'])} from high quality sources)")
    
    # Print high quality keypoints
    high_quality_names = [smpl_to_mediapipe_map[idx][1] for idx in detection_summary['high_quality_detections']]
    print(f"  High quality keypoints: {len(high_quality_names)}")
    print(f"    {high_quality_names}")
    
    # Print missing keypoints
    if detection_summary['missing_keypoints']:
        missing_names = [smpl_to_mediapipe_map[idx][1] for idx in detection_summary['missing_keypoints']]
        print(f"  Missing keypoints: {detection_summary['missing_count']}")
        print(f"    {missing_names}")
    
    return smpl_landmarks

# def convert_mediapipe_to_smpl_landmarks(combined_landmarks, landmark_report):
#     """
#     Convert MediaPipe landmarks to SMPL keypoints, using the landmark_report to
#     verify which keypoints were properly detected.
    
#     Args:
#         combined_landmarks: List of combined 3D landmarks from MediaPipe
#         landmark_report: Dictionary with information about detected landmarks
        
#     Returns:
#         smpl_landmarks: Dictionary containing SMPL keypoints with their 3D coordinates
#     """
#     # Define the mapping between MediaPipe landmarks and SMPL keypoints
#     # Format: {smpl_index: (mediapipe_index, description)}
#     smpl_to_mediapipe_map = {
#         0: (None, 'pelvis'),  # No direct MediaPipe equivalent, can be derived from hips
#         1: (23, 'left_hip'),
#         2: (24, 'right_hip'),
#         3: (None, 'spine1'),  # No direct MediaPipe equivalent
#         4: (25, 'left_knee'),
#         5: (26, 'right_knee'),
#         6: (None, 'spine2'),  # No direct MediaPipe equivalent
#         7: (27, 'left_ankle'),
#         8: (28, 'right_ankle'),
#         9: (None, 'spine3'),  # No direct MediaPipe equivalent
#         10: (31, 'left_foot'),  # MediaPipe left_foot_index
#         11: (32, 'right_foot'),  # MediaPipe right_foot_index
#         12: (None, 'neck'),  # Could be derived from shoulders
#         13: (None, 'left_collar'),  # No direct MediaPipe equivalent
#         14: (None, 'right_collar'),  # No direct MediaPipe equivalent
#         15: (0, 'head'),  # MediaPipe nose, approximate for head
#         16: (11, 'left_shoulder'),
#         17: (12, 'right_shoulder'),
#         18: (13, 'left_elbow'),
#         19: (14, 'right_elbow'),
#         20: (15, 'left_wrist'),
#         21: (16, 'right_wrist')
#     }
    
#     # Create a dictionary to store SMPL landmarks
#     smpl_landmarks = {
#         'points': {},  # Will contain 3D coordinates for each detected SMPL keypoint
#         'indices': [],  # Will contain the indices of detected SMPL keypoints
#         'confidences': {},  # Will contain confidence values for each SMPL keypoint
#         'detection_status': {}  # Will record which keypoints were detected/derived
#     }
    
#     # Create a lookup for the MediaPipe landmarks
#     mediapipe_lookup = {landmark['landmark_index']: landmark for landmark in combined_landmarks}
    
#     # Verify which MediaPipe keypoints were detected in both views
#     detected_in_both = set(landmark_report['detected_in_both'])
#     complete_3d_landmarks = set(landmark_report['complete_3d_landmarks'])
    
#     # Process direct mappings first
#     for smpl_idx, (mediapipe_idx, description) in smpl_to_mediapipe_map.items():
#         if mediapipe_idx is not None:
#             if mediapipe_idx in mediapipe_lookup:
#                 # Check if this landmark was detected in both views or has a complete 3D point
#                 quality = "high" if mediapipe_idx in detected_in_both else "partial"
                
#                 # We have a direct mapping to a detected MediaPipe landmark
#                 landmark = mediapipe_lookup[mediapipe_idx]
#                 smpl_landmarks['points'][smpl_idx] = landmark['point_3d']
#                 smpl_landmarks['indices'].append(smpl_idx)
#                 smpl_landmarks['confidences'][smpl_idx] = landmark['combined_visibility']
#                 smpl_landmarks['detection_status'][smpl_idx] = f'direct_{quality}'
#             else:
#                 # This MediaPipe keypoint was not properly detected
#                 print(f"MediaPipe keypoint {mediapipe_idx} needed for SMPL '{description}' was not detected")
    
#     # Handle special cases that require derived calculations
    
#     # Pelvis (midpoint of left and right hip)
#     if 1 in smpl_landmarks['points'] and 2 in smpl_landmarks['points']:
#         hip_quality = smpl_landmarks['detection_status'][1].split('_')[1] + "_" + smpl_landmarks['detection_status'][2].split('_')[1]
        
#         left_hip = smpl_landmarks['points'][1]
#         right_hip = smpl_landmarks['points'][2]
#         pelvis = [(left_hip[0] + right_hip[0])/2, 
#                  (left_hip[1] + right_hip[1])/2, 
#                  (left_hip[2] + right_hip[2])/2]
#         smpl_landmarks['points'][0] = pelvis
#         smpl_landmarks['indices'].append(0)
#         smpl_landmarks['confidences'][0] = (smpl_landmarks['confidences'][1] + 
#                                            smpl_landmarks['confidences'][2]) / 2
#         smpl_landmarks['detection_status'][0] = f'derived_from_hips_{hip_quality}'
    
#     # Neck (midpoint between shoulders, slightly elevated)
#     if 16 in smpl_landmarks['points'] and 17 in smpl_landmarks['points']:
#         shoulder_quality = smpl_landmarks['detection_status'][16].split('_')[1] + "_" + smpl_landmarks['detection_status'][17].split('_')[1]
        
#         left_shoulder = smpl_landmarks['points'][16]
#         right_shoulder = smpl_landmarks['points'][17]
#         # Calculate midpoint of shoulders
#         mid_shoulders = [(left_shoulder[0] + right_shoulder[0])/2,
#                         (left_shoulder[1] + right_shoulder[1])/2,
#                         (left_shoulder[2] + right_shoulder[2])/2]
#         # Elevate slightly for neck position
#         if 15 in smpl_landmarks['points']:  # If head is present
#             head = smpl_landmarks['points'][15]
#             # Place neck 1/4 of the distance from mid_shoulders to head
#             neck = [mid_shoulders[0] + (head[0] - mid_shoulders[0]) * 0.25,
#                    mid_shoulders[1] + (head[1] - mid_shoulders[1]) * 0.25,
#                    mid_shoulders[2] + (head[2] - mid_shoulders[2]) * 0.25]
            
#             head_quality = smpl_landmarks['detection_status'][15].split('_')[1]
#             neck_quality = f"shoulder_head_{shoulder_quality}_{head_quality}"
#         else:
#             # Simple elevation without head reference
#             neck_elevation = 0.1  # Adjust based on your model scale
#             neck = [mid_shoulders[0], 
#                     mid_shoulders[1] + neck_elevation,
#                     mid_shoulders[2]]
#             neck_quality = f"shoulders_only_{shoulder_quality}"
        
#         smpl_landmarks['points'][12] = neck
#         smpl_landmarks['indices'].append(12)
#         smpl_landmarks['confidences'][12] = (smpl_landmarks['confidences'][16] + 
#                                             smpl_landmarks['confidences'][17]) / 2
#         smpl_landmarks['detection_status'][12] = f'derived_{neck_quality}'
    
#     # Left and right collar (derived from shoulder and neck)
#     if 12 in smpl_landmarks['points']:
#         if 16 in smpl_landmarks['points']:  # Left collar
#             neck = smpl_landmarks['points'][12]
#             left_shoulder = smpl_landmarks['points'][16]
#             left_collar = [(neck[0] + left_shoulder[0])/2,
#                           (neck[1] + left_shoulder[1])/2,
#                           (neck[2] + left_shoulder[2])/2]
            
#             smpl_landmarks['points'][13] = left_collar
#             smpl_landmarks['indices'].append(13)
#             smpl_landmarks['confidences'][13] = smpl_landmarks['confidences'][16] * 0.9  # Slightly lower confidence
#             smpl_landmarks['detection_status'][13] = f'derived_from_neck_shoulder_{smpl_landmarks["detection_status"][16].split("_")[1]}'
        
#         if 17 in smpl_landmarks['points']:  # Right collar
#             neck = smpl_landmarks['points'][12]
#             right_shoulder = smpl_landmarks['points'][17]
#             right_collar = [(neck[0] + right_shoulder[0])/2,
#                            (neck[1] + right_shoulder[1])/2,
#                            (neck[2] + right_shoulder[2])/2]
            
             
#             smpl_landmarks['points'][14] = right_collar
#             smpl_landmarks['indices'].append(14)
#             smpl_landmarks['confidences'][14] = smpl_landmarks['confidences'][17] * 0.9  # Slightly lower confidence
#             smpl_landmarks['detection_status'][14] = f'derived_from_neck_shoulder_{smpl_landmarks["detection_status"][17].split("_")[1]}'
    
#     # Spine points (derived from pelvis, mid-back, and neck)
#     if 0 in smpl_landmarks['points'] and 12 in smpl_landmarks['points']:
#         pelvis = smpl_landmarks['points'][0]
#         neck = smpl_landmarks['points'][12]
        
#         # Calculate spine points by dividing the space between pelvis and neck
#         spine1 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.35,
#                  pelvis[1] + (neck[1] - pelvis[1]) * 0.35,
#                  pelvis[2] + (neck[2] - pelvis[2]) * 0.35]
        
#         spine2 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.5,
#                  pelvis[1] + (neck[1] - pelvis[1]) * 0.5,
#                  pelvis[2] + (neck[2] - pelvis[2]) * 0.5]
        
#         spine3 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.75,
#                  pelvis[1] + (neck[1] - pelvis[1]) * 0.75,
#                  pelvis[2] + (neck[2] - pelvis[2]) * 0.75]
        
#         new_pelvis = [(pelvis[0] + spine1[0])/2.0, 
#                       (pelvis[1] + spine1[1])/2.0,
#                       (pelvis[2] + spine1[2])/2.0]
#         # Store spine points
#         smpl_landmarks['points'][3] = spine1
#         smpl_landmarks['points'][6] = spine2
#         smpl_landmarks['points'][9] = spine3

#         # recalculating pelvis 
#         smpl_landmarks['points'][0] = new_pelvis


#         ## recalculating collars
#         # modified left_collar z coordinate 
#         left_collar[2] = (neck[2] +  spine3[2])/2.0
#         right_collar[2] = (neck[2] +  spine3[2])/2.0
#         smpl_landmarks['points'][13] = left_collar
#         smpl_landmarks['points'][14] = right_collar


        
#         smpl_landmarks['indices'].extend([3, 6, 9])
        
#         # Decreasing confidence as we move up the spine
#         spine_conf = (smpl_landmarks['confidences'][0] + smpl_landmarks['confidences'][12]) / 2
#         smpl_landmarks['confidences'][3] = spine_conf * 0.9
#         smpl_landmarks['confidences'][6] = spine_conf * 0.85
#         smpl_landmarks['confidences'][9] = spine_conf * 0.8
        
#         spine_quality = f"pelvis_neck_{smpl_landmarks['detection_status'][0].split('_')[1]}_{smpl_landmarks['detection_status'][12].split('_')[1]}"
#         smpl_landmarks['detection_status'][3] = f'derived_spine1_{spine_quality}'
#         smpl_landmarks['detection_status'][6] = f'derived_spine2_{spine_quality}'
#         smpl_landmarks['detection_status'][9] = f'derived_spine3_{spine_quality}'
    
#     # Sort the indices for consistent ordering
#     smpl_landmarks['indices'] = sorted(smpl_landmarks['indices'])
    
#     # Organize detection information by category
#     detection_info = {
#         'direct_from_both_views': [],
#         'direct_from_partial_view': [],
#         'derived_from_high_quality': [],
#         'derived_from_partial': []
#     }
    
#     for idx, status in smpl_landmarks['detection_status'].items():
#         if status.startswith('direct'):
#             if 'high' in status:
#                 detection_info['direct_from_both_views'].append(idx)
#             else:
#                 detection_info['direct_from_partial_view'].append(idx)
#         elif status.startswith('derived'):
#             if 'high' in status:
#                 detection_info['derived_from_high_quality'].append(idx)
#             else:
#                 detection_info['derived_from_partial'].append(idx)
    
#     # Create a summary of detected keypoints
#     detection_summary = {
#         'direct_detections': [idx for idx, status in smpl_landmarks['detection_status'].items() 
#                              if status.startswith('direct')],
#         'derived_detections': [idx for idx, status in smpl_landmarks['detection_status'].items() 
#                               if status.startswith('derived')],
#         'high_quality_detections': detection_info['direct_from_both_views'] + detection_info['derived_from_high_quality'],
#         'partial_quality_detections': detection_info['direct_from_partial_view'] + detection_info['derived_from_partial'],
#         'missing_keypoints': [idx for idx in range(22) if idx not in smpl_landmarks['indices']]
#     }
    
#     # Add summary statistics
#     detection_summary['total_detected'] = len(smpl_landmarks['indices'])
#     detection_summary['direct_detected'] = len(detection_summary['direct_detections'])
#     detection_summary['derived_detected'] = len(detection_summary['derived_detections'])
#     detection_summary['high_quality_count'] = len(detection_summary['high_quality_detections'])
#     detection_summary['partial_quality_count'] = len(detection_summary['partial_quality_detections'])
#     detection_summary['missing_count'] = len(detection_summary['missing_keypoints'])
#     detection_summary['detection_rate'] = detection_summary['total_detected'] / 22  # 22 SMPL keypoints total
    
#     smpl_landmarks['detection_info'] = detection_info
#     smpl_landmarks['detection_summary'] = detection_summary
    
#     # Print summary report
#     print("\nSMPL Keypoint Detection Summary:")
#     print(f"  Total keypoints detected: {detection_summary['total_detected']}/22 ({detection_summary['detection_rate']*100:.1f}%)")
#     print(f"  Direct detections: {detection_summary['direct_detected']} ({len(detection_info['direct_from_both_views'])} high quality)")
#     print(f"  Derived detections: {detection_summary['derived_detected']} ({len(detection_info['derived_from_high_quality'])} from high quality sources)")
    
#     # Print high quality keypoints
#     high_quality_names = [smpl_to_mediapipe_map[idx][1] for idx in detection_summary['high_quality_detections']]
#     print(f"  High quality keypoints: {len(high_quality_names)}")
#     print(f"    {high_quality_names}")
    
#     # Print missing keypoints
#     if detection_summary['missing_keypoints']:
#         missing_names = [smpl_to_mediapipe_map[idx][1] for idx in detection_summary['missing_keypoints']]
#         print(f"  Missing keypoints: {detection_summary['missing_count']}")
#         print(f"    {missing_names}")
    
#     return smpl_landmarks
# Format: {smpl_index: (mediapipe_index, description)}
smpl_to_mediapipe_map = {
        0: (None, 'pelvis'),  # No direct MediaPipe equivalent, can be derived from hips
        1: (23, 'left_hip'),
        2: (24, 'right_hip'),
        3: (None, 'spine1'),  # No direct MediaPipe equivalent
        4: (25, 'left_knee'),
        5: (26, 'right_knee'),
        6: (None, 'spine2'),  # No direct MediaPipe equivalent
        7: (27, 'left_ankle'),
        8: (28, 'right_ankle'),
        9: (None, 'spine3'),  # No direct MediaPipe equivalent
        10: (31, 'left_foot'),  # MediaPipe left_foot_index
        11: (32, 'right_foot'),  # MediaPipe right_foot_index
        12: (None, 'neck'),  # Could be derived from shoulders
        13: (None, 'left_collar'),  # No direct MediaPipe equivalent
        14: (None, 'right_collar'),  # No direct MediaPipe equivalent
        15: (0, 'head'),  # MediaPipe nose, approximate for head
        16: (11, 'left_shoulder'),
        17: (12, 'right_shoulder'),
        18: (13, 'left_elbow'),
        19: (14, 'right_elbow'),
        20: (15, 'left_wrist'),
        21: (16, 'right_wrist')
    }
    

def print_landmark_report(front_landmarks,side_landmarks):

    # Print front view landmarks (XZ coordinates)
    print("\n===== FRONT VIEW LANDMARKS (XZ Coordinates) =====")
    print(f"{'Index':<6} {'Name':<20} {'X':<10} {'Z':<10} {'Visibility':<10}")
    print("-" * 60)
    
    for landmark in front_landmarks:
        idx = landmark['landmark_index']
        point_3d = landmark['point_2d']
        name = landmark_names.get(idx, f"Unknown-{idx}")
        x = point_3d[0]
        z = point_3d[2]
        visibility = landmark['visibility']
        
        print(f"{idx:<6} {name:<20} {x:<10.4f} {z:<10.4f} {visibility:<10.4f}")
    
    # Print side view landmarks (YZ coordinates)
    print("\n===== SIDE VIEW LANDMARKS (YZ Coordinates) =====")
    print(f"{'Index':<6} {'Name':<20} {'Y':<10} {'Z':<10} {'Visibility':<10}")
    print("-" * 60)
    
    for landmark in side_landmarks:
        idx = landmark['landmark_index']
        point_3d = landmark['point_3d']
        name = landmark_names.get(idx, f"Unknown-{idx}")
        y = point_3d[1]
        z = point_3d[2]
        visibility = landmark['visibility']
        
        print(f"{idx:<6} {name:<20} {y:<10.4f} {z:<10.4f} {visibility:<10.4f}")
    
    # Visualize the landmarks in their respective projections
    import matplotlib.pyplot as plt
    
    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot front view landmarks (XZ plane)
    front_x = [lm['point_3d'][0] for lm in front_landmarks if lm['visibility'] > 0.1]
    front_z = [lm['point_3d'][2] for lm in front_landmarks if lm['visibility'] > 0.1]
    front_idx = [lm['landmark_index'] for lm in front_landmarks if lm['visibility'] > 0.1]
    
    ax1.scatter(front_x, front_z, c='blue', alpha=0.7)
    for i, idx in enumerate(front_idx):
        name = landmark_names.get(idx, f"{idx}")
        ax1.annotate(name, (front_x[i], front_z[i]), fontsize=8)
    
    ax1.set_title('Front View Landmarks (XZ Plane)')
    ax1.set_xlabel('X Coordinate')
    ax1.set_ylabel('Z Coordinate')
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # Plot side view landmarks (YZ plane)
    side_y = [lm['point_3d'][1] for lm in side_landmarks if lm['visibility'] > 0.1]
    side_z = [lm['point_3d'][2] for lm in side_landmarks if lm['visibility'] > 0.1]
    side_idx = [lm['landmark_index'] for lm in side_landmarks if lm['visibility'] > 0.1]
    
    ax2.scatter(side_y, side_z, c='red', alpha=0.7)
    for i, idx in enumerate(side_idx):
        name = landmark_names.get(idx, f"{idx}")
        ax2.annotate(name, (side_y[i], side_z[i]), fontsize=8)
    
    ax2.set_title('Side View Landmarks (YZ Plane)')
    ax2.set_xlabel('Y Coordinate')
    ax2.set_ylabel('Z Coordinate')
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()
    
    # Create a comparison of Z coordinates from both views
    # This helps to check consistency between front and side views
    common_landmarks = []
    for front_lm in front_landmarks:
        for side_lm in side_landmarks:
            if front_lm['landmark_index'] == side_lm['landmark_index']:
                common_landmarks.append({
                    'index': front_lm['landmark_index'],
                    'name': landmark_names.get(front_lm['landmark_index'], f"Unknown-{front_lm['landmark_index']}"),
                    'front_z': front_lm['point_3d'][2],
                    'side_z': side_lm['point_3d'][2],
                    'diff': abs(front_lm['point_3d'][2] - side_lm['point_3d'][2]),
                    'front_visibility': front_lm['visibility'],
                    'side_visibility': side_lm['visibility']
                })
                break
    
    # Print Z-coordinate comparison
    print("\n===== Z-COORDINATE COMPARISON BETWEEN VIEWS =====")
    print(f"{'Index':<6} {'Name':<20} {'Front Z':<10} {'Side Z':<10} {'Diff':<10} {'Front Vis':<10} {'Side Vis':<10}")
    print("-" * 80)
    
    for lm in common_landmarks:
        print(f"{lm['index']:<6} {lm['name']:<20} {lm['front_z']:<10.4f} {lm['side_z']:<10.4f} " + 
              f"{lm['diff']:<10.4f} {lm['front_visibility']:<10.4f} {lm['side_visibility']:<10.4f}")
    
    # Calculate average Z difference for landmarks with good visibility
    good_diffs = [lm['diff'] for lm in common_landmarks 
                  if lm['front_visibility'] > 0.5 and lm['side_visibility'] > 0.5]
    
    if good_diffs:
        avg_diff = sum(good_diffs) / len(good_diffs)
        print(f"\nAverage Z difference for visible landmarks: {avg_diff:.4f}")
        print(f"Maximum Z difference: {max(good_diffs):.4f}")
        print(f"Minimum Z difference: {min(good_diffs):.4f}")
  


def conditionally_swap_left_right_landmarks(combined_landmarks):
    """
    Conditionally swap left and right landmarks based on body structural analysis.
    Uses multiple reference points to determine body orientation and correct left/right assignments.
    
    Args:
        combined_landmarks: List of dictionaries containing landmark data
        
    Returns:
        corrected_landmarks: List of dictionaries with corrected landmarks
    """
    import copy
    import numpy as np
    
    # Create a deep copy to avoid modifying the original
    corrected_landmarks = copy.deepcopy(combined_landmarks)
    
    # Create a dictionary for easy access to landmarks
    landmark_dict = {lm['name']: lm for lm in corrected_landmarks}
    
    # Check if we have all necessary landmarks for determining orientation
    required_landmarks = ['nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
    if not all(lm in landmark_dict for lm in required_landmarks):
        print("Warning: Missing key landmarks. Cannot determine orientation reliably.")
        return corrected_landmarks
    
    # Get coordinates for key body parts
    nose_coord = np.array(landmark_dict['nose']['point_3d'])
    left_shoulder_coord = np.array(landmark_dict['left_shoulder']['point_3d'])
    right_shoulder_coord = np.array(landmark_dict['right_shoulder']['point_3d'])
    left_hip_coord = np.array(landmark_dict['left_hip']['point_3d'])
    right_hip_coord = np.array(landmark_dict['right_hip']['point_3d'])
    
    # Calculate midpoints
    shoulder_midpoint = (left_shoulder_coord + right_shoulder_coord) / 2
    hip_midpoint = (left_hip_coord + right_hip_coord) / 2
    
    # Step 1: Determine if body is upright or upside down
    is_upright = shoulder_midpoint[2] > hip_midpoint[2]
    
    print(f"Body orientation: {'Upright' if is_upright else 'Upside down'}")
    
    # Step 2: Determine facing direction (±y)
    # For an upright body, check if the nose is in front of or behind the shoulder midpoint
    # For an upside-down body, the logic is reversed
    
    # Vector from hip midpoint to shoulder midpoint (defines the body's vertical axis)
    vertical_axis = shoulder_midpoint - hip_midpoint
    
    # Vector from shoulder midpoint to nose
    to_nose = nose_coord - shoulder_midpoint
    
    # Project the to_nose vector onto the y-axis to determine facing direction
    # We assume the coordinate system has y pointing forward/backward
    facing_positive_y = None
    
    if is_upright:
        # In upright pose, positive y direction is determined by nose position relative to shoulders
        facing_positive_y = to_nose[1] > 0
    else:
        # In upside-down pose, the logic is reversed
        facing_positive_y = to_nose[1] < 0
    
    print(f"Body is facing: {'+y' if facing_positive_y else '-y'} direction")
    
    # Step 3: Check if left/right assignment is correct
    # This depends on both the upright status and facing direction
    needs_swap = False
    
    # Calculate shoulder width vector (from right to left shoulder)
    shoulder_width_vector = left_shoulder_coord - right_shoulder_coord
    
    # Calculate hip width vector (from right to left hip)
    hip_width_vector = left_hip_coord - right_hip_coord
    
    # In standard anatomical position (upright, facing -y), 
    # the x-component of these vectors should be positive 
    # (left shoulder/hip has greater x value than right)
    
    # Analyze both shoulders and hips for a more robust determination
    shoulder_correct = shoulder_width_vector[0] > 0
    hip_correct = hip_width_vector[0] > 0
    
    # Adjust expected orientation based on body position
    if facing_positive_y:
        # If facing +y, we expect the opposite x-ordering
        shoulder_correct = not shoulder_correct
        hip_correct = not hip_correct
    
    # Take a "vote" from shoulders and hips
    # If both suggest incorrectness, we swap
    # If they disagree, we trust the shoulders more
    if not shoulder_correct:
        if not hip_correct:
            # Both suggest swap is needed
            needs_swap = True
            print("Both shoulders and hips suggest incorrect left/right assignment")
        else:
            # Shoulders suggest swap, hips don't
            # We trust shoulders more for upper body
            needs_swap = True
            print("Shoulders suggest incorrect left/right assignment (overriding hips)")
    elif not hip_correct:
        # Shoulders say no swap, hips say swap
        # If available, check additional evidence from knees or elbows
        if 'left_knee' in landmark_dict and 'right_knee' in landmark_dict:
            knee_vector = np.array(landmark_dict['left_knee']['point_3d']) - np.array(landmark_dict['right_knee']['point_3d'])
            knee_correct = knee_vector[0] > 0
            if facing_positive_y:
                knee_correct = not knee_correct
            
            if not knee_correct:
                # Knees agree with hips
                needs_swap = True
                print("Hips and knees suggest incorrect left/right assignment (overriding shoulders)")
        else:
            # No additional evidence, trust shoulders
            print("Shoulders and hips disagree, trusting shoulders (no swap)")
    
    # If no swap needed, return the original copy
    if not needs_swap:
        print("No swap needed - returning original landmarks")
        return corrected_landmarks
    
    print("Swapping left and right landmarks...")
    
    # Define pairs of left-right landmarks to swap
    swap_pairs = [
        ("left_eye_inner", "right_eye_inner"),
        ("left_eye", "right_eye"),
        ("left_eye_outer", "right_eye_outer"),
        ("left_ear", "right_ear"),
        ("mouth_left", "mouth_right"),
        ("left_shoulder", "right_shoulder"),
        ("left_elbow", "right_elbow"),
        ("left_wrist", "right_wrist"),
        ("left_pinky", "right_pinky"),
        ("left_index", "right_index"),
        ("left_thumb", "right_thumb"),
        ("left_hip", "right_hip"),
        ("left_knee", "right_knee"),
        ("left_ankle", "right_ankle"),
        ("left_heel", "right_heel"),
        ("left_foot_index", "right_foot_index")
    ]
    
    # Swap the coordinates for each pair
    swapped_count = 0
    for left_name, right_name in swap_pairs:
        # Ensure both landmarks exist
        if left_name in landmark_dict and right_name in landmark_dict:
            left_landmark = landmark_dict[left_name]
            right_landmark = landmark_dict[right_name]
            
            # Swap their coordinates
            left_landmark['point_3d'], right_landmark['point_3d'] = (
                right_landmark['point_3d'], left_landmark['point_3d']
            )
            
            # Swap confidences too
            left_landmark['combined_visibility'], right_landmark['combined_visibility'] = (
                right_landmark['combined_visibility'], left_landmark['combined_visibility']
            )
            
            swapped_count += 1
    
    print(f"Swapped coordinates for {swapped_count} pairs of left-right landmarks")
    return corrected_landmarks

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

def translate_landmarks_to_pointcloud_centroid_with_z_align(combined_landmarks, point_cloud_vertices):
    """
    Translate the landmarks to the centroid of the point cloud and then align the min Z values
    
    Args:
        combined_landmarks: List of combined 3D landmarks
        point_cloud_vertices: Numpy array of vertex points (Nx3)
        
    Returns:
        translated_landmarks: List of landmarks translated to the point cloud centroid and Z-aligned
    """
    import numpy as np
    import copy
    
    # Create a deep copy of landmarks to avoid modifying originals
    translated_landmarks = copy.deepcopy(combined_landmarks)
    
    # Extract landmark points as numpy array
    landmark_points = np.array([landmark['point_3d'] for landmark in translated_landmarks])
    
    # Step 1: Translate to centroid
    # Compute centroids for both point sets
    landmark_centroid = np.mean(landmark_points, axis=0)
    pointcloud_centroid = np.mean(point_cloud_vertices, axis=0)
    
    # Calculate translation vector (from landmark centroid to point cloud centroid)
    translation_vector = pointcloud_centroid - landmark_centroid
    
    print(f"Landmark centroid: {landmark_centroid}")
    print(f"Point cloud centroid: {pointcloud_centroid}")
    print(f"Centroid translation vector: {translation_vector}")
    
    # Apply translation to all landmark points
    for i, landmark in enumerate(translated_landmarks):
        # Convert to numpy array, translate, and convert back to list
        point = np.array(landmark['point_3d'])
        translated_point = point + translation_vector
        landmark['point_3d'] = translated_point.tolist()
    
    # Step 2: Align minimum Z values
    # Get updated landmark points
    updated_landmark_points = np.array([landmark['point_3d'] for landmark in translated_landmarks])
    
    # Calculate min Z values for both sets
    landmark_min_z = np.min(updated_landmark_points[:, 2])
    pointcloud_min_z = np.min(point_cloud_vertices[:, 2])
    
    # Calculate Z translation needed
    z_translation = pointcloud_min_z - landmark_min_z
    
    print(f"Landmark min Z: {landmark_min_z}")
    print(f"Point cloud min Z: {pointcloud_min_z}")
    print(f"Z translation needed: {z_translation}")
    
    # Apply Z translation to all landmark points
    for landmark in translated_landmarks:
        landmark['point_3d'][2] += z_translation
    



    # Calculate min y values for both sets
    landmark_min_y = np.min(updated_landmark_points[:, 1])
    pointcloud_min_y = np.min(point_cloud_vertices[:, 1])
    
    # Calculate Z translation needed
    y_translation = pointcloud_min_y - landmark_min_y
    
    print(f"Landmark min Z: {landmark_min_y}")
    print(f"Point cloud min Z: {pointcloud_min_y}")
    print(f"Z translation needed: {y_translation}")
    
    # Apply Z translation to all landmark points
    for landmark in translated_landmarks:
        landmark['point_3d'][1] += y_translation
    
    return translated_landmarks


def visualize_3d_landmarks_and_pointcloud(point_cloud_vertices, combined_landmarks, confidence_threshold=0.1, 
                                         figsize=(12, 10), point_alpha=0.9, save_path=None):
    """
    Visualize only the 3D view of the point cloud and combined landmarks with skeleton.
    
    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        combined_landmarks: List of combined 3D landmarks from combine_projections_to_3d function
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
        point_alpha: Alpha transparency for the point cloud (0-1)
        save_path: Optional path to save the figure
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    
    # MediaPipe pose connections (pairs of keypoint indices that should be connected)
    # Based on MediaPipe Pose topology: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
    connections = [
        # Torso
        (11, 12), (11, 23), (12, 24), (23, 24),  # Hips and shoulders
        (11, 13), (12, 14),  # Hip to knee
        (13, 15), (14, 16),  # Knee to ankle
        (24, 12), (23, 11),  # Shoulder to hip
        (23, 25), (24, 26),  # Shoulder to elbow
        (25, 27), (26, 28),  # Elbow to wrist
        
        # Face
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),  # Face outline
        (9, 10),  # Mouth
        
        # Eyes
        (0, 4), (0, 1),
        
        # Head with torso
        (0, 33), (33, 7),  # Top of head to nose to bottom of face
        (33, 23), (33, 24),  # Nose to shoulders
    ]
    
    # Convert combined_landmarks to a numpy array for easier processing
    landmarks_array = []
    landmark_indices = []
    
    for landmark in combined_landmarks:
        landmark_indices.append(landmark['landmark_index'])
        point = landmark['point_3d']
        confidence = landmark['combined_visibility']
        landmarks_array.append([point[0], point[1], point[2], confidence])
    
    keypoints_3d = np.array(landmarks_array)
    
    # Check if keypoints_3d is None or empty
    if keypoints_3d is None or len(keypoints_3d) == 0:
        print("No keypoints to visualize.")
        
        # Create figure with just point cloud
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot point cloud
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2], 
                   c='blue', alpha=point_alpha, s=3)
        ax.set_title('Point Cloud (No Keypoints Detected)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return
    
    # Create figure with only 3D view
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Set title and labels
    ax.set_title('3D Pose Estimation')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Plot point cloud in background
    if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
        # Use all points for 3D view but with higher alpha
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2], 
                  c='lightgray', alpha=point_alpha, s=1)
    
    # Plot keypoints
    keypoint_colors = plt.cm.rainbow(np.linspace(0, 1, keypoints_3d.shape[0]))
    
    # Plot keypoints
    for i, idx in enumerate(landmark_indices):
        if keypoints_3d[i, 3] > confidence_threshold:  # If confidence is high enough
            x, y, z, conf = keypoints_3d[i]
            
            # Plot point with size based on confidence
            point_size = 30 + 20 * conf  # Larger points for higher confidence
            ax.scatter(x, y, z, c=[keypoint_colors[i]], s=point_size)
            
            # Add label with index
            ax.text(x, y, z, f'{idx}', fontsize=8)
    
    # Create a map from landmark index to array index
    idx_to_array_idx = {landmark_indices[i]: i for i in range(len(landmark_indices))}
    
    # Draw connections between keypoints
    for connection in connections:
        idx1, idx2 = connection
        
        # Check if the landmark indices exist in our combined landmarks
        if idx1 in idx_to_array_idx and idx2 in idx_to_array_idx:
            array_idx1 = idx_to_array_idx[idx1]
            array_idx2 = idx_to_array_idx[idx2]
            
            # Only draw connections if both keypoints are valid
            if (array_idx1 < len(keypoints_3d) and array_idx2 < len(keypoints_3d) and 
                keypoints_3d[array_idx1, 3] > confidence_threshold and keypoints_3d[array_idx2, 3] > confidence_threshold):
                
                x1, y1, z1, _ = keypoints_3d[array_idx1]
                x2, y2, z2, _ = keypoints_3d[array_idx2]
                
                # Draw 3D line with thicker lines for higher confidence
                conf_avg = (keypoints_3d[array_idx1, 3] + keypoints_3d[array_idx2, 3]) / 2
                line_width = 1.5 + conf_avg * 2  # Thicker lines for higher confidence
                ax.plot([x1, x2], [y1, y2], [z1, z2], 'r-', linewidth=line_width, alpha=0.8)
    
    # Set equal aspect ratio
    # Get the bounds
    x = keypoints_3d[:, 0]
    y = keypoints_3d[:, 1]
    z = keypoints_3d[:, 2]
    
    # Calculate the ranges
    x_range = np.max(x) - np.min(x)
    y_range = np.max(y) - np.min(y)
    z_range = np.max(z) - np.min(z)
    
    # Get the centers
    x_center = (np.max(x) + np.min(x)) / 2
    y_center = (np.max(y) + np.min(y)) / 2
    z_center = (np.max(z) + np.min(z)) / 2
    
    # Get the max range for equal aspect ratio
    max_range = max(x_range, y_range, z_range) / 2
    
    # Set the bounds with equal distances in each dimension
    ax.set_xlim(x_center - max_range, x_center + max_range)
    ax.set_ylim(y_center - max_range, y_center + max_range)
    ax.set_zlim(z_center - max_range, z_center + max_range)
    
    # Adjust the viewing angle for better visualization
    ax.view_init(elev=20, azim=30)
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Show plot
    # Show plot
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
    plt.show()



### smpl visualizer 

def visualize_smpl_landmarks_and_pointcloud(point_cloud_vertices, smpl_landmarks, confidence_threshold=0.1,
                                           figsize=(12, 10), point_alpha=0.9, save_path=None):
    """
    Visualize the 3D view of the point cloud and SMPL landmarks with the proper kinematic structure.
    
    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks function
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
        point_alpha: Alpha transparency for the point cloud (0-1)
        save_path: Optional path to save the figure
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    
    # Define SMPL-H kinematic tree (parent-child relationships)
    kinematic_tree = [
        -1,    # 0: pelvis (root, no parent)
        0,     # 1: left_hip
        0,     # 2: right_hip
        0,     # 3: spine1
        1,     # 4: left_knee
        2,     # 5: right_knee
        3,     # 6: spine2
        4,     # 7: left_ankle
        5,     # 8: right_ankle
        6,     # 9: spine3
        7,     # 10: left_foot
        8,     # 11: right_foot
        9,     # 12: neck
        12,    # 13: left_collar
        12,    # 14: right_collar
        12,    # 15: head
        13,    # 16: left_shoulder
        14,    # 17: right_shoulder
        16,    # 18: left_elbow
        17,    # 19: right_elbow
        18,    # 20: left_wrist
        19     # 21: right_wrist
    ]
    
    # SMPL keypoint names for labels
    smpl_keypoint_names = {
        0: 'pelvis',
        1: 'left_hip',
        2: 'right_hip',
        3: 'spine1',
        4: 'left_knee',
        5: 'right_knee',
        6: 'spine2',
        7: 'left_ankle',
        8: 'right_ankle',
        9: 'spine3',
        10: 'left_foot',
        11: 'right_foot',
        12: 'neck',
        13: 'left_collar',
        14: 'right_collar',
        15: 'head',
        16: 'left_shoulder',
        17: 'right_shoulder',
        18: 'left_elbow',
        19: 'right_elbow',
        20: 'left_wrist',
        21: 'right_wrist'
    }
    
    # Create figure with only 3D view
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Set title and labels
    ax.set_title('SMPL Skeleton and Point Cloud')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Plot point cloud in background
    if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2], 
                  c='lightgray', alpha=point_alpha, s=3, label='Point Cloud')
    
    # Check if we have landmarks to visualize
    if not smpl_landmarks or 'points' not in smpl_landmarks or not smpl_landmarks['points']:
        print("No SMPL landmarks to visualize.")
        
        # Just show the point cloud
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return
    
    # Extract all points and confidences
    all_points = []
    all_confidences = []
    detected_indices = []
    
    for idx in range(22):  # SMPL has 22 keypoints (0-21)
        if idx in smpl_landmarks['points']:
            point = smpl_landmarks['points'][idx]
            confidence = smpl_landmarks['confidences'].get(idx, 0.0)
            
            if confidence >= confidence_threshold:
                all_points.append(point)
                all_confidences.append(confidence)
                detected_indices.append(idx)
    
    # Convert to numpy arrays
    points_array = np.array(all_points)
    confidences_array = np.array(all_confidences)
    
    # Color for different parts
    body_colors = {
        'torso': 'blue',       # Pelvis, spine, neck
        'left_leg': 'green',   # Left hip, knee, ankle, foot
        'right_leg': 'cyan',   # Right hip, knee, ankle, foot
        'left_arm': 'red',     # Left shoulder, elbow, wrist
        'right_arm': 'magenta',# Right shoulder, elbow, wrist
        'head': 'yellow'       # Head
    }
    
    # Map keypoint indices to body parts
    body_part_map = {
        0: 'torso',    # pelvis
        1: 'left_leg', # left_hip
        2: 'right_leg',# right_hip
        3: 'torso',    # spine1
        4: 'left_leg', # left_knee
        5: 'right_leg',# right_knee
        6: 'torso',    # spine2
        7: 'left_leg', # left_ankle
        8: 'right_leg',# right_ankle
        9: 'torso',    # spine3
        10: 'left_leg',# left_foot
        11: 'right_leg',# right_foot
        12: 'torso',   # neck
        13: 'left_arm',# left_collar
        14: 'right_arm',# right_collar
        15: 'head',    # head
        16: 'left_arm',# left_shoulder
        17: 'right_arm',# right_shoulder
        18: 'left_arm',# left_elbow
        19: 'right_arm',# right_elbow
        20: 'left_arm',# left_wrist
        21: 'right_arm' # right_wrist
    }
    
    # Plot each keypoint
    for i, idx in enumerate(detected_indices):
        x, y, z = points_array[i]
        confidence = confidences_array[i]
        
        # Point color based on body part
        point_color = body_colors.get(body_part_map.get(idx, 'torso'))
        
        # Plot point with size based on confidence
        point_size = 30 + 20 * confidence  # Larger points for higher confidence
        ax.scatter(x, y, z, c=point_color, s=point_size, label=smpl_keypoint_names[idx] if i == 0 else "")
        
        # Add label with index and name
        label_text = f'{idx}:{smpl_keypoint_names[idx]}'
        ax.text(x, y, z, label_text, fontsize=7)
    
    # Draw connections based on the kinematic tree
    for child_idx in range(len(kinematic_tree)):
        parent_idx = kinematic_tree[child_idx]
        
        # Skip the root joint
        if parent_idx == -1:
            continue
        
        # Check if both parent and child joints are detected
        if parent_idx in smpl_landmarks['points'] and child_idx in smpl_landmarks['points']:
            parent_conf = smpl_landmarks['confidences'].get(parent_idx, 0.0)
            child_conf = smpl_landmarks['confidences'].get(child_idx, 0.0)
            
            # Only draw if both confidences are above threshold
            if parent_conf >= confidence_threshold and child_conf >= confidence_threshold:
                parent_point = smpl_landmarks['points'][parent_idx]
                child_point = smpl_landmarks['points'][child_idx]
                
                # Choose line color based on body part
                line_color = body_colors.get(body_part_map.get(child_idx, 'torso'))
                
                # Draw 3D line with thickness based on confidence
                conf_avg = (parent_conf + child_conf) / 2
                line_width = 1.5 + conf_avg * 2  # Thicker lines for higher confidence
                
                ax.plot([parent_point[0], child_point[0]], 
                       [parent_point[1], child_point[1]], 
                       [parent_point[2], child_point[2]], 
                       c=line_color, linewidth=line_width, alpha=0.8)
    
    # Set equal aspect ratio if we have points
    if len(points_array) > 0:
        # Calculate the ranges
        x_range = np.max(points_array[:, 0]) - np.min(points_array[:, 0])
        y_range = np.max(points_array[:, 1]) - np.min(points_array[:, 1])
        z_range = np.max(points_array[:, 2]) - np.min(points_array[:, 2])
        
        # Get the centers
        x_center = (np.max(points_array[:, 0]) + np.min(points_array[:, 0])) / 2
        y_center = (np.max(points_array[:, 1]) + np.min(points_array[:, 1])) / 2
        z_center = (np.max(points_array[:, 2]) + np.min(points_array[:, 2])) / 2
        
        # Get the max range for equal aspect ratio
        max_range = max(x_range, y_range, z_range) / 2
        
        # Set the bounds with equal distances in each dimension
        ax.set_xlim(x_center - max_range, x_center + max_range)
        ax.set_ylim(y_center - max_range, y_center + max_range)
        ax.set_zlim(z_center - max_range, z_center + max_range)
    
    # Adjust the viewing angle for better visualization
    ax.view_init(elev=20, azim=30)
    
    # Add a quality indicator in the corner
    # high_quality_count = len(smpl_landmarks['detection_summary']['high_quality_detections']) 
    # total_count = 22
    # quality_text = f"Detection: {len(detected_indices)}/{total_count} joints\n"
    # quality_text += f"High Quality: {high_quality_count}/{len(detected_indices)} joints"
    
    # ax.text2D(0.02, 0.98, quality_text, transform=ax.transAxes, fontsize=9,
    #          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))
    
    # Add simple legend for body parts
    legend_elements = []
    for part, color in body_colors.items():
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                         label=part.replace('_', ' ').capitalize(),
                                         markerfacecolor=color, markersize=8))
    
    # Add the legend in the upper right corner
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Show plot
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
    
    plt.show()

    
## smpl projection viewr for estimating the joint locations 

def visualize_smpl_landmarks_and_pointcloud_projections(point_cloud_vertices, smpl_landmarks, 
                                                 confidence_threshold=0.1, figsize=(16, 8),
                                                 point_alpha=0.9, save_path=None):
    """
    Visualize the XZ and YZ projections of the point cloud and SMPL landmarks.
    
    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks function
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
        point_alpha: Alpha transparency for the point cloud (0-1)
        save_path: Optional path to save the figure
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import matplotlib.gridspec as gridspec
    
    # Define SMPL-H kinematic tree (parent-child relationships)
    kinematic_tree = [
        -1,    # 0: pelvis (root, no parent)
        0,     # 1: left_hip
        0,     # 2: right_hip
        0,     # 3: spine1
        1,     # 4: left_knee
        2,     # 5: right_knee
        3,     # 6: spine2
        4,     # 7: left_ankle
        5,     # 8: right_ankle
        6,     # 9: spine3
        7,     # 10: left_foot
        8,     # 11: right_foot
        9,     # 12: neck
        12,    # 13: left_collar
        12,    # 14: right_collar
        12,    # 15: head
        13,    # 16: left_shoulder
        14,    # 17: right_shoulder
        16,    # 18: left_elbow
        17,    # 19: right_elbow
        18,    # 20: left_wrist
        19     # 21: right_wrist
    ]
    
    # SMPL keypoint names (only used for legend)
    smpl_keypoint_names = {
        0: 'pelvis',
        1: 'left_hip',
        2: 'right_hip',
        3: 'spine1',
        4: 'left_knee',
        5: 'right_knee',
        6: 'spine2',
        7: 'left_ankle',
        8: 'right_ankle',
        9: 'spine3',
        10: 'left_foot',
        11: 'right_foot',
        12: 'neck',
        13: 'left_collar',
        14: 'right_collar',
        15: 'head',
        16: 'left_shoulder',
        17: 'right_shoulder',
        18: 'left_elbow',
        19: 'right_elbow',
        20: 'left_wrist',
        21: 'right_wrist'
    }
    
    # Create figure with two subplots
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1])
    
    # XZ projection (left subplot)
    ax1 = plt.subplot(gs[0])
    ax1.set_title('XZ Projection')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Z')
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # YZ projection (right subplot)
    ax2 = plt.subplot(gs[1])
    ax2.set_title('YZ Projection')
    ax2.set_xlabel('Y')
    ax2.set_ylabel('Z')
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    # Check if we have landmarks to visualize
    if not smpl_landmarks or 'points' not in smpl_landmarks or not smpl_landmarks['points']:
        print("No SMPL landmarks to visualize.")
        
        # Just show the point cloud if available
        if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
            # XZ projection
            ax1.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 2], 
                       c='lightgray', alpha=point_alpha, s=3, label='Point Cloud')
            
            # YZ projection
            ax2.scatter(point_cloud_vertices[:, 1], point_cloud_vertices[:, 2], 
                       c='lightgray', alpha=point_alpha, s=3, label='Point Cloud')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return
    
    # Extract all points and confidences
    all_points = []
    all_confidences = []
    detected_indices = []
    
    for idx in range(22):  # SMPL has 22 keypoints (0-21)
        if idx in smpl_landmarks['points']:
            point = smpl_landmarks['points'][idx]
            confidence = smpl_landmarks['confidences'].get(idx, 0.0)
            
            if confidence >= confidence_threshold:
                all_points.append(point)
                all_confidences.append(confidence)
                detected_indices.append(idx)
    
    # Convert to numpy arrays
    points_array = np.array(all_points)
    confidences_array = np.array(all_confidences)
    
    # Color for different parts
    body_colors = {
        'torso': 'blue',       # Pelvis, spine, neck
        'left_leg': 'green',   # Left hip, knee, ankle, foot
        'right_leg': 'cyan',   # Right hip, knee, ankle, foot
        'left_arm': 'red',     # Left shoulder, elbow, wrist
        'right_arm': 'magenta',# Right shoulder, elbow, wrist
        'head': 'yellow'       # Head
    }
    
    # Map keypoint indices to body parts
    body_part_map = {
        0: 'torso',    # pelvis
        1: 'left_leg', # left_hip
        2: 'right_leg',# right_hip
        3: 'torso',    # spine1
        4: 'left_leg', # left_knee
        5: 'right_leg',# right_knee
        6: 'torso',    # spine2
        7: 'left_leg', # left_ankle
        8: 'right_leg',# right_ankle
        9: 'torso',    # spine3
        10: 'left_leg',# left_foot
        11: 'right_leg',# right_foot
        12: 'torso',   # neck
        13: 'left_arm',# left_collar
        14: 'right_arm',# right_collar
        15: 'head',    # head
        16: 'left_arm',# left_shoulder
        17: 'right_arm',# right_shoulder
        18: 'left_arm',# left_elbow
        19: 'right_arm',# right_elbow
        20: 'left_arm',# left_wrist
        21: 'right_arm' # right_wrist
    }
    
    # Plot point cloud in both projections if available
    if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
        # XZ projection
        ax1.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 2], 
                   c='lightgray', alpha=point_alpha, s=1, label='Point Cloud')
        
        # YZ projection
        ax2.scatter(point_cloud_vertices[:, 1], point_cloud_vertices[:, 2], 
                   c='lightgray', alpha=point_alpha, s=1, label='Point Cloud')
    
    # Draw connections based on the kinematic tree for both projections
    for child_idx in range(len(kinematic_tree)):
        parent_idx = kinematic_tree[child_idx]
        
        # Skip the root joint
        if parent_idx == -1:
            continue
        
        # Check if both parent and child joints are detected
        if parent_idx in smpl_landmarks['points'] and child_idx in smpl_landmarks['points']:
            parent_conf = smpl_landmarks['confidences'].get(parent_idx, 0.0)
            child_conf = smpl_landmarks['confidences'].get(child_idx, 0.0)
            
            # Only draw if both confidences are above threshold
            if parent_conf >= confidence_threshold and child_conf >= confidence_threshold:
                parent_point = smpl_landmarks['points'][parent_idx]
                child_point = smpl_landmarks['points'][child_idx]
                
                # Choose line color based on body part
                line_color = body_colors.get(body_part_map.get(child_idx, 'torso'))
                
                # Draw XZ projection line
                ax1.plot([parent_point[0], child_point[0]], 
                        [parent_point[2], child_point[2]], 
                        c=line_color, linewidth=2, alpha=0.8)
                
                # Draw YZ projection line
                ax2.plot([parent_point[1], child_point[1]], 
                        [parent_point[2], child_point[2]], 
                        c=line_color, linewidth=2, alpha=0.8)
    
    # Plot each keypoint for both projections
    for i, idx in enumerate(detected_indices):
        x, y, z = points_array[i]
        confidence = confidences_array[i]
        
        # Point color based on body part
        point_color = body_colors.get(body_part_map.get(idx, 'torso'))
        
        # Plot point with size based on confidence
        point_size = 50 + 20 * confidence  # Larger points for higher confidence
        
        # XZ projection
        ax1.scatter(x, z, c=point_color, s=point_size, 
                   label=smpl_keypoint_names[idx] if i == 0 else "")
        
        # YZ projection
        ax2.scatter(y, z, c=point_color, s=point_size)
        
        # Simplified label with just the joint number and coordinates
        label_text = f'{idx}: ({x:.2f}, {y:.2f}, {z:.2f})'
        
        # Add text labels with coordinates - without background
        ax1.annotate(label_text, (x, z), fontsize=8, 
                   xytext=(5, 5), textcoords='offset points',
                   color='black')
        
        ax2.annotate(label_text, (y, z), fontsize=8, 
                   xytext=(5, 5), textcoords='offset points',
                   color='black')
    
    # Set equal aspect ratio
    ax1.set_aspect('equal')
    ax2.set_aspect('equal')
    
    # Add simple legend for body parts in the first subplot
    legend_elements = []
    for part, color in body_colors.items():
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                         label=part.replace('_', ' ').capitalize(),
                                         markerfacecolor=color, markersize=8))
    
    ax1.legend(handles=legend_elements, loc='best', fontsize=8)
    
    # Set the limits to be the same for both axes
    if len(points_array) > 0:
        # Calculate the global min and max for better comparison
        x_min, x_max = np.min(points_array[:, 0]), np.max(points_array[:, 0])
        y_min, y_max = np.min(points_array[:, 1]), np.max(points_array[:, 1])
        z_min, z_max = np.min(points_array[:, 2]), np.max(points_array[:, 2])
        
        # Add some margin
        margin = 0.1
        x_range = x_max - x_min
        y_range = y_max - y_min
        z_range = z_max - z_min
        
        x_min -= margin * x_range
        x_max += margin * x_range
        y_min -= margin * y_range
        y_max += margin * y_range
        z_min -= margin * z_range
        z_max += margin * z_range
        
        # Set limits
        ax1.set_xlim(x_min, x_max)
        ax1.set_ylim(z_min, z_max)  # Z axis
        ax2.set_xlim(y_min, y_max)
        ax2.set_ylim(z_min, z_max)  # Z axis
    
    # Add finer grid
    ax1.grid(True, linestyle='--', alpha=0.5, which='both')
    ax2.grid(True, linestyle='--', alpha=0.5, which='both')
    ax1.minorticks_on()
    ax2.minorticks_on()
    ax1.grid(which='minor', linestyle=':', alpha=0.2)
    ax2.grid(which='minor', linestyle=':', alpha=0.2)
    
    # Overall figure title
    plt.suptitle('SMPL Skeleton Projections with Coordinates', fontsize=16)
    
    # Tight layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Make room for the overall title
    
    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return fig




def visualize_smpl_json_and_pointcloud(point_cloud_vertices, json_file_path, confidence_threshold=0.1,
                                           figsize=(12, 10), point_alpha=0.8, save_path=None):
    """
    Visualize the 3D view of the point cloud and SMPL landmarks with the proper kinematic structure.
    
    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        json_file_path: Path to the JSON file containing SMPL joint coordinates
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
        point_alpha: Alpha transparency for the point cloud (0-1)
        save_path: Optional path to save the figure
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    import json
    
    # Define SMPL-H kinematic tree (parent-child relationships)
    kinematic_tree = [
        -1,    # 0: pelvis (root, no parent)
        0,     # 1: left_hip
        0,     # 2: right_hip
        0,     # 3: spine1
        1,     # 4: left_knee
        2,     # 5: right_knee
        3,     # 6: spine2
        4,     # 7: left_ankle
        5,     # 8: right_ankle
        6,     # 9: spine3
        7,     # 10: left_foot
        8,     # 11: right_foot
        9,     # 12: neck
        12,    # 13: left_collar
        12,    # 14: right_collar
        12,    # 15: head
        13,    # 16: left_shoulder
        14,    # 17: right_shoulder
        16,    # 18: left_elbow
        17,    # 19: right_elbow
        18,    # 20: left_wrist
        19     # 21: right_wrist
    ]
    
    # SMPL keypoint names for labels
    smpl_keypoint_names = {
        0: 'pelvis',
        1: 'left_hip',
        2: 'right_hip',
        3: 'spine1',
        4: 'left_knee',
        5: 'right_knee',
        6: 'spine2',
        7: 'left_ankle',
        8: 'right_ankle',
        9: 'spine3',
        10: 'left_foot',
        11: 'right_foot',
        12: 'neck',
        13: 'left_collar',
        14: 'right_collar',
        15: 'head',
        16: 'left_shoulder',
        17: 'right_shoulder',
        18: 'left_elbow',
        19: 'right_elbow',
        20: 'left_wrist',
        21: 'right_wrist'
    }
    
    # Reverse mapping from joint names to indices
    name_to_idx = {name: idx for idx, name in smpl_keypoint_names.items()}
    
    # Load JSON file
    try:
        with open(json_file_path, 'r') as f:
            joints_data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        return
    
    # Create figure with only 3D view
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Set title and labels
    ax.set_title('SMPL Skeleton and Point Cloud')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Plot point cloud in background
    if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2], 
                  c='lightgray', alpha=point_alpha, s=1, label='Point Cloud')
    
    # Check if we have landmarks to visualize
    if not joints_data:
        print("No SMPL landmarks to visualize.")
        
        # Just show the point cloud
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return
    
    # Extract all points and create a simplified version of the original landmarks structure
    smpl_landmarks = {
        'points': {},
        'confidences': {},
        'detection_summary': {
            'high_quality_detections': []
        }
    }
    
    for joint_name, coords in joints_data.items():
        if joint_name in name_to_idx:
            idx = name_to_idx[joint_name]
            smpl_landmarks['points'][idx] = coords
            # Set a default confidence of 1.0 since we don't have confidence in the JSON
            smpl_landmarks['confidences'][idx] = 1.0
            # Consider all detections as high quality
            smpl_landmarks['detection_summary']['high_quality_detections'].append(idx)
    
    # Extract all points and confidences
    all_points = []
    all_confidences = []
    detected_indices = []
    
    for idx in range(22):  # SMPL has 22 keypoints (0-21)
        if idx in smpl_landmarks['points']:
            point = smpl_landmarks['points'][idx]
            confidence = smpl_landmarks['confidences'].get(idx, 0.0)
            
            if confidence >= confidence_threshold:
                all_points.append(point)
                all_confidences.append(confidence)
                detected_indices.append(idx)
    
    # Convert to numpy arrays
    points_array = np.array(all_points)
    confidences_array = np.array(all_confidences)
    
    # Color for different parts
    body_colors = {
        'torso': 'blue',       # Pelvis, spine, neck
        'left_leg': 'green',   # Left hip, knee, ankle, foot
        'right_leg': 'cyan',   # Right hip, knee, ankle, foot
        'left_arm': 'red',     # Left shoulder, elbow, wrist
        'right_arm': 'magenta',# Right shoulder, elbow, wrist
        'head': 'yellow'       # Head
    }
    
    # Map keypoint indices to body parts
    body_part_map = {
        0: 'torso',    # pelvis
        1: 'left_leg', # left_hip
        2: 'right_leg',# right_hip
        3: 'torso',    # spine1
        4: 'left_leg', # left_knee
        5: 'right_leg',# right_knee
        6: 'torso',    # spine2
        7: 'left_leg', # left_ankle
        8: 'right_leg',# right_ankle
        9: 'torso',    # spine3
        10: 'left_leg',# left_foot
        11: 'right_leg',# right_foot
        12: 'torso',   # neck
        13: 'left_arm',# left_collar
        14: 'right_arm',# right_collar
        15: 'head',    # head
        16: 'left_arm',# left_shoulder
        17: 'right_arm',# right_shoulder
        18: 'left_arm',# left_elbow
        19: 'right_arm',# right_elbow
        20: 'left_arm',# left_wrist
        21: 'right_arm' # right_wrist
    }
    
    # Plot each keypoint
    for i, idx in enumerate(detected_indices):
        x, y, z = points_array[i]
        confidence = confidences_array[i]
        
        # Point color based on body part
        point_color = body_colors.get(body_part_map.get(idx, 'torso'))
        
        # Plot point with size based on confidence
        point_size = 30 + 20 * confidence  # Larger points for higher confidence
        ax.scatter(x, y, z, c=point_color, s=point_size, label=smpl_keypoint_names[idx] if i == 0 else "")
        
        # Add label with index and name
        label_text = f'{idx}:{smpl_keypoint_names[idx]}'
        ax.text(x, y, z, label_text, fontsize=7)
    
    # Draw connections based on the kinematic tree
    for child_idx in range(len(kinematic_tree)):
        parent_idx = kinematic_tree[child_idx]
        
        # Skip the root joint
        if parent_idx == -1:
            continue
        
        # Check if both parent and child joints are detected
        if parent_idx in smpl_landmarks['points'] and child_idx in smpl_landmarks['points']:
            parent_conf = smpl_landmarks['confidences'].get(parent_idx, 0.0)
            child_conf = smpl_landmarks['confidences'].get(child_idx, 0.0)
            
            # Only draw if both confidences are above threshold
            if parent_conf >= confidence_threshold and child_conf >= confidence_threshold:
                parent_point = smpl_landmarks['points'][parent_idx]
                child_point = smpl_landmarks['points'][child_idx]
                
                # Choose line color based on body part
                line_color = body_colors.get(body_part_map.get(child_idx, 'torso'))
                
                # Draw 3D line with thickness based on confidence
                conf_avg = (parent_conf + child_conf) / 2
                line_width = 1.5 + conf_avg * 2  # Thicker lines for higher confidence
                
                ax.plot([parent_point[0], child_point[0]], 
                       [parent_point[1], child_point[1]], 
                       [parent_point[2], child_point[2]], 
                       c=line_color, linewidth=line_width, alpha=0.8)
    
    # Set equal aspect ratio if we have points
    if len(points_array) > 0:
        # Calculate the ranges
        x_range = np.max(points_array[:, 0]) - np.min(points_array[:, 0])
        y_range = np.max(points_array[:, 1]) - np.min(points_array[:, 1])
        z_range = np.max(points_array[:, 2]) - np.min(points_array[:, 2])
        
        # Get the centers
        x_center = (np.max(points_array[:, 0]) + np.min(points_array[:, 0])) / 2
        y_center = (np.max(points_array[:, 1]) + np.min(points_array[:, 1])) / 2
        z_center = (np.max(points_array[:, 2]) + np.min(points_array[:, 2])) / 2
        
        # Get the max range for equal aspect ratio
        max_range = max(x_range, y_range, z_range) / 2
        
        # Set the bounds with equal distances in each dimension
        ax.set_xlim(x_center - max_range, x_center + max_range)
        ax.set_ylim(y_center - max_range, y_center + max_range)
        ax.set_zlim(z_center - max_range, z_center + max_range)
    
    # Adjust the viewing angle for better visualization
    ax.view_init(elev=20, azim=30)
    
    # Add a quality indicator in the corner
    high_quality_count = len(smpl_landmarks['detection_summary']['high_quality_detections']) 
    total_count = 22
    quality_text = f"Detection: {len(detected_indices)}/{total_count} joints\n"
    quality_text += f"High Quality: {high_quality_count}/{len(detected_indices)} joints"
    
    ax.text2D(0.02, 0.98, quality_text, transform=ax.transAxes, fontsize=9,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))
    
    # Add simple legend for body parts
    legend_elements = []
    for part, color in body_colors.items():
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                         label=part.replace('_', ' ').capitalize(),
                                         markerfacecolor=color, markersize=8))
    
    # Add the legend in the upper right corner
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Show plot
    plt.show()

# Example usage:
# visualize_smpl_landmarks_and_pointcloud(point_cloud_vertices, 'path/to/joint_data.json', 
#                                        confidence_threshold=0.1, figsize=(12, 10),
#                                        point_alpha=0.8, save_path='output.png')

def translate_smpl_landmarks_to_pointcloud(smpl_landmarks, point_cloud_vertices):
    """
    Translate the SMPL landmarks such that the pelvis (index 0) 
    coincides with the centroid of the point cloud.

    Args:
        smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks
        point_cloud_vertices: Numpy array of vertex points (Nx3)
    
    Returns:
        translated_smpl_landmarks: SMPL landmarks translated to align with the point cloud
    """
    import numpy as np
    import copy
    
    # Create a deep copy of landmarks to avoid modifying originals
    translated_smpl_landmarks = copy.deepcopy(smpl_landmarks)
    
    # Extract landmark points as numpy array
    smpl_points = []
    for idx in translated_smpl_landmarks['indices']:
        smpl_points.append(translated_smpl_landmarks['points'][idx])
    
    landmark_points = np.array(smpl_points)
    
    # Step 1: Translate pelvis (index 0) to point cloud centroid
    # Get the pelvis point (index 0)
    pelvis_point = np.array(translated_smpl_landmarks['points'][translated_smpl_landmarks['indices'][0]])
    
    # Compute point cloud centroid
    pointcloud_centroid = np.mean(point_cloud_vertices, axis=0)
    
    # Calculate translation vector (from pelvis point to point cloud centroid)
    translation_vector = pointcloud_centroid - pelvis_point
    
    print(f"SMPL pelvis point: {pelvis_point}")
    print(f"Point cloud centroid: {pointcloud_centroid}")
    print(f"Centroid translation vector: {translation_vector}")
    
    # Apply translation to all landmark points
    for idx in translated_smpl_landmarks['indices']:
        point = np.array(translated_smpl_landmarks['points'][idx])
        translated_point = point + translation_vector
        translated_smpl_landmarks['points'][idx] = translated_point.tolist()
    
    # Step 2: Align minimum Z values
    # Get updated landmark points
    updated_points = []
    for idx in translated_smpl_landmarks['indices']:
        updated_points.append(translated_smpl_landmarks['points'][idx])
    
    updated_landmark_points = np.array(updated_points)
    
    # Calculate min Z values for both sets
    landmark_min_z = np.min(updated_landmark_points[:, 2])
    pointcloud_min_z = np.min(point_cloud_vertices[:, 2])
    
    # Calculate Z translation needed
    z_translation = pointcloud_min_z - landmark_min_z
    
    print(f"SMPL landmark min Z: {landmark_min_z}")
    print(f"Point cloud min Z: {pointcloud_min_z}")
    print(f"Z translation needed: {z_translation}")
    
    # Apply Z translation to all landmark points
    for idx in translated_smpl_landmarks['indices']:
        translated_smpl_landmarks['points'][idx][2] += z_translation
    
    # Add translation information to the landmarks dictionary
    translated_smpl_landmarks['translation_info'] = {
        'pelvis_translation': translation_vector.tolist(),
        'z_alignment': z_translation,
        'original_pelvis_point': pelvis_point.tolist(),
        'target_centroid': pointcloud_centroid.tolist()
    }
    
    return translated_smpl_landmarks






### gui developement
import open3d as o3d
import numpy as np
import tkinter as tk
from tkinter import ttk
import time
import os

class VertexAlignerGUI:
    def __init__(self, source_vertices, target_vertices, downsample_voxel = None):
        """
        Initialize the aligner with two sets of vertices.
        
        Parameters:
        source_vertices: numpy array of shape (N, 3)
        target_vertices: numpy array of shape (M, 3)
        """
        # Store the original vertices
        self.source_vertices = source_vertices
        self.target_vertices = target_vertices
        
        # Make a copy of the source vertices to manipulate
        self.working_vertices = np.copy(source_vertices)
        
        # Current transformation parameters
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]  # In radians
        self.scale = 1.0
        
        # Convert vertices to point clouds for visualization
        self.source_cloud = o3d.geometry.PointCloud()
        self.source_cloud.points = o3d.utility.Vector3dVector(source_vertices)
        
        self.target_cloud = o3d.geometry.PointCloud()
        self.target_cloud.points = o3d.utility.Vector3dVector(target_vertices)
        
        self.working_cloud = o3d.geometry.PointCloud()
        self.working_cloud.points = o3d.utility.Vector3dVector(self.working_vertices)
        
        # Set different colors
        

        if downsample_voxel is not None:
            # Downsample the point clouds
            self.source_cloud = self.source_cloud.voxel_down_sample(voxel_size=downsample_voxel)
            self.target_cloud = self.target_cloud.voxel_down_sample(voxel_size=downsample_voxel)
            self.working_cloud = self.working_cloud.voxel_down_sample(voxel_size=downsample_voxel)
            

        # Flag to control if visualization needs update
        self.needs_update = True
        
        # Setup the GUI
        self.setup_gui()
        
        # Initialize visualizer but don't start it yet
        self.vis = None
        self.start_visualization()  

    def setup_gui(self):
        # Create the Tkinter window
        self.window = tk.Tk()
        self.window.title("Vertex Set Alignment Controls")
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Translation controls
        translation_frame = ttk.LabelFrame(self.window, text="Translation")
        translation_frame.pack(padx=10, pady=5, fill="x")
        
        slider_range = 0.5
        # X translation
        ttk.Label(translation_frame, text="X:").grid(row=0, column=0, padx=5, pady=5)
        self.tx_slider = ttk.Scale(translation_frame, from_=-slider_range, to=slider_range, length=200, 
                                  command=lambda x: self.update_translation(0, float(x)))
        self.tx_slider.set(0.0)
        self.tx_slider.grid(row=0, column=1, padx=5, pady=5)
        
        # Y translation
        ttk.Label(translation_frame, text="Y:").grid(row=1, column=0, padx=5, pady=5)
        self.ty_slider = ttk.Scale(translation_frame, from_=-slider_range, to=slider_range, length=200, 
                                  command=lambda y: self.update_translation(1, float(y)))
        self.ty_slider.set(0.0)
        self.ty_slider.grid(row=1, column=1, padx=5, pady=5)
        
        # Z translation
        ttk.Label(translation_frame, text="Z:").grid(row=2, column=0, padx=5, pady=5)
        self.tz_slider = ttk.Scale(translation_frame, from_=-slider_range, to=slider_range, length=200, 
                                  command=lambda z: self.update_translation(2, float(z)))
        self.tz_slider.set(0.0)
        self.tz_slider.grid(row=2, column=1, padx=5, pady=5)
        
        # Rotation controls
        rotation_frame = ttk.LabelFrame(self.window, text="Rotation (degrees)")
        rotation_frame.pack(padx=10, pady=5, fill="x")
        
        rot_range = 180
        # X rotation
        ttk.Label(rotation_frame, text="X:").grid(row=0, column=0, padx=5, pady=5)
        self.rx_slider = ttk.Scale(rotation_frame, from_=-180, to=180, length=200, 
                                  command=lambda x: self.update_rotation(0, float(x)))
        self.rx_slider.set(0.0)
        self.rx_slider.grid(row=0, column=1, padx=5, pady=5)
        
        # Y rotation
        ttk.Label(rotation_frame, text="Y:").grid(row=1, column=0, padx=5, pady=5)
        self.ry_slider = ttk.Scale(rotation_frame, from_=-rot_range, to=rot_range, length=200, 
                                  command=lambda y: self.update_rotation(1, float(y)))
        self.ry_slider.set(0.0)
        self.ry_slider.grid(row=1, column=1, padx=5, pady=5)
        
        # Z rotation
        ttk.Label(rotation_frame, text="Z:").grid(row=2, column=0, padx=5, pady=5)
        self.rz_slider = ttk.Scale(rotation_frame, from_=-rot_range, to=rot_range, length=200, 
                                  command=lambda z: self.update_rotation(2, float(z)))
        self.rz_slider.set(0.0)
        self.rz_slider.grid(row=2, column=1, padx=5, pady=5)
        
        # Scale control
        scale_frame = ttk.LabelFrame(self.window, text="Scale")
        scale_frame.pack(padx=10, pady=5, fill="x")
        
        ttk.Label(scale_frame, text="Scale:").grid(row=0, column=0, padx=5, pady=5)
        self.scale_slider = ttk.Scale(scale_frame, from_=0.5, to=2.0, length=200, 
                                     command=self.update_scale)
        self.scale_slider.set(1.0)
        self.scale_slider.grid(row=0, column=1, padx=5, pady=5)
        
        # View control buttons
        view_frame = ttk.LabelFrame(self.window, text="View Controls")
        view_frame.pack(padx=10, pady=5, fill="x")
        
        # X, Y, Z view buttons
        self.x_view_button = ttk.Button(view_frame, text="X View", command=lambda: self.change_view("x"))
        self.x_view_button.grid(row=0, column=0, padx=5, pady=5)
        
        self.y_view_button = ttk.Button(view_frame, text="Y View", command=lambda: self.change_view("y"))
        self.y_view_button.grid(row=0, column=1, padx=5, pady=5)
        
        self.z_view_button = ttk.Button(view_frame, text="Z View", command=lambda: self.change_view("z"))
        self.z_view_button.grid(row=0, column=2, padx=5, pady=5)
        
        # Free view button
        self.free_view_button = ttk.Button(view_frame, text="Free View", command=lambda: self.change_view("free"))
        self.free_view_button.grid(row=0, column=3, padx=5, pady=5)
        
        # Apply button
        self.apply_button = ttk.Button(self.window, text="Apply Transformation", 
                                      command=self.apply_transformation)
        self.apply_button.pack(padx=10, pady=10)
        
        # Reset button
        self.reset_button = ttk.Button(self.window, text="Reset", 
                                      command=self.reset_transformation)
        self.reset_button.pack(padx=10, pady=5)

        # Add this line to create the status_label
        self.status_label = ttk.Label(self.window, text="Status: Ready")
        self.status_label.pack(padx=10, pady=5)

    def change_view(self, view_direction):
        """Change the viewpoint of the visualizer"""
        # Signal the visualizer to change view
        view_file = "view_direction.txt"
        with open(view_file, "w") as f:
            f.write(view_direction)
        
        self.status_label.config(text=f"Status: Changed view to {view_direction.upper()}")

    def start_visualization(self):
        # This runs in a separate process to avoid OpenGL context issues
        import subprocess
        import pickle
        
        # Save the point clouds to temporary files
        target_file = "target_vertices.npy"
        working_file = "working_vertices.npy"
        
        np.save(target_file, self.target_vertices)
        np.save(working_file, self.working_vertices)
        
        # Create a visualizer script
        vis_script = """
import open3d as o3d
import numpy as np
import time
import os

# Load the point clouds
target_vertices = np.load("target_vertices.npy")
working_vertices = np.load("working_vertices.npy")

# Create point clouds
target_cloud = o3d.geometry.PointCloud()
target_cloud.points = o3d.utility.Vector3dVector(target_vertices)

working_cloud = o3d.geometry.PointCloud()
working_cloud.points = o3d.utility.Vector3dVector(working_vertices)

# Downsample point clouds for efficiency (adjust voxel_size based on your data)
# voxel_size = 0.05  # Larger voxel_size reduces more points
# target_cloud = target_cloud.voxel_down_sample(voxel_size)
# working_cloud = working_cloud.voxel_down_sample(voxel_size)

# Set colors with transparency effect
transparency = 1  # 0.0 (fully transparent) to 1.0 (fully opaque)
target_color = [1.0, 0.0, 0.0]  # Red for target
working_color = [0.0, 0.0, 1.0]  # Blue for working
# Blend with white to simulate transparency
#target_color = [c * transparency + (1 - transparency) for c in target_color]
#working_color = [c * transparency + (1 - transparency) for c in working_color]

target_cloud.paint_uniform_color(target_color)
working_cloud.paint_uniform_color(working_color)

# Create coordinate frame/triad to show XYZ directions
coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=0.1, origin=[0, 0, 0]
)

# Create visualizer
vis = o3d.visualization.Visualizer()
vis.create_window("Point Cloud Alignment", width=1280, height=900)  # Smaller window for low-compute
vis.add_geometry(target_cloud)
vis.add_geometry(working_cloud)
vis.add_geometry(coordinate_frame)

# Optimize rendering options for low-compute
render_option = vis.get_render_option()
render_option.point_size = 1.5  # Small point size for faster rendering
render_option.background_color = np.array([0.9, 0.9, 0.9])  # Light gray background
render_option.show_coordinate_frame = False  # Disable extra coordinate frame for simplicity


# Function to set standard views
def set_view(view_direction, vis):
    view_control = vis.get_view_control()
    if view_direction == "x":
        # Look along X-axis
        view_control.set_front([1, 0, 0])
        view_control.set_up([0, 0, 1])
    elif view_direction == "y":
        # Look along Y-axis
        view_control.set_front([0, 1, 0])
        view_control.set_up([0, 0, 1])
    elif view_direction == "z":
        # Look along Z-axis
        view_control.set_front([0, 0, 1])
        view_control.set_up([0, 1, 0])
    elif view_direction == "free":
        # Set to a default free view (isometric-like)
        view_control.set_front([1, 1, 1])
        view_control.set_up([0, 0, 1])
    # Reset bounding box to make sure we see all objects
    view_control.set_zoom(0.8)

# Main loop
last_modified = os.path.getmtime("working_vertices.npy")
running = True

# Set initial view
set_view("free", vis)

while running:
    vis.poll_events()
    vis.update_renderer()
    
    # Check if working vertices file has been updated
    current_modified = os.path.getmtime("working_vertices.npy")
    if current_modified > last_modified:
        try:
            updated_vertices = np.load("working_vertices.npy")
            working_cloud.points = o3d.utility.Vector3dVector(updated_vertices)
            vis.update_geometry(working_cloud)
            last_modified = current_modified
        except Exception as e:
            print(f"Error updating: {e}")
    
    # Check for view direction changes
    view_file = "view_direction.txt"
    if os.path.exists(view_file):
        try:
            with open(view_file, 'r') as f:
                view_direction = f.read().strip()
            set_view(view_direction, vis)
            # Remove the file after processing
            os.remove(view_file)
        except Exception as e:
            print(f"Error changing view: {e}")
    
    # Check for exit signal
    if os.path.exists("exit_visualization.signal"):
        running = False
        break
    
    time.sleep(0.1)

vis.destroy_window()
os.remove("target_vertices.npy")
os.remove("working_vertices.npy")
if os.path.exists("view_direction.txt"):
    os.remove("view_direction.txt")
if os.path.exists("exit_visualization.signal"):
    os.remove("exit_visualization.signal")
"""
        
        # Write the script to a file
        with open("visualizer.py", "w") as f:
            f.write(vis_script)
        
        # Run the script in a separate process
        self.vis_process = subprocess.Popen(["python", "visualizer.py"])
        
        self.status_label.config(text="Status: Visualizer started")
    
    def update_translation(self, axis, value):
        self.translation[axis] = value
        self.update_transformation()
    
    def update_rotation(self, axis, value):
        # Convert degrees to radians
        self.rotation[axis] = np.radians(value)
        self.update_transformation()
    
    def update_scale(self, value):
        self.scale = float(value)
        self.update_transformation()
    
    def update_transformation(self):
        # Start with a copy of the original source vertices
        self.working_vertices = np.copy(self.source_vertices)
        
        # Get centroid for scaling
        centroid = np.mean(self.working_vertices, axis=0)
        
        # Apply scale
        self.working_vertices = (self.working_vertices - centroid) * self.scale + centroid
        
        # Create rotation matrix from Euler angles (XYZ order)
        R = self.get_rotation_matrix()
        
        # Apply rotation around centroid
        self.working_vertices = (self.working_vertices - centroid) @ R.T + centroid
        
        # Apply translation
        self.working_vertices += np.array(self.translation)
        
        # Update the working cloud for visualization
        self.working_cloud.points = o3d.utility.Vector3dVector(self.working_vertices)
        
        # Save to file for the external visualizer to pick up
        np.save("working_vertices.npy", self.working_vertices)
        
        #self.status_label.config(text=f"Status: Updated (T={self.translation}, R={np.degrees(self.rotation)}, S={self.scale})")
    
    def get_rotation_matrix(self):
        # Create rotation matrices for X, Y, and Z axes
        rx = np.array([
            [1, 0, 0],
            [0, np.cos(self.rotation[0]), -np.sin(self.rotation[0])],
            [0, np.sin(self.rotation[0]), np.cos(self.rotation[0])]
        ])
        
        ry = np.array([
            [np.cos(self.rotation[1]), 0, np.sin(self.rotation[1])],
            [0, 1, 0],
            [-np.sin(self.rotation[1]), 0, np.cos(self.rotation[1])]
        ])
        
        rz = np.array([
            [np.cos(self.rotation[2]), -np.sin(self.rotation[2]), 0],
            [np.sin(self.rotation[2]), np.cos(self.rotation[2]), 0],
            [0, 0, 1]
        ])
        
        # Combine the rotations (order: XYZ)
        return rz @ ry @ rx
    
    def reset_transformation(self):
        # Reset all transformation parameters
        self.translation = [0.0, 0.0, 0.0]
        self.rotation = [0.0, 0.0, 0.0]
        self.scale = 1.0
        
        # Reset sliders
        self.tx_slider.set(0.0)
        self.ty_slider.set(0.0)
        self.tz_slider.set(0.0)
        self.rx_slider.set(0.0)
        self.ry_slider.set(0.0)
        self.rz_slider.set(0.0)
        self.scale_slider.set(1.0)
        
        # Update the visualization
        self.working_vertices = np.copy(self.source_vertices)
        self.working_cloud.points = o3d.utility.Vector3dVector(self.working_vertices)
        np.save("working_vertices.npy", self.working_vertices)
        
        self.change_view("free")
        self.status_label.config(text="Status: Reset to original")
    
    def apply_transformation(self):
        # Create exit signal for visualizer
        if hasattr(self, 'vis_process'):
            # Signal the visualizer to exit
            with open("exit_visualization.signal", "w") as f:
                f.write("exit")
        
        # Close the window
        self.window.destroy()
    
    def on_closing(self):
        # Create exit signal for visualizer
        if hasattr(self, 'vis_process'):
            # Signal the visualizer to exit
            with open("exit_visualization.signal", "w") as f:
                f.write("exit")
        
        # Close the window
        self.window.destroy()
    
    def run(self):
        # Start the Tkinter main loop
        self.window.mainloop()
        
        # Return the final transformed vertices and parameters
        transformation = {
            'translation': self.translation,
            'rotation': self.rotation,
            'scale': self.scale
        }
        return self.working_vertices, transformation
   

#### post processing code 



import numpy as np
import time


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



def spatial_filter_correspondence_dense(smpl_vertices, aligned_input_vertices, scale_factor=50.0):
    """
    Establish correspondence between SMPL vertices and a much larger aligned input mesh
    using spatial filtering to reduce computational cost.
    
    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices (M >> N)
        scale_factor: Factor to divide the model height by to determine search radius
        
    Returns:
        correspondence: numpy array of shape (N,) where correspondence[i] gives the index in 
                       aligned_input_vertices that corresponds to smpl_vertices[i]
    """
    n_smpl_vertices = smpl_vertices.shape[0]
    n_input_vertices = aligned_input_vertices.shape[0]
    
    print(f"Finding correspondence between {n_smpl_vertices} SMPL vertices and {n_input_vertices} input vertices")
    start_time = time.time()
    
    # Calculate model height and search scale
    min_z = np.min(smpl_vertices[:, 2])
    max_z = np.max(smpl_vertices[:, 2])
    model_height = max_z - min_z
    search_scale = model_height / scale_factor
    
    print(f"Model height: {model_height:.4f}")
    print(f"Search scale: {search_scale:.4f}")
    
    # Initialize correspondence array
    correspondence = np.full(n_smpl_vertices, -1, dtype=np.int32)
    
    # Keep track of which input vertices have been assigned
    assigned_input_vertices = np.zeros(n_input_vertices, dtype=bool)
    
    # Count of SMPL vertices that had to expand their search radius
    expanded_search_count = 0
    
    # Process each SMPL vertex
    for i in range(n_smpl_vertices):
        if i % 100 == 0:  # Progress reporting
            elapsed = time.time() - start_time
            print(f"Processing vertex {i}/{n_smpl_vertices} ({i/n_smpl_vertices*100:.1f}%) - Elapsed time: {elapsed:.2f}s")
        
        # Get current SMPL vertex coordinates
        x, y, z = smpl_vertices[i]
        
        # Initial search scale
        current_scale = search_scale
        max_attempts = 5  # Maximum number of times to expand search radius
        attempts = 0
        found_match = False
        
        while not found_match and attempts < max_attempts:
            # Create bounding box for spatial filtering
            x_min, x_max = x - current_scale, x + current_scale
            y_min, y_max = y - current_scale, y + current_scale
            z_min, z_max = z - current_scale, z + current_scale
            
            # Find vertices within the bounding box that haven't been assigned yet
            within_box = (
                (aligned_input_vertices[:, 0] >= x_min) & 
                (aligned_input_vertices[:, 0] <= x_max) &
                (aligned_input_vertices[:, 1] >= y_min) & 
                (aligned_input_vertices[:, 1] <= y_max) &
                (aligned_input_vertices[:, 2] >= z_min) & 
                (aligned_input_vertices[:, 2] <= z_max) &
                ~assigned_input_vertices
            )
            
            # Get indices of vertices within the box
            candidate_indices = np.where(within_box)[0]
            
            if len(candidate_indices) > 0:
                # Calculate distances to all candidates
                candidate_vertices = aligned_input_vertices[candidate_indices]
                distances = np.linalg.norm(candidate_vertices - smpl_vertices[i], axis=1)
                
                # Find the closest
                min_idx = np.argmin(distances)
                closest_idx = candidate_indices[min_idx]
                
                # Assign correspondence and mark as used
                correspondence[i] = closest_idx
                assigned_input_vertices[closest_idx] = True
                found_match = True
            else:
                # No unassigned vertices in the box, increase search radius
                current_scale *= 1.5
                attempts += 1
                
                if attempts > 1:  # Only count as expanded if had to expand more than once
                    expanded_search_count += 1
        
        # If still no match found after max attempts, find the closest unassigned vertex globally
        if not found_match:
            print(f"Warning: No match found within expanded box for SMPL vertex {i}. Performing global search.")
            
            # Get all unassigned vertices
            unassigned_indices = np.where(~assigned_input_vertices)[0]
            
            if len(unassigned_indices) == 0:
                raise ValueError("No unassigned input vertices left!")
            
            # Calculate distances to all unassigned vertices
            unassigned_vertices = aligned_input_vertices[unassigned_indices]
            distances = np.linalg.norm(unassigned_vertices - smpl_vertices[i], axis=1)
            
            # Find the closest
            min_idx = np.argmin(distances)
            closest_idx = unassigned_indices[min_idx]
            
            # Assign correspondence and mark as used
            correspondence[i] = closest_idx
            assigned_input_vertices[closest_idx] = True
    
    # Report results
    elapsed_time = time.time() - start_time
    print(f"Correspondence completed in {elapsed_time:.2f} seconds")
    print(f"Vertices that required expanded search: {expanded_search_count}/{n_smpl_vertices} ({expanded_search_count/n_smpl_vertices*100:.1f}%)")
    
    # Verify the correspondence
    if np.any(correspondence == -1):
        print(f"WARNING: {np.sum(correspondence == -1)}/{n_smpl_vertices} SMPL vertices were not assigned!")
    
    if len(np.unique(correspondence)) != n_smpl_vertices:
        print(f"WARNING: Only {len(np.unique(correspondence))}/{n_smpl_vertices} unique input vertices were assigned!")
    
    return correspondence

def spatial_filter_correspondence_sparse(smpl_vertices, aligned_input_vertices, scale_factor=10.0):
    """
    Establish correspondence between SMPL vertices and a much larger aligned input mesh
    using spatial filtering. Assumes meshes are well-aligned.
    
    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices (M >> N)
        scale_factor: Factor to divide the model height by to determine search radius
        
    Returns:
        correspondence: numpy array of shape (N,) where correspondence[i] gives the index in 
                       aligned_input_vertices that corresponds to smpl_vertices[i]
    """
    n_smpl_vertices = smpl_vertices.shape[0]
    n_input_vertices = aligned_input_vertices.shape[0]
    
    print(f"Finding correspondence between {n_smpl_vertices} SMPL vertices and {n_input_vertices} input vertices")
    start_time = time.time()
    
    # Calculate model height and search scale
    model_height = np.max(smpl_vertices, axis=0) - np.min(smpl_vertices, axis=0)
    search_radius = np.max(model_height) / scale_factor
    
    print(f"Model dimensions: {model_height}")
    print(f"Search radius: {search_radius:.4f}")
    
    # Initialize correspondence array
    correspondence = np.full(n_smpl_vertices, -1, dtype=np.int32)
    
    # Process each SMPL vertex - simple local search
    for i in range(n_smpl_vertices):
        if i % 500 == 0:  # Progress reporting
            elapsed = time.time() - start_time
            print(f"Processing vertex {i}/{n_smpl_vertices} ({i/n_smpl_vertices*100:.1f}%) - Elapsed: {elapsed:.2f}s")
        
        # Current SMPL vertex
        smpl_vertex = smpl_vertices[i]
        
        # Find vertices within search radius
        distances = np.linalg.norm(aligned_input_vertices - smpl_vertex, axis=1)
        within_radius = distances <= search_radius
        
        if np.any(within_radius):
            # Find closest vertex within radius
            candidate_indices = np.where(within_radius)[0]
            candidate_distances = distances[candidate_indices]
            closest_idx = candidate_indices[np.argmin(candidate_distances)]
            correspondence[i] = closest_idx
        else:
            # If nothing within radius, just take the globally closest
            # This should rarely happen if meshes are well-aligned
            correspondence[i] = np.argmin(distances)
    
    # Report results
    elapsed_time = time.time() - start_time
    print(f"Correspondence completed in {elapsed_time:.2f} seconds")
    
    # Verify the correspondence
    unassigned_count = np.sum(correspondence == -1)
    if unassigned_count > 0:
        print(f"WARNING: {unassigned_count}/{n_smpl_vertices} SMPL vertices were not assigned!")
    else:
        print(f"✅ All {n_smpl_vertices} SMPL vertices successfully assigned")
    
    # Check for duplicate assignments (expected since M >> N)
    unique_assignments = len(np.unique(correspondence))
    print(f"Unique input vertices used: {unique_assignments}/{n_smpl_vertices} (duplicates are normal)")
    
    return correspondence


def evaluate_correspondence_quality(smpl_vertices, aligned_input_vertices, correspondence):
    """
    Evaluate the quality of the correspondence by measuring distances between corresponding vertices.
    
    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices
        correspondence: numpy array of shape (N,) giving the correspondence mapping
    
    Returns:
        distances: numpy array of distances between corresponding vertices
    """
    # For each SMPL vertex, find its corresponding aligned input vertex
    corresponding_vertices = aligned_input_vertices[correspondence]
    
    # Calculate distances between corresponding vertices
    distances = np.linalg.norm(smpl_vertices - corresponding_vertices, axis=1)
    
    # Print statistics
    print("\nCorrespondence Quality Metrics:")
    print(f"Mean distance: {np.mean(distances):.6f}")
    print(f"Median distance: {np.median(distances):.6f}")
    print(f"Min distance: {np.min(distances):.6f}")
    print(f"Max distance: {np.max(distances):.6f}")
    print(f"Standard deviation: {np.std(distances):.6f}")
    
    # Identify outliers (vertices with unusually large distances)
    threshold = np.mean(distances) + 2 * np.std(distances)
    outliers = np.where(distances > threshold)[0]
    print(f"Outliers (distance > mean + 2*std): {len(outliers)} vertices ({len(outliers)/len(distances)*100:.2f}%)")
    
    if len(outliers) > 0:
        print(f"Top 10 largest distances:")
        largest_indices = np.argsort(distances)[-10:][::-1]
        for idx in largest_indices:
            print(f"  SMPL vertex {idx}: distance = {distances[idx]:.6f}")
    
    return distances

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
    
    # Create a histogram of distances
    plt.figure(figsize=(10, 6))
    plt.hist(distances, bins=50, alpha=0.7, color='skyblue')
    plt.axvline(np.mean(distances), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {np.mean(distances):.4f}')
    plt.axvline(np.median(distances), color='green', linestyle='dashed', linewidth=2, label=f'Median: {np.median(distances):.4f}')
    plt.xlabel('Distance Between Corresponding Vertices')
    plt.ylabel('Frequency')
    plt.title('Distribution of Vertex Distances')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Save histogram
    histogram_path = output_path.replace('.png', '_histogram.png')
    plt.savefig(histogram_path, dpi=300, bbox_inches='tight')
    print(f"Histogram saved to {histogram_path}")
    
    if(verbose):
        plt.show()
     




import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.colors as mcolors

def visualize_sparse_to_dense_correspondence(smpl_vertices, aligned_input_vertices, correspondence, 
                                            m=10, shift_distance=1.5, 
                                            output_path="sparse_to_dense_correspondence.png",verbose=False):
    """
    Create a visualization of correspondence between a sparse point cloud (SMPL) and 
    a dense point cloud (aligned input), with color-coding for corresponding vertices.
    
    Args:
        smpl_vertices: Sparse point cloud as numpy array (N, 3) - SMPL vertices
        aligned_input_vertices: Dense point cloud as numpy array (M, 3) - aligned input vertices (M >> N)
        correspondence: numpy array of shape (N,) where correspondence[i] gives the index in 
                       aligned_input_vertices that corresponds to smpl_vertices[i]
        m: Number of corresponding points to highlight with lines
        shift_distance: Distance to separate the two point clouds
        output_path: Path to save the output image
    """
    # Ensure inputs are proper numpy arrays with correct shape
    smpl_vertices = np.asarray(smpl_vertices)
    aligned_input_vertices = np.asarray(aligned_input_vertices)
    correspondence = np.asarray(correspondence)
    
    # Check shapes and fix if needed
    if len(smpl_vertices.shape) != 2 or smpl_vertices.shape[1] != 3:
        print(f"Warning: Reshaping smpl_vertices from {smpl_vertices.shape}")
        smpl_vertices = np.reshape(smpl_vertices, (-1, 3))
        
    if len(aligned_input_vertices.shape) != 2 or aligned_input_vertices.shape[1] != 3:
        print(f"Warning: Reshaping aligned_input_vertices from {aligned_input_vertices.shape}")
        aligned_input_vertices = np.reshape(aligned_input_vertices, (-1, 3))
    
    print(f"Point cloud shapes: SMPL {smpl_vertices.shape}, Aligned Input {aligned_input_vertices.shape}")
    print(f"Correspondence shape: {correspondence.shape}")
    
    # Create a colormap for correspondence visualization
    n_smpl_vertices = len(smpl_vertices)
    n_input_vertices = len(aligned_input_vertices)
    
    # Create a distinct colormap for SMPL vertices
    smpl_colors = cm.rainbow(np.linspace(0, 1, n_smpl_vertices))
     
    
    # Also create a focused view of just the correspondence (without the unmatched points)
    create_focused_correspondence_view(
        smpl_vertices, 
        aligned_input_vertices, 
        correspondence, 
        smpl_colors,
        output_path=output_path.replace('.png', '_focused.png'),verbose=verbose
    )
    
    return output_path
def create_focused_correspondence_view(smpl_vertices, aligned_input_vertices, correspondence, 
                                       smpl_colors, output_path="focused_correspondence.png",verbose=False):
    """
    Create a focused view showing only the matched vertices from both point clouds.
    Separates the point clouds with proper spacing and maintains equal aspect ratio.
    """
    # Create figure with a single 3D subplot
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection="3d")
    
    # Get only the matched input vertices
    matched_input_indices = correspondence
    matched_input_vertices = aligned_input_vertices[matched_input_indices]
    
    # Determine the separation distance based on the x-range of combined point clouds
    all_vertices = np.vstack([smpl_vertices, matched_input_vertices])
    x_min, x_max = np.min(all_vertices[:, 0]), np.max(all_vertices[:, 0])
    x_range = x_max - x_min
    separation = x_range * 0.6  # 60% of the range for clear separation
    
    # Create copies to modify without affecting originals
    smpl_vertices_shifted = smpl_vertices.copy()
    matched_input_vertices_shifted = matched_input_vertices.copy()
    
    # Shift the point clouds apart in X direction
    smpl_vertices_shifted[:, 0] -= separation / 1.3
    matched_input_vertices_shifted[:, 0] += separation / 1.3
    
    # Plot SMPL vertices
    ax.scatter(
        smpl_vertices_shifted[:, 0], 
        smpl_vertices_shifted[:, 1], 
        smpl_vertices_shifted[:, 2], 
        c=smpl_colors,
        s=30,
        alpha=0.8,
        label='SMPL Vertices'
    )
    
    # Plot only the matched input vertices with corresponding colors
    ax.scatter(
        matched_input_vertices_shifted[:, 0], 
        matched_input_vertices_shifted[:, 1], 
        matched_input_vertices_shifted[:, 2], 
        c=smpl_colors,
        s=30,
        alpha=0.8,
           label='Matched Input Vertices'
    )
    
    # Set title and labels
    ax.set_title("Focused View of Matched Vertices Only", fontsize=14)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    
    # Set equal aspect ratio for all axes
    all_points = np.vstack([smpl_vertices_shifted, matched_input_vertices_shifted])
    x_mid = np.mean(all_points[:, 0])
    y_mid = np.mean(all_points[:, 1])
    z_mid = np.mean(all_points[:, 2])
    
    # Find the max range across all dimensions
    max_range = max([
        np.max(all_points[:, 0]) - np.min(all_points[:, 0]),
        np.max(all_points[:, 1]) - np.min(all_points[:, 1]),
        np.max(all_points[:, 2]) - np.min(all_points[:, 2])
    ]) / 2.0
    
    # Set limits with equal aspect ratio
    ax.set_xlim(x_mid - max_range, x_mid + max_range)
    ax.set_ylim(y_mid - max_range, y_mid + max_range)
    ax.set_zlim(z_mid - max_range, z_mid + max_range)
    
    # Force equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    
    # Add legend
    ax.legend(loc='upper right')
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Focused visualization saved to {output_path}")
    
    if(verbose):
        # Try to display
        try:
            plt.show()
        except Exception as e:
            print(f"Could not display interactive plot: {e}")
    
    return output_path



# Example usage in main function:
 

# Set the print precision for NumPy arrays
np.set_printoptions(precision=7)  # Set to 4 decimal places



# Method 1: Using NumPy (simplest, just vertices)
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



def save_joints_to_json(joints, output_path):
    """
    Save joint coordinates from a PyTorch tensor to a JSON file.
    
    Args:
        joints: PyTorch tensor of shape [22, 3] containing joint coordinates
        output_path: Path to save the JSON file
        
    Returns:
        None
    """
    import json
    import torch
    import numpy as np
    
    # Joint names mapping
    joint_names = {
        0: 'pelvis',
        1: 'left_hip',
        2: 'right_hip',
        3: 'spine1',
        4: 'left_knee',
        5: 'right_knee',
        6: 'spine2',
        7: 'left_ankle',
        8: 'right_ankle',
        9: 'spine3',
        10: 'left_foot',
        11: 'right_foot',
        12: 'neck',
        13: 'left_collar',
        14: 'right_collar',
        15: 'head',
        16: 'left_shoulder',
        17: 'right_shoulder',
        18: 'left_elbow',
        19: 'right_elbow',
        20: 'left_wrist',
        21: 'right_wrist',
    }
    
    # Make sure joints is detached from computational graph and on CPU
    if isinstance(joints, torch.Tensor):
        if joints.requires_grad:
            joints = joints.detach()
        if joints.is_cuda:
            joints = joints.cpu()
        joints = joints.numpy()
    
    # Create dictionary to store joints
    joints_dict = {}
    
    # Add each joint with its coordinates
    for idx, name in joint_names.items():
        if idx < len(joints):
            # Convert coordinates to list for JSON serialization
            coords = joints[idx].tolist()
            joints_dict[name] = coords
    
    # Write to JSON file
    with open(output_path, 'w') as f:
        json.dump(joints_dict, f, indent=2)
    
    print(f"Saved joint coordinates to {output_path}")



## segmentation file 
def map_smpl_indices_with_correspondence(smpl_json_path, output_json_path, correspondence_array):
    """
    Map SMPL indices to new indices using a correspondence array and save to a new JSON file.
    
    Args:
        smpl_json_path (str): Path to the original SMPL JSON file containing indices
        output_json_path (str): Path where the new JSON file will be saved
        correspondence_array (np.ndarray or list): Array containing the mapping from SMPL indices
                                                  to new indices
    
    Returns:
        dict: The mapped JSON data
    """
    import json
    import numpy as np
    import os
    
    # Load the SMPL JSON file
    try:
        with open(smpl_json_path, 'r') as f:
            smpl_data = json.load(f)
    except Exception as e:
        print(f"Error loading SMPL JSON file: {e}")
        return None
    
    # Convert correspondence_array to numpy array if it's not already
    if not isinstance(correspondence_array, np.ndarray):
        correspondence_array = np.array(correspondence_array)
    
    # Create a new dictionary to store the mapped data
    mapped_data = {}
    
    # Iterate through the SMPL data and replace indices
    for key, value in smpl_data.items():
        if isinstance(value, list):
            # If the value is a list of indices
            mapped_indices = []
            for idx in value:
                if isinstance(idx, int) and 0 <= idx < len(correspondence_array):
                    mapped_indices.append(int(correspondence_array[idx]))
                else:
                    # If it's not an index or out of bounds, keep it as is
                    mapped_indices.append(idx)
            mapped_data[key] = mapped_indices
        elif isinstance(value, int) and 0 <= value < len(correspondence_array):
            # If the value is a single index
            mapped_data[key] = int(correspondence_array[value])
        else:
            # For non-index values (strings, nested objects, etc.), keep them as is
            mapped_data[key] = value
    
    # Save the mapped data to the output JSON file
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        
        with open(output_json_path, 'w') as f:
            json.dump(mapped_data, f, indent=2)
        print(f"Successfully saved mapped data to {output_json_path}")
    except Exception as e:
        print(f"Error saving mapped JSON file: {e}")
    
    return mapped_data



def smpl_to_original(bm,optimized_params,smpl_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True):
        
        body_output = bm(**optimized_params)
        ## extracting and saving joints 
        num_joints = 22

        joints = body_output.Jtr[0, :num_joints]
        joints = joints.cpu().detach().numpy()


        ## Step 1. Saving optimized parameters
        torch.save(optimized_params, config.parameter_file)

        ## Step 2. Saving segmented correspondences 
         
        map_smpl_indices_with_correspondence(config.template_segmentation , config.segmentation, correspondence)  
        
        ## Step3. Saving registered vertices and smpl joints 
        #  
        save_vertices_numpy(smpl_vertices, config.smpl_vertices)
        save_joints_to_json(joints, config.joints_smpl_path)
        save_vertices_numpy(original_target_vertices, config.registered_vertices)

        # Step 4. Creating and saving original joints 
        
        
        
       


        ## mapping smpl to original joints 
        transformed_joints = apply_inverse_transformation(joints, transformation, transformation_UI)
        transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation,transformation_UI)
        transformed_smpl_vertices, transformed_joints = translate_to_match_centroid(transformed_smpl_vertices,transformed_joints, original_target_vertices)
    
        save_joints_to_json(transformed_joints, config.joints_original_path)
        
        visualize_two_point_clouds_plain(original_target_vertices, transformed_smpl_vertices,shift_distance=0,verbose=verbose, output_path=config.final_registration)

            



### merging utils_pose_correction with the utils_main 
import numpy as np
import torch

from utils_python.ik_engine import IK_Engine
from utils_python.body_model import BodyModel
from colour import Color
from torch import nn
 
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

##############################################################################
##############################################################################
from scipy.spatial.distance import directed_hausdorff
from scipy.spatial import cKDTree

#### error calculations 

def compute_point_wise_chamfer_normalized(array1,array2,correspondence):
    """
    Compute normalized point-wise Chamfer distance for SMPL vertices
    
    Args:
        config: Configuration object with paths to aligned_vertices and smpl_vertices
        
    Returns:
        np.ndarray: Normalized Chamfer distances (0-1) for each SMPL vertex
    """
    import numpy as np
    from scipy.spatial import cKDTree
    
    # Load vertices
    aligned_vertices = array1
    smpl_vertices = array2
    
    # Load correspondence and rearrange aligned vertices
     
    aligned_vertices = aligned_vertices[correspondence]
    
    # Build KDTree for aligned vertices
    tree_aligned = cKDTree(aligned_vertices)
    
    # For each SMPL vertex, find distance to nearest aligned vertex
    distances, _ = tree_aligned.query(smpl_vertices)
    
    # Normalize distances to 0-1 range
    min_dist = distances.min()
    max_dist = distances.max()
    
    if max_dist > min_dist:
        normalized_distances = (distances - min_dist) / (max_dist - min_dist)
    else:
        normalized_distances = np.zeros_like(distances)
    
    return normalized_distances      



def compute_hausdorff_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute Hausdorff distance between two point clouds
    """
    try:
        # Directed Hausdorff distances
        hd_a_to_b = directed_hausdorff(points_a, points_b)[0]
        hd_b_to_a = directed_hausdorff(points_b, points_a)[0]
        
        # Symmetric Hausdorff distance
        hausdorff_dist = max(hd_a_to_b, hd_b_to_a)
        
        return hausdorff_dist
    except:
        # Fallback to max Chamfer distance
        tree_a = cKDTree(points_a)
        tree_b = cKDTree(points_b)
        
        distances_a_to_b, _ = tree_b.query(points_a)
        distances_b_to_a, _ = tree_a.query(points_b)
        
        return max(np.max(distances_a_to_b), np.max(distances_b_to_a))

def compute_rms_error(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute Root Mean Square error between corresponding points
    Assumes point correspondence (same number of points in same order)
    """
    if len(points_a) != len(points_b):
        raise ValueError("Points must have correspondence for RMS computation")
    
    squared_distances = np.sum((points_a - points_b) ** 2, axis=1)
    rms_error = np.sqrt(np.mean(squared_distances))
    
    return rms_error

def compute_mae_error(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """
    Compute Mean Absolute Error between corresponding points
    """
    if len(points_a) != len(points_b):
        raise ValueError("Points must have correspondence for MAE computation")
    
    distances = np.linalg.norm(points_a - points_b, axis=1)
    mae_error = np.mean(distances)
    
    return mae_error

def compute_volume_error(input_vertices: np.ndarray, 
                        registered_vertices: np.ndarray, 
                        faces: np.ndarray) -> float:
    """
    Compute relative volume error between two meshes
    """
    try:
        if faces is None or len(faces) == 0:
            print("Warning: No faces provided for volume computation")
            return float('nan')
        
        # Validate vertex-face compatibility
        max_face_idx = faces.max()
        if max_face_idx >= len(input_vertices) or max_face_idx >= len(registered_vertices):
            print(f"Warning: Face indices ({max_face_idx}) exceed vertex count ({len(input_vertices)})")
            return float('nan')
        
        # Create meshes with validation
        input_mesh = trimesh.Trimesh(vertices=input_vertices, faces=faces, validate=True)
        registered_mesh = trimesh.Trimesh(vertices=registered_vertices, faces=faces, validate=True)
        
        # Check if meshes are watertight (required for volume computation)
        if not input_mesh.is_watertight or not registered_mesh.is_watertight:
            print("Warning: Meshes are not watertight, volume computation may be inaccurate")
            return float('nan')
        
        # Compute volumes
        vol_input = abs(input_mesh.volume)
        vol_registered = abs(registered_mesh.volume)
        
        # Check for valid volumes
        if vol_input <= 0 or vol_registered <= 0 or not np.isfinite(vol_input) or not np.isfinite(vol_registered):
            print(f"Warning: Invalid volumes - input: {vol_input}, registered: {vol_registered}")
            return float('nan')
        
        # Relative volume error
        volume_error = abs(vol_input - vol_registered) / vol_input
        
        return volume_error
        
    except Exception as e:
        print(f"Warning: Volume computation failed: {e}")
        return float('nan')



def create_error_path(filename):
    # Split filename and remove extension
    base_name = filename.split('.')[0]
    
    # Define base error folder
    base_error_folder = "/scratch/vchaurasia/bodies_data_error/"
    
    # Create full folder path
    folder_path = os.path.join(base_error_folder, base_name)
    
    # Create folder if it doesn't exist
    os.makedirs(folder_path, exist_ok=True)
    
    # Define error path
    error_path = os.path.join(folder_path, "v2v.txt")
    
    return error_path

# Debug mode and iteration settings
verbose = 0# Set to True for verbose output, False for silent
num_iterations = 3000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling = None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs

# specifiy the path of the input mesh 
 
def main_for_slrum(config):
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    #vertices = np.load(config.smpl_vertices)
    #visualize_point_cloud_plain(vertices) ## for presentation
    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')

    print("template prepared")
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh,original_faces, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

 
    

    ## correcting translation
    # body_params = optimize_body_parameters(aligned_input_vertices,
    #     body_params,
    #     bm,
    #     ['trans' ],
    #     num_iterations= 300  ,#config.iterations['first_stage'],
    #     learning_rate=0.1
    # )

    # ## establishing correspondence for rotation after pose estimation 
    # # # Generate mesh with optimized parameters
    # body_output = bm(**body_params)
    # optimized_mesh = trimesh.Trimesh(
    #     vertices=c2c(body_output.v[0]), 
    #     faces=faces, 
    #     vertex_colors=np.tile(colors['red'], (6890, 1))
    # )
    # smpl_vertices = optimized_mesh.vertices
   
    smpl_vertices = smpl_vertices0
     


    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    # aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # # Run the GUI and get the aligned vertices
    # aligned_input_vertices, transformation = aligner.run()

     
    # transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation)

 
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Create mesh projections for pose detection using media pipe ')
    print("################################") 
    projection_info = create_mesh_projections(
        transformed_mesh, 
        original_faces,
        output_dir= config.object_dir,
        resolution=1200, 
       add_calibration=True
    )
 
 
    # # Estimate pose using projection info
    
    
    smpl_landmarks = estimate_pose_from_point_cloud(config,
        aligned_input_vertices, 
        projection_info, 
       verbose=verbose
    )
    



    
    ### first optimzing pose  
    
    #### 5. Optimize smpl keyjoints  to landmarks detected in step 4
    print("################################")
    print('Step   5.  Optimize smpl keyjoints  to landmarks detected in step 4')
    print("################################") 
    # optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
    #     body_params, 
    #     bm, 
    #    [ 'root_orient','trans', 'pose_body'],#config.to_optimize['first_stage'], # 
    #     num_iterations= num_iterations,#config.iterations['first_stage'], 
    #     learning_rate=0.01
    # )
    

    optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
       body_params, 
        bm, 
       [  'root_orient'],#
        num_iterations= 500,#config.iterations['first_stage'], 
        learning_rate=0.01
    )
 
 
    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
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

        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,verbose=verbose)

    


    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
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
    
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    #smpl_vertices = optimized_mesh.vertices
  
    if(verbose):
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0, verbose=verbose)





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
    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=True)
                    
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
        output_path=config.error_file, verbose = verbose
    )









