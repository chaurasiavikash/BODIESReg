

import os 
import cv2
import numpy as np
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
import open3d as o3d
import tempfile
import sys
from dataclasses import dataclass
from typing import Optional
#BodyModel, c2c, colors, compute_loss, save_vertices_for_visualization, optimized_mesh_params, save_point_clouds, align_point_cloud

# Force garbage collection to free memory
gc.collect()

# GPU setup and memory monitoring
def setup_device(device_preference=None):
    """Configure device: CUDA > CPU, with optional MPS for M1/M2."""
    device_preference = (device_preference or os.getenv('FASTREG_DEVICE', 'auto')).lower()

    if device_preference == 'cpu':
        print("Using CPU device by FASTREG_DEVICE override")
        return torch.device('cpu')

    if device_preference == 'cuda':
        if torch.cuda.is_available():
            print(f"GPUs available: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            return torch.device('cuda')
        print("FASTREG_DEVICE=cuda requested but CUDA is unavailable. Falling back to CPU.")
        return torch.device('cpu')

    if device_preference == 'mps':
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.zeros(1, device='mps')
                print("Using Metal Performance Shaders (MPS) by FASTREG_DEVICE override")
                return torch.device('mps')
            except Exception as e:
                print(f"MPS failed ({e}), falling back to CPU")
                return torch.device('cpu')
        print("FASTREG_DEVICE=mps requested but MPS is unavailable. Falling back to CPU.")
        return torch.device('cpu')

    if torch.cuda.is_available():
        print(f"GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        return torch.device('cuda')

    # MPS is experimental—users must explicitly enable via environment variable
    if os.getenv('FASTREG_USE_MPS') == '1':
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                test_tensor = torch.zeros(1, device='mps')
                print("Using Metal Performance Shaders (MPS) for macOS M1/M2 (experimental)")
                return torch.device('mps')
            except Exception as e:
                print(f"MPS failed ({e}), falling back to CPU")
                return torch.device('cpu')

    print("Using CPU device. (Set FASTREG_USE_MPS=1 to try experimental MPS on M1/M2)")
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


def _env_int(name, default):
    value = os.getenv(name)
    if value in (None, ''):
        return default
    return int(value)


def _env_float(name, default):
    value = os.getenv(name)
    if value in (None, ''):
        return default
    return float(value)


@dataclass
class RuntimeConfig:
    device: torch.device
    chamfer_direction: str
    chamfer_scan_to_smpl_weight: float
    chamfer_chunk_size: int
    downsampling: Optional[int]
    thread_mode: str
    final_bidirectional_fraction: float = 0.0
    final_scan_to_smpl_weight: float = 0.1


def make_runtime_config(device=None):
    device = torch.device(device or comp_device)
    device_type = device.type
    thread_mode = os.getenv('FASTREG_THREAD_MODE')
    if thread_mode is None:
        thread_mode = 'balanced' if device_type == 'cuda' else 'safe'
    thread_mode = thread_mode.lower()

    default_direction = 'bidirectional' if device_type == 'cuda' else 'smpl_to_scan'
    chamfer_direction = os.getenv('FASTREG_CHAMFER_DIRECTION', default_direction).lower()

    default_weight = 1.0 if chamfer_direction == 'bidirectional' else 0.0
    chamfer_scan_to_smpl_weight = _env_float('FASTREG_CHAMFER_SCAN_TO_SMPL_WEIGHT', default_weight)

    default_chunk_size = 2048 if device_type == 'cuda' else 512
    chamfer_chunk_size = _env_int('FASTREG_CHAMFER_CHUNK_SIZE', default_chunk_size)

    default_downsampling = 20000 if device_type == 'cuda' else 10000
    downsampling_value = os.getenv('FASTREG_DOWNSAMPLING')
    if downsampling_value is None:
        downsampling = default_downsampling
    elif downsampling_value.lower() in ('none', '0', ''):
        downsampling = None
    else:
        downsampling = int(downsampling_value)

    return RuntimeConfig(
        device=device,
        chamfer_direction=chamfer_direction,
        chamfer_scan_to_smpl_weight=chamfer_scan_to_smpl_weight,
        chamfer_chunk_size=chamfer_chunk_size,
        downsampling=downsampling,
        thread_mode=thread_mode,
        final_bidirectional_fraction=_env_float('FASTREG_FINAL_BIDIR_FRACTION', 0.0),
        final_scan_to_smpl_weight=_env_float('FASTREG_FINAL_SCAN_TO_SMPL_WEIGHT', 0.1),
    )


def apply_runtime_thread_settings(runtime_config):
    thread_mode = runtime_config.thread_mode
    if thread_mode == 'safe':
        thread_count = 1
    elif thread_mode == 'balanced':
        thread_count = min(4, os.cpu_count() or 1)
    elif thread_mode == 'max':
        thread_count = os.cpu_count() or 1
    else:
        raise ValueError(f"Unknown FASTREG_THREAD_MODE: {thread_mode}")

    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(max(1, min(2, thread_count)))
    except RuntimeError:
        pass
    return thread_count


def print_runtime_config(runtime_config):
    print("Runtime profile:")
    print(f"  device: {runtime_config.device}")
    print(f"  thread_mode: {runtime_config.thread_mode}")
    print(f"  chamfer_direction: {runtime_config.chamfer_direction}")
    print(f"  chamfer_scan_to_smpl_weight: {runtime_config.chamfer_scan_to_smpl_weight}")
    print(f"  chamfer_chunk_size: {runtime_config.chamfer_chunk_size}")
    print(f"  downsampling: {runtime_config.downsampling}")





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


def make_o3d_triangle_mesh(vertices, faces=None, vertex_color=None):
    """Create an Open3D triangle mesh from numpy or torch vertices."""
    mesh = o3d.geometry.TriangleMesh()
    vertices = np.asarray(c2c(vertices), dtype=np.float64)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)

    if faces is not None:
        faces = np.asarray(c2c(faces), dtype=np.int32)
        if faces.size:
            mesh.triangles = o3d.utility.Vector3iVector(faces)

    if vertex_color is not None:
        color = np.asarray(vertex_color, dtype=np.float64)
        if color.ndim == 1:
            color = np.tile(color, (len(vertices), 1))
        mesh.vertex_colors = o3d.utility.Vector3dVector(color[:, :3])

    if len(mesh.triangles) > 0:
        mesh.compute_vertex_normals()

    return mesh


def load_mesh_open3d(path):
    """Load a mesh with Open3D and return mesh, vertices, and faces arrays."""
    mesh = o3d.io.read_triangle_mesh(path, enable_post_processing=False)
    if mesh.is_empty():
        raise ValueError(f"Open3D could not load mesh: {path}")

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    return mesh, vertices, faces


def open3d_mesh_vertices(mesh):
    return np.asarray(mesh.vertices, dtype=np.float32)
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
        'pose_body': 1.0,   # Heavily penalize body pose changes
        'pose_hand': 1.0,    # Moderately penalize hand pose changes
        'betas': 1.0,        # Normal penalty for shape parameters
        'trans': 1,        # Low penalty for translation
        'root_orient': 1,  # Low-moderate penalty for root orientation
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

print_gpu_memory()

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


def _load_betas(amass_betas, num_betas, device):
    """
    Load betas from AMASS data, zero-padding or truncating to match num_betas.
    AMASS typically stores 16 betas; SMPLX models may expect up to 300.
    """
    amass_betas = np.array(amass_betas)
    n_avail = len(amass_betas)
    padded = np.zeros(num_betas, dtype=np.float32)
    padded[:min(n_avail, num_betas)] = amass_betas[:min(n_avail, num_betas)]
    return torch.Tensor(padded).unsqueeze(0).to(device)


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
    
    # Create the mesh with Open3D to avoid mixing native mesh backends.
    body_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['grey'])
    
    # Extract vertices
    vertices = open3d_mesh_vertices(body_mesh)
    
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
    
    # Create the mesh with Open3D to avoid mixing native mesh backends.
    body_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['grey'])
    
    # Extract vertices
    vertices = open3d_mesh_vertices(body_mesh)
    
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
    
    # Create the updated mesh with Open3D to avoid mixing native mesh backends.
    updated_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['grey'])
    
    # Extract vertices
    updated_vertices = open3d_mesh_vertices(updated_mesh)
    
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
    smpl_vertices = open3d_mesh_vertices(rotated_mesh)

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
    
    # Create the mesh with Open3D to avoid mixing native mesh backends.
    body_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['grey'])
    

    # Generate body with current parameters
    body_output = bm(**body_params)
    
    # Extract the joint positions
    num_joints = 22
    new_joints = c2c(body_output.Jtr[0])[:num_joints]
    print("new joints", new_joints)
    # Extract vertices
    smpl_vertices = open3d_mesh_vertices(body_mesh)
     
    return smpl_vertices, body_params 


def _chunk_min_distances(source_vertices, target_vertices, chunk_size=1024):
    """Return nearest-neighbor distances without allocating the full pairwise matrix."""
    if len(source_vertices) == 0 or len(target_vertices) == 0:
        return torch.empty(0, dtype=source_vertices.dtype, device=source_vertices.device)

    mins = []
    for start in range(0, len(source_vertices), chunk_size):
        source_chunk = source_vertices[start:start + chunk_size]
        chunk_min = None
        for target_start in range(0, len(target_vertices), chunk_size):
            target_chunk = target_vertices[target_start:target_start + chunk_size]
            distances = torch.cdist(source_chunk, target_chunk)
            target_min = torch.min(distances, dim=1)[0]
            chunk_min = target_min if chunk_min is None else torch.minimum(chunk_min, target_min)
        mins.append(chunk_min)
    return torch.cat(mins, dim=0)


def _directed_chamfer_distance(source_vertices, target_vertices, chunk_size=1024):
    min_source_to_target = _chunk_min_distances(source_vertices, target_vertices, chunk_size)
    return torch.mean(min_source_to_target)


def _chunked_chamfer_distance(
    smpl_vertices,
    input_vertices,
    chunk_size=1024,
    direction='bidirectional',
    scan_to_smpl_weight=1.0,
):
    direction = direction.lower()
    if direction not in ('bidirectional', 'smpl_to_scan', 'scan_to_smpl'):
        raise ValueError(f"Unknown chamfer direction: {direction}")

    smpl_to_scan = _directed_chamfer_distance(smpl_vertices, input_vertices, chunk_size)
    if direction == 'smpl_to_scan':
        return smpl_to_scan

    scan_to_smpl = _directed_chamfer_distance(input_vertices, smpl_vertices, chunk_size)
    if direction == 'scan_to_smpl':
        return scan_to_smpl

    return smpl_to_scan + scan_to_smpl_weight * scan_to_smpl


def chamfer_distance(
    smpl_vertices,
    input_vertices,
    register="full",
    correspondences=None,
    chunk_size=1024,
    direction='bidirectional',
    scan_to_smpl_weight=1.0,
):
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
        return _chunked_chamfer_distance(
            smpl_vertices,
            input_vertices,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )
    
    # With correspondences, process each group separately
    total_loss = torch.tensor(0.0, dtype=smpl_vertices.dtype, device=smpl_vertices.device)
    correspondence_count = 0
    
    # Keep track of which vertices have been assigned correspondence
    input_used_indices = set()
    smpl_used_indices = set()
    
    # Process each correspondence group
    for i, (input_indices, smpl_indices) in enumerate(correspondences):
        # Convert to tensors if they're lists
        input_indices = torch.tensor(input_indices, dtype=torch.long, device=input_vertices.device)
        smpl_indices = torch.tensor(smpl_indices, dtype=torch.long, device=smpl_vertices.device)
        
        # Get the corresponding vertices from each cloud
        input_correspondence = input_vertices[input_indices]
        smpl_correspondence = smpl_vertices[smpl_indices]
        
        # Track used indices
        input_used_indices.update(input_indices.tolist())
        smpl_used_indices.update(smpl_indices.tolist())
        
        group_loss = _chunked_chamfer_distance(
            smpl_correspondence,
            input_correspondence,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )
        total_loss += group_loss
        correspondence_count += 1
    
    ## if register is not full then we return loss only from the correspondence indices 
    if register!="full":
        if correspondence_count == 0:
            return total_loss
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
        
        remaining_loss = _chunked_chamfer_distance(
            remaining_smpl,
            remaining_input,
            chunk_size,
            direction,
            scan_to_smpl_weight,
        )
        total_loss += remaining_loss
        correspondence_count += 1
        
    # Return average loss
    return total_loss / correspondence_count


def optimize_body_parameters(input_vertices, body_params, bm, params_to_optimize, segmentation_indices=None, register="full", correspondences=None,
                           num_iterations=3000, learning_rate=0.01, param_weights=None,
                           runtime_config=None, chamfer_direction=None,
                           chamfer_scan_to_smpl_weight=None, chamfer_chunk_size=None):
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
        runtime_config: RuntimeConfig with hardware-aware Chamfer defaults
        chamfer_direction: Override for 'bidirectional', 'smpl_to_scan', or 'scan_to_smpl'
        chamfer_scan_to_smpl_weight: Weight for the scan-to-SMPL term in bidirectional mode
        chamfer_chunk_size: Chunk size for differentiable pairwise distance blocks
    
    Returns:
        optimized_params: Dictionary of optimized parameters
    """
    import time
    import torch
    import torch.optim as optim
    
    # Start timing
    start_time = time.time()
    if runtime_config is None:
        runtime_config = make_runtime_config(comp_device)
    active_chamfer_direction = chamfer_direction or runtime_config.chamfer_direction
    active_scan_to_smpl_weight = (
        runtime_config.chamfer_scan_to_smpl_weight
        if chamfer_scan_to_smpl_weight is None
        else chamfer_scan_to_smpl_weight
    )
    active_chunk_size = chamfer_chunk_size or runtime_config.chamfer_chunk_size
    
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
    print("Chamfer settings:")
    print(f"  direction: {active_chamfer_direction}")
    print(f"  scan_to_smpl_weight: {active_scan_to_smpl_weight}")
    print(f"  chunk_size: {active_chunk_size}")
    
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
        
        iteration_chamfer_direction = active_chamfer_direction
        iteration_scan_to_smpl_weight = active_scan_to_smpl_weight
        if (
            runtime_config.final_bidirectional_fraction > 0
            and active_chamfer_direction == 'smpl_to_scan'
            and iteration >= int(num_iterations * (1.0 - runtime_config.final_bidirectional_fraction))
        ):
            iteration_chamfer_direction = 'bidirectional'
            iteration_scan_to_smpl_weight = runtime_config.final_scan_to_smpl_weight

        # Compute the base loss (chamfer distance between model and target vertices)
        base_loss = chamfer_distance(
            model_vertices[segmentation_indices],
            input_vertices,
            register,
            correspondences,
            chunk_size=active_chunk_size,
            direction=iteration_chamfer_direction,
            scan_to_smpl_weight=iteration_scan_to_smpl_weight,
        )
        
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
        reg_loss_weight = 0   # for no pose aware initialization
        #reg_loss_weight = 0.001   # for pose aware initialization
        loss = base_loss + reg_loss * reg_loss_weight  # Scale regularization to be comparable to base loss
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

def optimize_body_parameters_decaying(
    input_vertices, body_params, bm, params_to_optimize,
    segmentation_indices=None, register="full", correspondences=None,
    num_iterations=3000, learning_rate=0.02,
    num_stages=5,
    param_weight_bases=None,
    data_weight_base=800.0,
    verbose=True,
    runtime_config=None,
    chamfer_direction=None,
    chamfer_scan_to_smpl_weight=None,
    chamfer_chunk_size=None,
):
    """
    Optimize SMPL parameters to fit a point cloud using the RVH/Bhatnagar
    decaying weight schedule.

    Weight schedule (matches fit_SMPLH.py in
    https://github.com/bharat-b7/RVH_Mesh_Registration):

        w_data(stage)  = data_weight_base
        w_param(stage) = param_weight_bases[param] / (1 + stage)

    where 'stage' is an integer in [0, num_stages-1]. The schedule advances
    every (num_iterations / num_stages) inner Adam steps.

    Reference base values (from RVH fit_SMPLH.py get_loss_weights):
        data (s2m + m2s):  ~ 400 * (1+it) + 400 / (1+it)  ~  800 at it=0
        betas:             10.0 / (1+it)
        pose_pr (body):    1e-5 / (1+it)
        joints (pose_obj): 100 / (1+it)

    Args:
        input_vertices: target vertices, numpy array or torch tensor
        body_params: dict of initial SMPL parameters (pose_body, betas, trans, ...)
        bm: SMPL/SMPL-H body model instance
        params_to_optimize: list of parameter names to optimize
        segmentation_indices: vertex indices to use, or None for all
        register: 'full' or 'partial', passed to chamfer_distance
        correspondences: optional pre-computed correspondences
        num_iterations: total number of Adam steps (default 3000)
        learning_rate: Adam learning rate (RVH uses 0.02)
        num_stages: number of weight-decay stages (RVH uses 5)
        param_weight_bases: dict of base weights per parameter.
            Defaults to RVH-style values:
                {'betas': 10.0, 'pose_body': 1e-5, 'pose_hand': 1e-5}
            Anything not in the dict gets base = 1.0.
        data_weight_base: weight on the Chamfer data term (default 800,
            matching the sum of s2m and m2s in RVH at stage 0)
        verbose: print progress

    Returns:
        optimized_params: dict of optimized SMPL parameters
    """
    import time
    import torch
    import torch.optim as optim

    start_time = time.time()
    if runtime_config is None:
        runtime_config = make_runtime_config(comp_device)
    active_chamfer_direction = chamfer_direction or runtime_config.chamfer_direction
    active_scan_to_smpl_weight = (
        runtime_config.chamfer_scan_to_smpl_weight
        if chamfer_scan_to_smpl_weight is None
        else chamfer_scan_to_smpl_weight
    )
    active_chunk_size = chamfer_chunk_size or runtime_config.chamfer_chunk_size

    # ----- default parameter-base weights (RVH values) ------------------------
    rvh_defaults = {
        'betas':     10.0,
        'pose_body': 1.0e-5,
        'pose_hand': 1.0e-5,
        'root_orient': 0.0,   # global orientation is not regularized in RVH
        'trans':       0.0,   # translation is not regularized in RVH
    }
    if param_weight_bases is None:
        param_weight_bases = {}
    # fill in missing parameters with RVH defaults, else 1.0
    for p in params_to_optimize:
        if p not in param_weight_bases:
            param_weight_bases[p] = rvh_defaults.get(p, 1.0)

    if verbose:
        print("RVH-style decaying weights (base values, will divide by 1+stage):")
        print(f"  data: {data_weight_base}")
        for p in params_to_optimize:
            print(f"  {p}: {param_weight_bases[p]}")
        print(f"  num_stages: {num_stages}, steps per stage: {num_iterations // num_stages}")
        print("Chamfer settings:")
        print(f"  direction: {active_chamfer_direction}")
        print(f"  scan_to_smpl_weight: {active_scan_to_smpl_weight}")
        print(f"  chunk_size: {active_chunk_size}")

    # ----- segmentation indices ----------------------------------------------
    if segmentation_indices is None:
        body_output = bm(**body_params)
        model_vertices = body_output.v[0]
        segmentation_indices = np.array(range(len(model_vertices)))

    # ----- input vertices to tensor ------------------------------------------
    if not isinstance(input_vertices, torch.Tensor):
        input_vertices = torch.tensor(input_vertices, dtype=torch.float32, device=comp_device)

    # ----- working copy of parameters ----------------------------------------
    params_copy = {k: v.clone() for k, v in body_params.items()}

    # store initial values for the deviation-from-initial regularizer
    initial_params = {p: params_copy[p].clone().detach()
                      for p in params_to_optimize if p in params_copy}

    # ----- attach gradients ---------------------------------------------------
    parameters, param_names = [], []
    for p in params_to_optimize:
        if p in params_copy:
            t = params_copy[p].clone().detach().requires_grad_(True)
            params_copy[p] = t
            parameters.append(t)
            param_names.append(p)
        else:
            print(f"Warning: parameter '{p}' not in body_params")

    optimizer = optim.Adam(parameters, lr=learning_rate)

    # ----- stage scheduler ---------------------------------------------------
    steps_per_stage = max(1, num_iterations // num_stages)

    def current_stage(iteration):
        # clamp so we don't overshoot num_stages-1
        return min(iteration // steps_per_stage, num_stages - 1)

    # ----- optimization loop --------------------------------------------------
    losses = []
    prev_stage = -1

    for iteration in range(num_iterations):
        stage = current_stage(iteration)

        if stage != prev_stage and verbose:
            print(f"\n--- Stage {stage} starting at iteration {iteration} ---")
            print(f"  data weight: {data_weight_base:.4g}")
            for p in param_names:
                w = param_weight_bases[p] / (1.0 + stage)
                print(f"  {p} weight: {w:.4g}")
            prev_stage = stage

        optimizer.zero_grad()

        # refresh params_copy with current optimised tensors
        for p, t in zip(param_names, parameters):
            params_copy[p] = t

        body_output = bm(**params_copy)
        model_vertices = body_output.v[0]

        iteration_chamfer_direction = active_chamfer_direction
        iteration_scan_to_smpl_weight = active_scan_to_smpl_weight
        if (
            runtime_config.final_bidirectional_fraction > 0
            and active_chamfer_direction == 'smpl_to_scan'
            and iteration >= int(num_iterations * (1.0 - runtime_config.final_bidirectional_fraction))
        ):
            iteration_chamfer_direction = 'bidirectional'
            iteration_scan_to_smpl_weight = runtime_config.final_scan_to_smpl_weight

        # data term
        data_loss = chamfer_distance(
            model_vertices[segmentation_indices],
            input_vertices,
            register,
            correspondences,
            chunk_size=active_chunk_size,
            direction=iteration_chamfer_direction,
            scan_to_smpl_weight=iteration_scan_to_smpl_weight,
        )

        # parameter regularization, weighted per parameter and per stage
        reg_total = torch.tensor(0.0, device=data_loss.device)
        for p, t in zip(param_names, parameters):
            if p not in initial_params:
                continue
            w_p = param_weight_bases[p] / (1.0 + stage)
            if w_p == 0.0:
                continue
            # deviation-from-initial in L2; switch to t.pow(2).sum() if you
            # want pure quadratic prior toward zero (closer to RVH's betas term)
            #reg_total = reg_total + w_p * torch.norm(t - initial_params[p]) ** 2
            if p == 'betas':
                reg_total = reg_total + w_p * (t ** 2).mean()
            else:
                reg_total = reg_total + w_p * torch.norm(t - initial_params[p]) ** 2


        loss = data_weight_base * data_loss + reg_total
        losses.append(loss.item())

        if verbose and iteration % 100 == 0:
            print(f"Iter {iteration:4d} | stage {stage} | "
                  f"data {data_weight_base * data_loss.item():.4f} | "
                  f"reg {reg_total.item():.6f} | total {loss.item():.4f}")

        loss.backward()
        optimizer.step()

    if verbose:
        print(f"\nOptimization completed in {time.time() - start_time:.2f} s")

    # ----- build return dict --------------------------------------------------
    optimized_params = {k: v.clone() for k, v in body_params.items()}
    for p, t in zip(param_names, parameters):
        optimized_params[p] = t.detach()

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
# def downsample_original_vertices(transformed_mesh, config, input_count, target_count):
#     # Step 1: Downsample if needed
#     if input_count > target_count:
#         try:
#             # Legacy decimation code removed from the active path.
#             ms = None
            
#             # CHANGE: Create a mesh from Open3D data
#             if hasattr(transformed_mesh, 'vertices'):  # It's an Open3D mesh
#                 vertices = np.asarray(transformed_mesh.vertices)
#                 faces = np.asarray(transformed_mesh.triangles)
#             else:  # It's a numpy array of vertices
#                 vertices = transformed_mesh
#                 # Load original mesh to get faces
#                 original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
#                 faces = np.asarray(original_mesh.triangles)
            
#             # Create mesh from vertices and faces
#             m = None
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
#             print(f"After decimation: {len(decimated_vertices)} vertices")
            
#         except Exception as e:
#             print(f"Decimation failed: {e}")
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

def load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices, target_count=10000):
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
  
    from scipy.spatial import ConvexHull
    
    print(f"Loading mesh file: {config.obj_file}")
    


    # Get file extension to determine file type
    extension = config.obj_file.split('.')[-1].lower()  # Convert to lowercase for consistency
    
    
    # Load the mesh based on file extension
    if extension in ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']:
        # Open3D supports these formats natively

         
        original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
        input_vertices = np.asarray(original_mesh.vertices)
        faces = np.asarray(original_mesh.triangles)
        original_vertices = input_vertices.copy()  # Save original vertices
        

        input_count = len(input_vertices)
        target_count = target_count or 10000
    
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
    
    matched_vertices =input_vertices

    matched_vertices = downsample_original_vertices(matched_vertices,config,input_count,target_count)
    
    # Step 2: Apply downsample to SMPL vertices
    print("Applying downsample to SMPL vertices...")
     
    # Step 3: Alignment and get transformation parameters
    ## centroid correction for downsampled vertices
     
    ## align vertices to SMPL orientation
   

    aligned_vertices, transform_params = align_and_get_transform(matched_vertices, smpl_vertices)
    

    #aligned_vertices = aligned_vertices - np.mean(aligned_vertices,axis=0) + np.mean(input_vertices,axis=0)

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
    transformed_vertices = mass_scaled + 1*target_centroid
     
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
     
    ## move aligned_vertices to transformed mesh vertices so that the key point detection from the mesh matches with the aligned vertices
    aligned_vertices = downsample_original_vertices(transformed_mesh,config,input_count,target_count)


    print()
    return aligned_vertices, original_vertices, original_colors,transformed_mesh, faces, transform_params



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
    0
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
def apply_transformation_to_mesh_UI(config,mesh, transformation,target_count=10000):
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
    
    num_original_vertices = len(transformed_vertices)   ## number of vertices in the original mesh
         
    aligned_vertices = downsample_original_vertices(
        transformed_mesh, config, num_original_vertices, target_count
    )
    ## derive aligned vertices from transformed_mesh 


    return transformed_mesh, aligned_vertices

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

def load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices, target_count=10000):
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
    target_count = target_count or 10000  ## we register against downsampled version first for a faster optimization. So instead of working with the 1 million vertices, we will work with a smaller set for the alignment and transformation calculation. After we get the transformation parameters, we will apply it to the original high resolution mesh and then downsample it to get the final aligned vertices.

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


def apply_full_transformation(vertices, transform_params, smpl_vertices):
    """
    Apply all transformations in sequence to vertices.
    """
    # Extract parameters
    source_centroid = transform_params['source_centroid']
    rotation_matrix1 = transform_params['rotation_matrix1']
    rotation_matrix2 = transform_params['rotation_matrix2'] 
    rotation_matrix3 = transform_params['rotation_matrix3']
    scale_factor = transform_params['scale_factor']
    mass_scale_factor = transform_params['mass_scale_factor']
    target_centroid = np.mean(smpl_vertices, axis=0)
    
    # Sequential transformations
    # 1. Center
    centered = vertices - source_centroid
    
    # 2. Apply rotations
    rotated = centered @ rotation_matrix1.T @ rotation_matrix2.T @ rotation_matrix3.T
    
    # 3. Apply original scaling
    scaled = rotated * scale_factor
    
    # 4. Apply translation based on alignment method
    if 'minmax_translation' in transform_params:
        intermediate = scaled + transform_params['minmax_translation']
    elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
        intermediate = scaled + transform_params['min_values_offset']
    else:
        if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
            offset_vector = transform_params['alignment_offset'] * transform_params['central_axis']
            intermediate = scaled + offset_vector + transform_params['target_centroid']
        else:
            intermediate = scaled + transform_params['target_centroid']
    
    # 5. Apply additional translations if any
    if 'translations' in transform_params and transform_params['translations']:
        for translation in transform_params['translations']:
            intermediate += translation['vector']
    
    # 6. Apply mass-preserving scaling
    intermediate_centroid = np.mean(intermediate, axis=0)
    mass_centered = intermediate - intermediate_centroid
    final_vertices = mass_centered * mass_scale_factor + target_centroid
    
    return final_vertices


def copy_mesh_properties(source_mesh, target_mesh, original_colors):
    """
    Copy texture and color information from source to target mesh.
    """
    # Copy texture information if available
    if hasattr(source_mesh, 'triangle_uvs') and len(source_mesh.triangle_uvs) > 0:
        target_mesh.triangle_uvs = source_mesh.triangle_uvs
    if hasattr(source_mesh, 'triangle_material_ids') and len(source_mesh.triangle_material_ids) > 0:
        target_mesh.triangle_material_ids = source_mesh.triangle_material_ids
    if hasattr(source_mesh, 'textures') and len(source_mesh.textures) > 0:
        target_mesh.textures = source_mesh.textures
    
    # Handle colors
    if original_colors is not None:
        target_mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
    else:
        target_mesh.paint_uniform_color([0.5, 0.5, 0.5])
    
    # Compute normals
    target_mesh.compute_vertex_normals()


def downsample_original_vertices(input_data, config, input_count, target_count):
    """
    Updated downsample function that handles both vertices and meshes efficiently.
    """
    if input_count <= target_count:
        if hasattr(input_data, 'vertices'):
            return np.asarray(input_data.vertices)
        else:
            return input_data.copy()
    
    if hasattr(input_data, 'vertices'):
        mesh = o3d.geometry.TriangleMesh(input_data)
        if len(mesh.triangles) > 0:
            target_triangles = max(target_count * 2, 4)
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_duplicated_vertices()
            mesh.remove_non_manifold_edges()
            vertices = np.asarray(mesh.vertices)
        else:
            vertices = np.asarray(mesh.vertices)
    else:
        vertices = np.asarray(input_data)

    if len(vertices) > target_count:
        indices = np.linspace(0, len(vertices) - 1, target_count, dtype=int)
        vertices = vertices[indices]
    elif len(vertices) < target_count and len(vertices) > 0:
        to_add = target_count - len(vertices)
        indices = np.random.choice(len(vertices), to_add, replace=True)
        noise = np.random.normal(0, 0.001, (to_add, 3))
        vertices = np.vstack([vertices, vertices[indices] + noise])

    print(f"Open3D downsampling: {len(vertices)} vertices")
    return vertices



def align_to_canonical_orientation(source_points):
    """
    Align point cloud to canonical orientation where:
    - Z-axis: dominant direction (height/length)
    - Y-axis: secondary direction (width/depth)  
    - X-axis: tertiary direction (front direction)
    
    Args:
        source_points: Source point cloud vertices to align
        
    Returns:
        aligned_points: Aligned source points
        transform_params: Dictionary with transformation parameters
    """
    # Convert inputs to numpy arrays if they aren't already
    source_points = np.asarray(source_points)
    
    # 1. Center the point cloud using mean centroid
    source_centroid = np.mean(source_points, axis=0)
    source_centered = source_points - source_centroid
    
    # 2. Compute principal axes using PCA
    source_cov = np.cov(source_centered, rowvar=False)
    source_eigenvalues, source_eigenvectors = np.linalg.eigh(source_cov)
    
    # Sort eigenvectors by eigenvalues in descending order
    source_idx = np.argsort(source_eigenvalues)[::-1]
    source_eigenvectors = source_eigenvectors[:, source_idx]
    source_eigenvalues = source_eigenvalues[source_idx]
    
    # Extract the three principal axes
    dominant_axis = source_eigenvectors[:, 0]     # Largest variance (height)
    secondary_axis = source_eigenvectors[:, 1]    # Second largest (width/depth)
    tertiary_axis = source_eigenvectors[:, 2]     # Smallest (front/back)
    
    print(f"Principal component variances: {source_eigenvalues}")
    
    # 3. Define target canonical axes
    target_z = np.array([0, 0, 1])  # Z-axis (up)
    target_y = np.array([0, 1, 0])  # Y-axis (side)
    target_x = np.array([1, 0, 0])  # X-axis (front)
    
    # 4. First rotation: align dominant axis with Z-axis
    # Ensure dominant axis points in positive Z direction
    if np.dot(dominant_axis, target_z) < 0:
        dominant_axis = -dominant_axis
    
    # Compute rotation to align dominant axis with Z
    rotation_axis1 = np.cross(dominant_axis, target_z)
    if np.linalg.norm(rotation_axis1) < 1e-10:
        # Already aligned or anti-aligned
        if np.dot(dominant_axis, target_z) < 0:
            # Anti-parallel - rotate 180 degrees around Y-axis
            rotation_matrix1 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        else:
            # Already aligned
            rotation_matrix1 = np.eye(3)
    else:
        # Normalize rotation axis
        rotation_axis1 = rotation_axis1 / np.linalg.norm(rotation_axis1)
        # Compute angle
        cos_angle = np.dot(dominant_axis, target_z)
        angle1 = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        # Create rotation matrix using Rodrigues' formula
        K1 = np.array([
            [0, -rotation_axis1[2], rotation_axis1[1]],
            [rotation_axis1[2], 0, -rotation_axis1[0]],
            [-rotation_axis1[1], rotation_axis1[0], 0]
        ])
        rotation_matrix1 = np.eye(3) + np.sin(angle1) * K1 + (1 - np.cos(angle1)) * (K1 @ K1)
    
    # Apply first rotation
    rotated_source = source_centered @ rotation_matrix1.T
    
    # 5. Second rotation: align secondary axis with Y-axis
    # Transform secondary axis by first rotation
    rotated_secondary = rotation_matrix1 @ secondary_axis
    
    # Project onto XY plane (remove Z component since we want to preserve Z alignment)
    projected_secondary = rotated_secondary.copy()
    projected_secondary[2] = 0  # Remove Z component
    projected_secondary = projected_secondary / np.linalg.norm(projected_secondary)
    
    # Ensure secondary axis points in positive Y direction
    if np.dot(projected_secondary, target_y) < 0:
        projected_secondary = -projected_secondary
    
    # Compute rotation around Z-axis to align with Y
    cos_angle2 = np.dot(projected_secondary, target_y)
    angle2 = np.arccos(np.clip(cos_angle2, -1.0, 1.0))
    
    # Determine direction of rotation around Z-axis
    cross_prod = np.cross(projected_secondary, target_y)
    if cross_prod[2] < 0:  # Z component determines direction
        angle2 = -angle2
    
    # Create rotation matrix around Z-axis
    rotation_matrix2 = np.array([
        [np.cos(angle2), -np.sin(angle2), 0],
        [np.sin(angle2), np.cos(angle2), 0],
        [0, 0, 1]
    ])
    
    # Apply second rotation
    twice_rotated_source = rotated_source @ rotation_matrix2.T
    
    # 6. Optional third rotation: ensure proper handedness
    # Check if the resulting coordinate system is right-handed
    # After alignment: dominant->Z, secondary->Y, tertiary should align with X
    rotated_tertiary = rotation_matrix2 @ rotation_matrix1 @ tertiary_axis
    
    # If tertiary axis points in negative X direction, flip around Z
    if np.dot(rotated_tertiary, target_x) < 0:
        print("Flipping around Z-axis to ensure right-handed coordinate system")
        rotation_matrix3 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])  # 180° around Z
        final_rotated_source = twice_rotated_source @ rotation_matrix3.T
    else:
        rotation_matrix3 = np.eye(3)
        final_rotated_source = twice_rotated_source
    
    # 7. Final translation to place at origin (optional - can be skipped)
    # Just translate back by original centroid for now
    final_aligned_points = final_rotated_source + source_centroid
    
    # Store transformation parameters
    transform_params = {
        'source_centroid': source_centroid,
        'rotation_matrix1': rotation_matrix1,
        'rotation_matrix2': rotation_matrix2, 
        'rotation_matrix3': rotation_matrix3,
        'dominant_axis': dominant_axis,
        'secondary_axis': secondary_axis,
        'tertiary_axis': tertiary_axis,
        'eigenvalues': source_eigenvalues
    }
    
    print(f"Aligned to canonical orientation:")
    print(f"  Z-axis (height): dominant axis")
    print(f"  Y-axis (width): secondary axis") 
    print(f"  X-axis (front): tertiary axis")
    
    return np.asarray(final_aligned_points), transform_params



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


import os

def downsample_mesh(file_path, target_num_vertices, output_path=None):
    """
    Downsample a mesh using Open3D to approximately the target number of vertices.
    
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
    
    mesh = o3d.io.read_triangle_mesh(file_path, enable_post_processing=False)
    if mesh.is_empty():
        raise ValueError(f"Open3D could not load mesh: {file_path}")

    original_vertices = len(mesh.vertices)
    print(f"Original mesh vertices: {original_vertices}")

    if original_vertices > target_num_vertices and len(mesh.triangles) > 0:
        target_triangles = max(target_num_vertices * 2, 4)
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
    elif original_vertices > target_num_vertices:
        pcd = o3d.geometry.PointCloud()
        pcd.points = mesh.vertices
        voxel_size = 0.01 * (original_vertices / target_num_vertices) ** (1 / 3)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        mesh = make_o3d_triangle_mesh(np.asarray(pcd.points))

    decimated_vertices = len(mesh.vertices)
    print(f"After Open3D downsampling: {decimated_vertices} vertices")
    
    # Determine output path
    if output_path is None:
        # Create output filename
        base_name = os.path.splitext(file_path)[0]
        output_path = f"{base_name}_decimated_{decimated_vertices}verts.obj"
    
    o3d.io.write_triangle_mesh(output_path, mesh)
    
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
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(input_vertices)

        voxel_size = 0.01 * (input_count / target_count)**(1/3)
        downsampled_pcd = temp_pcd.voxel_down_sample(voxel_size=voxel_size)
        decimated_vertices = np.asarray(downsampled_pcd.points)
        print(f"After Open3D voxel downsampling: {len(decimated_vertices)} vertices")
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


def visualize_high_error_regions(smpl_vertices, scan_vertices, error_array, num_visual=10, 
                                 figsize=(15, 12), output_path=None, verbose=True):
    """
    Visualize two point clouds with high-error regions highlighted.
    
    Args:
        smpl_vertices: SMPL mesh vertices (N, 3)
        scan_vertices: Scan vertices (N, 3)
        error_array: Per-vertex error values (N,)
        num_visual: Number of highest error points to highlight
        figsize: Figure size for visualization
        output_path: Path to save the figure
        verbose: Whether to display the plot
        
    Returns:
        fig, ax: matplotlib figure and axis objects
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    
    # Ensure inputs are proper numpy arrays
    smpl_vertices = np.asarray(smpl_vertices)
    scan_vertices = np.asarray(scan_vertices)
    error_array = np.asarray(error_array)
    
    # Validate shapes
    if smpl_vertices.shape[0] != error_array.shape[0]:
        raise ValueError(f"Error array length {error_array.shape[0]} doesn't match vertices {smpl_vertices.shape[0]}")
    
    # Find indices of highest errors
    num_visual = min(num_visual, len(error_array))
    highest_error_indices = np.argsort(error_array)[-num_visual:][::-1]
    
    print(f"Top {num_visual} highest error points:")
    for rank, idx in enumerate(highest_error_indices, 1):
        print(f"  {rank}. Point {idx}: error = {error_array[idx]:.4f} mm")
    
    # Create figure with two 3D subplots
    fig = plt.figure(figsize=figsize)
    
    # Subplot 1: SMPL vertices with errors highlighted
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Plot all SMPL vertices with low alpha
    ax1.scatter(smpl_vertices[:, 0], smpl_vertices[:, 1], smpl_vertices[:, 2],
               c='lightblue', s=5, alpha=0.3, label='SMPL Vertices')
    
    # Highlight high-error points
    high_error_smpl = smpl_vertices[highest_error_indices]
    high_error_values = error_array[highest_error_indices]
    
    # Color by error magnitude
    scatter1 = ax1.scatter(high_error_smpl[:, 0], high_error_smpl[:, 1], high_error_smpl[:, 2],
                          c=high_error_values, cmap='hot', s=100, alpha=0.9, 
                          edgecolors='red', linewidths=2, label='High Error Points')
    
    # Add text labels for top points
    for i, idx in enumerate(highest_error_indices[:5]):  # Label top 5
        point = smpl_vertices[idx]
        ax1.text(point[0], point[1], point[2], f'  {i+1}', fontsize=9, color='red')
    
    ax1.set_title('SMPL Vertices - High Error Regions', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    cbar1 = plt.colorbar(scatter1, ax=ax1, pad=0.1)
    cbar1.set_label('Error (mm)')
    
    # Subplot 2: Scan vertices with corresponding errors
    ax2 = fig.add_subplot(122, projection='3d')
    
    # Plot all scan vertices with low alpha
    ax2.scatter(scan_vertices[:, 0], scan_vertices[:, 1], scan_vertices[:, 2],
               c='lightgreen', s=5, alpha=0.3, label='Scan Vertices')
    
    # Highlight corresponding high-error points
    high_error_scan = scan_vertices[highest_error_indices]
    
    scatter2 = ax2.scatter(high_error_scan[:, 0], high_error_scan[:, 1], high_error_scan[:, 2],
                          c=high_error_values, cmap='hot', s=100, alpha=0.9,
                          edgecolors='red', linewidths=2, label='Corresponding High Error Points')
    
    # Add text labels
    for i, idx in enumerate(highest_error_indices[:5]):  # Label top 5
        point = scan_vertices[idx]
        ax2.text(point[0], point[1], point[2], f'  {i+1}', fontsize=9, color='red')
    
    ax2.set_title('Scan Vertices - Corresponding High Error Regions', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    cbar2 = plt.colorbar(scatter2, ax=ax2, pad=0.1)
    cbar2.set_label('Error (mm)')
    
    # Set equal aspect ratio and viewing angle for both subplots
    for ax in [ax1, ax2]:
        # Get limits
        all_points = np.vstack([smpl_vertices, scan_vertices])
        max_range = np.max(np.ptp(all_points, axis=0)) / 2
        mid = np.mean(all_points, axis=0)
        
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        ax.view_init(elev=20, azim=45)
    
    plt.suptitle(f'High Error Regions Visualization (Top {num_visual} Points)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save if requested
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")
    
    if verbose:
        plt.show()
    
    return fig, ax1, ax2


def visualize_error_distribution_with_highlights(smpl_vertices, error_array, num_visual=10,
                                                 output_path=None, verbose=True):
    """
    Create a 2D visualization showing error distribution and highlighting problem areas.
    
    Args:
        smpl_vertices: SMPL mesh vertices (N, 3)
        error_array: Per-vertex error values (N,)
        num_visual: Number of highest error points to highlight
        output_path: Path to save the figure
        verbose: Whether to display the plot
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    smpl_vertices = np.asarray(smpl_vertices)
    error_array = np.asarray(error_array)
    
    num_visual = min(num_visual, len(error_array))
    highest_error_indices = np.argsort(error_array)[-num_visual:][::-1]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Error histogram
    ax = axes[0, 0]
    ax.hist(error_array, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax.axvline(np.mean(error_array), color='green', linestyle='--', linewidth=2, 
              label=f'Mean: {np.mean(error_array):.2f} mm')
    ax.axvline(np.median(error_array), color='orange', linestyle='--', linewidth=2,
              label=f'Median: {np.median(error_array):.2f} mm')
    ax.axvline(error_array[highest_error_indices[0]], color='red', linestyle='--', linewidth=2,
              label=f'Max: {error_array[highest_error_indices[0]]:.2f} mm')
    ax.set_xlabel('Error (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Plot 2: Error along body height (Y-axis)
    ax = axes[0, 1]
    sorted_indices = np.argsort(smpl_vertices[:, 1])  # Sort by Y coordinate
    heights = smpl_vertices[sorted_indices, 1]
    errors_sorted = error_array[sorted_indices]
    
    ax.scatter(heights, errors_sorted, alpha=0.5, s=10, c='blue', label='All points')
    
    # Highlight high-error points
    high_error_heights = smpl_vertices[highest_error_indices, 1]
    high_error_values = error_array[highest_error_indices]
    ax.scatter(high_error_heights, high_error_values, c='red', s=100, 
              edgecolors='darkred', linewidths=2, label=f'Top {num_visual} errors', zorder=5)
    
    ax.set_xlabel('Height (Y coordinate)')
    ax.set_ylabel('Error (mm)')
    ax.set_title('Error Distribution Along Body Height')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Plot 3: Top 10 error points ranking
    ax = axes[1, 0]
    top_errors = error_array[highest_error_indices]
    ranks = np.arange(1, len(top_errors) + 1)
    
    bars = ax.barh(ranks, top_errors, color='red', alpha=0.7, edgecolor='darkred', linewidth=2)
    
    # Add value labels on bars
    for i, (rank, error) in enumerate(zip(ranks, top_errors)):
        ax.text(error + 0.5, rank, f'{error:.2f}', va='center', fontsize=9)
    
    ax.set_ylabel('Rank')
    ax.set_xlabel('Error (mm)')
    ax.set_title(f'Top {num_visual} Highest Errors')
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis='x')
    
    # Plot 4: Body region heatmap (X-Z projection colored by error)
    ax = axes[1, 1]
    
    # Create scatter plot colored by error
    scatter = ax.scatter(smpl_vertices[:, 0], smpl_vertices[:, 2], 
                        c=error_array, cmap='hot', s=20, alpha=0.6)
    
    # Highlight high-error points
    high_error_x = smpl_vertices[highest_error_indices, 0]
    high_error_z = smpl_vertices[highest_error_indices, 2]
    ax.scatter(high_error_x, high_error_z, c='red', s=100,
              edgecolors='darkred', linewidths=2, marker='*', zorder=5,
              label=f'Top {num_visual} errors')
    
    ax.set_xlabel('X coordinate')
    ax.set_ylabel('Z coordinate (front-back)')
    ax.set_title('Body Region Heatmap (Top View)')
    ax.legend()
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Error (mm)')
    ax.set_aspect('equal')
    
    plt.suptitle(f'Error Analysis - Highlighting {num_visual} Problematic Regions', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Error analysis saved to {output_path}")
    
    if verbose:
        plt.show()
    
    return fig, axes


# Example usage in your workflow:
def analyze_and_visualize_errors(smpl_vertices, scan_vertices, error_original_frame, 
                                config, num_visual=10):
    """
    Complete error analysis workflow
    """
    # Visualization 1: High-error regions in 3D
    print("\n=== Visualizing High Error Regions ===")
    visualize_high_error_regions(
        smpl_vertices, 
        scan_vertices, 
        error_original_frame,
        num_visual=num_visual,
        output_path=os.path.join(config.object_dir, 'high_error_regions_3d.png'),
        verbose=True
    )
    
    # Visualization 2: Error distribution analysis
    print("\n=== Analyzing Error Distribution ===")
    visualize_error_distribution_with_highlights(
        smpl_vertices,
        error_original_frame,
        num_visual=num_visual,
        output_path=os.path.join(config.object_dir, 'error_analysis.png'),
        verbose=True
    )
    
    # Print statistics for problem areas
    print("\n=== Problem Area Statistics ===")
    highest_indices = np.argsort(error_original_frame)[-num_visual:][::-1]
    
    for rank, idx in enumerate(highest_indices, 1):
        vertex = smpl_vertices[idx]
        error = error_original_frame[idx]
        body_region = classify_body_region(vertex)
        print(f"Rank {rank}: {body_region} - Error: {error:.2f} mm at position ({vertex[0]:.2f}, {vertex[1]:.2f}, {vertex[2]:.2f})")


def classify_body_region(vertex):
    """Classify which body region a vertex belongs to based on coordinates."""
    y = vertex[1]
    x = vertex[0]
    z = vertex[2]
    
    # Simple region classification based on body proportions
    if y > 0.7:  # Top 30%
        return "Head/Neck"
    elif y > 0.5:  # Middle-upper 20%
        region = "Upper Torso"
        if abs(x) > 0.15:
            return region + " (Arms)"
        return region
    elif y > 0.3:  # Middle-lower 20%
        return "Lower Torso/Hips"
    elif y > 0.1:  # Lower 20%
        return "Thighs"
    else:  # Bottom 10%
        return "Legs/Feet"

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
    import gc
    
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
        finally:
            try:
                plt.close(fig)
            except Exception:
                pass
            gc.collect()
    else:
        try:
            plt.close(fig)
        except Exception:
            pass
        gc.collect()
    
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
    mesh : o3d.geometry.TriangleMesh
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
def create_projection_image(vertices, colors, plane, output_path, resolution=800, 
                            dot_size=0.5, mesh_bounds=None, add_calibration=True, faces=None):
    """
    Create a 2D projection image of a mesh on a specified plane without any labels or axes.
    
    Args:
        vertices: Mesh vertices (Nx3 array)
        colors: Vertex colors (Nx3 array)
        plane: Projection plane ('xy', 'yz', 'xz')
        output_path: Path to save the image
        resolution: Image resolution in pixels
        dot_size: Size of points in the scatter plot (used when faces=None)
        mesh_bounds: Dictionary with mesh min/max values for each dimension
        add_calibration: Whether to add calibration markers
        faces: Mesh faces (Mx3 array) - indices into vertices. If None, uses scatter plot.
        
    Returns:
        info: Dictionary with projection information for coordinate mapping
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.collections import PolyCollection
    
    # Store current interactive mode and turn it off for this function
    was_interactive = plt.isinteractive()
    plt.ioff()  # Turn off interactive mode
    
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
    
    # Project vertices to 2D for this view
    projected_vertices = np.column_stack([x_coords, y_coords])
    
    # Choose rendering method based on whether faces are provided
    if faces is not None:
        # ── Determine the depth axis (axis pointing toward the viewer) ──────
        # For each projection plane the "into screen" axis is the one not in the plane
        depth_axis_map = {'xy': 2, 'xz': 1, 'yz': 0, 'zy': 0}
        depth_idx = depth_axis_map.get(plane, 1)

        # ── Compute face normals for back-face culling ───────────────────────
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        edge1 = v1 - v0
        edge2 = v2 - v0
        normals = np.cross(edge1, edge2)            # unnormalised normals (Mx3)

        # The viewing direction is along the negative depth axis
        # (camera is at +inf looking toward -inf, so view dir = -depth_axis)
        # A face is front-facing when its normal component along the view dir > 0
        # i.e. normal[depth_idx] < 0  (normal points toward the camera)
        # We accept both signs to avoid discarding thin/flat meshes –
        # instead we just use depth sorting (painter's algorithm).
        # However we DO cull faces whose normal is exactly perpendicular
        # (degenerate / zero-area faces).
        normal_magnitudes = np.linalg.norm(normals, axis=1)
        valid_mask = normal_magnitudes > 1e-10        # discard degenerate faces
        valid_faces  = faces[valid_mask]
        valid_normals = normals[valid_mask]
        valid_normal_magnitudes = normal_magnitudes[valid_mask]

        # Back-face culling: keep only faces whose normal has a component
        # pointing toward the viewer along the depth axis.
        view_component = valid_normals[:, depth_idx]
        # For the XZ / XY planes the camera looks along -Y / -Z respectively.
        # The sign convention: normals pointing toward camera → discard the others.
        # We keep faces where |view_component| > 0 (i.e. not edge-on) and the
        # face is on the near side (view_component has the "toward viewer" sign).
        # To be robust, keep all faces but sort back→front so near ones win.
        front_mask = view_component != 0             # exclude exactly edge-on
        culled_faces = valid_faces[front_mask]
        culled_normals = valid_normals[front_mask]
        culled_view_component = view_component[front_mask]

        # Optional stricter culling: only faces whose normal points toward camera
        # Uncomment the following two lines if you want hard back-face culling:
        # facing_mask = culled_view_component < 0
        # culled_faces = culled_faces[facing_mask]

        # ── Painter's algorithm: sort faces back-to-front ────────────────────
        face_centroids_depth = np.mean(vertices[culled_faces][:, :, depth_idx], axis=1)
        # Sort from far to near (camera is at +inf → farthest has largest depth value)
        sort_order = np.argsort(-face_centroids_depth)   # descending depth = back first
        sorted_faces = culled_faces[sort_order]

        # ── Build polygons and colours ────────────────────────────────────────
        polygons = []
        face_colors = []

        for face in sorted_faces:
            face_vertices = projected_vertices[face]
            face_color = np.mean(colors[face], axis=0)
            polygons.append(face_vertices)
            face_colors.append(face_color)

        # Create a PolyCollection for efficient rendering
        poly_collection = PolyCollection(polygons,
                                         facecolors=face_colors,
                                         edgecolors='none',
                                         alpha=1.0)
        ax.add_collection(poly_collection)
    else:
        # Use scatter plot for sparse meshes or when faces are not available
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
    
    # Save the figure without showing it
    try:
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
        
        # Get the exact dimension of the saved image
        img = plt.imread(output_path)
        img_height, img_width = img.shape[:2]
        
    finally:
        # Clean up and restore interactive mode
        plt.close(fig)
        if was_interactive:
            plt.ion()  # Restore interactive mode if it was on
    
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
    
    # Print key mapping information for debugging
    print(f"\nProjection info for {plane}:")
    print(f"Image dimensions: {img_width}px × {img_height}px")
    print(f"Coordinate range: X[{x_min:.4f}, {x_max:.4f}], Y[{y_min:.4f}, {y_max:.4f}]")
    print(f"Scale factor X: {projection_info['scale_factor_x']:.6f} units/pixel")
    print(f"Scale factor Y: {projection_info['scale_factor_y']:.6f} units/pixel")
    print(f"Rendering method: {'Face-based' if faces is not None else 'Scatter plot'}")
    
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

        point_3d = [front_dict.get(idx, {}).get('x'), 
                    side_dict.get(idx, {}).get('y'), 
                    front_dict.get(idx, {}).get('z')  ]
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
import gc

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
        self.close()
    
    def on_closing(self):
        self.close()

    def close(self):
        if hasattr(self, 'vis_process'):
            try:
                with open("exit_visualization.signal", "w") as f:
                    f.write("exit")
                self.vis_process.wait(timeout=3)
            except Exception:
                try:
                    self.vis_process.terminate()
                    self.vis_process.wait(timeout=2)
                except Exception:
                    try:
                        self.vis_process.kill()
                    except Exception:
                        pass

        for path in ("target_vertices.npy", "working_vertices.npy", "view_direction.txt", "exit_visualization.signal", "visualizer.py"):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass

        try:
            self.window.quit()
        except Exception:
            pass
        try:
            self.window.destroy()
        except Exception:
            pass
        gc.collect()
    
    def run(self):
        # Start the Tkinter main loop
        try:
            self.window.mainloop()
        finally:
            self.close()
        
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

# saving transformation parameters as JSON (with numpy array handling)
def save_transformation_json(transformation, path):
    """Save transformation dict as JSON (numpy arrays converted to lists)."""
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    with open(path, 'w') as f:
        json.dump(transformation, f, indent=2, default=convert)
    print(f"Transformation saved to {path} (JSON)")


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
        # If transformation is None it is treated as identity (no-op) — SMPL vertices are
        # already in the original coordinate frame, so we copy them directly and still
        # apply the centroid alignment and save all outputs as normal.
        if transformation is not None or transformation_UI is not False:
            ## mapping smpl to original joints
            transformed_joints = apply_inverse_transformation(joints, transformation, transformation_UI)
            transformed_smpl_vertices = apply_inverse_transformation(smpl_vertices, transformation, transformation_UI)
        else:
            print("transformation is None — treating as identity (no inverse transform applied).")
            transformed_smpl_vertices = smpl_vertices.copy()
            transformed_joints = joints.copy()

        # centroid alignment and vertex-0 pinning (always applied regardless of transformation)
        transformed_smpl_vertices, transformed_joints = translate_to_match_centroid(transformed_smpl_vertices, transformed_joints, original_target_vertices)

        # final adjustment to match the original target vertices since they have different centroids
        # Explanation: Due to different distribution of vertices in the original target and the smpl mesh, even after applying the inverse transformation, there can still be a noticeable offset between the two. This is because the original target vertices may have a different centroid (center of mass) compared to the smpl vertices. To address this, we calculate the centroid of both the transformed smpl vertices and the original target vertices, and then translate the transformed smpl vertices and joints so that their centroid matches that of the original target. This final adjustment helps to ensure that the registered smpl mesh is properly aligned with the original target in terms of position, which can improve the accuracy of any subsequent analysis or visualization.
        # since matching the centroid does not necessarily mean that the smpl vertices will be perfectly aligned with the original target vertices.
        transformed_smpl_vertices = transformed_smpl_vertices - transformed_smpl_vertices[0] + original_target_vertices[0]

        ## saving transformation from original to smpl (save None-safe JSON; skipped if no transformation)
        if transformation is not None:
            save_transformation_json(transformation, config.transformation_path)

        save_vertices_numpy(transformed_smpl_vertices, config.transformed_smpl_vertices)  ## transformed smpl vertices in the original space
        save_joints_to_json(transformed_joints, config.joints_original_path)


        # error calculation in the original frame
        # NOTE: units match the vertex coordinate units (metres for CHI3D, mm for bodies dataset)
        v2v_error_original =  np.linalg.norm(original_target_vertices - transformed_smpl_vertices, axis=1)
        ## smpl mesh height is 2 meters
        #Z range: -0.2056 to 1.8400  → height = 2.0456
        with open(config.v2v_error_path_original, "w") as f:
            for error in v2v_error_original:
                f.write(f"{error}\n")
        
        visualize_two_point_clouds_plain(original_target_vertices, transformed_smpl_vertices,shift_distance=0,verbose=verbose, output_path=config.final_registration)

        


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

def compute_point_wise_chamfer_distance(array1, array2, correspondence):
    """
    Compute point-wise Chamfer distance for SMPL vertices
    
    Args:
        array1: First vertex array (aligned vertices)
        array2: Second vertex array (SMPL vertices)
        correspondence: Correspondence indices to rearrange array1
        
    Returns:
        np.ndarray: Actual Chamfer distances for each SMPL vertex (in same units as input)
    """
    import numpy as np
    from scipy.spatial import cKDTree
    
    # Load vertices
    aligned_vertices = array1
    smpl_vertices = array2
    
    # Rearrange aligned vertices using correspondence
    aligned_vertices = aligned_vertices[correspondence]
    
    # Build KDTree for aligned vertices
    tree_aligned = cKDTree(aligned_vertices)
    
    # For each SMPL vertex, find distance to nearest aligned vertex
    distances, _ = tree_aligned.query(smpl_vertices)  # Fixed syntax error
    
    # Return actual distances (no normalization)
    return distances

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
def compute_vertex_error(points_a: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """
    Compute per-vertex Euclidean distance between corresponding points
    Assumes point correspondence (same number of points in same order)
    
    Args:
        points_a: First set of points, shape (N, 3)
        points_b: Second set of points, shape (N, 3)
    
    Returns:
        per_vertex_distances: Euclidean distance for each vertex, shape (N,)
    """
    if len(points_a) != len(points_b):
        raise ValueError("Points must have correspondence for vertex-to-vertex computation")
    
    # Calculate squared differences for each dimension
    squared_differences = (points_a - points_b) ** 2
    
    # Sum across dimensions (x, y, z) and take square root for Euclidean distance
    per_vertex_distances = np.sqrt(np.sum(squared_differences, axis=1))
    
    return per_vertex_distances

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
        
        input_mesh = make_o3d_triangle_mesh(input_vertices, faces)
        registered_mesh = make_o3d_triangle_mesh(registered_vertices, faces)

        # Check if meshes are watertight (required for volume computation)
        if not input_mesh.is_watertight() or not registered_mesh.is_watertight():
            print("Warning: Meshes are not watertight, volume computation may be inaccurate")
            return float('nan')

        # Compute volumes
        vol_input = abs(input_mesh.get_volume())
        vol_registered = abs(registered_mesh.get_volume())
        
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
    



## error statistics 
import numpy as np
import json

def calculate_and_save_statistics(error_dict, output_file="segment_statistics.json"):
    """
    Calculate mean and std for each segment and save to JSON file
    
    Args:
        error_dict: Dictionary with body parts as keys and error lists as values
        output_file: Path to save the statistics JSON file
    
    Returns:
        mean_dict: Dictionary with mean errors
        std_dict: Dictionary with standard deviations
    """
    mean_dict = {}
    std_dict = {}
    
    for key, error_list in error_dict.items():
        # Concatenate all errors for this segment
        all_errors = np.concatenate(error_list)
        
        # Calculate statistics
        mean_dict[key] = float(np.mean(all_errors))
        std_dict[key] = float(np.std(all_errors))
    
    # Save to JSON file for easy loading later
    stats_data = {
        'mean': mean_dict,
        'std': std_dict,
        'metadata': {
            'total_segments': len(mean_dict),
            'description': 'Mean and standard deviation of chamfer distances by body segment'
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(stats_data, f, indent=2)
    
    print(f"Statistics saved to {output_file}")
    return mean_dict, std_dict

def load_statistics(input_file="segment_statistics.json"):
    """
    Load previously saved statistics from JSON file
    
    Returns:
        mean_dict: Dictionary with mean errors
        std_dict: Dictionary with standard deviations
    """
    with open(input_file, 'r') as f:
        stats_data = json.load(f)
    
    return stats_data['mean'], stats_data['std']

def clean_body_part_name(name):
    """
    Convert body part names to proper LaTeX formatting
    """
    name_mapping = {
        'head': 'Head',
        'neck': 'Neck',
        'spine': 'Spine',
        'spine1': 'Spine 1',
        'spine2': 'Spine 2',
        'hips': 'Hips',
        'leftShoulder': 'Left Shoulder',
        'rightShoulder': 'Right Shoulder',
        'leftArm': 'Left Arm',
        'rightArm': 'Right Arm',
        'leftForeArm': 'Left Forearm',
        'rightForeArm': 'Right Forearm',
        'leftHand': 'Left Hand',
        'rightHand': 'Right Hand',
        'leftHandIndex1': 'Left Hand Index',
        'rightHandIndex1': 'Right Hand Index',
        'leftUpLeg': 'Left Upper Leg',
        'rightUpLeg': 'Right Upper Leg',
        'leftLeg': 'Left Leg',
        'rightLeg': 'Right Leg',
        'leftFoot': 'Left Foot',
        'rightFoot': 'Right Foot',
        'leftToeBase': 'Left Toe Base',
        'rightToeBase': 'Right Toe Base'
    }
    return name_mapping.get(name, name.title())

def get_color_category(mean_error):
    """
    Determine color category based on mean error (in mm)
    """
    if mean_error < 20:
        if mean_error < 15:
            return "green!20"
        elif mean_error < 17:
            return "green!15"
        elif mean_error < 19:
            return "green!10"
        else:
            return "green!5"
    elif mean_error < 30:
        if mean_error < 25:
            return "yellow!20"
        else:
            return "yellow!30"
    elif mean_error < 40:
        if mean_error < 35:
            return "orange!20"
        elif mean_error < 38:
            return "orange!30"
        else:
            return "orange!40"
    else:
        if mean_error < 45:
            return "red!20"
        elif mean_error < 50:
            return "red!30"
        else:
            return "red!40"

def generate_latex_table(mean_dict, std_dict, output_file="body_part_table.tex", 
                        caption="Registration performance by anatomical region"):
    """
    Generate LaTeX table with mean errors and standard deviations, sorted by mean error
    
    Args:
        mean_dict: Dictionary with mean errors
        std_dict: Dictionary with standard deviations
        output_file: Output LaTeX file path
        caption: Table caption
    """
    
    # Combine data and sort by mean error
    combined_data = []
    for key in mean_dict.keys():
        combined_data.append({
            'key': key,
            'clean_name': clean_body_part_name(key),
            'mean': mean_dict[key],
            'std': std_dict[key]
        })
    
    # Sort by mean error (ascending)
    combined_data.sort(key=lambda x: x['mean'])
    
    # Generate LaTeX table
    latex_content = []
    
    # Table header
    latex_content.extend([
        "\\begin{table}[!ht]",
        "\\centering",
        f"\\caption{{{caption}: Mean and standard deviation of Chamfer distance errors across human 3D scans sorted by performance. Color coding indicates performance categories: excellent (green, $<$20mm), moderate (yellow, 20-30mm), challenging (orange, 30-40mm), and most difficult (red, $>$40mm).}}",
        "\\label{tab:body_part_errors_with_std}",
        "\\begin{tabular}{@{}lcc@{}}",
        "\\toprule",
        "\\textbf{Body Part} & \\textbf{Mean Error (mm)} & \\textbf{Std Dev (mm)} \\\\",
        "\\midrule"
    ])
    
    # Table rows
    for item in combined_data:
        color = get_color_category(item['mean'])
        mean_str = f"{item['mean']:.1f}"
        std_str = f"{item['std']:.1f}"
        
        latex_content.append(
            f"\\rowcolor{{{color}}} {item['clean_name']} & {mean_str} & {std_str} \\\\"
        )
    
    # Table footer
    latex_content.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    # Write to file
    with open(output_file, 'w') as f:
        f.write('\n'.join(latex_content))
    
    print(f"LaTeX table saved to {output_file}")
    
    # Also print to console for easy copying
    print("\n" + "="*50)
    print("LATEX TABLE (ready to copy-paste):")
    print("="*50)
    print('\n'.join(latex_content))
    
    return combined_data

def generate_summary_table(combined_data):
    """
    Generate a simple summary table for quick reference
    """
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(f"{'Body Part':<20} {'Mean (mm)':<12} {'Std (mm)':<12}")
    print("-" * 60)
    
    for item in combined_data:
        print(f"{item['clean_name']:<20} {item['mean']:<12.1f} {item['std']:<12.1f}")

# Main workflow function
def process_errors_to_latex_table(error_dict, output_prefix="results"):
    """
    Complete workflow: calculate stats, save data, generate LaTeX table
    
    Args:
        error_dict: Your populated error dictionary
        output_prefix: Prefix for output files
    """
    
    print("Step 1: Calculating statistics...")
    mean_dict, std_dict = calculate_and_save_statistics(
        error_dict, 
        f"{output_prefix}_statistics.json"
    )
    
    print("\nStep 2: Generating LaTeX table...")
    combined_data = generate_latex_table(
        mean_dict, 
        std_dict, 
        f"{output_prefix}_table.tex"
    )
    
    print("\nStep 3: Generating summary...")
    generate_summary_table(combined_data)
    
    return mean_dict, std_dict, combined_data

# Example usage after you have populated error_dict:
"""
# After your error collection loop:
mean_dict, std_dict, combined_data = process_errors_to_latex_table(error_dict)

# Or if you want to load previously saved statistics:
mean_dict, std_dict = load_statistics("results_statistics.json")
combined_data = generate_latex_table(mean_dict, std_dict, "final_table.tex")
"""



import numpy as np
import matplotlib.pyplot as plt

def compute_spatial_silhouette_profile(vertices, num_slices=50):
    """
    Compute Enhanced Spatial Body Silhouette Profile (Anatomical Volume Profile)
    
    Args:
        vertices: (N, 3) array of 3D points
        num_slices: number of horizontal slices
    
    Returns:
        heights: height percentiles (0 to 1)
        features: array of shape (num_slices, 5) containing [area, centroid_x, centroid_z, moment_xx, moment_zz]
    """
    # Get height range
    min_height = vertices[:, 1].min()  # Assuming Y is up
    max_height = vertices[:, 1].max()
    total_height = max_height - min_height
    
    # Create height slices
    height_levels = np.linspace(min_height, max_height, num_slices + 1)
    heights = np.linspace(0, 1, num_slices)  # Normalized heights (0 to 1)
    
    # Feature matrix: [area, centroid_x, centroid_z, moment_xx, moment_zz]
    features = np.zeros((num_slices, 5))
    
    for i in range(num_slices):
        # Get points in this height slice
        h_bottom = height_levels[i]
        h_top = height_levels[i + 1]
        
        # Find points within this height range
        in_slice = (vertices[:, 1] >= h_bottom) & (vertices[:, 1] < h_top)
        slice_points = vertices[in_slice]
        
        if len(slice_points) == 0:
            features[i] = [0, 0, 0, 0, 0]  # All zeros for empty slices
            continue
        
        # Project to X-Z plane for 2D analysis
        xz_points = slice_points[:, [0, 2]]
        
        # Feature 1: Cross-sectional area
        try:
            from scipy.spatial import ConvexHull
            if len(slice_points) >= 3:
                hull = ConvexHull(xz_points)
                area = hull.volume  # In 2D, volume = area
            else:
                area = 0
        except:
            # Fallback: use bounding box area
            if len(slice_points) > 0:
                x_range = xz_points[:, 0].max() - xz_points[:, 0].min()
                z_range = xz_points[:, 1].max() - xz_points[:, 1].min()
                area = x_range * z_range
            else:
                area = 0
        
        # Features 2-3: Centroid coordinates (X, Z)
        if len(xz_points) > 0:
            centroid_x = np.mean(xz_points[:, 0])
            centroid_z = np.mean(xz_points[:, 1])
        else:
            centroid_x = 0
            centroid_z = 0
        
        # Features 4-5: Second moments (shape distribution)
        if len(xz_points) > 0:
            # Center the points around centroid
            centered_x = xz_points[:, 0] - centroid_x
            centered_z = xz_points[:, 1] - centroid_z
            
            # Compute second moments (spread in each direction)
            moment_xx = np.mean(centered_x ** 2)
            moment_zz = np.mean(centered_z ** 2)
        else:
            moment_xx = 0
            moment_zz = 0
        
        # Store all features for this slice
        features[i] = [area, centroid_x, centroid_z, moment_xx, moment_zz]
    
    return heights, features

def normalize_spatial_features(features):
    """
    Normalize feature matrix for comparison
    
    Args:
        features: (num_slices, 5) array of spatial features
    
    Returns:
        normalized_features: normalized feature matrix
    """
    normalized_features = np.zeros_like(features)
    
    # Normalize each feature type separately
    for j in range(features.shape[1]):
        feature_col = features[:, j]
        max_val = np.max(np.abs(feature_col))
        if max_val > 1e-8:  # Avoid division by zero
            normalized_features[:, j] = feature_col / max_val
        else:
            normalized_features[:, j] = feature_col
    
    return normalized_features

def compute_spatial_avp_similarity(smpl_features, scan_features):
    """
    Compute spatial AVP similarity using Approach 1: Weighted distance in feature space
    
    Args:
        smpl_features: (num_slices, 5) SMPL spatial features
        scan_features: (num_slices, 5) scan spatial features
    
    Returns:
        similarity_score: single scalar between 0-1 (1 = identical)
    """
    # Normalize features
    smpl_normalized = normalize_spatial_features(smpl_features)
    scan_normalized = normalize_spatial_features(scan_features)
    
    # Compute weighted Euclidean distance
    # Weights for [area, centroid_x, centroid_z, moment_xx, moment_zz]
    feature_weights = np.array([0.4, 0.25, 0.25, 1.05, 1.05])
    
    # Calculate weighted differences for each slice
    slice_distances = []
    for i in range(smpl_normalized.shape[0]):
        # Feature difference for this slice
        feature_diff = smpl_normalized[i] - scan_normalized[i]
        
        # Weighted Euclidean distance for this slice
        weighted_distance = np.sqrt(np.sum((feature_weights * feature_diff) ** 2))
        slice_distances.append(weighted_distance)
    
    # Overall distance (mean across all slices)
    overall_distance = np.mean(slice_distances)
    
    # Convert distance to similarity score (0-1 range)
    similarity_score = np.exp(-overall_distance)
    
    return similarity_score

def compare_spatial_silhouette_profiles(smpl_vertices, scan_vertices, num_slices=50, plot=False):
    """
    Compare spatial silhouette profiles between SMPL and scan
    
    Returns:
        similarity_score: 0-1 score (1 = identical profiles)
        smpl_features: SMPL spatial features
        scan_features: Scan spatial features
    """
    # Compute spatial features
    heights, smpl_features = compute_spatial_silhouette_profile(smpl_vertices, num_slices)
    _, scan_features = compute_spatial_silhouette_profile(scan_vertices, num_slices)
    
    # Compute spatial similarity
    similarity_score = compute_spatial_avp_similarity(smpl_features, scan_features)
    
    if plot:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Area profiles
        ax1.plot(heights, smpl_features[:, 0], 'b-', label='SMPL Area', linewidth=2)
        ax1.plot(heights, scan_features[:, 0], 'r-', label='Scan Area', linewidth=2)
        ax1.set_xlabel('Height (normalized)')
        ax1.set_ylabel('Cross-sectional Area')
        ax1.set_title('Area Profiles')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Centroid X trajectories
        ax2.plot(heights, smpl_features[:, 1], 'b-', label='SMPL Centroid X', linewidth=2)
        ax2.plot(heights, scan_features[:, 1], 'r-', label='Scan Centroid X', linewidth=2)
        ax2.set_xlabel('Height (normalized)')
        ax2.set_ylabel('Centroid X Position')
        ax2.set_title('Centroid X Trajectories')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Centroid Z trajectories
        ax3.plot(heights, smpl_features[:, 2], 'b-', label='SMPL Centroid Z', linewidth=2)
        ax3.plot(heights, scan_features[:, 2], 'r-', label='Scan Centroid Z', linewidth=2)
        ax3.set_xlabel('Height (normalized)')
        ax3.set_ylabel('Centroid Z Position')
        ax3.set_title('Centroid Z Trajectories')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Shape moments
        ax4.plot(heights, smpl_features[:, 3], 'b-', label='SMPL Moment XX', linewidth=2)
        ax4.plot(heights, scan_features[:, 3], 'r-', label='Scan Moment XX', linewidth=2)
        ax4.plot(heights, smpl_features[:, 4], 'b--', label='SMPL Moment ZZ', linewidth=2)
        ax4.plot(heights, scan_features[:, 4], 'r--', label='Scan Moment ZZ', linewidth=2)
        ax4.set_xlabel('Height (normalized)')
        ax4.set_ylabel('Second Moments')
        ax4.set_title('Shape Distribution Moments')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'Spatial Body Silhouette Profile Comparison\nSpatial AVP Score: {similarity_score:.3f}', fontsize=14)
        plt.tight_layout()
        plt.show()
    
    return similarity_score, smpl_features, scan_features

def analyze_spatial_anatomical_features(features, heights):
    """
    Analyze anatomical features from the spatial silhouette profile
    """
    # Extract area profile for traditional analysis
    area_profile = features[:, 0]
    
    # Find peaks and valleys in area
    from scipy.signal import find_peaks
    
    peaks, _ = find_peaks(area_profile, height=0.3, distance=5)
    valleys, _ = find_peaks(-area_profile, height=-0.8, distance=5)
    
    # Analyze centroid trajectories
    centroid_x_range = np.max(features[:, 1]) - np.min(features[:, 1])
    centroid_z_range = np.max(features[:, 2]) - np.min(features[:, 2])
    
    # Analyze shape consistency
    moment_variability = np.std(features[:, 3]) + np.std(features[:, 4])
    
    spatial_features = {
        'num_peaks': len(peaks),
        'num_valleys': len(valleys),
        'peak_heights': heights[peaks] if len(peaks) > 0 else [],
        'valley_heights': heights[valleys] if len(valleys) > 0 else [],
        'max_width_height': heights[np.argmax(area_profile)],
        'min_width_height': heights[np.argmin(area_profile)],
        'area_smoothness': np.std(np.diff(area_profile)),
        'centroid_x_range': centroid_x_range,
        'centroid_z_range': centroid_z_range,
        'shape_variability': moment_variability
    }
    
    return spatial_features

# Example usage
def evaluate_registration_with_spatial_silhouette(smpl_vertices, scan_vertices):
    """
    Evaluate registration quality using enhanced spatial silhouette profile
    """
    print("Computing Enhanced Spatial Body Silhouette Profiles...")
    
    similarity_score, smpl_features, scan_features = compare_spatial_silhouette_profiles(
        smpl_vertices, scan_vertices, num_slices=50, plot=False
    )
    
    # Analyze spatial anatomical features
    heights = np.linspace(0, 1, smpl_features.shape[0])
    smpl_spatial_features = analyze_spatial_anatomical_features(smpl_features, heights)
    scan_spatial_features = analyze_spatial_anatomical_features(scan_features, heights)
    
    print(f"\nSpatial AVP Similarity Score: {similarity_score:.3f}")
    print(f"SMPL centroid X range: {smpl_spatial_features['centroid_x_range']:.3f}")
    print(f"Scan centroid X range: {scan_spatial_features['centroid_x_range']:.3f}")
    print(f"SMPL centroid Z range: {smpl_spatial_features['centroid_z_range']:.3f}")
    print(f"Scan centroid Z range: {scan_spatial_features['centroid_z_range']:.3f}")
    
    # Enhanced anatomical interpretation
    if similarity_score > 0.95:
        quality = "Excellent spatial-anatomical match"
    elif similarity_score > 0.85:
        quality = "Very good spatial-anatomical match"
    elif similarity_score > 0.70:
        quality = "Good spatial-anatomical match"
    elif similarity_score > 0.50:
        quality = "Fair spatial-anatomical match"
    elif similarity_score > 0.30:
        quality = "Poor spatial-anatomical match"
    else:
        quality = "Very poor - likely anatomically impossible"
    
    print(f"Assessment: {quality}")
    
    return similarity_score, smpl_spatial_features, scan_spatial_features




import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

def compute_slice_overlap_dice(smpl_slice_points, scan_slice_points, grid_resolution=100):
    """
    Compute DICE overlap coefficient for a height slice using grid discretization
    
    Args:
        smpl_slice_points: (N, 2) points in X-Z plane for SMPL
        scan_slice_points: (M, 2) points in X-Z plane for scan
        grid_resolution: resolution for discretization
    
    Returns:
        dice_score: DICE overlap coefficient [0, 1]
    """
    if len(smpl_slice_points) < 3 or len(scan_slice_points) < 3:
        return 0.0
    
    # Get combined bounding box
    all_points = np.vstack([smpl_slice_points, scan_slice_points])
    x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
    z_min, z_max = all_points[:, 1].min(), all_points[:, 1].max()
    
    # Add small padding
    padding = max(x_max - x_min, z_max - z_min) * 0.1
    x_min -= padding; x_max += padding
    z_min -= padding; z_max += padding
    
    # Create grid
    x_grid = np.linspace(x_min, x_max, grid_resolution)
    z_grid = np.linspace(z_min, z_max, grid_resolution)
    xx, zz = np.meshgrid(x_grid, z_grid)
    grid_points = np.stack([xx.ravel(), zz.ravel()], axis=1)
    
    # Create binary masks using convex hulls
    try:
        smpl_hull = ConvexHull(smpl_slice_points)
        scan_hull = ConvexHull(scan_slice_points)
        
        # Check which grid points are inside each hull
        smpl_mask = points_in_convex_hull(grid_points, smpl_slice_points, smpl_hull)
        scan_mask = points_in_convex_hull(grid_points, scan_slice_points, scan_hull)
        
        # Compute DICE coefficient: 2 * |A ∩ B| / (|A| + |B|)
        intersection = np.sum(smpl_mask & scan_mask)
        union_size = np.sum(smpl_mask) + np.sum(scan_mask)
        
        if union_size == 0:
            return 0.0
        
        dice_score = 2.0 * intersection / union_size
        return dice_score
        
    except:
        # Fallback: use bounding box overlap
        smpl_x_min, smpl_x_max = smpl_slice_points[:, 0].min(), smpl_slice_points[:, 0].max()
        smpl_z_min, smpl_z_max = smpl_slice_points[:, 1].min(), smpl_slice_points[:, 1].max()
        scan_x_min, scan_x_max = scan_slice_points[:, 0].min(), scan_slice_points[:, 0].max()
        scan_z_min, scan_z_max = scan_slice_points[:, 1].min(), scan_slice_points[:, 1].max()
        
        # Intersection rectangle
        x_overlap = max(0, min(smpl_x_max, scan_x_max) - max(smpl_x_min, scan_x_min))
        z_overlap = max(0, min(smpl_z_max, scan_z_max) - max(smpl_z_min, scan_z_min))
        intersection_area = x_overlap * z_overlap
        
        # Union area
        smpl_area = (smpl_x_max - smpl_x_min) * (smpl_z_max - smpl_z_min)
        scan_area = (scan_x_max - scan_x_min) * (scan_z_max - scan_z_min)
        union_area = smpl_area + scan_area
        
        if union_area == 0:
            return 0.0
        
        return 2.0 * intersection_area / union_area

def points_in_convex_hull(points, hull_points, hull):
    """
    Check which points are inside a convex hull
    """
    from scipy.spatial.distance import cdist
    
    # Simple approach: check if point is on the correct side of all hull facets
    try:
        # For 2D convex hull, use matplotlib's path
        from matplotlib.path import Path
        
        # Get hull vertices in correct order
        hull_vertices = hull_points[hull.vertices]
        path = Path(hull_vertices)
        inside = path.contains_points(points)
        return inside
        
    except:
        # Fallback: conservative approach
        return np.zeros(len(points), dtype=bool)

def compute_slice_orientation_similarity(smpl_slice_points, scan_slice_points):
    """
    Compute orientation similarity using PCA-based principal axes
    
    Args:
        smpl_slice_points: (N, 2) points in X-Z plane for SMPL
        scan_slice_points: (M, 2) points in X-Z plane for scan
    
    Returns:
        orientation_score: orientation similarity [0, 1]
    """
    if len(smpl_slice_points) < 3 or len(scan_slice_points) < 3:
        return 0.0
    
    try:
        # Center the points
        smpl_centered = smpl_slice_points - np.mean(smpl_slice_points, axis=0)
        scan_centered = scan_slice_points - np.mean(scan_slice_points, axis=0)
        
        # Compute covariance matrices
        smpl_cov = np.cov(smpl_centered.T)
        scan_cov = np.cov(scan_centered.T)
        
        # Get principal axes (eigenvectors)
        smpl_eigenvals, smpl_eigenvecs = np.linalg.eigh(smpl_cov)
        scan_eigenvals, scan_eigenvecs = np.linalg.eigh(scan_cov)
        
        # Sort by eigenvalues (largest first)
        smpl_order = np.argsort(smpl_eigenvals)[::-1]
        scan_order = np.argsort(scan_eigenvals)[::-1]
        
        smpl_principal = smpl_eigenvecs[:, smpl_order[0]]  # Major axis
        scan_principal = scan_eigenvecs[:, scan_order[0]]  # Major axis
        
        # Compute angle between principal axes
        # Note: eigenvectors can point in either direction, so use absolute dot product
        dot_product = np.abs(np.dot(smpl_principal, scan_principal))
        dot_product = np.clip(dot_product, 0, 1)  # Avoid numerical issues
        
        # Convert to angle
        angle_diff = np.arccos(dot_product)
        
        # Convert angle to similarity score (0 = orthogonal, 1 = aligned)
        # Use cosine similarity: cos(0) = 1, cos(π/2) = 0
        orientation_score = np.cos(angle_diff)
        
        return max(0, orientation_score)
        
    except:
        # Fallback: return neutral score
        return 0.5

def compute_overlap_orientation_profile(vertices, num_slices=50):
    """
    Compute overlap and orientation profiles for body
    
    Args:
        vertices: (N, 3) array of 3D points
        num_slices: number of horizontal slices
    
    Returns:
        heights: height percentiles (0 to 1)
        slice_data: list of (slice_points_xz) for each height slice
    """
    # Get height range
    min_height = vertices[:, 1].min()  # Assuming Y is up
    max_height = vertices[:, 1].max()
    
    # Create height slices
    height_levels = np.linspace(min_height, max_height, num_slices + 1)
    heights = np.linspace(0, 1, num_slices)
    
    slice_data = []
    
    for i in range(num_slices):
        # Get points in this height slice
        h_bottom = height_levels[i]
        h_top = height_levels[i + 1]
        
        in_slice = (vertices[:, 1] >= h_bottom) & (vertices[:, 1] < h_top)
        slice_points = vertices[in_slice]
        
        if len(slice_points) > 0:
            # Project to X-Z plane
            slice_points_xz = slice_points[:, [0, 2]]
        else:
            slice_points_xz = np.empty((0, 2))
        
        slice_data.append(slice_points_xz)
    
    return heights, slice_data

def compare_overlap_orientation_profiles(smpl_vertices, scan_vertices, num_slices=50, plot=False):
    """
    Compare overlap and orientation between SMPL and scan using Option 3 (minimum)
    
    Returns:
        registration_score: single score = min(overlap_score, orientation_score)
        overlap_score: average DICE overlap across slices
        orientation_score: average orientation similarity across slices
        detailed_scores: per-slice breakdown
    """
    # Get slice data for both meshes
    heights, smpl_slices = compute_overlap_orientation_profile(smpl_vertices, num_slices)
    _, scan_slices = compute_overlap_orientation_profile(scan_vertices, num_slices)
    
    overlap_scores = []
    orientation_scores = []
    slice_details = []
    
    # Compare each height slice
    for i in range(num_slices):
        smpl_slice = smpl_slices[i]
        scan_slice = scan_slices[i]
        
        # Compute overlap (DICE)
        overlap = compute_slice_overlap_dice(smpl_slice, scan_slice)
        
        # Compute orientation similarity
        orientation = compute_slice_orientation_similarity(smpl_slice, scan_slice)
        
        overlap_scores.append(overlap)
        orientation_scores.append(orientation)
        
        slice_details.append({
            'height': heights[i],
            'overlap': overlap,
            'orientation': orientation,
            'slice_score': min(overlap, orientation)  # Option 3: minimum
        })
    
    # Overall scores
    overall_overlap = np.mean(overlap_scores)
    overall_orientation = np.mean(orientation_scores)
    
    # Option 3: Registration quality is minimum of the two aspects
    registration_score = min(overall_overlap, overall_orientation)
    
    if plot:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Overlap scores per slice
        ax1.plot(heights, overlap_scores, 'g-', label='Overlap (DICE)', linewidth=2, marker='o')
        ax1.set_xlabel('Height (normalized)')
        ax1.set_ylabel('DICE Overlap Score')
        ax1.set_title(f'Overlap Profile (Mean: {overall_overlap:.3f})')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Plot 2: Orientation scores per slice
        ax2.plot(heights, orientation_scores, 'b-', label='Orientation', linewidth=2, marker='s')
        ax2.set_xlabel('Height (normalized)')
        ax2.set_ylabel('Orientation Similarity')
        ax2.set_title(f'Orientation Profile (Mean: {overall_orientation:.3f})')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)
        
        # Plot 3: Per-slice minimum scores
        slice_mins = [min(o, r) for o, r in zip(overlap_scores, orientation_scores)]
        ax3.plot(heights, slice_mins, 'r-', label='Min(Overlap, Orientation)', linewidth=2, marker='^')
        ax3.set_xlabel('Height (normalized)')
        ax3.set_ylabel('Slice Registration Score')
        ax3.set_title(f'Per-Slice Quality (Option 3)')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1)
        
        # Plot 4: Combined view
        ax4.plot(heights, overlap_scores, 'g-', label=f'Overlap ({overall_overlap:.3f})', linewidth=2)
        ax4.plot(heights, orientation_scores, 'b-', label=f'Orientation ({overall_orientation:.3f})', linewidth=2)
        ax4.axhline(y=registration_score, color='r', linestyle='--', 
                   label=f'Final Score ({registration_score:.3f})', linewidth=2)
        ax4.set_xlabel('Height (normalized)')
        ax4.set_ylabel('Similarity Score')
        ax4.set_title('Registration Quality Assessment')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 1)
        
        plt.suptitle(f'Overlap + Orientation Registration Assessment\nFinal Score: {registration_score:.3f}', fontsize=14)
        plt.tight_layout()
        plt.show()
    
    return registration_score, overall_overlap, overall_orientation, slice_details

def interpret_registration_quality(registration_score, overlap_score, orientation_score):
    """
    Interpret the registration quality with diagnostic information
    """
    # Determine which aspect is the limiting factor
    limiting_factor = "overlap" if overlap_score < orientation_score else "orientation"
    
    if registration_score > 0.9:
        quality = "Excellent"
        detail = "Both overlap and orientation are excellent"
    elif registration_score > 0.8:
        quality = "Very Good"
        detail = "Both aspects are very good"
    elif registration_score > 0.7:
        quality = "Good"
        detail = "Both aspects are acceptable"
    elif registration_score > 0.6:
        quality = "Fair"
        detail = f"Limited by {limiting_factor} ({min(overlap_score, orientation_score):.3f})"
    elif registration_score > 0.4:
        quality = "Poor"
        detail = f"Poor {limiting_factor} ({min(overlap_score, orientation_score):.3f})"
    else:
        quality = "Very Poor"
        detail = f"Very poor {limiting_factor} - likely anatomically incorrect"
    
    return quality, detail


import numpy as np
from scipy.spatial import ConvexHull

def slice_orientation_similarity(scan_verts,
                                 smpl_verts,
                                 N_slices=40,
                                 thickness_ratio=1.5,
                                 sigma_theta=0.4,   # radians (~23 deg)
                                 alpha=0.20,
                                 beta=0.7,
                                 min_points_per_slice=8,
                                 debug=False):
    """
    Compute a slice-based orientation+centroid similarity between two 3D bodies.

    Inputs:
        scan_verts : (N,3) numpy array of scan points
        smpl_verts : (M,3) numpy array of SMPL vertices
        N_slices : number of slices along body axis (default 40)
        thickness_ratio : how thick each slice is relative to (extent/N_slices)
        sigma_theta : orientation kernel width in radians
        alpha : centroid normalization factor (centroid tol = alpha * sqrt(area))
        beta : exponent mixing weight for orientation vs centroid (0..1)
               larger beta => more weight to orientation
        min_points_per_slice : ignore slices with less than this many points in both sets
        debug : if True, return (score, per_slice_dict) for inspection

    Returns:
        score : float in (0,1], higher = more similar
        (if debug=True) also returns per-slice breakdown dictionary
    """

    # --- basic validation
    scan_verts = np.asarray(scan_verts).reshape(-1, 3)
    smpl_verts = np.asarray(smpl_verts).reshape(-1, 3)
    if scan_verts.shape[0] < 3 or smpl_verts.shape[0] < 3:
        return 0.0 if not debug else (0.0, {})

    # --- compute a shared body axis via PCA on the combined cloud
    combined = np.vstack([scan_verts, smpl_verts])
    centroid = combined.mean(axis=0)
    # center
    C = combined - centroid
    # compute principal directions via SVD
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    axis = Vt[0]  # main principal axis (unit length)
    # ensure axis is unit
    axis = axis / np.linalg.norm(axis)

    # create orthonormal basis (e1, e2) for slice plane
    # pick an arbitrary vector not collinear with axis
    arb = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(arb, axis)) > 0.9:
        arb = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, arb)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    e2 /= np.linalg.norm(e2)

    # compute scalar coordinates along axis for combined points
    t_comb = np.dot(combined - centroid, axis)
    t_min, t_max = t_comb.min(), t_comb.max()
    body_length = max(1e-6, t_max - t_min)
    slice_step = body_length / N_slices
    thickness = slice_step * thickness_ratio

    # precompute t coords for each set
    t_scan = np.dot(scan_verts - centroid, axis)
    t_smpl = np.dot(smpl_verts - centroid, axis)

    # accumulators for weighted geometric mean
    weighted_log_sum = 0.0
    total_weight = 0.0

    per_slice = []  # for debugging / inspection

    for i in range(N_slices):
        t_center = t_min + (i + 0.5) * slice_step

        # select points within slice thickness
        mask_scan = np.abs(t_scan - t_center) <= (thickness / 2.0)
        mask_smpl = np.abs(t_smpl - t_center) <= (thickness / 2.0)
        pts_scan = scan_verts[mask_scan]
        pts_smpl = smpl_verts[mask_smpl]

        # skip slices that are essentially empty
        if (pts_scan.shape[0] < min_points_per_slice) and (pts_smpl.shape[0] < min_points_per_slice):
            continue

        # project onto slice plane coordinates centered at slice center point
        slice_center_point = centroid + axis * t_center

        def project_to_plane(pts):
            rel = pts - slice_center_point  # (k,3)
            x = np.dot(rel, e1)
            y = np.dot(rel, e2)
            return np.stack([x, y], axis=1)  # (k,2)

        proj_scan = project_to_plane(pts_scan) if pts_scan.shape[0] > 0 else np.zeros((0, 2))
        proj_smpl = project_to_plane(pts_smpl) if pts_smpl.shape[0] > 0 else np.zeros((0, 2))

        # compute convex hull areas (2D). handle small counts
        def convex_area(pts2d):
            if pts2d.shape[0] < 3:
                return 0.0
            try:
                hull = ConvexHull(pts2d)
                return hull.volume  # in 2D 'volume' is area
            except Exception:
                # fallback to zero area if hull fails
                return 0.0

        area_scan = convex_area(proj_scan)
        area_smpl = convex_area(proj_smpl)
        weight = max(area_scan, area_smpl)
        if weight <= 0:
            # if both zero area but there are points, we can fallback to approximate area via variance
            # approximate width ~ sqrt(var_x*var_y)
            def approx_area(pts2d):
                if pts2d.shape[0] < 2:
                    return 0.0
                vx = pts2d[:, 0].var()
                vy = pts2d[:, 1].var()
                return max(1e-8, np.sqrt(vx * vy))
            area_scan = area_scan or approx_area(proj_scan)
            area_smpl = area_smpl or approx_area(proj_smpl)
            weight = max(area_scan, area_smpl)
            if weight <= 0:
                continue

        # compute principal orientation (2D PCA via SVD) for each projected cloud
        def principal_axis_angle(pts2d):
            if pts2d.shape[0] < 2:
                return 0.0, np.array([1.0, 0.0])
            C2 = pts2d - pts2d.mean(axis=0)
            U2, S2, Vt2 = np.linalg.svd(C2, full_matrices=False)
            principal = Vt2[0]  # direction vector (2,)
            angle = np.arctan2(principal[1], principal[0])  # angle in [-pi, pi]
            return angle, principal

        ang_scan, u_scan = principal_axis_angle(proj_scan)
        ang_smpl, u_smpl = principal_axis_angle(proj_smpl)

        # orientation difference: handle 180-degree ambiguity by taking the smaller angle
        delta_ang = np.abs(ang_scan - ang_smpl)
        delta_ang = np.mod(delta_ang, np.pi)  # wrap to [0, pi)
        if delta_ang > (np.pi / 2):
            # flip to the supplementary angle (since axes are directionless)
            delta_ang = np.pi - delta_ang

        # orientation similarity (Gaussian kernel)
        s_theta = np.exp(- (delta_ang / (sigma_theta + 1e-12)) ** 2)

        # centroid distance in plane
        def planar_centroid(pts2d):
            if pts2d.shape[0] == 0:
                return np.array([0.0, 0.0])
            return pts2d.mean(axis=0)
        cen_scan = planar_centroid(proj_scan)
        cen_smpl = planar_centroid(proj_smpl)
        d = np.linalg.norm(cen_scan - cen_smpl)

        # normalization width (local scale)
        w = np.sqrt(max(area_scan, area_smpl))
        denom = (alpha * (w + 1e-12))
        s_c = np.exp(- (d / denom) ** 2)

        # combine orientation and centroid score
        s_slice = (s_theta ** beta) * (s_c ** (1.0 - beta))

        # accumulate weighted log for geometric mean
        weighted_log_sum += weight * np.log(max(s_slice, 1e-12))
        total_weight += weight

        per_slice.append({
            'i': i,
            't_center': float(t_center),
            'area_scan': float(area_scan),
            'area_smpl': float(area_smpl),
            'delta_ang_deg': float(np.degrees(delta_ang)),
            'centroid_dist': float(d),
            's_theta': float(s_theta),
            's_c': float(s_c),
            's_slice': float(s_slice),
            'weight': float(weight),
        })

    if total_weight <= 0:
        score = 0.0
    else:
        score = float(np.exp(weighted_log_sum / total_weight))

    if debug:
        return score, per_slice
    return score

# Main evaluation function
def evaluate_registration_overlap_orientation(smpl_vertices, scan_vertices, num_slices=50, plot=False):
    """
    Evaluate SMPL registration quality using overlap + orientation approach
    
    Returns:
        registration_score: single quality score [0, 1]
    """
    registration_score, overlap_score, orientation_score, slice_details = compare_overlap_orientation_profiles(
        smpl_vertices, scan_vertices, num_slices, plot
    )
    
    quality, detail = interpret_registration_quality(registration_score, overlap_score, orientation_score)
    
    print(f"Registration Quality Assessment:")
    print(f"  Overlap Score: {overlap_score:.3f}")
    print(f"  Orientation Score: {orientation_score:.3f}")
    print(f"  Final Score: {registration_score:.3f} ({quality})")
    print(f"  Details: {detail}")
    
    return registration_score






















#########################################################################################
#                      Main function class for registration pipeline
#########################################################################################

## import necessary functions for pose detection
from utils_python.utils_pose_correction import run_with_memory_cleanup, estimate_pose_and_update_body_params_LBFGS


class FastRegPipeline:
    """
    Elegant FastReg pipeline for human mesh registration.
    Designed for both single processing and batch processing.
    """
    
    def __init__(self, verbose=0, num_iterations=1000, downsampling=None):
        """
        Initialize pipeline with global settings.
        
        Args:
            verbose: 0=silent, 1=show output and visualizations
            num_iterations: Number of optimization iterations
            downsampling: Vertex count for downsampling (None=no downsampling)
        """
        self.verbose = verbose
        self.num_iterations = num_iterations
        self.downsampling = downsampling
        
        # Pipeline state
        self.bm = None
        self.faces = None
        self.config = None
        
    def setup_config(self, obj_file_name, input_dir, output_dir, gender, model_name):
        """
        Setup configuration for current processing task.
        
        Args:
            obj_file_name: Name of the input mesh file
            input_dir: Directory containing input file
            output_dir: Directory for output files
            gender: 'male', 'female', or 'neutral'
            model_name: 'smpl', 'smplh', or 'smplx'
            
        Returns:
            config: Configuration object
        """
        self.config = Config(
            obj_file_name=obj_file_name, 
            input_dir=input_dir, 
            output_dir=output_dir,
            gender=gender, 
            model_name=model_name
        )
        return self.config
    
    def step1_load_parameters(self):
        """Step 1: Load SMPL model and initial parameters."""
        if self.verbose >= 0:
            print("################################")
            print('Step 1: Loading parameters')
            print("################################")
        
        # Load model
        self.bm, self.faces = load_body_model(self.config)
        
        # Load initial parameters
        body_params, _, smpl_vertices0 = load_amass_parameters(self.config, self.bm)
        
        if self.verbose >= 0:
            print("Template prepared")
        
        # Handle downsampling if requested
        if self.downsampling is not None:
            downsample_mesh(self.config.obj_file, self.downsampling, self.config.downsampled_file)
            self.config.obj_file = self.config.downsampled_file
            
        return body_params, smpl_vertices0
    
    def step2_align_mesh(self, smpl_vertices0):
        """Step 2: Align input mesh to template mesh."""
        if self.verbose >= 0:
            print("################################")
            print('Step 2: Aligning input mesh to template mesh')
            print("################################")
        
        aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = \
            load_align_and_transform_mesh_with_mass_preservation(self.config, smpl_vertices0)
        
        if self.verbose >= 1:
            print("Aligned mesh prepared")
            print("Centroid of aligned vertices:", np.mean(aligned_input_vertices, axis=0))
            print("Centroid of aligned mesh:", np.mean(np.asarray(transformed_mesh.vertices), axis=0))
        
        # Save aligned vertices
        save_vertices_numpy(aligned_input_vertices, self.config.aligned_vertices)
        
        return aligned_input_vertices, original_vertices, transformed_mesh, original_faces, transformation
    
    def step3_optimize_translation(self, aligned_input_vertices, body_params):
        """Step 3: Optimize translation parameters."""
        if self.verbose >= 0:
            print("################################")
            print('Step 3: Optimizing translation')
            print("################################")
        
        body_params = optimize_body_parameters(
            aligned_input_vertices,
            body_params,
            self.bm,
            ['trans'],
            num_iterations=300,
            learning_rate=0.1
        )
        
        return body_params
    
    def step4_create_projections(self, transformed_mesh, original_faces):
        """Step 4: Create mesh projections for pose detection."""
        if self.verbose >= 0:
            print("################################")
            print('Step 4: Creating mesh projections for pose detection')
            print("################################")
        
        projection_info = create_mesh_projections(
            transformed_mesh,
            original_faces,
            output_dir=self.config.object_dir,
            resolution=1200,
            add_calibration=True
        )
        
        return projection_info
    
    def step5_estimate_pose(self, aligned_input_vertices, projection_info, body_params):
        """Step 5: Estimate pose from projections and optimize."""
        if self.verbose >= 0:
            print("################################")
            print('Step 5: Estimating pose and optimizing keypoints')
            print("################################")
        
        # Estimate pose from projections
        smpl_landmarks = estimate_pose_from_point_cloud(
            self.config,
            aligned_input_vertices,
            projection_info,
            verbose=self.verbose
        )
        
        # Optimize using VPoser
        optimized_params = run_with_memory_cleanup(
            estimate_pose_and_update_body_params_LBFGS,
            smpl_landmarks,
            body_params,
            self.config,
            device=comp_device
        )
        
        # Generate optimized mesh
        body_output = self.bm(**optimized_params)
        optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], self.faces, colors['red'])
        smpl_vertices = open3d_mesh_vertices(optimized_mesh)
        
        # Visualize if verbose
        if self.verbose >= 1:
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=self.verbose)
        
        return optimized_params, smpl_vertices
    
    def step6_optimize_full_body(self, aligned_input_vertices, optimized_params):
        """Step 6: Optimize full body parameters."""
        if self.verbose >= 0:
            print("################################")
            print('Step 6: Optimizing full body parameters')
            print("################################")
        
        optimized_params = optimize_body_parameters(
            aligned_input_vertices,
            optimized_params,
            self.bm,
            self.config.to_optimize['first_stage'],
            num_iterations=self.num_iterations,
            learning_rate=0.005
        )
        
        # Generate final mesh
        body_output = self.bm(**optimized_params)
        optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], self.faces, colors['red'])
        smpl_vertices = open3d_mesh_vertices(optimized_mesh)
        
        return optimized_params, smpl_vertices
    
    def step7_establish_correspondence(self, smpl_vertices, transformed_mesh):
        """Step 7: Establish correspondence between meshes."""
        if self.verbose >= 0:
            print("################################")
            print('Step 7: Establishing correspondence between meshes')
            print("################################")
        
        dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
        
        # Find correspondence
        correspondence = spatial_filter_correspondence(
            smpl_vertices,
            dense_aligned_input_vertices,
            scale_factor=50.0
        )
        
        target_vertices = dense_aligned_input_vertices[correspondence]
        
        return correspondence, target_vertices, dense_aligned_input_vertices
    
    def step8_finetune_parameters(self, target_vertices, optimized_params):
        """Step 8: Fine-tune parameters using correspondence."""
        if self.verbose >=0:
            print("################################")
            print('Step 8: Fine-tuning parameters using correspondence')
            print("################################")
        
        optimized_params = finetune_optimized_body_parameters(
            target_vertices,
            optimized_params,
            self.bm,
            self.config.to_optimize['first_stage'],
            num_iterations=1000,
            learning_rate=0.005
        )
        
        return optimized_params
    
    def step9_save_results(self, optimized_params, smpl_vertices, aligned_input_vertices, 
                          original_vertices, correspondence, transformation):
        """Step 9: Save final results and parameters."""
        if self.verbose >= 0:
            print("################################")
            print('Step 9: Saving results')
            print("################################")
        
        # Save optimized parameters
        
        torch.save(optimized_params, self.config.parameter_file)
        
        # Final visualization
        if self.verbose >= 1:
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, 
                                           shift_distance=0, verbose=self.verbose)
        
        # Save correspondence and transformations
        original_target_vertices = original_vertices[correspondence]
        smpl_to_original(self.bm, optimized_params, smpl_vertices, aligned_input_vertices,
                        original_target_vertices, correspondence, transformation, self.config,
                        verbose=self.verbose)
        
        if self.verbose >= 1:
            print("Correspondence saved as correspondence.npy")
    
    def step10_evaluate_quality(self, smpl_vertices, dense_aligned_input_vertices):
        """Step 10: Evaluate correspondence quality."""
        if self.verbose >= 0:
            print("################################")
            print('Step 10: Evaluating correspondence quality')
            print("################################")
        
        # Re-establish correspondence for evaluation
        correspondence = spatial_filter_correspondence(
            smpl_vertices,
            dense_aligned_input_vertices,
            scale_factor=50.0
        )
        
        # Visualize quality
        visualize_correspondence_quality(
            smpl_vertices,
            dense_aligned_input_vertices,
            correspondence,
            output_path=self.config.error_file,
            verbose=self.verbose
        )
        
        return correspondence
    
    def process_single(self, obj_file_name, input_dir, output_dir, gender, model_name):
        """
        Process a single mesh file through the complete pipeline.
        
        Args:
            obj_file_name: Name of the input mesh file
            input_dir: Directory containing input file
            output_dir: Directory for output files
            gender: 'male', 'female', or 'neutral'
            model_name: 'smpl', 'smplh', or 'smplx'
            
        Returns:
            dict: Results including optimized parameters and correspondence
        """
        try:
            # Setup
            self.setup_config(obj_file_name, input_dir, output_dir, gender, model_name)
            
            # Execute pipeline steps
            body_params, smpl_vertices0 = self.step1_load_parameters()
            
            aligned_input_vertices, original_vertices, transformed_mesh, original_faces, transformation = \
                self.step2_align_mesh(smpl_vertices0)
            
            body_params = self.step3_optimize_translation(aligned_input_vertices, body_params)
            
            projection_info = self.step4_create_projections(transformed_mesh, original_faces)
            
            optimized_params, smpl_vertices = self.step5_estimate_pose(
                aligned_input_vertices, projection_info, body_params)
            
            optimized_params, smpl_vertices = self.step6_optimize_full_body(
                aligned_input_vertices, optimized_params)
            
            correspondence, target_vertices, dense_aligned_input_vertices = \
                self.step7_establish_correspondence(smpl_vertices, transformed_mesh)
            
            optimized_params = self.step8_finetune_parameters(target_vertices, optimized_params)
            
            self.step9_save_results(optimized_params, smpl_vertices, aligned_input_vertices,
                                  original_vertices, correspondence, transformation)
            
            final_correspondence = self.step10_evaluate_quality(smpl_vertices, dense_aligned_input_vertices)
            
            if self.verbose >= 1:
                print(f"✅ Successfully processed: {obj_file_name}")
            
            return {
                'success': True,
                'optimized_params': optimized_params,
                'correspondence': final_correspondence,
                'smpl_vertices': smpl_vertices,
                'config': self.config
            }
            
        except Exception as e:
            if self.verbose >= 1:
                print(f"❌ Error processing {obj_file_name}: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'obj_file_name': obj_file_name
            }
    
    def process_batch(self, file_configs):
        """
        Process multiple files in batch.
        
        Args:
            file_configs: List of dictionaries, each containing:
                - obj_file_name: Input file name
                - input_dir: Input directory
                - output_dir: Output directory  
                - gender: Gender specification
                - model_name: Model type
                
        Returns:
            list: Results for each processed file
        """
        results = []
        total_files = len(file_configs)
        
        if self.verbose >= 1:
            print(f"🚀 Starting batch processing of {total_files} files...")
        
        for i, config in enumerate(file_configs, 1):
            if self.verbose >= 1:
                print(f"\n📁 Processing file {i}/{total_files}: {config['obj_file_name']}")
            
            result = self.process_single(**config)
            result['batch_index'] = i
            results.append(result)
            
            # Summary for batch processing
            if self.verbose >= 1:
                status = "✅ Success" if result['success'] else "❌ Failed"
                print(f"   {status}")
        
        # Batch summary
        if self.verbose >= 1:
            successful = sum(1 for r in results if r['success'])
            print(f"\n📊 Batch Summary: {successful}/{total_files} files processed successfully")
        
        return results

 




### code for downsampling the original mesh wiht colors and textures. import numpy as np
import open3d as o3d
import os
from pathlib import Path

def downsample_mesh_complete(input_file_path, target_vertex_count, output_file_path=None, preserve_colors=True, preserve_normals=True):
    """
    Robustly downsample a complete mesh with Open3D.
    
    Parameters:
    -----------
    input_file_path : str
        Path to the input mesh file
    target_vertex_count : int
        Target number of vertices after downsampling
    output_file_path : str, optional
        Path to save the downsampled mesh. If None, returns the mesh object
    preserve_colors : bool
        Whether to preserve vertex/face colors during downsampling
    preserve_normals : bool
        Whether to preserve vertex/face normals during downsampling
    
    Returns:
    --------
    tuple: (vertices, faces, colors, mesh_info)
        - vertices: np.array of vertex coordinates
        - faces: np.array of face indices
        - colors: np.array of vertex colors (None if no colors)
        - mesh_info: dict with mesh properties
    """
    mesh = o3d.io.read_triangle_mesh(input_file_path, enable_post_processing=False)
    if mesh.is_empty():
        raise ValueError(f"Open3D could not load mesh: {input_file_path}")

    initial_vertex_count = len(mesh.vertices)
    initial_face_count = len(mesh.triangles)
    has_colors = mesh.has_vertex_colors()

    print(f"Initial mesh: {initial_vertex_count} vertices, {initial_face_count} faces")

    if initial_vertex_count > target_vertex_count and initial_face_count > 0:
        target_triangles = max(target_vertex_count * 2, 4)
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
    elif initial_vertex_count > target_vertex_count:
        pcd = o3d.geometry.PointCloud()
        pcd.points = mesh.vertices
        if has_colors:
            pcd.colors = mesh.vertex_colors
        voxel_size = 0.01 * (initial_vertex_count / target_vertex_count) ** (1 / 3)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        mesh = make_o3d_triangle_mesh(np.asarray(pcd.points))
        if pcd.has_colors():
            mesh.vertex_colors = pcd.colors

    vertices = np.asarray(mesh.vertices)
    if len(vertices) > target_vertex_count:
        indices = np.linspace(0, len(vertices) - 1, target_vertex_count, dtype=int)
        vertices = vertices[indices]
        colors_out = np.asarray(mesh.vertex_colors)[indices] if mesh.has_vertex_colors() else None
        faces = None
    else:
        colors_out = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
        faces = np.asarray(mesh.triangles) if len(mesh.triangles) > 0 else None

    mesh_info = {
        'has_colors': colors_out is not None,
        'has_faces': faces is not None,
        'has_normals': mesh.has_vertex_normals(),
        'original_vertex_count': initial_vertex_count,
        'final_vertex_count': len(vertices)
    }

    if output_file_path is not None:
        o3d.io.write_triangle_mesh(output_file_path, mesh)

    return vertices, faces, colors_out, mesh_info

def _fallback_open3d_downsampling(input_file_path, target_vertex_count):
    """Fallback method using Open3D."""
    
    print("Using Open3D fallback downsampling...")
    
    try:
        mesh = o3d.io.read_triangle_mesh(input_file_path)
        vertices = np.asarray(mesh.vertices)
        
        if len(vertices) <= target_vertex_count:
            faces = np.asarray(mesh.triangles) if len(mesh.triangles) > 0 else None
            colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
        else:
            # Simple uniform sampling
            step = len(vertices) // target_vertex_count
            indices = np.arange(0, len(vertices), step)[:target_vertex_count]
            vertices = vertices[indices]
            faces = None  # Open3D fallback loses topology
            colors = np.asarray(mesh.vertex_colors)[indices] if mesh.has_vertex_colors() else None
        
        mesh_info = {
            'has_colors': colors is not None,
            'has_faces': faces is not None,
            'has_normals': False,
            'original_vertex_count': len(np.asarray(mesh.vertices)),
            'final_vertex_count': len(vertices),
            'fallback_method': 'open3d'
        }
        
        return vertices, faces, colors, mesh_info
        
    except Exception as e:
        print(f"Open3D fallback also failed: {e}")
        raise RuntimeError("All downsampling methods failed")

# Updated integration function
def load_and_downsample_mesh(config, target_count=10000):
    """
    Load and downsample mesh with full attribute preservation.
    
    Parameters:
    -----------
    config : Config object
        Configuration object with obj_file path
    target_count : int
        Target number of vertices
        
    Returns:
    --------
    dict: Complete mesh data including all attributes
    """
    
    print(f"Loading and downsampling mesh: {config.obj_file}")
    
    # Generate output filename for downsampled mesh
    input_path = Path(config.obj_file)
    output_filename = f"{input_path.stem}_downsampled_{target_count}{input_path.suffix}"
    output_path = input_path.parent / output_filename
    
    # Downsample the complete mesh
    vertices, faces, colors, mesh_info = downsample_mesh_complete(
        config.obj_file,
        target_count,
        output_file_path=str(output_path)
    )
    
    print(f"Downsampling complete:")
    print(f"  Original vertices: {mesh_info['original_vertex_count']}")
    print(f"  Final vertices: {mesh_info['final_vertex_count']}")
    print(f"  Reduction ratio: {mesh_info.get('decimation_ratio', 'N/A'):.3f}")
    print(f"  Has colors: {mesh_info['has_colors']}")
    print(f"  Has faces: {mesh_info['has_faces']}")
    
    # Update config to point to downsampled mesh for subsequent operations
    config.downsampled_file = str(output_path)
    
    return {
        'vertices': vertices,
        'faces': faces,
        'colors': colors,
        'mesh_info': mesh_info,
        'downsampled_file_path': str(output_path),
        'original_file_path': config.obj_file
    }

# Example usage in your existing workflow
def updated_mesh_processing_workflow(config, target_count=10000):
    """
    Updated workflow that properly handles complete mesh downsampling.
    """
    
    # Load original mesh info
    extension = config.obj_file.split('.')[-1].lower()
    print(f"Processing {extension} file: {config.obj_file}")
    
    # Check if downsampling is needed
    if extension in ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']:
        # Quick vertex count check
        temp_mesh = o3d.io.read_triangle_mesh(config.obj_file)
        input_count = len(temp_mesh.vertices)
        print(f"Original mesh has {input_count} vertices")
        
        if input_count > target_count:
            print(f"Downsampling from {input_count} to {target_count} vertices...")
            
            # Use the complete downsampling function
            mesh_data = load_and_downsample_mesh(config, target_count)
            
            # Update config to use downsampled mesh
            config.obj_file = mesh_data['downsampled_file_path']
            
            print(f"Updated config.obj_file to: {config.obj_file}")
            
            return mesh_data
        else:
            print("No downsampling needed")
            return {
                'vertices': np.asarray(temp_mesh.vertices),
                'faces': np.asarray(temp_mesh.triangles) if len(temp_mesh.triangles) > 0 else None,
                'colors': np.asarray(temp_mesh.vertex_colors) if temp_mesh.has_vertex_colors() else None,
                'mesh_info': {
                    'has_colors': temp_mesh.has_vertex_colors(),
                    'has_faces': len(temp_mesh.triangles) > 0,
                    'original_vertex_count': input_count,
                    'final_vertex_count': input_count
                },
                'downsampled_file_path': config.obj_file,
                'original_file_path': config.obj_file
            }
    else:
        raise ValueError(f"Unsupported file format: {extension}")

 
   
   
   
