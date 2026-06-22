import gc
import json
import os
import os.path as osp
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import mediapipe.framework.formats.landmark_pb2 as landmark_pb2
import numpy as np
import open3d as o3d
import torch
import torch.optim as optim
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.ndimage import binary_fill_holes, gaussian_filter

#BodyModel, c2c, colors, compute_loss, save_vertices_for_visualization, optimized_mesh_params, save_point_clouds, align_point_cloud

# Force garbage collection to free memory
gc.collect()

# GPU setup and memory monitoring
def setup_device(device_preference=None):
    """Configure device: CUDA > MPS > CPU, with explicit override support."""
    device_preference = (device_preference or os.getenv('FASTREG_DEVICE', 'auto')).lower()
    mps_disabled = os.getenv('FASTREG_DISABLE_MPS', '0').lower() in ('1', 'true', 'yes', 'on')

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
        if mps_disabled:
            print("FASTREG_DEVICE=mps requested but FASTREG_DISABLE_MPS=1. Falling back to CPU.")
            return torch.device('cpu')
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

    if not mps_disabled:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.zeros(1, device='mps')
                print("Using Metal Performance Shaders (MPS) automatically. Set FASTREG_DISABLE_MPS=1 to force CPU.")
                return torch.device('mps')
            except Exception as e:
                print(f"MPS failed ({e}), falling back to CPU")
                return torch.device('cpu')

    print("Using CPU device.")
    return torch.device('cpu')

def print_gpu_memory():
    """Print current GPU memory usage statistics."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} memory allocated: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB")
            print(f"GPU {i} memory cached: {torch.cuda.memory_reserved(i) / 1024**2:.2f} MB")
    elif (
        hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and comp_device.type == 'mps'
    ):
        try:
            print(f"MPS memory allocated: {torch.mps.current_allocated_memory() / 1024**2:.2f} MB")
        except Exception:
            print("MPS memory monitoring unavailable.")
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


def _env_bool(name, default):
    value = os.getenv(name)
    if value in (None, ''):
        return default
    return value.lower() in ('1', 'true', 'yes', 'on')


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


@dataclass
class OptimizationConfig:
    log_interval: int = 100
    record_loss_history: bool = False
    use_torch_compile: bool = False
    adam_iterations: Optional[int] = None
    lbfgs_iterations: Optional[int] = None
    fine_tune_iterations: int = 1000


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


def make_optimization_config():
    log_interval = max(1, _env_int('FASTREG_LOG_INTERVAL', 100))
    adam_value = os.getenv('FASTREG_ADAM_ITERATIONS')
    lbfgs_value = os.getenv('FASTREG_LBFGS_ITERATIONS')

    return OptimizationConfig(
        log_interval=log_interval,
        record_loss_history=_env_bool('FASTREG_RECORD_LOSS_HISTORY', False),
        use_torch_compile=_env_bool('FASTREG_USE_TORCH_COMPILE', False),
        adam_iterations=None if adam_value in (None, '') else int(adam_value),
        lbfgs_iterations=None if lbfgs_value in (None, '') else int(lbfgs_value),
        fine_tune_iterations=_env_int('FASTREG_FINE_TUNE_ITERATIONS', 1000),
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


def print_optimization_config(optimization_config):
    print("Optimization profile:")
    print(f"  log_interval: {optimization_config.log_interval}")
    print(f"  record_loss_history: {optimization_config.record_loss_history}")
    print(f"  use_torch_compile: {optimization_config.use_torch_compile}")
    print(f"  adam_iterations: {optimization_config.adam_iterations}")
    print(f"  lbfgs_iterations: {optimization_config.lbfgs_iterations}")
    print(f"  fine_tune_iterations: {optimization_config.fine_tune_iterations}")





# Get the current working directory


from utils_python.body_model import BodyModel, resolve_body_model_file
from utils_python.utils_visualization import (
    visualize_two_point_clouds_stable,
    visualize_two_point_clouds_plain,
    visualize_point_cloud_plain,
    visualize_correspondence_quality,
    visualize_sparse_to_dense_correspondence,
    create_focused_correspondence_view,
    visualize_high_error_regions,
    visualize_error_distribution_with_highlights,
    analyze_and_visualize_errors,
    classify_body_region,
)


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
        self.vposer_body_model_dir = resolve_body_model_file(self.support_dir, model_name, gender)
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
        self.transformation_UI_path = os.path.join(object_dir, "transformation_UI.json")    # transformation from original to smpl space , we will apply inverse of this transformation to the smpl vertices and joints to get them in the original space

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
        if stage not in self.to_optimize:
            raise ValueError(f"Stage {stage} not recognized. Use 'first_stage' or 'second_stage'")

        return {
            'learning_rate': self.learning_rate,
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
                'to_optimize': self.to_optimize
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
    bm_fname = resolve_body_model_file(config.support_dir, config.model_name, config.subject_gender)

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


def load_body_parameters_pt(parameter_path, device=None):
    """
    Load saved SMPL body parameters safely across CPU, CUDA, and MPS.
    """
    device = device or comp_device
    body_params = torch.load(parameter_path, map_location='cpu')
    return {
        key: value.detach().clone().to(device) if torch.is_tensor(value) else value
        for key, value in body_params.items()
    }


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

    pose_hand_dim = int(getattr(bm, 'init_pose_hand', torch.zeros(1, 0)).shape[1])
    pose_hand_values = np.zeros((1, pose_hand_dim), dtype=np.float32)
    if pose_hand_dim > 0 and bdata['poses'].shape[1] > 66:
        available_pose_hand = bdata['poses'][0:1, 66:66 + pose_hand_dim]
        pose_hand_values[:, :available_pose_hand.shape[1]] = available_pose_hand

    betas = _load_betas(bdata['betas'], bm.num_betas, comp_device)

    # Extract parameters for frame 0 only
    body_params = {
        'root_orient': torch.Tensor(bdata['poses'][0:1, :3]).to(comp_device),          # Global root orientation
        'pose_body': torch.Tensor(bdata['poses'][0:1, 3:66]).to(comp_device),          # Body joint rotations
        'pose_hand': torch.Tensor(pose_hand_values).to(comp_device),                   # Hand joint rotations
        'trans': torch.Tensor(bdata['trans'][0:1]).to(comp_device),                    # Global body translation
        'betas': betas,                                                                # Body shape parameters
    }
    # DMPLs only for SMPL/SMPLH – smplx doesn't support them
    if config.model_name != 'smplx' and 'dmpls' in bdata and bm.num_dmpls is not None:
        dmpls = np.zeros((1, bm.num_dmpls), dtype=np.float32)
        available_dmpls = bdata['dmpls'][0:1, :bm.num_dmpls]
        dmpls[:, :available_dmpls.shape[1]] = available_dmpls
        body_params['dmpls'] = torch.Tensor(dmpls).to(comp_device)

    # Generate the body model output
    body_output = bm(**body_params)

    # Extract faces
    faces = c2c(bm.f)

    # Create the mesh with Open3D to avoid mixing native mesh backends.
    body_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['grey'])

    # Extract vertices
    vertices = open3d_mesh_vertices(body_mesh)

    return body_params,  vertices










# Get rest pose joints from SMPL model




def _chunk_min_distances(source_vertices, target_vertices, chunk_size=1024):
    """Return minimum pairwise distances without allocating the full pairwise matrix."""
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
                           chamfer_scan_to_smpl_weight=None, chamfer_chunk_size=None,
                           optimization_config=None):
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
        optimization_config: OptimizationConfig controlling opt-in faster profiles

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
    if optimization_config is None:
        optimization_config = make_optimization_config()
    active_chamfer_direction = chamfer_direction or runtime_config.chamfer_direction
    active_scan_to_smpl_weight = (
        runtime_config.chamfer_scan_to_smpl_weight
        if chamfer_scan_to_smpl_weight is None
        else chamfer_scan_to_smpl_weight
    )
    active_chunk_size = chamfer_chunk_size or runtime_config.chamfer_chunk_size
    adam_iterations = (
        num_iterations
        if optimization_config.adam_iterations is None
        else max(0, min(num_iterations, optimization_config.adam_iterations))
    )
    lbfgs_iterations = (
        max(0, num_iterations - adam_iterations)
        if optimization_config.lbfgs_iterations is None
        else max(0, optimization_config.lbfgs_iterations)
    )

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
    print("  backend: chunked torch.cdist Chamfer")
    print("Optimization settings:")
    print(f"  total_iterations: {num_iterations}")
    print(f"  adam_iterations: {adam_iterations}")
    print(f"  lbfgs_iterations: {lbfgs_iterations}")
    print(f"  log_interval: {optimization_config.log_interval}")
    print(f"  record_loss_history: {optimization_config.record_loss_history}")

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
    losses = []

    def compute_loss(active_input_vertices, iteration, total_iterations):
        # Update the parameters dictionary with current values
        for param_name, param in zip(param_names, parameters):
            params_copy[param_name] = param

        # Forward pass through the body model
        body_output = bm(**params_copy)
        model_vertices = body_output.v[0]

        iteration_chamfer_direction = active_chamfer_direction
        iteration_scan_to_smpl_weight = active_scan_to_smpl_weight
        if (
            runtime_config.final_bidirectional_fraction > 0
            and active_chamfer_direction == 'smpl_to_scan'
            and iteration >= int(total_iterations * (1.0 - runtime_config.final_bidirectional_fraction))
        ):
            iteration_chamfer_direction = 'bidirectional'
            iteration_scan_to_smpl_weight = runtime_config.final_scan_to_smpl_weight

        base_loss = chamfer_distance(
            model_vertices[segmentation_indices],
            active_input_vertices,
            register,
            correspondences,
            chunk_size=active_chunk_size,
            direction=iteration_chamfer_direction,
            scan_to_smpl_weight=iteration_scan_to_smpl_weight,
        )

        reg_loss = torch.tensor(0.0, dtype=base_loss.dtype, device=base_loss.device)
        for param_name, param in zip(param_names, parameters):
            if param_name in initial_params:
                weight = param_weights.get(param_name, 1.0)
                reg_loss = reg_loss + torch.norm(param - initial_params[param_name]) * weight

        reg_loss_weight = 0.001   # use 0 for no pose aware initialization

        loss = base_loss + reg_loss * reg_loss_weight
        return loss, base_loss, reg_loss

    if optimization_config.use_torch_compile and hasattr(torch, "compile"):
        try:
            compute_loss = torch.compile(compute_loss)
            print("torch.compile enabled for Step 6 loss function.")
        except Exception as exc:
            print(f"torch.compile setup failed ({exc}); continuing without compilation.")

    def maybe_record_loss(loss):
        if optimization_config.record_loss_history:
            losses.append(float(loss.detach().cpu()))

    def run_adam_stage(stage_name, active_input_vertices, iterations, lr):
        if iterations <= 0:
            return
        optimizer = optim.Adam(parameters, lr=lr)
        stage_start = time.time()
        print(f"{stage_name}: Adam for {iterations} iterations on {len(active_input_vertices)} points (lr={lr})")
        for iteration in range(iterations):
            optimizer.zero_grad()
            loss, base_loss, reg_loss = compute_loss(active_input_vertices, iteration, iterations)
            maybe_record_loss(loss)

            if iteration % optimization_config.log_interval == 0 or iteration == iterations - 1:
                print(
                    f"{stage_name} iter {iteration}: "
                    f"Base Loss = {base_loss.item():.6f}, "
                    f"Reg Loss = {reg_loss.item():.6f}, "
                    f"Total = {loss.item():.6f}"
                )

            loss.backward()
            optimizer.step()
        print(f"{stage_name}: Adam completed in {time.time() - stage_start:.2f} seconds")

    def run_lbfgs_stage(stage_name, active_input_vertices, iterations):
        if iterations <= 0:
            return
        optimizer = optim.LBFGS(
            parameters,
            lr=1.0,
            max_iter=iterations,
            line_search_fn='strong_wolfe',
        )
        stage_start = time.time()
        print(f"{stage_name}: LBFGS finisher for up to {iterations} steps on {len(active_input_vertices)} points")

        def closure():
            optimizer.zero_grad()
            loss, _, _ = compute_loss(active_input_vertices, iterations - 1, iterations)
            loss.backward()
            return loss

        final_loss = optimizer.step(closure)
        maybe_record_loss(final_loss)
        with torch.no_grad():
            _, final_base_loss, final_reg_loss = compute_loss(active_input_vertices, iterations - 1, iterations)
        print(
            f"{stage_name}: LBFGS completed in {time.time() - stage_start:.2f} seconds "
            f"(Base Loss = {final_base_loss.item():.6f}, Reg Loss = {final_reg_loss.item():.6f})"
        )

    run_adam_stage("Step 6 Adam", input_vertices, adam_iterations, learning_rate)
    run_lbfgs_stage("Step 6 LBFGS", input_vertices, lbfgs_iterations)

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
                            num_iterations=3000, learning_rate=0.01,
                            optimization_config=None):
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
    if optimization_config is None:
        optimization_config = make_optimization_config()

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
        if optimization_config.record_loss_history:
            losses.append(float(loss.detach().cpu()))

        # Print the loss at regular intervals
        if iteration % optimization_config.log_interval == 0 or iteration == num_iterations - 1:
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

    # Use the module runtime device by default so CUDA/MPS/CPU stay consistent.
    active_device = torch.device(comp_device if comp_device is not None else globals().get("comp_device", "cpu"))

    # Helper function to compute loss between model joints and target landmarks
    def compute_joint_landmark_loss(model_joints, target_landmarks, relevant_indices):
        # Extract only the relevant joints using the indices
        relevant_model_joints = model_joints[relevant_indices]

        # Convert target landmarks to tensor if it's not already
        if isinstance(target_landmarks, np.ndarray):
            target_landmarks = torch.tensor(target_landmarks, dtype=torch.float32, device=active_device)
        else:
            target_landmarks = target_landmarks.to(active_device)
        relevant_model_joints = relevant_model_joints.to(active_device)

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
    target_landmarks = torch.tensor(target_points, dtype=torch.float32, device=active_device)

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


    # Forward manual order is base transform first, then UI transform.
    # Inverse order must therefore be UI inverse first, then base inverse.
    # Forward UI order is scale -> rotation -> translation.
    if transform_UI not in (False, None):
        # Extract transformation parameters
        ui_params = transform_UI

        # 1. Inverse of translation (subtract instead of add)
        if 'translation' in ui_params and any(t != 0 for t in ui_params['translation']):
            transformed_vertices -= np.array(ui_params['translation'])

        # Forward UI rotation/scaling are centered on the mesh centroid used
        # when applying transformation_UI. Reuse that same centroid for joints.
        if 'centroid' in ui_params:
            centroid = np.asarray(ui_params['centroid'], dtype=transformed_vertices.dtype)
        else:
            centroid = np.mean(transformed_vertices, axis=0)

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


    if transform_params is None:
        if is_tensor:
            return torch.tensor(transformed_vertices, device=device)
        return transformed_vertices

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
    transformation['centroid'] = centroid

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


def _load_mass_preservation_input_mesh(config):
    import open3d as o3d
    import numpy as np

    print(f"Loading mesh file: {config.obj_file}")
    extension = config.obj_file.split('.')[-1].lower()

    if extension in ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']:
        original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
        original_vertices = np.asarray(original_mesh.vertices)
        original_faces = np.asarray(original_mesh.triangles)

        has_colors = original_mesh.has_vertex_colors()
        if has_colors:
            print(f"Original {extension} mesh has vertex colors - these will be preserved")
            original_colors = np.asarray(original_mesh.vertex_colors)
        else:
            print(f"Original {extension} mesh does not have vertex colors")
            original_colors = None
    else:
        raise ValueError(f"Unsupported file format: {extension}")

    return original_mesh, original_vertices, original_faces, original_colors


def detect_mesh_unit_and_scale_to_meters(vertices):
    """
    Detect common scan units from robust body extent and return conversion to meters.
    """
    import numpy as np

    robust_min = np.percentile(vertices, 1, axis=0)
    robust_max = np.percentile(vertices, 99, axis=0)
    robust_extent = robust_max - robust_min
    max_extent = float(np.max(robust_extent))

    if max_extent > 100:
        detected_unit = "mm"
        unit_scale_to_meters = 0.001
    elif max_extent > 10:
        detected_unit = "cm"
        unit_scale_to_meters = 0.01
    else:
        detected_unit = "m"
        unit_scale_to_meters = 1.0

    print(f"Detected scan unit: {detected_unit} (scale to meters: {unit_scale_to_meters})")
    print(f"Robust scan extent before unit conversion: {robust_extent}")
    return detected_unit, unit_scale_to_meters


def _convert_mass_preservation_mesh_to_meters(original_mesh, original_vertices):
    import open3d as o3d

    detected_unit, unit_scale_to_meters = detect_mesh_unit_and_scale_to_meters(original_vertices)
    if unit_scale_to_meters != 1.0:
        original_vertices = original_vertices * unit_scale_to_meters
        original_mesh.vertices = o3d.utility.Vector3dVector(original_vertices)

    return original_mesh, original_vertices, detected_unit, unit_scale_to_meters


def _downsample_mass_preservation_alignment_vertices(original_vertices, config, target_count):
    input_count = len(original_vertices)
    print(f"Loaded mesh with {input_count} vertices, target: {target_count}")

    if input_count > target_count and input_count > 15000:
        print("Downsampling for alignment calculation...")
        return downsample_original_vertices(
            original_vertices, config, input_count, target_count
        )

    print(f"Skipping downsampling (input_count={input_count} not significantly above target={target_count})")
    return original_vertices.copy()


def _calculate_mass_preservation_transform_params(downsampled_for_alignment, smpl_vertices):
    print("Calculating alignment parameters...")
    alignment_mode = 'full'  # Change to 'full' for full alignment, 'first_third' for faster partial alignment

    if alignment_mode == 'full':
        aligned_vertices_temp, transform_params = align_and_get_transform(
            downsampled_for_alignment, smpl_vertices
        )
    else:
        aligned_vertices_temp, transform_params = align_first_third_and_get_transform(
            downsampled_for_alignment, smpl_vertices
        )

    print("Skipping mass-preserving scaling after unit normalization.")
    transform_params['mass_scale_factor'] = 1.0
    transform_params['mass_volume_ratio'] = 1.0
    transform_params['mass_method'] = 'unit_normalized_identity'

    return transform_params


def _build_mass_preserved_transformed_mesh(original_mesh, original_vertices, original_colors,
                                           transform_params, smpl_vertices):
    import open3d as o3d

    print("Applying complete transformation to high-resolution mesh...")
    transformed_vertices = apply_full_transformation(original_vertices, transform_params, smpl_vertices)

    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    copy_mesh_properties(original_mesh, transformed_mesh, original_colors)

    return transformed_mesh, transformed_vertices


def _downsample_mass_preserved_transformed_mesh(transformed_mesh, transformed_vertices,
                                                config, target_count):
    import numpy as np

    print("Final downsampling of transformed mesh...")
    num_original_vertices = len(transformed_vertices)   ## number of vertices in the original mesh

    if num_original_vertices > target_count and num_original_vertices > 15000:
        return downsample_original_vertices(
            transformed_mesh, config, num_original_vertices, target_count
        ), num_original_vertices

    print(f"Skipping final downsampling (input_count={num_original_vertices} not significantly above target={target_count})")
    return np.asarray(transformed_mesh.vertices), num_original_vertices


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
    import numpy as np

    target_count = target_count or 10000  ## we register against downsampled version first for a faster optimization. So instead of working with the 1 million vertices, we will work with a smaller set for the alignment and transformation calculation. After we get the transformation parameters, we will apply it to the original high resolution mesh and then downsample it to get the final aligned vertices.

    original_mesh, original_vertices, original_faces, original_colors = _load_mass_preservation_input_mesh(config)
    original_mesh, original_vertices, detected_unit, unit_scale_to_meters = _convert_mass_preservation_mesh_to_meters(
        original_mesh, original_vertices
    )

    downsampled_for_alignment = _downsample_mass_preservation_alignment_vertices(
        original_vertices, config, target_count
    )

    transform_params = _calculate_mass_preservation_transform_params(
        downsampled_for_alignment, smpl_vertices
    )
    transform_params['detected_unit'] = detected_unit
    transform_params['unit_scale_to_meters'] = unit_scale_to_meters

    transformed_mesh, transformed_vertices = _build_mass_preserved_transformed_mesh(
        original_mesh, original_vertices, original_colors, transform_params, smpl_vertices
    )

    aligned_vertices, num_original_vertices = _downsample_mass_preserved_transformed_mesh(
        transformed_mesh, transformed_vertices, config, target_count
    )

    ## if the original mesh is too dense, we dont need faces for creating solid images. so we will pass none in that case
    if  num_original_vertices > 30000:
        original_faces = None

    # recalculating source centroid
    transform_params ['source_centroid']=  np.mean(original_vertices,axis=0)

    print("transformation of input to smpl complete. returning results.")
    return aligned_vertices, original_vertices, original_colors, transformed_mesh, original_faces, transform_params


def load_transformation_json(transformation):
    """Load a saved transformation JSON path, or pass through an existing dict."""
    import json
    import os

    if transformation in (False, None):
        return False
    if isinstance(transformation, dict):
        return dict(transformation)
    if isinstance(transformation, (str, os.PathLike)):
        with open(transformation, 'r') as f:
            return json.load(f)
    raise TypeError(f"Unsupported transformation type: {type(transformation)}")


def load_and_apply_transformation(config, smpl_vertices, custom_transformation, custom_transformation_UI, target_count=10000):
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
    import numpy as np

    target_count = target_count or 10000  ## we register against downsampled version first for a faster optimization. So instead of working with the 1 million vertices, we will work with a smaller set for the alignment and transformation calculation. After we get the transformation parameters, we will apply it to the original high resolution mesh and then downsample it to get the final aligned vertices.

    original_mesh, original_vertices, original_faces, original_colors = _load_mass_preservation_input_mesh(config)
    original_mesh, original_vertices, detected_unit, unit_scale_to_meters = _convert_mass_preservation_mesh_to_meters(
        original_mesh, original_vertices
    )

    transform_params = load_transformation_json(custom_transformation)
    transform_UI = load_transformation_json(custom_transformation_UI)

    if transform_params is False:
        raise ValueError("custom_transformation must be provided for load_and_apply_transformation")

    transform_params['detected_unit'] = detected_unit
    transform_params['unit_scale_to_meters'] = unit_scale_to_meters

    transformed_vertices = apply_transformation_to_vertices(
        original_vertices, transform_params, transform_UI
    )

    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    copy_mesh_properties(original_mesh, transformed_mesh, original_colors)

    aligned_vertices, num_original_vertices = _downsample_mass_preserved_transformed_mesh(
        transformed_mesh, transformed_vertices, config, target_count
    )

    if num_original_vertices > 30000:
        original_faces = None

    return aligned_vertices, original_vertices, original_colors, transformed_mesh, original_faces, transform_params


def apply_transformation_to_vertices(vertices, transform_params=None, transform_UI=False):
    """
    Apply saved base transformation first, then optional UI transformation.
    """
    import numpy as np

    transformed_vertices = np.asarray(vertices).copy()

    if transform_params is not None:
        source_centroid = np.asarray(transform_params['source_centroid'])
        rotation_matrix1 = np.asarray(transform_params['rotation_matrix1'])
        rotation_matrix2 = np.asarray(transform_params['rotation_matrix2'])
        rotation_matrix3 = np.asarray(transform_params['rotation_matrix3'])
        scale_factor = transform_params.get('scale_factor', 1.0)
        mass_scale_factor = transform_params.get('mass_scale_factor', 1.0)
        target_centroid = np.asarray(transform_params.get('target_centroid', np.mean(transformed_vertices, axis=0)))

        transformed_vertices = transformed_vertices - source_centroid
        transformed_vertices = transformed_vertices @ rotation_matrix1.T @ rotation_matrix2.T @ rotation_matrix3.T
        transformed_vertices = transformed_vertices * scale_factor

        if 'minmax_translation' in transform_params:
            transformed_vertices = transformed_vertices + np.asarray(transform_params['minmax_translation'])
        elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
            transformed_vertices = transformed_vertices + np.asarray(transform_params['min_values_offset'])
        else:
            if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
                offset_vector = transform_params['alignment_offset'] * np.asarray(transform_params['central_axis'])
                transformed_vertices = transformed_vertices + offset_vector + target_centroid
            else:
                transformed_vertices = transformed_vertices + target_centroid

        if 'translations' in transform_params and transform_params['translations']:
            for translation in transform_params['translations']:
                transformed_vertices = transformed_vertices + np.asarray(translation['vector'])

        intermediate_centroid = np.mean(transformed_vertices, axis=0)
        transformed_vertices = (
            (transformed_vertices - intermediate_centroid) * mass_scale_factor
            + target_centroid
        )

    if transform_UI not in (False, None):
        ui_params = transform_UI
        centroid = np.asarray(
            ui_params.get('centroid', np.mean(transformed_vertices, axis=0)),
            dtype=transformed_vertices.dtype,
        )

        if 'scale' in ui_params and ui_params['scale'] != 1.0:
            transformed_vertices = (
                (transformed_vertices - centroid) * ui_params['scale'] + centroid
            )

        if 'rotation' in ui_params and any(r != 0 for r in ui_params['rotation']):
            rotation = ui_params['rotation']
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
            rotation_matrix = rz @ ry @ rx
            transformed_vertices = (
                (transformed_vertices - centroid) @ rotation_matrix.T + centroid
            )

        if 'translation' in ui_params and any(t != 0 for t in ui_params['translation']):
            transformed_vertices = transformed_vertices + np.asarray(ui_params['translation'])

    return transformed_vertices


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

    # 6. Unit-normalized path: do not scale scan to template body size.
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

    # Keep scale as identity. Body-size differences are handled by SMPL optimization.
    scale_factor = 1.0
    print(f"Height scaling factor disabled after unit normalization: {scale_factor:.4f}")

    # Apply identity scaling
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


def align_first_third_and_get_transform(source_points, target_points):
    """
    Test alignment variant: align first and third PCA axes, not first and second.
    Keeps the same transform_params keys as align_and_get_transform.
    """
    source_points = np.asarray(source_points)
    target_points = np.asarray(target_points)

    source_centroid = np.mean(source_points, axis=0)
    target_centroid = np.mean(target_points, axis=0)

    source_centered = source_points - source_centroid
    target_centered = target_points - target_centroid

    source_cov = np.cov(source_centered, rowvar=False)
    target_cov = np.cov(target_centered, rowvar=False)

    source_eigenvalues, source_eigenvectors = np.linalg.eigh(source_cov)
    target_eigenvalues, target_eigenvectors = np.linalg.eigh(target_cov)

    source_idx = np.argsort(source_eigenvalues)[::-1]
    source_eigenvectors = source_eigenvectors[:, source_idx]

    target_idx = np.argsort(target_eigenvalues)[::-1]
    target_eigenvectors = target_eigenvectors[:, target_idx]

    source_axes = source_eigenvectors.T
    target_axes = target_eigenvectors.T

    source_axis1 = source_axes[0] / np.linalg.norm(source_axes[0])
    target_axis1 = target_axes[0] / np.linalg.norm(target_axes[0])

    rotation_axis1 = np.cross(source_axis1, target_axis1)
    if np.linalg.norm(rotation_axis1) < 1e-10:
        if np.dot(source_axis1, target_axis1) < 0:
            if abs(source_axis1[0]) < abs(source_axis1[1]):
                perp = np.array([0, source_axis1[2], -source_axis1[1]])
            else:
                perp = np.array([source_axis1[2], 0, -source_axis1[0]])
            rotation_axis1 = perp / np.linalg.norm(perp)
            angle1 = np.pi
        else:
            rotation_axis1 = np.array([1, 0, 0])
            angle1 = 0
    else:
        rotation_axis1 = rotation_axis1 / np.linalg.norm(rotation_axis1)
        cos_angle = np.dot(source_axis1, target_axis1)
        angle1 = np.arccos(np.clip(cos_angle, -1.0, 1.0))

    K1 = np.array([
        [0, -rotation_axis1[2], rotation_axis1[1]],
        [rotation_axis1[2], 0, -rotation_axis1[0]],
        [-rotation_axis1[1], rotation_axis1[0], 0]
    ])
    rotation_matrix1 = np.eye(3) + np.sin(angle1) * K1 + (1 - np.cos(angle1)) * (K1 @ K1)
    rotated_source = source_centered @ rotation_matrix1.T

    temp_cov = np.cov(rotated_source, rowvar=False)
    temp_eigenvalues, temp_eigenvectors = np.linalg.eigh(temp_cov)
    temp_idx = np.argsort(temp_eigenvalues)[::-1]
    temp_eigenvectors = temp_eigenvectors[:, temp_idx]
    rotated_source_axes = temp_eigenvectors.T

    source_axis3 = rotated_source_axes[2] / np.linalg.norm(rotated_source_axes[2])
    target_axis3 = target_axes[2] / np.linalg.norm(target_axes[2])

    source_axis3 = source_axis3 - np.dot(source_axis3, target_axis1) * target_axis1
    source_axis3 = source_axis3 / np.linalg.norm(source_axis3)

    target_axis3 = target_axis3 - np.dot(target_axis3, target_axis1) * target_axis1
    target_axis3 = target_axis3 / np.linalg.norm(target_axis3)

    cos_angle2 = np.dot(source_axis3, target_axis3)
    angle2 = np.arccos(np.clip(cos_angle2, -1.0, 1.0))

    cross_prod = np.cross(source_axis3, target_axis3)
    if np.dot(cross_prod, target_axis1) < 0:
        angle2 = -angle2

    K2 = np.array([
        [0, -target_axis1[2], target_axis1[1]],
        [target_axis1[2], 0, -target_axis1[0]],
        [-target_axis1[1], target_axis1[0], 0]
    ])
    rotation_matrix2 = np.eye(3) + np.sin(angle2) * K2 + (1 - np.cos(angle2)) * (K2 @ K2)
    twice_rotated_source = rotated_source @ rotation_matrix2.T

    rotation_matrix3 = np.eye(3)
    thrice_rotated_source = twice_rotated_source
    print("Using first-third PCA alignment (no additional third-axis flip)")

    central_axis = target_eigenvectors[:, 0]

    scale_factor = 1.0
    print(f"Height scaling factor disabled after unit normalization: {scale_factor:.4f}")

    scaled_source = thrice_rotated_source * scale_factor
    target_original = target_centered + target_centroid

    source_min = np.min(scaled_source, axis=0)
    source_max = np.max(scaled_source, axis=0)
    target_min = np.min(target_original, axis=0)
    target_max = np.max(target_original, axis=0)

    source_minmax_centroid = (source_min + source_max) / 2
    target_minmax_centroid = (target_min + target_max) / 2

    print(f"Source min-max centroid: {source_minmax_centroid}")
    print(f"Target min-max centroid: {target_minmax_centroid}")

    minmax_translation = target_minmax_centroid - source_minmax_centroid
    print(f"Min-max centroid translation: {minmax_translation}")

    final_aligned_points = scaled_source + minmax_translation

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
        'minmax_translation': minmax_translation,
        'alignment_axis_mode': 'first_third'
    }

    return np.asarray(final_aligned_points), transform_params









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








# Example usage in your workflow:





#####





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
                                         figsize=(12, 10), point_alpha=0.9, save_path=None, title =None):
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
    if title is not None:
        fig.suptitle(title, fontsize=16)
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






### vertex aligner moved to utils_python/utils_aligner.py


#### post processing code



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






import matplotlib.pyplot as plt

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


        # final adjustment to match the original target vertices since they have different centroids
        # Explanation: Due to different distribution of vertices in the original target and the smpl mesh, even after applying the inverse transformation, there can still be a noticeable offset between the two. This is because the original target vertices may have a different centroid (center of mass) compared to the smpl vertices. To address this, we calculate the centroid of both the transformed smpl vertices and the original target vertices, and then translate the transformed smpl vertices and joints so that their centroid matches that of the original target. This final adjustment helps to ensure that the registered smpl mesh is properly aligned with the original target in terms of position, which can improve the accuracy of any subsequent analysis or visualization.
        # since matching the centroid does not necessarily mean that the smpl vertices will be perfectly aligned with the original target vertices.
        adjusted_centroid = original_target_vertices[0] -transformed_smpl_vertices[0]  # Using the first vertex of the original target as the reference point
        transformed_smpl_vertices = transformed_smpl_vertices + adjusted_centroid
        transformed_joints = transformed_joints + adjusted_centroid

        ## saving transformation from original to smpl (save None-safe JSON; skipped if no transformation)
        if transformation is not None:
            save_transformation_json(transformation, config.transformation_path)
        if transformation_UI is not False:
            save_transformation_json(transformation_UI, config.transformation_UI_path)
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
