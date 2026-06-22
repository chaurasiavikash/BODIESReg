import gc
import json
import os
import os.path as osp
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import open3d as o3d
import torch
import torch.optim as optim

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
from utils_python.utils_correspondence import (
    spatial_filter_correspondence,
    spatial_filter_correspondence_dense,
    spatial_filter_correspondence_sparse,
    map_smpl_indices_with_correspondence,
)
from utils_python.utils_io import (
    save_vertices_numpy,
    save_joints_to_json,
    save_transformation_json,
)
from utils_python.utils_transform import (
    apply_inverse_transformation,
    apply_transformation_to_mesh_UI,
    detect_mesh_unit_and_scale_to_meters,
    load_align_and_transform_mesh_with_mass_preservation,
    load_transformation_json,
    load_and_apply_transformation,
    apply_transformation_to_vertices,
    apply_full_transformation,
    copy_mesh_properties,
    downsample_original_vertices,
    align_and_get_transform,
)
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
    visualize_3d_landmarks_and_pointcloud,
    visualize_smpl_landmarks_and_pointcloud,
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




def open3d_mesh_vertices(mesh):
    return np.asarray(mesh.vertices, dtype=np.float32)
# Configuration parameters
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

from utils_python.utils_pose_detection import (
    create_mesh_projections,
    create_projection_image,
    detect_pose_from_projection,
    combine_projections_to_3d_with_report,
    draw_landmarks_on_image,
    convert_mediapipe_to_smpl_landmarks,
    smpl_to_mediapipe_map,
    conditionally_swap_left_right_landmarks,
    estimate_pose_from_point_cloud,
)


### vertex aligner moved to utils_python/utils_aligner.py


#### post processing code




# Set the print precision for NumPy arrays
np.set_printoptions(precision=7)  # Set to 4 decimal places



# Method 1: Using NumPy (simplest, just vertices)


## segmentation file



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
