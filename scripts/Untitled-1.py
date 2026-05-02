
class Config:
    """Configuration class to hold all parameters."""
    
    def __init__(self, obj_file_name, input_dir, gender, model_name):
        # Base path setup
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        
        # Key directories
        self.support_dir = os.path.join(project_root, 'support_data')
        self.input_dir = os.path.join(project_root, input_dir)
        self.results_dir = os.path.join(project_root, 'results')
        self.html_folder = os.path.join(project_root, 'utils_html')
        
        # Data and model files
        self.amass_npz_fname        = os.path.join(self.support_dir,  'pretrained_models', 'dmpl_sample.npz')
        self.vposer_expr_dir        = os.path.join(self.support_dir,    'vposer_v2_05')
        self.vposer_body_model_dir  = os.path.join(self.support_dir, 'body_models', model_name, gender, 'model.npz')
        self.pose_detection_model   = os.path.join(self.support_dir,  'pretrained_models', 'pose_landmarker_heavy.task')
        self.segmentation_json      = os.path.join(self.support_dir,  'json_files', 'smpl_vert_segmentation.json')
        self.MRI_parameters         = os.path.join(self.support_dir,  'pretrained_models', 'transformations_MRI.json')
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
        self.param_weights = {
        'pose_body': 5.0,   # Heavily penalize body pose changes
        'pose_hand': 5.0,    # Moderately penalize hand pose changes
        'betas': 1.0,        # Normal penalty for shape parameters
        'trans': 0.1,        # Low penalty for translation
        'root_orient': 0.5,   # Low-moderate penalty for root orientation
        'dmpls': 0.1,        # Low penalty for dmpls
        }
 

        self.file_name = obj_file_name
        self.obj_file = os.path.join(self.input_dir, obj_file_name)
        self.downsampled_file = os.path.join(self.input_dir, obj_file_name,"_downsample.obj") 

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
        self.correspondence_file = os.path.join(object_dir, "correspondence.npy")
        self.error_file = os.path.join(object_dir, "error.png")
        self.joints_original_path = os.path.join(object_dir, "joints_original.json")
        self.joints_smpl_path = os.path.join(object_dir, "joints_smpl.json")
        self.registered_vertices = os.path.join(object_dir, "vertices.npy")
        self.smpl_vertices = os.path.join(object_dir, "smpl_vertices.npy")
        self.smpl_object = os.path.join(object_dir, "smpl_object.obj")
        self.segmentation = os.path.join(object_dir, "segmentation.json")
        self.segmentation_reduced = os.path.join(object_dir, "segmentation_reduced.json")
        self.processed_data = os.path.join(object_dir, "processed_data.json")
        self.final_registration = os.path.join(object_dir, "original_registration_cloud.png")
        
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
    pretrained_parameters =  os.path.join(config.support_dir,  'pretrained_models', 'MRI_optimized_parameters.pt')
    body_params = torch.load(pretrained_parameters )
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
    
   
    ## rotate body params about y axis by 180 degrees
    #body_params['root_orient'] = rotate_root_orient(body_params['root_orient'], axis = "y", angle_z = 180)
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



def load_custom_model(config,body_params):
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
    
   
    ## rotate body params about y axis by 180 degrees
    #body_params['root_orient'] = rotate_root_orient(body_params['root_orient'], axis = "y", angle_z = 180)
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
    
    return bm 
