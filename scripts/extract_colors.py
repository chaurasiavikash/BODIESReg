import open3d as o3d
import numpy as np
import os
import argparse
import json

def extract_vertex_colors(input_obj_path, output_color_path=None):
    """
    Extract vertex colors from an OBJ file using Open3D and save them to a file.
    
    Args:
        input_obj_path (str): Path to the input OBJ file
        output_color_path (str, optional): Path to save the color data
            If None, uses the same name as the input file with .colors.json extension
            
    Returns:
        bool: True if successful, False otherwise
    """
    # Check if the file exists
    if not os.path.isfile(input_obj_path):
        print(f"Error: Input file not found: {input_obj_path}")
        return False
    
    # Set default output path if not provided
    if output_color_path is None:
        output_dir = os.path.dirname(input_obj_path)
        base_name = os.path.splitext(os.path.basename(input_obj_path))[0]
        output_color_path = os.path.join(output_dir, f"{base_name}.colors.json")
    
    try:
        # Load the mesh with Open3D
        print(f"Loading mesh: {input_obj_path}")
        mesh = o3d.io.read_triangle_mesh(input_obj_path)
        
        # Check if the mesh has vertex colors
        if not mesh.has_vertex_colors():
            print(f"Mesh does not have vertex colors. Will try to extract them another way.")
            
            # Try to read vertex colors directly from the OBJ file
            # This is a fallback in case Open3D doesn't detect the colors
            colors = extract_vertex_colors_from_obj(input_obj_path)
            
            if colors is None or len(colors) == 0:
                print("Could not extract vertex colors.")
                return False
                
            # Convert the colors to numpy array for saving
            color_array = np.array(colors)
        else:
            # Get vertex colors as a numpy array
            print(f"Mesh has {len(mesh.vertices)} vertices with colors")
            color_array = np.asarray(mesh.vertex_colors)
        
        # Save the color data to a file
        print(f"Saving vertex colors to: {output_color_path}")
        save_colors_to_file(output_color_path, color_array)
        
        print(f"Successfully extracted and saved vertex colors.")
        return True
        
    except Exception as e:
        print(f"Error extracting vertex colors: {e}")
        return False

def extract_vertex_colors_from_obj(obj_file_path):
    """
    Manually extract vertex colors from an OBJ file.
    This is a fallback method if Open3D doesn't detect colors.
    """
    vertex_colors = []
    
    try:
        with open(obj_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line.startswith('v '):
                    continue
                
                parts = line.split()
                if len(parts) >= 7:  # v x y z r g b
                    try:
                        r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
                        # Normalize to 0-1 range if needed
                        if r > 1 or g > 1 or b > 1:
                            r, g, b = r/255, g/255, b/255
                        vertex_colors.append([r, g, b])
                    except (ValueError, IndexError):
                        continue
    
    except Exception as e:
        print(f"Error manually extracting vertex colors: {e}")
    
    return vertex_colors

def save_colors_to_file(output_path, color_array):
    """
    Save color data to a file in JSON format.
    
    Args:
        output_path (str): Path to save the data
        color_array (numpy.ndarray): Array of color values
    """
    # Convert to standard Python list for JSON serialization
    color_list = color_array.tolist()
    
    # Save to a JSON file
    with open(output_path, 'w') as f:
        json.dump({
            'num_vertices': len(color_list),
            'colors': color_list
        }, f)



 
import numpy as np
import json
import os
import random
import math
import sys

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

# IMPORTANT: Do NOT import torch-dependent utilities here
# Instead, we define lightweight functions that Blender needs

# ============= Lightweight Path and Config Management (No Torch) =============



def setup_paths(person_id, pose_id, root_folder="/scratch/vchaurasia/SkinMeshes/"):
    # ... (keep the docstring the same)
    
    # Check which folder variant exists (prioritize non-x2)
    base_scan_dir = os.path.join(root_folder, person_id, f"3DScan_{person_id}")
    
    # Option 1: Regular folder (prioritized)
    folder = f"3DScan_{person_id}_{pose_id}"
    input_dir = os.path.join(base_scan_dir, folder)
    
    
    
    # Create output directory path
    output_dir = input_dir + "_registered"
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    else:
        print(f"Output directory already exists: {output_dir}")
    obj_file_name = f"3DScan_{person_id}_{pose_id}_mesh_open.obj"
    # Construct obj file name based on pose_id and x2 variant
    
    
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
        'gender': gender
    }
    
    return paths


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
        self.original_colors = os.path.join(object_dir, "original_colors.json")  # vertex colors of the original mesh
          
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

 
  

# Function to load config from job list by line number
def load_config_from_line(line_number):
    """
    Load config from a specific line in the job list.
    
    Args:
        line_number: Line number (1-indexed) in job_list_sorted_by_error.txt
        
    Returns:
        config: Config object for that job
    """
    with open("/home/vchaurasia/projects/FastReg/scripts/job_list_sorted_by_error.txt", "r") as file:
        for i, line in enumerate(file, start=1):
            if i == line_number:
                person_id, pose_id = line.strip().split(",")
                job_key = f"{person_id},{pose_id}"
                
                print(f"Loading job from line {line_number}: person_id = {person_id}, pose_id = {pose_id}")
                
                try:
                    paths = setup_paths(person_id, pose_id)
                    obj_file_name = paths['obj_file_name']
                    config = Config(
                        obj_file_name=obj_file_name,
                        input_dir=paths['input_dir'],
                        output_dir=paths['output_dir'],
                        gender=paths['gender'],
                        model_name='smplh'
                    )
                    return config
                except Exception as e:
                    print(f"Error processing {job_key}: {e}")
                    return None
    
    print(f"Line {line_number} not found in job list")
    return None

 
 

LINE_NUMBER = 167  # Change this to load different jobs from the list
config = load_config_from_line(LINE_NUMBER)
 



 
obj_path = config.obj_file
colors_path = config.original_colors 







extract_vertex_colors(obj_path , colors_path)