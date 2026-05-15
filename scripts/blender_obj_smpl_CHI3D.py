import bpy
import numpy as np
import json
import os
import random
import math
import sys
import open3d as o3d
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


# ============= Lightweight Utility Functions (No Torch) =============

def c2c(tensor):
    """Convert tensor to numpy array (lightweight, no torch required)."""
    if isinstance(tensor, np.ndarray):
        return tensor
    try:
        # Try torch conversion
        return tensor.detach().cpu().numpy()
    except:
        # Fallback for non-torch tensors
        return np.array(tensor)


def apply_inverse_transformation(vertices, transform_params, transform_UI=False):
    """
    Apply inverse transformation to vertices.
    Lightweight version without torch dependencies.
    
    Args:
        vertices: Numpy array of vertices
        transform_params: Dictionary with transformation parameters
        transform_UI: Additional UI transformation parameters
        
    Returns:
        Transformed vertices as numpy array
    """
    transformed_vertices = vertices.copy()
    
    # Apply UI transformation if provided
    if transform_UI is not False and isinstance(transform_UI, dict):
        # Apply inverse translation
        if 'translation' in transform_UI:
            transformed_vertices -= np.array(transform_UI['translation'])
        
        # Apply inverse rotation (simplified - just reverse order)
        if 'rotation' in transform_UI:
            # Note: Full rotation matrix math would go here
            # For now, just return the vertices
            pass
    
    # Apply stored transformations from transform_params if available
    if isinstance(transform_params, dict):
        if 'translation' in transform_params:
            transformed_vertices -= np.array(transform_params['translation'])
    
    return transformed_vertices

# SMPL keypoint names for labels
smpl_keypoint_names = {
    0: 'pelvis', 1: 'left_hip', 2: 'right_hip', 3: 'spine1',
    4: 'left_knee', 5: 'right_knee', 6: 'spine2',
    7: 'left_ankle', 8: 'right_ankle', 9: 'spine3',
    10: 'left_foot', 11: 'right_foot', 12: 'neck',
    13: 'left_collar', 14: 'right_collar', 15: 'head',
    16: 'left_shoulder', 17: 'right_shoulder', 18: 'left_elbow',
    19: 'right_elbow', 20: 'left_wrist', 21: 'right_wrist'
}

# Define SMPL-H kinematic tree (parent-child relationships)
kinematic_tree = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 12, 12, 13, 14, 16, 17, 18, 19
]

def generate_distinct_colors(n):
    """Generate n visually distinct colors using HSV color space"""
    colors = []
    for i in range(n):
        hue = i / n
        saturation = 0.7 + random.uniform(0, 0.3)  # 0.7-1.0
        value = 0.7 + random.uniform(0, 0.3)  # 0.7-1.0
        
        # Convert HSV to RGB
        h = hue * 6
        c = value * saturation
        x = c * (1 - abs(h % 2 - 1))
        m = value - c
        
        if h < 1:
            r, g, b = c, x, 0
        elif h < 2:
            r, g, b = x, c, 0
        elif h < 3:
            r, g, b = 0, c, x
        elif h < 4:
            r, g, b = 0, x, c
        elif h < 5:
            r, g, b = x, 0, c
        else:
            r, g, b = c, 0, x
            
        colors.append((r+m, g+m, b+m))
    
    # Shuffle colors to avoid similar colors being adjacent
    random.shuffle(colors)
    return colors

def load_or_generate_colors(part_names, colors_file):
    """Load colors from file or generate new ones"""
    if os.path.exists(colors_file):
        try:
            with open(colors_file, 'r') as f:
                color_data = json.load(f)
                
            # Check if all part names are in the file
            if all(part in color_data for part in part_names):
                print(f"Loaded colors from {colors_file}")
                # Convert back from list to tuple
                colors = [tuple(color_data[part]) for part in part_names]
                return colors
        except Exception as e:
            print(f"Error loading colors from file: {e}")
    
    # Generate new colors if file doesn't exist or is invalid
    colors = generate_distinct_colors(len(part_names))
    
    # Save the colors for future use
    color_data = {part: list(color) for part, color in zip(part_names, colors)}
    with open(colors_file, 'w') as f:
        json.dump(color_data, f, indent=2)
    print(f"Generated and saved new colors to {colors_file}")
    
    return colors

def clear_scene_except_cameras_lights():
    """Clear the scene except for cameras and lights"""
    # Make sure cameras and lights are visible
    for obj in bpy.data.objects:
        if obj.type in ['CAMERA', 'LIGHT']:
            # Make sure the object is visible in viewport
            obj.hide_viewport = False
            # Make sure the object is visible in renders
            obj.hide_render = False
            # Make sure the object is selectable
            obj.hide_select = False
            
            # Make sure the object's collection is visible
            for collection in bpy.data.collections:
                if obj.name in collection.objects:
                    collection.hide_viewport = False
                    collection.hide_render = False
                    
            print(f"Found and made visible: {obj.name} ({obj.type})")

    # Clear existing objects except cameras and lights
    for obj in bpy.data.objects:
        if obj.type not in ['CAMERA', 'LIGHT']:
            obj.select_set(True)
        else:
            obj.select_set(False)
    bpy.ops.object.delete()

def filter_mesh_by_parts(vertices, faces, segmentation, included_parts=None, excluded_parts=None):
    """
    Filter mesh to only include vertices and faces from specified parts.
    
    Args:
        vertices: Original vertices array
        faces: Original faces array
        segmentation: Dictionary mapping part names to vertex indices
        included_parts: List of parts to include (if None, include all not in excluded_parts)
        excluded_parts: List of parts to exclude (if None, exclude none)
        
    Returns:
        new_vertices: Array of filtered vertices
        new_faces: Array of filtered faces with remapped indices
        vertex_map: Mapping from old vertex indices to new ones
    """
    # Determine which parts to include
    if included_parts is not None:
        parts_to_use = [part for part in included_parts if part in segmentation]
    elif excluded_parts is not None:
        parts_to_use = [part for part in segmentation.keys() if part not in excluded_parts]
    else:
        parts_to_use = list(segmentation.keys())
    
    # Create a set of all vertices to include
    included_vertices = set()
    for part in parts_to_use:
        if part in segmentation:
            included_vertices.update(segmentation[part])
    
    # Create a mapping from old vertex indices to new ones
    vertex_map = {}
    new_vertices = []
    
    for old_idx in sorted(included_vertices):
        vertex_map[old_idx] = len(new_vertices)
        new_vertices.append(vertices[old_idx])
    
    # Filter and remap faces
    new_faces = []
    for face in faces:
        # Check if all vertices in the face are included
        if all(v in included_vertices for v in face):
            # Remap vertex indices to the new indices
            new_face = [vertex_map[v] for v in face]
            new_faces.append(new_face)
    
    print(f"Original mesh: {len(vertices)} vertices, {len(faces)} faces")
    print(f"Filtered mesh: {len(new_vertices)} vertices, {len(new_faces)} faces")
    print(f"Removed: {len(vertices) - len(new_vertices)} vertices, {len(faces) - len(new_faces)} faces")
    
    return np.array(new_vertices), np.array(new_faces), vertex_map
def visualize_point_clouds(vertices_list, colors_list=None, point_radius=0.005):
    """
    Visualize one or two point clouds with specified colors.
    
    Args:
        vertices_list: List of numpy arrays containing point cloud vertices
                      (either a single array or a list of two arrays)
        colors_list: List of colors for each point cloud (default: None)
                    Each color can be either a single (r,g,b) tuple for the entire cloud
                    or an array of colors for each vertex
        point_radius: Radius of points in the visualization
    
    Returns:
        List of created point cloud objects
    """
    import numpy as np
    import bpy
    import time
    
    # Start timing
    start_time = time.time()
    
    # Clear scene (except cameras and lights)
    clear_scene_except_cameras_lights()
    
    # Convert to list if a single vertices array is provided
    if not isinstance(vertices_list, list):
        vertices_list = [vertices_list]
    
    # Initialize colors if not provided
    if colors_list is None:
        colors_list = [(1, 0, 0, 1)]  # Default red
    
    # Convert to list if a single color is provided
    if not isinstance(colors_list, list):
        colors_list = [colors_list]
    
    # Extend colors list if needed
    while len(colors_list) < len(vertices_list):
        # Add different default colors for second point cloud
        if len(colors_list) == 1:
            colors_list.append((0, 0, 1, 1))  # Blue for second cloud
        else:
            colors_list.append((0, 1, 0, 1))  # Green for any additional clouds
    
    # Track created objects
    created_objects = []
    
    # Process each point cloud
    for i, vertices in enumerate(vertices_list):
        # Skip if empty
        if vertices is None or len(vertices) == 0:
            print(f"Skipping empty point cloud {i}")
            continue
            
        # Set cloud name
        mesh_name = f"PointCloud_{i}"
        
        # Create a new mesh
        mesh_data = bpy.data.meshes.new(mesh_name)
        mesh_data.from_pydata(vertices.tolist(), [], [])
        mesh_data.update()
        
        # Create a new object with the mesh
        obj = bpy.data.objects.new(mesh_name, mesh_data)
        
        # Link the object to the scene
        scene = bpy.context.scene
        scene.collection.objects.link(obj)
        
        # Set origin to geometry
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        
        # Store original location before setting origin
        original_location = obj.location.copy()
        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
        
        # Move to world origin
        obj.location = (0, 0, 0)
        
        # Get color for this point cloud
        color = colors_list[i]
        
        # Check if color is an array (per-vertex colors) or a single tuple
        is_array = isinstance(color, np.ndarray) and len(color.shape) > 0 and color.shape[0] > 1
        
        if is_array:
            # For array colors, get a representative color (first element)
            if color.shape[0] > 0:
                if len(color[0]) >= 3:
                    representative_color = tuple(color[0]) 
                    if len(representative_color) == 3:
                        representative_color = (*representative_color, 1.0)
                else:
                    representative_color = (1, 0, 0, 1)  # Default red
            else:
                representative_color = (1, 0, 0, 1)  # Default red
            
            # Use the representative color
            setup_point_cloud_display(obj, representative_color, point_radius)
        else:
            # Single color tuple
            setup_point_cloud_display(obj, color, point_radius)
        
        created_objects.append(obj)
        print(f"Created point cloud {i} with {len(vertices)} points")
    
    # Print timing info
    end_time = time.time()
    print(f"Visualization completed in {end_time - start_time:.2f} seconds")
    
    return created_objects

def setup_point_cloud_display(pcd_obj, color=(1,0,0,1), point_radius=0.005):
    """
    Set up geometry nodes to display an object as a point cloud with a single color.
    
    Args:
        pcd_obj: Blender object to display as point cloud
        color: Color for points as (r,g,b) or (r,g,b,a) tuple
        point_radius: Radius of the displayed points
    """
    import bpy
    
    # Add a Geometry Nodes modifier
    geo_nodes_mod = pcd_obj.modifiers.new(name="GeometryNodes", type='NODES')
    
    # Create a new geometry node tree
    geo_tree = bpy.data.node_groups.new(name=f"{pcd_obj.name}_GeoTree", type='GeometryNodeTree')
    geo_nodes_mod.node_group = geo_tree
    
    # Clear all existing nodes
    geo_tree.nodes.clear()
    
    # Create input and output nodes
    input_node = geo_tree.nodes.new(type="NodeGroupInput")
    input_node.location = (-400, 0)
    
    output_node = geo_tree.nodes.new(type="NodeGroupOutput")
    output_node.location = (400, 0)
    
    # Add interface sockets - use inputs/outputs directly for older Blender versions
    try:
        # Try new API (Blender 3.2+)
        geo_tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        geo_tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    except AttributeError:
        # Fall back to old API for Blender < 3.2
        geo_tree.inputs.new(name="Geometry", type='NodeSocketGeometry')
        geo_tree.outputs.new(name="Geometry", type='NodeSocketGeometry')
    
    # Add Mesh to Points node
    mesh_to_points = geo_tree.nodes.new(type="GeometryNodeMeshToPoints")
    mesh_to_points.location = (-200, 0)
    mesh_to_points.inputs["Radius"].default_value = point_radius
    
    # Create material with the desired color
    material_name = f"{pcd_obj.name}_Material"
    mat = bpy.data.materials.new(name=material_name)
    
    # Set material color directly (not using nodes)
    mat.use_nodes = False
    
    # Ensure color is in the right format
    if isinstance(color, tuple) and len(color) >= 3:
        if len(color) == 3:
            mat.diffuse_color = (*color, 1.0)
        else:
            mat.diffuse_color = color
    else:
        # Default color
        mat.diffuse_color = (1, 0, 0, 1)
    
    # Add Set Material node
    set_material = geo_tree.nodes.new(type="GeometryNodeSetMaterial")
    set_material.location = (200, 0)
    set_material.inputs["Material"].default_value = mat
    
    # Connect nodes
    geo_tree.links.new(input_node.outputs[0], mesh_to_points.inputs["Mesh"])
    geo_tree.links.new(mesh_to_points.outputs["Points"], set_material.inputs["Geometry"])
    geo_tree.links.new(set_material.outputs["Geometry"], output_node.inputs[0])
    
    return geo_tree

def clear_scene_except_cameras_lights():
    """Clear all objects from the scene except cameras and lights."""
     
    # Deselect all
    bpy.ops.object.select_all(action='DESELECT')
    
    # Select all objects except cameras and lights
    for obj in bpy.data.objects:
        if obj.type not in ['CAMERA', 'LIGHT']:
            obj.select_set(True)
    
    # Delete selected objects
    if bpy.context.selected_objects:
        bpy.ops.object.delete()
    
    print("Scene cleared except cameras and lights")

# Example usage:
# vertices1 = np.load(config.smpl_vertices)
# vertices2 = np.load(config.smpl_vertices)
# colors1 = np.ones((len(vertices1), 4)) * np.array([1, 0, 0, 1])  # Red for all points
# colors2 = np.ones((len(vertices2), 4)) * np.array([0, 0, 1, 1])  # Blue for all points
# obj_list = visualize_point_clouds([vertices1, vertices2], [colors1, colors2], point_radius=0.01)

def clear_scene_except_cameras_lights():
    """Clear all objects from the scene except cameras and lights."""
    import bpy
    
    # Deselect all
    bpy.ops.object.select_all(action='DESELECT')
    
    # Select all objects except cameras and lights
    for obj in bpy.data.objects:
        if obj.type not in ['CAMERA', 'LIGHT']:
            obj.select_set(True)
    
    # Delete selected objects
    if bpy.context.selected_objects:
        bpy.ops.object.delete()
    
    print("Scene cleared except cameras and lights")
def create_editable_point_cloud(vertices, colors=None, name="EditablePointCloud"):
    """
    Create a point cloud as a mesh object with vertices that can be directly edited in Edit Mode.
    This approach does NOT use Geometry Nodes, allowing for direct vertex editing.
    
    Args:
        vertices: Numpy array of vertex coordinates
        colors: Either a single color tuple or array of per-vertex colors
        name: Name of the created object
        
    Returns:
        The created Blender object
    """
    
    
    # Create a new mesh
    mesh_data = bpy.data.meshes.new(name)
    
    # Create vertices without edges or faces
    mesh_data.from_pydata(vertices.tolist(), [], [])
    mesh_data.update()
    
    # Create object and link to scene
    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(obj)
    
    # Make object active and select it
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    
    # Set origin to geometry center
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    
    # Assign colors
    if colors is not None:
        # Handle different color input formats
        if isinstance(colors, tuple) or (isinstance(colors, np.ndarray) and colors.ndim == 1):
            # Single color for all vertices
            single_color = colors
            if len(single_color) == 3:
                single_color = (*single_color, 1.0)
                
            # Create and assign material
            mat = bpy.data.materials.new(name=f"{name}_material")
            mat.use_nodes = False
            mat.diffuse_color = single_color
            obj.data.materials.append(mat)
            
        elif isinstance(colors, np.ndarray) and colors.ndim > 1:
            # Per-vertex colors
            if not obj.data.vertex_colors:
                color_layer = obj.data.vertex_colors.new(name="Color")
            else:
                color_layer = obj.data.vertex_colors["Color"]
                
            # Assign colors to each vertex
            for i, loop in enumerate(obj.data.loops):
                vertex_idx = loop.vertex_index
                if vertex_idx < len(colors):
                    col = colors[vertex_idx]
                    if len(col) == 3:
                        color_layer.data[i].color = (*col, 1.0)
                    else:
                        color_layer.data[i].color = col
    
    # ----- Material (flat Emission – lighting-independent, matches viewport colour) -----
    render_mat = bpy.data.materials.new(name=f"{name}_RenderMaterial")
    render_mat.use_nodes = True
    render_mat.node_tree.nodes.clear()

    nodes = render_mat.node_tree.nodes
    links = render_mat.node_tree.links

    emission = nodes.new(type='ShaderNodeEmission')
    out      = nodes.new(type='ShaderNodeOutputMaterial')
    links.new(emission.outputs['Emission'], out.inputs['Surface'])

    # Determine the display colour from what was passed in
    if colors is not None:
        if isinstance(colors, np.ndarray) and colors.ndim > 1 and len(colors) > 0:
            base_col = tuple(colors[0][:3])          # first vertex colour
        elif isinstance(colors, (tuple, list)):
            base_col = tuple(colors[:3])
        else:
            base_col = (0.0, 0.0, 1.0)
    else:
        base_col = (0.0, 0.0, 1.0)                  # default blue

    emission.inputs['Color'].default_value    = (*base_col, 1.0)
    emission.inputs['Strength'].default_value = 1.0
    render_mat.blend_method = 'OPAQUE'

    obj.data.materials.append(render_mat)

    # ----- Geometry Nodes – instance a small sphere at every vertex -----
    # A mesh that has only vertices (no faces/edges) produces nothing in the
    # renderer.  We use Geometry Nodes to place an icosphere at each vertex
    # so the point cloud is visible both in the viewport and in renders.
    gn_mod = obj.modifiers.new(name="GN_PointCloud", type='NODES')
    gt = bpy.data.node_groups.new(name=f"{name}_GN", type='GeometryNodeTree')
    gn_mod.node_group = gt
    gt.nodes.clear()

    try:
        gt.interface.new_socket(name="Geometry", in_out='INPUT',  socket_type='NodeSocketGeometry')
        gt.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    except AttributeError:
        gt.inputs.new( name="Geometry", type='NodeSocketGeometry')
        gt.outputs.new(name="Geometry", type='NodeSocketGeometry')

    n_in   = gt.nodes.new(type="NodeGroupInput");  n_in.location  = (-500, 0)
    n_out  = gt.nodes.new(type="NodeGroupOutput"); n_out.location = ( 500, 0)
    n_iop  = gt.nodes.new(type="GeometryNodeInstanceOnPoints"); n_iop.location = (100, 0)
    n_ico  = gt.nodes.new(type="GeometryNodeMeshIcoSphere");    n_ico.location = (-200, -150)
    n_mat  = gt.nodes.new(type="GeometryNodeSetMaterial");      n_mat.location = (300, 0)

    n_ico.inputs["Radius"].default_value     = POINT_CLOUD_RADIUS   # ← set at top of main block
    n_ico.inputs["Subdivisions"].default_value = 1
    n_mat.inputs["Material"].default_value   = render_mat

    gt.links.new(n_in.outputs[0],           n_iop.inputs["Points"])
    gt.links.new(n_ico.outputs["Mesh"],     n_iop.inputs["Instance"])
    gt.links.new(n_iop.outputs["Instances"],n_mat.inputs["Geometry"])
    gt.links.new(n_mat.outputs["Geometry"], n_out.inputs[0])

    # Make sure the object is fully visible
    obj.hide_viewport = False
    obj.hide_render   = False
    obj.display_type  = 'SOLID'
    obj.show_in_front = False

    print(f"Created editable point cloud with {len(vertices)} vertices (render-ready)")
    return obj


def export_mesh_to_ply(obj, filepath):
    """
    Export a mesh object to PLY file format.
    
    Args:
        obj: Blender object to export
        filepath: Path to save the PLY file
        
    Returns:
        True if export succeeded, False otherwise
    """
     
    
    # Ensure file has .ply extension
    if not filepath.lower().endswith('.ply'):
        filepath += '.ply'
    
    # Select only the target object
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    
    # Export to PLY
    bpy.ops.export_mesh.ply(
        filepath=filepath,
        use_selection=True,
        use_mesh_modifiers=True,  # Apply any modifiers if present
        use_normals=True,
        use_colors=True,  # Export vertex colors if present
        global_scale=1.0
    )
    
    # Verify export
    if os.path.exists(filepath) and os.path.getsize(filepath) > 100:
        print(f"Successfully exported to {filepath}")
        print(f"File size: {os.path.getsize(filepath)} bytes")
        return True
    else:
        print(f"Export failed or file is empty: {filepath}")
        return False

# Example usage:
"""
import numpy as np

# Load vertices
vertices = np.load("path/to/vertices.npy")

# Create editable point cloud
obj = create_editable_point_cloud(vertices, colors=(1, 0, 0, 1), name="EditableCloud")

# Now you can:
# 1. Select the object
# 2. Enter edit mode (Tab key)
# 3. Select and edit vertices directly
# 4. Exit edit mode when done (Tab key)

# Then export the edited point cloud
export_mesh_to_ply(obj, "path/to/save/edited_cloud.ply")
"""

# If you need to manually enable vertex display in the viewport:
def enable_vertex_display():
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.overlay.show_extra_edge_length = True
                    space.overlay.show_extra_face_area = True
                    space.overlay.show_faces = False
                    space.overlay.show_face_center = False
                    space.overlay.show_edge_crease = False
                    space.overlay.show_edge_sharp = False
                    space.overlay.show_edge_bevel_weight = False
                    space.overlay.show_edge_seams = False
                    space.overlay.show_vertices = True
                    # Increase vertex size for better visibility
                    space.overlay.vertex_size = 5
# Example usage:
# vertices1 = np.load('point_cloud1.npy')
# vertices2 = np.load('point_cloud2.npy') 
# obj_list = visualize_point_clouds([vertices1, vertices2], [(1,0,0,1), (0,0,1,1)], point_radius=0.01)

# Example usage:
## object file name etc
# model to use 

  

# ── IMAR / BODIES dataset paths (mirror main_CHI3D.py & error_analysis_CHI3D.py) ──
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
OUTPUT_DIR_MANUAL          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered_manual'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'

IMAR_DIR         = os.path.dirname(PROCESSED_FILES_LOG)
SORTED_LIST_PATH = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error.txt')

# Function to load config from job list by line number
def load_config_from_line(line_number):
    """
    Load config from a specific line in processed_files_sorted_by_error.txt.
    Each line is an OBJ file name (with or without .obj extension).

    Args:
        line_number: Line number (1-indexed) in processed_files_sorted_by_error.txt

    Returns:
        config: Config object for that job, or None on failure
    """
    if not os.path.exists(SORTED_LIST_PATH):
        print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
        return None

    with open(SORTED_LIST_PATH, "r") as f:
        for i, line in enumerate(f, start=1):
            if i == line_number:
                obj_file_name = line.strip()
                if not obj_file_name.endswith('.obj'):
                    obj_file_name += '.obj'

                print(f"Loading job from line {line_number}: {obj_file_name}")

                try:
                    config = Config(
                        obj_file_name=obj_file_name,
                        input_dir=INPUT_DIR,
                        output_dir=OUTPUT_DIR,
                        gender=GENDER,
                        model_name=MODEL_NAME
                    )
                    return config
                except Exception as e:
                    print(f"Error creating config for {obj_file_name}: {e}")
                    return None

    print(f"Line {line_number} not found in {SORTED_LIST_PATH}")
    return None

 



def extract_vertex_colors_from_obj_file(filepath):
    """
    Parse vertex colors directly from an OBJ file that stores them inline
    as  ``v x y z r g b``  (7 values per vertex line).

    Colors are returned in 0-1 range.  Returns an empty list if no colored
    vertices are found.

    Args:
        filepath: Absolute path to the OBJ file
    Returns:
        List of [R, G, B] floats in 0-1 range, one entry per vertex
    """
    vertex_colors = []
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if not line.startswith('v '):
                    continue
                parts = line.split()
                if len(parts) >= 7:          # v x y z r g b
                    try:
                        r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
                        # Normalise to 0-1 if values look like 0-255
                        if r > 1.0 or g > 1.0 or b > 1.0:
                            r, g, b = r / 255.0, g / 255.0, b / 255.0
                        vertex_colors.append([r, g, b])
                    except (ValueError, IndexError):
                        continue
    except Exception as e:
        print(f"⚠ Error reading OBJ for vertex colors: {e}")
    return vertex_colors


def get_vertex_colors_in_memory(input_obj_path):
    """
    Extract vertex colors from an OBJ file using Open3D and return them
    in-memory as a list of [R, G, B] floats in 0-1 range.
    Preserves the exact same logic as the JSON-based workflow.

    Args:
        input_obj_path (str): Path to the input OBJ file
    Returns:
        list of [R, G, B] floats, or [] on failure
    """
    if not os.path.isfile(input_obj_path):
        print(f"Error: Input file not found: {input_obj_path}")
        return []

    try:
        print(f"Loading mesh: {input_obj_path}")
        mesh = o3d.io.read_triangle_mesh(input_obj_path)

        if not mesh.has_vertex_colors():
            print("Mesh does not have vertex colors. Trying manual OBJ parsing …")
            colors = extract_vertex_colors_from_obj(input_obj_path)
            if not colors:
                print("Could not extract vertex colors.")
                return []
            return colors  # already a list of [R, G, B]
        else:
            print(f"Mesh has {len(mesh.vertices)} vertices with colors")
            return np.asarray(mesh.vertex_colors).tolist()  # list of [R, G, B]

    except Exception as e:
        print(f"Error extracting vertex colors: {e}")
        return []


def get_vertex_colors_in_memory(input_obj_path):
    """
    Extract vertex colors from an OBJ file and return them as a list – no
    file is written to disk.  Uses the same logic as extract_vertex_colors:
      1. Open3D (preferred)
      2. Manual 'v x y z r g b' line parsing (fallback)

    Args:
        input_obj_path: Absolute path to the OBJ file
    Returns:
        List of [R, G, B] floats in 0-1 range, or [] on failure
    """
    if not os.path.isfile(input_obj_path):
        print(f"Error: Input file not found: {input_obj_path}")
        return []
    try:
        print(f"Loading mesh for in-memory color extraction: {input_obj_path}")
        mesh = o3d.io.read_triangle_mesh(input_obj_path)
        if mesh.has_vertex_colors():
            print(f"  Open3D: {len(mesh.vertices)} vertices with colors")
            return np.asarray(mesh.vertex_colors).tolist()
        else:
            print("  Open3D: no vertex colors – falling back to manual OBJ parse")
    except Exception as e:
        print(f"  Open3D failed ({e}) – falling back to manual OBJ parse")

    colors = extract_vertex_colors_from_obj(input_obj_path)
    if colors:
        print(f"  Manual parse: {len(colors)} vertex colors found")
    else:
        print("  Manual parse: no vertex colors found")
    return colors


def extract_vertex_colors(input_obj_path, output_color_path=None):
    """
    Extract vertex colors from an OBJ file using Open3D and save them to a file.
    (Kept for backward-compatibility; prefer get_vertex_colors_in_memory().)

    Args:
        input_obj_path (str): Path to the input OBJ file
        output_color_path (str, optional): Path to save the color data
    Returns:
        bool: True if successful, False otherwise
    """
    if not os.path.isfile(input_obj_path):
        print(f"Error: Input file not found: {input_obj_path}")
        return False

    if output_color_path is None:
        output_dir = os.path.dirname(input_obj_path)
        base_name = os.path.splitext(os.path.basename(input_obj_path))[0]
        output_color_path = os.path.join(output_dir, f"{base_name}.colors.json")

    colors = get_vertex_colors_in_memory(input_obj_path)
    if not colors:
        return False

    print(f"Saving vertex colors to: {output_color_path}")
    save_colors_to_file(output_color_path, np.array(colors))
    print("Successfully extracted and saved vertex colors.")
    return True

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


def apply_vertex_colors_from_list(obj, colors):
    """
    Apply a list of [R, G, B] (or [R, G, B, A]) colors directly to a mesh
    object using bmesh, without requiring a JSON file on disk.

    Args:
        obj:    Blender mesh object
        colors: List of [R, G, B] or [R, G, B, A] floats in 0-1 range
    Returns:
        True on success, False on failure
    """
    import bmesh
    if not colors:
        return False
    try:
        mesh = obj.data
        if not mesh.vertex_colors:
            mesh.vertex_colors.new(name="Col")
        color_layer_name = mesh.vertex_colors[0].name

        bm = bmesh.new()
        bm.from_mesh(mesh)

        if color_layer_name not in bm.loops.layers.color:
            col_attr = bm.loops.layers.color.new(color_layer_name)
        else:
            col_attr = bm.loops.layers.color[color_layer_name]

        for face in bm.faces:
            for loop in face.loops:
                vi = loop.vert.index
                if vi < len(colors):
                    c = colors[vi]
                    loop[col_attr] = (c[0], c[1], c[2], c[3] if len(c) == 4 else 1.0)

        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        print(f"✓ Vertex colors applied to {obj.name} ({len(colors)} colors)")
        return True
    except Exception as e:
        print(f"⚠ Error applying vertex colors from list: {e}")
        import traceback; traceback.print_exc()
        return False


def apply_vertex_colors_directly(obj, color_file_path):
    """
    Apply vertex colors to a mesh object from a JSON color file.
    Uses bmesh for precise per-vertex color assignment.

    Args:
        obj: Blender mesh object
        color_file_path: Path to JSON file with a 'colors' key containing
                         a list of [R, G, B] or [R, G, B, A] values per vertex
    Returns:
        True on success, False on failure
    """
    import bmesh

    if not os.path.exists(color_file_path):
        print(f"⚠ Color file not found: {color_file_path}")
        return False

    try:
        with open(color_file_path, 'r') as f:
            color_data = json.load(f)
        colors = color_data.get('colors', [])
        print(f"Loaded {len(colors)} vertex colors from {color_file_path}")

        mesh = obj.data

        # Ensure a vertex-color layer exists
        if not mesh.vertex_colors:
            mesh.vertex_colors.new(name="Col")
        color_layer_name = mesh.vertex_colors[0].name

        # Use bmesh for per-loop assignment
        bm = bmesh.new()
        bm.from_mesh(mesh)

        if color_layer_name not in bm.loops.layers.color:
            col_attr = bm.loops.layers.color.new(color_layer_name)
        else:
            col_attr = bm.loops.layers.color[color_layer_name]

        for face in bm.faces:
            for loop in face.loops:
                vi = loop.vert.index
                if vi < len(colors):
                    c = colors[vi]
                    loop[col_attr] = (c[0], c[1], c[2], c[3] if len(c) == 4 else 1.0)

        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        print(f"✓ Vertex colors applied to {obj.name}")
        return True

    except Exception as e:
        print(f"⚠ Error applying vertex colors: {e}")
        import traceback
        traceback.print_exc()
        return False


def set_up_material_for_vertex_colors(obj):
    """
    Set up an Emission-based material that displays vertex colors exactly as
    stored – no lighting, no gamma shift – matching MeshLab's appearance.

    Node graph:
        VertexColor  →  [Gamma γ=2.2 correction]  →  Emission  →  Material Output

    The Gamma node converts the sRGB-stored vertex colors to linear space so
    that Blender's renderer reproduces the exact RGB values you see in MeshLab.

    Args:
        obj: Blender mesh object
    Returns:
        The created/modified material
    """
    if not obj.data.materials:
        mat = bpy.data.materials.new(name=f"VertexColor_{obj.name}")
        obj.data.materials.append(mat)
    else:
        mat = obj.data.materials[0]

    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    color_layer_name = obj.data.vertex_colors[0].name if obj.data.vertex_colors else "Col"

    # ── Nodes ────────────────────────────────────────────────────────────────
    out        = nodes.new(type='ShaderNodeOutputMaterial'); out.location        = ( 600,  0)
    emission   = nodes.new(type='ShaderNodeEmission');       emission.location   = ( 300,  0)
    gamma      = nodes.new(type='ShaderNodeGamma');          gamma.location      = (   0,  0)
    vert_color = nodes.new(type='ShaderNodeVertexColor');    vert_color.location = (-350,  0)

    vert_color.layer_name = color_layer_name
    gamma.inputs["Gamma"].default_value = 2.2   # sRGB → linear (matches MeshLab view)
    emission.inputs["Strength"].default_value = 1.0

    # ── Links ────────────────────────────────────────────────────────────────
    links.new(vert_color.outputs["Color"], gamma.inputs["Color"])
    links.new(gamma.outputs["Color"],      emission.inputs["Color"])
    links.new(emission.outputs["Emission"], out.inputs["Surface"])

    mat.blend_method = 'OPAQUE'
    mat.use_backface_culling = False
    print(f"✓ Vertex-color (Emission/flat) material set up: {mat.name}")
    return mat


def load_obj_with_textures(filepath):
    """
    Load an OBJ file and apply colour data in this priority order:
      1. Vertex colours extracted in-memory (Open3D / manual parse)
      2. Texture image from the same directory (fallback)

    No intermediate JSON file is written or read.

    Args:
        filepath: Absolute path to the OBJ file
    Returns:
        The loaded Blender object, or None on failure
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found: {filepath}")
        return None

    print(f"Loading OBJ file: {filepath}")
    bpy.ops.import_scene.obj(filepath=filepath, use_smooth_groups=True)

    imported_objects = bpy.context.selected_objects
    if not imported_objects:
        print("Error: No objects were imported")
        return None

    obj = imported_objects[0]

    # Derive directory / basename early – used by both colour paths and the
    # texture-image fallback.
    obj_dir      = os.path.dirname(os.path.abspath(filepath))
    obj_basename = os.path.splitext(os.path.basename(filepath))[0]

    # ── 1. Try vertex colours (in-memory, no JSON round-trip) ───────────────
    colors = get_vertex_colors_in_memory(filepath)
    if colors:
        print(f"✓ Extracted {len(colors)} vertex colours in-memory")
        ok = apply_vertex_colors_from_list(obj, colors)
        if ok:
            set_up_material_for_vertex_colors(obj)
            print("✓ Vertex colours applied successfully")
            return obj
        else:
            print("⚠ Vertex-colour application failed – falling back to texture image")
    else:
        print("  No vertex colours found in OBJ – searching for texture images …")

    # ── 2. Fallback: texture image ───────────────────────────────────────────
    import glob
    texture_patterns = [
        f"{obj_basename}*.jpg", f"{obj_basename}*.png",
        f"{obj_basename}*.jpeg", f"{obj_basename}*.bmp",
        "*.jpg", "*.png", "*.jpeg", "*.bmp",
    ]
    found_textures = []
    for pattern in texture_patterns:
        matches = glob.glob(os.path.join(obj_dir, pattern))
        found_textures.extend(matches)
        if matches:
            print(f"  Found: {[os.path.basename(m) for m in matches]}")
    found_textures = list(set(found_textures))

    if found_textures:
        texture_file = found_textures[0]
        print(f"\n✓ Using texture image: {os.path.basename(texture_file)}")
        try:
            image = bpy.data.images.load(texture_file)
            mat = obj.data.materials[0] if obj.data.materials else \
                  bpy.data.materials.new(name=f"{obj.name}_Material")
            if not obj.data.materials:
                obj.data.materials.append(mat)

            mat.use_nodes = True
            mat.node_tree.nodes.clear()
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links

            tex_node  = nodes.new(type='ShaderNodeTexImage');      tex_node.image = image
            bsdf_node = nodes.new(type='ShaderNodeBsdfPrincipled')
            out_node  = nodes.new(type='ShaderNodeOutputMaterial')

            links.new(tex_node.outputs['Color'], bsdf_node.inputs['Base Color'])
            links.new(bsdf_node.outputs['BSDF'], out_node.inputs['Surface'])

            for face in obj.data.polygons:
                face.material_index = 0

            print("✓ Texture image applied successfully")
        except Exception as e:
            print(f"⚠ Could not apply texture image: {e}")
            import traceback; traceback.print_exc()
    else:
        print(f"⚠ No colour data found in: {obj_dir}")
        print(f"  Available files: {os.listdir(obj_dir)[:10]}")

    return obj


def scale_object(obj, scale_factor):
    """
    Scale an object by baking the scale factor directly into mesh vertex
    coordinates. This keeps obj.scale at (1, 1, 1) so that:
      - vertex.co  always reflects the true scaled position
      - matrix_world @ vertex.co  is always correct
    Using bpy.ops.object.transform_apply() is avoided here because it
    requires a specific operator context and can silently fail.

    Args:
        obj: Blender object to scale
        scale_factor: Uniform scale factor (e.g., 0.005)
    """
    if obj is None:
        return

    for v in obj.data.vertices:
        v.co.x *= scale_factor
        v.co.y *= scale_factor
        v.co.z *= scale_factor

    obj.data.update()

    # Ensure the object-level scale is (1,1,1) so matrix_world contains no
    # hidden multiplier that would make vertex.co look wrong in world space.
    obj.scale = (1.0, 1.0, 1.0)

    print(f"✓ Scaled {obj.name} by {scale_factor} (baked into vertex data, obj.scale=(1,1,1))")

def scale_vertices(vertices, scale_factor):
    """
    Scale vertices by a given factor.
    
    Args:
        vertices: Numpy array of vertices
        scale_factor: Scale factor (e.g., 0.005)
        
    Returns:
        Scaled vertices array
    """
    return vertices * scale_factor

def delete_cube():
    """Delete the default cube if it exists."""
    if "Cube" in bpy.data.objects:
        cube = bpy.data.objects["Cube"]
        bpy.data.objects.remove(cube, do_unlink=True)
        print("✓ Deleted default cube")
    else:
        print("No default cube found")

def align_objects_to_origin(obj):
    """
    Move and center an object at the world origin (0, 0, 0).
    
    Args:
        obj: Blender object to align
    """
    if obj is None:
        return
    
    # Set origin to geometry center
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    
    # Move to world origin
    obj.location = (0, 0, 0)
    print(f"✓ Aligned {obj.name} to origin (0, 0, 0)")

def setup_viewport_for_textures():
    """
    Configure viewport shading to display vertex colors with flat/unlit
    appearance matching MeshLab:
      - Material Preview mode
      - Scene lights OFF (so the Emission shader is the only light source)
      - World lighting OFF
    """
    try:
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.type = 'MATERIAL'
                        # Disable scene/world lighting so Emission shows raw color
                        space.shading.use_scene_lights = False
                        space.shading.use_scene_world  = False
                        print("✓ Set viewport to Material Preview (flat/unlit – matches MeshLab)")
                        break
    except Exception as e:
        print(f"Note: Could not set viewport shading: {e}")


# ============= Main Execution Code for Blender =============

# Delete the default cube
delete_cube()

LINE_NUMBER  = 320        # 1-indexed line in processed_files_sorted_by_error.txt

# ── Display mode – set independently for scan and registered SMPL ─────────────
# Each can be: 'pointcloud' | 'solid' | 'wireframe'
DISPLAY_MODE_SCAN = 'solid'       # raw body scan
DISPLAY_MODE_SMPL = 'solid'       # registered SMPL-X mesh (auto output)

WIREFRAME_THICKNESS  = 1.5    # edge line width in pixels (use_pixel_size=True → all edges visible)
POINT_CLOUD_RADIUS   = 0.003  # icosphere radius for point cloud display (scene units / metres)
SMPL_ALPHA           = 0.45   # transparency of the registered SMPL mesh (0=invisible, 1=fully solid)
SMPL_COLOR           = (0.85, 0.10, 0.05, SMPL_ALPHA)   # red  ← change RGB here

# ── Optional: manual registration overlay ────────────────────────────────────
# Set SHOW_MANUAL = True to also display the manually-registered SMPL from
# OUTPUT_DIR_MANUAL.  The object will appear in green so it is easy to
# distinguish from the automatic result (red).
SHOW_MANUAL         = False      # ← flip to True to show manual result
DISPLAY_MODE_MANUAL = 'solid'        # same options as DISPLAY_MODE_SMPL
MANUAL_ALPHA        = 0.45           # transparency for the manual mesh
MANUAL_COLOR        = (0.85, 0.10, 0.05, MANUAL_ALPHA)   # green

config = load_config_from_line(LINE_NUMBER)

# ── Helper: read OBJ vertices AND faces ──────────────────────────────────────
def load_obj_vertices_and_faces(filepath):
    """
    Parse an OBJ file and return (vertices, faces) as numpy arrays.
    Faces are zero-indexed triangles / quads (mixed ok).
    Returns (None, None) on failure.
    """
    verts, faces = [], []
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    parts = line.split()[1:]
                    # OBJ indices are 1-based; strip uv/normal suffixes (e.g. "4/1/2" → 4)
                    idx = [int(p.split('/')[0]) - 1 for p in parts]
                    faces.append(idx)
        print(f"✓ Parsed {len(verts)} verts, {len(faces)} faces from {os.path.basename(filepath)}")
    except Exception as e:
        print(f"✗ Could not parse OBJ: {e}")
        return None, None
    v = np.array(verts, dtype=np.float32) if verts else None
    return v, faces

# ── Helper: create a solid flat-shaded mesh object ───────────────────────────
def create_solid_mesh(vertices, faces, color_rgba, name):
    """
    Create a solid Blender mesh with a flat Emission material (no lighting).
    vertices : numpy (N,3)
    faces    : list of index lists (triangles or quads)
    color_rgba : (r,g,b,a) 0-1 floats
    """
    mesh_data = bpy.data.meshes.new(name)
    mesh_data.from_pydata(vertices.tolist(), [], faces)
    mesh_data.update()

    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Flat Emission material so colour is independent of scene lighting
    mat = bpy.data.materials.new(name=f"{name}_Mat")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    emission = nodes.new('ShaderNodeEmission')
    out      = nodes.new('ShaderNodeOutputMaterial')
    emission.inputs['Color'].default_value    = color_rgba
    emission.inputs['Strength'].default_value = 1.0
    links.new(emission.outputs['Emission'], out.inputs['Surface'])
    # Use BLEND transparency when alpha < 1, otherwise stay fully opaque
    mat.blend_method         = 'BLEND' if color_rgba[3] < 1.0 else 'OPAQUE'
    mat.use_backface_culling = False
    obj.data.materials.append(mat)

    obj.hide_viewport = False
    obj.hide_render   = False
    print(f"✓ Created solid mesh '{name}': {len(vertices)} verts, {len(faces)} faces")
    return obj

# ── Helper: create a wireframe mesh (see-through, great for pose clarity) ────
def enable_freestyle_edges(line_thickness=1.5, line_color=(0.0, 0.0, 0.0, 1.0)):
    """
    Configure Freestyle on the 'solid' scene/view-layer.
    The 'pointCloud' scene/view-layer has Freestyle disabled in the .blend file,
    so point clouds are never processed by edge detection.
    """
    scene = bpy.data.scenes.get('solid') or bpy.context.scene
    scene.render.use_freestyle = True

    vl = scene.view_layers.get('solid') or scene.view_layers[0]
    vl.use_freestyle = True

    freestyle = vl.freestyle_settings
    freestyle.use_smoothness = True

    line_set = freestyle.linesets[0]
    line_set.linestyle.thickness = line_thickness
    line_set.linestyle.color     = line_color[:3]
    line_set.linestyle.alpha     = line_color[3]

    line_set.select_silhouette = True
    line_set.select_edge_mark  = True
    line_set.select_crease     = True
    line_set.select_border     = False
    line_set.select_contour    = True
    line_set.select_by_collection = False   # no collection filter needed — wrong scene objects won't be there at all

    print(f"✓ Freestyle configured on scene='solid': thickness={line_thickness}, color={line_color}")


def assign_object_to_scene(obj, scene_name):
    """
    Move an object so it lives ONLY in the named scene's master collection.
    It is unlinked from every other scene it may currently be in.

    In Blender, objects created via bpy.context.collection.objects.link() land
    in the active scene.  This function relocates them without touching mesh data.
    """
    target_scene = bpy.data.scenes.get(scene_name)
    if target_scene is None:
        print(f"⚠  Scene '{scene_name}' not found – object '{obj.name}' left in current scene")
        return

    # Link into target scene (safe to call even if already there)
    if obj.name not in target_scene.collection.objects:
        target_scene.collection.objects.link(obj)

    # Unlink from every OTHER scene
    for scene in bpy.data.scenes:
        if scene.name == scene_name:
            continue
        if obj.name in scene.collection.objects:
            scene.collection.objects.unlink(obj)

    print(f"✓ '{obj.name}' assigned to scene '{scene_name}'")


def create_wireframe_mesh(vertices, faces, color_rgba, name, thickness=0.005):
    """
    Create a see-through wireframe mesh using Blender's ShaderNodeWireframe.

    The Wireframe shader node outputs 1.0 on edge pixels and 0.0 on face interior
    pixels, letting us mix a coloured Emission (edges) with a Transparent BSDF
    (face interiors).  Result: only the edges are visible in BOTH the viewport
    (Material Preview) AND the final render (EEVEE / Cycles).

    vertices  : numpy (N,3)
    faces     : list of index lists (triangles or quads)
    color_rgba: (r,g,b,a) — edge colour
    thickness : wire width in scene units (fed to the Wireframe node)
    """
    # ── Solid mesh (faces needed so the Wireframe node has edges to work with) ─
    mesh_data = bpy.data.meshes.new(name)
    mesh_data.from_pydata(vertices.tolist(), [], faces)
    mesh_data.update()

    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # ── Wireframe shader material ─────────────────────────────────────────────
    mat = bpy.data.materials.new(name=f"{name}_Mat")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Transparent for face interiors
    n_transp  = nodes.new('ShaderNodeBsdfTransparent')
    n_transp.location = (-200, -100)

    # Emission for edge lines
    n_emit    = nodes.new('ShaderNodeEmission')
    n_emit.location = (-200, 100)
    n_emit.inputs['Color'].default_value    = color_rgba
    n_emit.inputs['Strength'].default_value = 1.0

    # Wireframe node: outputs 1 on edges, 0 on face interiors
    n_wire    = nodes.new('ShaderNodeWireframe')
    n_wire.location = (-400, 0)
    n_wire.inputs['Size'].default_value = 1.5   # width in pixels — shows ALL edges
    n_wire.use_pixel_size = True                # pixel mode → every edge visible at any zoom

    # Mix: 0 → transparent, 1 → emission
    n_mix     = nodes.new('ShaderNodeMixShader')
    n_mix.location = (100, 0)

    n_out     = nodes.new('ShaderNodeOutputMaterial')
    n_out.location = (350, 0)

    links.new(n_wire.outputs['Fac'],         n_mix.inputs['Fac'])
    links.new(n_transp.outputs['BSDF'],      n_mix.inputs[1])
    links.new(n_emit.outputs['Emission'],    n_mix.inputs[2])
    links.new(n_mix.outputs['Shader'],       n_out.inputs['Surface'])

    # BLEND so the transparent parts actually show through
    mat.blend_method     = 'BLEND'
    mat.use_backface_culling = False
    obj.data.materials.append(mat)

    obj.hide_viewport = False
    obj.hide_render   = False
    print(f"✓ Created shader wireframe '{name}': {len(vertices)} verts, {len(faces)} faces, size={thickness}")
    return obj

# ── Load data and apply shared centring ──────────────────────────────────────
scan_obj_path = config.obj_file
scan_blender_obj      = None
registered_blender_obj = None

if os.path.exists(scan_obj_path):
    scan_vertices, scan_faces = load_obj_vertices_and_faces(scan_obj_path)
    if scan_vertices is not None:
        # Centre both datasets using the scan centroid so alignment is preserved
        shared_centroid     = scan_vertices.mean(axis=0)
        scan_vertices       = scan_vertices - shared_centroid
        registered_vertices = np.load(config.transformed_smpl_vertices) - shared_centroid
        print(f"✓ Centred both datasets (offset: {shared_centroid})")

        def _create_object(vertices, faces, mode, color_rgba, name):
            """Dispatch to the right creator based on mode string."""
            if mode == 'solid':
                return create_solid_mesh(vertices, faces, color_rgba, name)
            elif mode == 'wireframe':
                return create_wireframe_mesh(vertices, faces, color_rgba, name,
                                             thickness=WIREFRAME_THICKNESS)
            else:  # 'pointcloud'
                colors = np.ones((len(vertices), 4)) * np.array(color_rgba)
                return create_editable_point_cloud(vertices, colors, name=name)

        def _scene_for_mode(mode):
            """Solid/wireframe objects belong to the 'solid' scene;
               point clouds belong to the 'pointCloud' scene."""
            return 'solid' if mode in ('solid', 'wireframe') else 'pointCloud'

        # ── Scan (blue) ───────────────────────────────────────────────────────
        scan_blender_obj = _create_object(
            scan_vertices, scan_faces,
            mode       = DISPLAY_MODE_SCAN,
            color_rgba = (0.0, 0.0, 1.0, 1.0),
            name       = f"Scan_{DISPLAY_MODE_SCAN.capitalize()}"
        )
        assign_object_to_scene(scan_blender_obj, _scene_for_mode(DISPLAY_MODE_SCAN))

        # ── Registered SMPL (red) ─────────────────────────────────────────────
        registered_blender_obj = _create_object(
            registered_vertices, scan_faces,
            mode       = DISPLAY_MODE_SMPL,
            color_rgba = SMPL_COLOR,
            name       = f"Registered_{DISPLAY_MODE_SMPL.capitalize()}"
        )
        assign_object_to_scene(registered_blender_obj, _scene_for_mode(DISPLAY_MODE_SMPL))

        # ── Manual registration (green) – optional ────────────────────────────
        if SHOW_MANUAL:
            config_manual = Config(
                obj_file_name = config.file_name,
                input_dir     = INPUT_DIR,
                output_dir    = OUTPUT_DIR_MANUAL,
                gender        = GENDER,
                model_name    = MODEL_NAME,
            )
            manual_npy = config_manual.transformed_smpl_vertices
            if os.path.exists(manual_npy):
                manual_vertices = np.load(manual_npy) - shared_centroid
                manual_blender_obj = _create_object(
                    manual_vertices, scan_faces,
                    mode       = DISPLAY_MODE_MANUAL,
                    color_rgba = MANUAL_COLOR,
                    name       = f"Registered_Manual_{DISPLAY_MODE_MANUAL.capitalize()}"
                )
                assign_object_to_scene(manual_blender_obj, _scene_for_mode(DISPLAY_MODE_MANUAL))
                print(f"✔ Manual registration loaded  [{DISPLAY_MODE_MANUAL}]  →  {manual_npy}")
            else:
                print(f"⚠ Manual registration not found, skipping: {manual_npy}")

        # ── Freestyle – only on the 'solid' scene/view-layer ─────────────────
        # Point clouds live in 'pointCloud' scene which has Freestyle disabled
        # in the .blend file, so edge detection never touches them.
        needs_freestyle = (
            DISPLAY_MODE_SCAN in ('solid', 'wireframe')
            or DISPLAY_MODE_SMPL in ('solid', 'wireframe')
            or (SHOW_MANUAL and DISPLAY_MODE_MANUAL in ('solid', 'wireframe'))
        )
        if needs_freestyle:
            enable_freestyle_edges(line_thickness=1.5, line_color=(0.0, 0.0, 0.0, 1.0))
    else:
        print("✗ No vertices loaded from scan OBJ")
else:
    print(f"✗ Scan OBJ file not found: {scan_obj_path}")
    # Still show the registered cloud even without the scan
    registered_vertices = np.load(config.transformed_smpl_vertices)
    reg_colors = np.ones((len(registered_vertices), 4)) * np.array([1, 0, 0, 1])
    registered_blender_obj = create_editable_point_cloud(
        registered_vertices, reg_colors, name="Registered_SMPL_PointCloud"
    )

# Setup viewport shading
setup_viewport_for_textures()
print("\n" + "="*80)
print(f"BLENDER SCENE SETUP COMPLETE!  [scan={DISPLAY_MODE_SCAN}  |  smpl={DISPLAY_MODE_SMPL}  |  manual={'off' if not SHOW_MANUAL else DISPLAY_MODE_MANUAL}]")
print("  Blue = raw scan  |  Red = registered SMPL (auto)  |  Green = registered SMPL (manual, if SHOW_MANUAL=True)")
print("="*80)


# ============= Head / Segment Removal =============

def remove_segments_from_scan(scan_obj, registered_pcd, config,
                               segments_to_remove=None, expand_margin=0.0):
    """
    Remove body segments from the raw scan mesh.

    Coordinate-frame strategy
    -------------------------
    After all transformations both objects share the same rotation R and
    scan_obj sits exactly at world origin (location = 0, scale = 1).  So
    scan_obj local space == world space.

    registered_pcd has the same rotation R and a small location offset L.
    Therefore, for any vertex v expressed in registered_pcd local coords:

        scan_local(v)  =  v.co  +  R⁻¹ @ L

    We read SMPL head vertex coords directly from registered_pcd.data.vertices
    (they are already in the correctly centered local frame) and shift them by
    R⁻¹ @ L to land in scan_obj local space.

    The spatial filter on the 1M-vertex scan uses numpy vectorised ops via
    foreach_get (no Python loop over scan vertices).

    Args:
        scan_obj          : Blender mesh object (the raw coloured scan).
        registered_pcd    : Blender object for the SMPL-registered point cloud
                            (must already be scaled / aligned).
        config            : Config object (provides template_segmentation path).
        segments_to_remove: list of segmentation keys to remove.
                            Defaults to ['head'] (neck is intentionally excluded).
        expand_margin     : float – padding (in scan local units) added to every
                            side of the bounding box.

    Returns:
        int – number of scan vertices removed.
    """
    import bmesh

    if segments_to_remove is None:
        segments_to_remove = ['head']

    print(f"\nRemoving segments {segments_to_remove} from '{scan_obj.name}' …")

    # ── 1. Load segmentation ─────────────────────────────────────────────────
    with open(config.template_segmentation, 'r') as f:
        segmentation = json.load(f)

    # ── 2. Collect target SMPL vertex indices ────────────────────────────────
    smpl_target_indices = []
    for seg_key in segments_to_remove:
        if seg_key in segmentation:
            smpl_target_indices.extend(segmentation[seg_key])
            print(f"  '{seg_key}': {len(segmentation[seg_key])} SMPL vertices")
        else:
            print(f"  ⚠ Segment '{seg_key}' not found in segmentation – skipping")

    if not smpl_target_indices:
        print("  ⚠ No SMPL vertices found – aborting")
        return 0

    n_smpl = len(registered_pcd.data.vertices)
    smpl_target_indices = [i for i in set(smpl_target_indices) if i < n_smpl]
    print(f"  Total SMPL vertices in target segments: {len(smpl_target_indices)}")

    # ── 3. Convert SMPL head vertices to scan_obj local space ────────────────
    # scan_obj is at world origin (location=0, scale=1) so scan local == world.
    # registered_pcd has same rotation R and location offset L.
    # scan_local(v) = v.co  +  R⁻¹ @ L
    R_inv  = scan_obj.rotation_euler.to_matrix().inverted()
    L_reg  = registered_pcd.location
    offset = np.array(R_inv @ L_reg, dtype=np.float64)   # small value, e.g. (-0.18, 0.04, 0.84)

    head_smpl_scan_local = (
        np.array([registered_pcd.data.vertices[i].co for i in smpl_target_indices],
                 dtype=np.float64)
        + offset
    )

    bb_min = head_smpl_scan_local.min(axis=0) - expand_margin
    bb_max = head_smpl_scan_local.max(axis=0) + expand_margin

    # Expand X bounds by 1.5× and Z bounds by 1.01× around their midpoints
    # to robustly catch hair/bun geometry.
    x_mid = (bb_min[0] + bb_max[0]) / 2.0
    x_half = (bb_max[0] - bb_min[0]) / 2.0 * 1.5
    bb_min[0] = x_mid - x_half
    bb_max[0] = x_mid + x_half

    z_mid = (bb_min[2] + bb_max[2]) / 2.0
    z_half = (bb_max[2] - bb_min[2]) / 2.0 * 1.01
    bb_min[2] = z_mid - z_half
    bb_max[2] = z_mid + z_half

    print(f"  Bounding box (scan local space, from {len(smpl_target_indices)} SMPL vertices):")
    print(f"    min = [{bb_min[0]:.4f}, {bb_min[1]:.4f}, {bb_min[2]:.4f}]")
    print(f"    max = [{bb_max[0]:.4f}, {bb_max[1]:.4f}, {bb_max[2]:.4f}]")

    # ── 4. Bulk-read all scan vertex coords (no Python loop) ─────────────────
    mesh   = scan_obj.data
    n_scan = len(mesh.vertices)
    flat   = np.empty(n_scan * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', flat)
    scan_coords = flat.reshape(n_scan, 3).astype(np.float64)

    # ── 5. Vectorised bbox test ───────────────────────────────────────────────
    inside_mask = (
        (scan_coords[:, 0] >= bb_min[0]) & (scan_coords[:, 0] <= bb_max[0]) &
        (scan_coords[:, 1] >= bb_min[1]) & (scan_coords[:, 1] <= bb_max[1]) &
        (scan_coords[:, 2] >= bb_min[2]) & (scan_coords[:, 2] <= bb_max[2])
    )
    indices_to_remove = np.where(inside_mask)[0].tolist()
    print(f"  Scan vertices inside bounding box (to delete): {len(indices_to_remove)}")

    if not indices_to_remove:
        print("  ⚠ Nothing to delete.")
        print(f"    Scan coord sample: {scan_coords[0]} … {scan_coords[-1]}")
        print(f"    SMPL head bbox   : {bb_min} → {bb_max}")
        return 0

    # ── 6. Delete via bmesh ───────────────────────────────────────────────────
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    verts_to_delete = [bm.verts[i] for i in indices_to_remove if i < len(bm.verts)]
    bmesh.ops.delete(bm, geom=verts_to_delete, context='VERTS')
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    print(f"  ✓ Removed {len(indices_to_remove)} vertices (+ incident faces/edges)")
    return len(indices_to_remove)

# Head removal is disabled – use remove_segments_from_scan() manually if needed.