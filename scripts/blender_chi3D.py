
import bpy
import numpy as np
import json
import os
import random
import math
import open3d as o3d

 # Clear existing objects
# Clear existing objects except cameras and lights
for obj in bpy.data.objects:
    if obj.type not in ['CAMERA', 'LIGHT']:
        obj.select_set(True)
    else:
        obj.select_set(False)
bpy.ops.object.delete()

# ----------------- CONFIGURATION -----------------
# Set these paths to your files
 

## inputs 
obj_file_name = "3DScan_010_01_mesh_open"# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'female'  ## choose between "male", "female", and "neutral"

# model to use 

 
model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"

## debug mode true or false
debug = True
num_iterations = 3000

num_iterations_correspondence = 1000
num_iterations_pose = 1000
downsampling = None    
#downsampling = 100000



# Configuration parameters
 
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
        self.amass_npz_fname = os.path.join(self.support_dir,  'pretrained_models', 'dmpl_sample.npz')
        self.vposer_expr_dir = os.path.join(self.support_dir,    'vposer_v2_05')
        self.vposer_body_model_dir = os.path.join(self.support_dir, 'body_models', model_name, gender, 'model.npz')
        self.pose_detection_model = os.path.join(self.support_dir,  'pretrained_models', 'pose_landmarker_heavy.task')
        
        self.template_segmentation =os.path.join(self.support_dir,  'json_files',  'smpl_vert_segmentation.json')
        self.colors_file = os.path.join(self.support_dir,  'json_files',  'smpl_part_colors.json')
        self.smpl_faces = os.path.join(self.support_dir, 'pretrained_models',  'smpl_faces.npy')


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

        self.file_name = obj_file_name
        self.obj_file = os.path.join(self.input_dir, obj_file_name)
        self.input_vertices = read_ply_vertices(self.obj_file)  
      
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
 


import bpy
import numpy as np
import json
import os
import random
from mathutils import Vector, Quaternion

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

def visualize_smpl_exclude_parts(config, exclude_parts=None, show_skeleton=True):
    """
    Visualize SMPL model with option to exclude specific body parts.
    
    Args:
        config: Configuration object with file paths
        exclude_parts: List of body part names to exclude (default: None)
        show_skeleton: Whether to show skeleton (default: True)
    
    Returns:
        The created body mesh object
    """
    # Start timing
    import time
    start_time = time.time()
    
    # Set up file paths
    vertices_file =  config.input_vertices#  config.smpl_vertices #"for_figure3.npy" #
    segmentation_file = config.template_segmentation  # Using the correct segmentation path
    joints_file = config.joints_smpl_path
    colors_file = config.colors_file  # Using the correct colors path
    faces_file = config.smpl_faces    # Using the correct faces path
    
    # Define visualization parameters
    joint_radius = 0.02  # Size of joint spheres
    bone_radius = 0.01   # Thickness of bone cylinders
    joint_color = (1.0, 1.0, 0.0, 1.0)  # Yellow
    bone_color = (0.8, 0.8, 0.8, 1.0)    # Light gray
    transparency = 0.8
    
    # Clear scene (except cameras and lights)
    clear_scene_except_cameras_lights()
    
    # Load SMPL vertices
    vertices = np.load(vertices_file)
    print(f"Loaded {len(vertices)} vertices")
    
    # Load segmentation data
    with open(segmentation_file, 'r') as f:
        segmentation = json.load(f)
    print(f"Loaded segmentation with {len(segmentation)} body parts")
    
    # Load faces using numpy load
    faces = np.load(faces_file)
    print(f"Loaded faces data with {len(faces)} faces")
    
    # Filter out excluded parts and get filtered mesh
    filtered_vertices, filtered_faces, vertex_map = filter_mesh_by_parts(
        vertices, faces, segmentation, 
        included_parts=None, 
        excluded_parts=exclude_parts
    )
    
    # Update segmentation to use new vertex indices
    filtered_segmentation = {}
    for part_name, part_vertices in segmentation.items():
        if exclude_parts and part_name in exclude_parts:
            continue
        
        # Map old vertex indices to new ones
        new_indices = []
        for v in part_vertices:
            if v in vertex_map:
                new_indices.append(vertex_map[v])
        
        if new_indices:
            filtered_segmentation[part_name] = new_indices
    
    # Load joints if needed
    if show_skeleton:
        with open(joints_file, 'r') as f:
            joints_data = json.load(f)
        print(f"Loaded joint data with {len(joints_data)} joints")
        
        # Extract joint coordinates in order
        joint_positions = []
        for i in range(len(smpl_keypoint_names)):
            joint_name = smpl_keypoint_names[i]
            if joint_name in joints_data:
                joint_positions.append(joints_data[joint_name])
            else:
                print(f"Warning: Joint {joint_name} not found in joints file")
                joint_positions.append([0, 0, 0])  # Default position if missing
    
    # Create a new mesh
    mesh_data = bpy.data.meshes.new("SMPL_Mesh")
    mesh_data.from_pydata(filtered_vertices.tolist(), [], filtered_faces.tolist())
    mesh_data.update()
    
    # Create a new object with the mesh
    obj = bpy.data.objects.new("SMPL_Object", mesh_data)
    
    # Link the object to the scene
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    
    # Set origin to geometry and move to world origin
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    
    # Store original location before setting origin
    original_location = obj.location.copy()
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    
    # Calculate the translation applied
    translation_offset = obj.location - original_location
    print(f"Applied translation offset: {translation_offset}")
    
    # Move to world origin
    obj.location = (0, 0, 0)
    
    # Create materials for each body part
    part_names = list(filtered_segmentation.keys())
    print(f"Rendering these parts: {part_names}")
    
    # Load or generate colors
    colors = load_or_generate_colors(part_names, colors_file)
    
    # Create materials for each body part
    for i, part_name in enumerate(part_names):
        # Create a new material
        mat = bpy.data.materials.new(name=f"Material_{part_name}")
        mat.use_nodes = False  # Use simple material for better compatibility
        mat.diffuse_color =  (colors[i][0], colors[i][1], colors[i][2], transparency)
        
        # Create a vertex group for this part
        vg = obj.vertex_groups.new(name=part_name)
        vg.add(filtered_segmentation[part_name], 1.0, 'REPLACE')
        
        # Add the material to the object
        obj.data.materials.append(mat)
    
    # Assign materials to faces based on vertex groups
    for poly in obj.data.polygons:
        # Find which material (body part) the face belongs to
        assigned = False
        
        # Check each part to see which has the most vertices in this face
        best_part = None
        best_count = 0
        
        for part_idx, part_name in enumerate(part_names):
            # Get vertices in this part
            part_verts = set(filtered_segmentation[part_name])
            
            # Count how many vertices of this face are in this part
            vert_count = sum(1 for v in poly.vertices if v in part_verts)
            
            if vert_count > best_count:
                best_count = vert_count
                best_part = part_idx
        
        if best_part is not None:
            poly.material_index = best_part
            assigned = True
        
        # If no matching part was found, assign to first material
        if not assigned and len(part_names) > 0:
            poly.material_index = 0
    
    # Add skeleton if requested
    if show_skeleton:
        # Create a collection for the skeleton
        if "Skeleton" in bpy.data.collections:
            skeleton_collection = bpy.data.collections["Skeleton"]
        else:
            skeleton_collection = bpy.data.collections.new("Skeleton")
            bpy.context.scene.collection.children.link(skeleton_collection)
        
        # Create joints (spheres)
        joint_objects = []
        for i, pos in enumerate(joint_positions):
            joint_name = smpl_keypoint_names[i]
            
            # Save the current active collection
            current_collection = bpy.context.view_layer.active_layer_collection.collection
            
            # Set skeleton collection as active
            for layer_collection in bpy.context.view_layer.layer_collection.children:
                if layer_collection.name == skeleton_collection.name:
                    bpy.context.view_layer.active_layer_collection = layer_collection
                    break
            
            # Apply the same translation offset to the joint position
            adjusted_pos = np.array(pos) - np.array([translation_offset.x, translation_offset.y, translation_offset.z])
            
            bpy.ops.mesh.primitive_uv_sphere_add(radius=joint_radius, location=adjusted_pos)
            joint_obj = bpy.context.active_object
            joint_obj.name = f"Joint_{joint_name}"
            
            # Create material for joint
            mat = bpy.data.materials.new(name=f"Joint_Material_{joint_name}")
            mat.use_nodes = False
            mat.diffuse_color = joint_color
            joint_obj.data.materials.append(mat)
            
            joint_objects.append(joint_obj)
            
            # Restore the original active collection
            for layer_collection in bpy.context.view_layer.layer_collection.children:
                if layer_collection.collection == current_collection:
                    bpy.context.view_layer.active_layer_collection = layer_collection
                    break
        
        # Create bones (cylinders connecting joints)
        for i, parent_idx in enumerate(kinematic_tree):
            if parent_idx >= 0:  # Skip root which has no parent
                child_pos = joint_positions[i]
                parent_pos = joint_positions[parent_idx]
                
                child_name = smpl_keypoint_names[i]
                parent_name = smpl_keypoint_names[parent_idx]
                bone_name = f"{parent_name}_to_{child_name}"
                
                # Set skeleton collection as active
                for layer_collection in bpy.context.view_layer.layer_collection.children:
                    if layer_collection.name == skeleton_collection.name:
                        bpy.context.view_layer.active_layer_collection = layer_collection
                        break
                
                # Create the cylinder in the skeleton collection
                bpy.ops.mesh.primitive_cylinder_add(
                    radius=bone_radius, 
                    depth=1.0,  # Will be scaled to correct length
                    location=(0, 0, 0)
                )
                bone_obj = bpy.context.active_object
                bone_obj.name = f"Bone_{bone_name}"
                
                # Create material for bone
                mat = bpy.data.materials.new(name=f"Bone_Material_{bone_name}")
                mat.use_nodes = False
                mat.diffuse_color = bone_color
                bone_obj.data.materials.append(mat)
                
                # Calculate bone properties
                direction = np.array(child_pos) - np.array(parent_pos)
                length = np.linalg.norm(direction)
                
                if length < 1e-6:  # Skip if too short
                    bpy.data.objects.remove(bone_obj)
                    continue
                    
                # Position at midpoint
                midpoint = (np.array(parent_pos) + np.array(child_pos)) / 2
                
                # Adjust midpoint since we moved the body mesh to the origin
                midpoint_adjusted = midpoint - np.array([translation_offset.x, translation_offset.y, translation_offset.z])
                bone_obj.location = midpoint_adjusted 
                
                # Scale to match length
                bone_obj.scale = (1.0, 1.0, length)
                
                # Calculate rotation to align with direction
                if abs(direction[2]) < 0.999:  # Not already aligned with Z
                    # Convert to quaternion for proper alignment
                    up = Vector((0, 0, 1))
                    dir_vec = Vector(direction) / length
                    axis = up.cross(dir_vec)
                    angle = up.angle(dir_vec)
                    bone_obj.rotation_euler = Quaternion(axis, angle).to_euler()
    
    # Print timing info
    end_time = time.time()
    print(f"Visualization completed in {end_time - start_time:.2f} seconds")
    
    return obj

def visualize_smpl_include_parts(config, include_parts=None, show_skeleton=True):
    """
    Visualize SMPL model with only specified body parts included.
    
    Args:
        config: Configuration object with file paths
        include_parts: List of body part names to include (default: None, includes all)
        show_skeleton: Whether to show skeleton (default: True)
    
    Returns:
        The created body mesh object
    """
    # If include_parts is None or empty, show all parts
    if not include_parts:
        return visualize_smpl_exclude_parts(config, None, show_skeleton)
    
    # Load segmentation data to get all available parts
    with open(config.template_segmentation, 'r') as f:
        segmentation = json.load(f)
    
    # Check if the requested parts exist
    valid_include_parts = [part for part in include_parts if part in segmentation]
    
    if len(valid_include_parts) != len(include_parts):
        missing = set(include_parts) - set(valid_include_parts)
        print(f"Warning: Some requested parts not found in segmentation: {missing}")
        print(f"Available parts are: {list(segmentation.keys())}")
    
    # Get all parts that should be excluded (all parts minus included ones)
    all_parts = set(segmentation.keys())
    exclude_parts = list(all_parts - set(valid_include_parts))
    
    # Use the exclude function directly with the computed exclude_parts
    return visualize_smpl_exclude_parts(config, exclude_parts, show_skeleton)

def visualize_smpl_with_skeleton(config, show_skeleton=True):
    """
    Visualize complete SMPL model with optional skeleton.
    
    Args:
        config: Configuration object with file paths
        show_skeleton: Whether to show skeleton (default: True)
    
    Returns:
        The created body mesh object
    """
    # Just call the exclude function with no exclusions
    return visualize_smpl_exclude_parts(config, None, show_skeleton)


def visualize_plain(config, exclude_parts=None, as_point_cloud=False, point_radius=0.005):
    """
    Visualize SMPL model with option to exclude specific body parts.
    
    Args:
        config: Configuration object with file paths
        exclude_parts: List of body part names to exclude (default: None)
        as_point_cloud: Whether to show as point cloud (default: False)
        point_radius: Radius of points when displaying as point cloud
    
    Returns:
        The created body mesh object
    """
    # Start timing
    import time
    start_time = time.time()
    
    # Set up file paths
    vertices_file = config.input_vertices#config.smpl_vertices #"for_figure3.npy" #

    segmentation_file = config.template_segmentation
    faces_file = config.smpl_faces
    
    # Clear scene (except cameras and lights)
    clear_scene_except_cameras_lights()
    
    # Load SMPL vertices
    vertices =       config.input_vertices#np.load(vertices_file)
    print(f"Loaded {len(vertices)} vertices")
    
    # Load segmentation data
    with open(segmentation_file, 'r') as f:
        segmentation = json.load(f)
    print(f"Loaded segmentation with {len(segmentation)} body parts")
    
    # Load faces using numpy load
    faces = np.load(faces_file)
    print(f"Loaded faces data with {len(faces)} faces")
    
    # Filter out excluded parts and get filtered mesh
    filtered_vertices, filtered_faces, vertex_map = filter_mesh_by_parts(
        vertices, faces, segmentation, 
        included_parts=None, 
        excluded_parts=exclude_parts
    )
    
    # Create a new mesh
    mesh_name = "SMPL_Mesh"
    mesh_data = bpy.data.meshes.new(mesh_name)
    mesh_data.from_pydata(filtered_vertices.tolist(), [], filtered_faces.tolist())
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
    
    # Calculate the translation applied
    translation_offset = obj.location - original_location
    print(f"Applied translation offset: {translation_offset}")
    
    # Move to world origin
    obj.location = (0, 0, 0)
    
    # Create a single grey material
    mat = bpy.data.materials.new(name="Body_Material")
    mat.use_nodes = False
    mat.diffuse_color = (1, 0.5, 0.5, .3)
    obj.data.materials.append(mat)
    
    # Set up point cloud visualization if requested
    if as_point_cloud:
        setup_geometry_nodes_for_pcd(obj, "PCDMaterial", point_radius)
    
    # Print timing info
    end_time = time.time()
    print(f"Visualization completed in {end_time - start_time:.2f} seconds")
    
    return obj

def setup_geometry_nodes_for_pcd(pcd_obj, material_name="PCDMaterial", point_radius=0.15):
    """
    Assign a geometry node tree to visualize a point cloud object.
    Args:
        pcd_obj (bpy.types.Object): The point cloud object to visualize.
        material_name (str): The name of the material to use for the points.
        point_radius (float): The radius of the points in the visualization.
    Returns:
        bpy.types.NodeTree: The created geometry node tree.
    """
    # Add a Geometry Nodes modifier to the point cloud object
    geo_nodes_mod = pcd_obj.modifiers.new(name="GeometryNodes", type='NODES')
    # Create a new geometry node tree
    geo_tree = bpy.data.node_groups.new(name=f"{pcd_obj.name}_GeoTree", type='GeometryNodeTree')
    geo_nodes_mod.node_group = geo_tree
    # Clear all existing nodes
    geo_tree.nodes.clear()
    # Add the Group Input node
    input_node = geo_tree.nodes.new(type="NodeGroupInput")
    input_node.location = (-300, 0)
    # Add the Group Output node
    output_node = geo_tree.nodes.new(type="NodeGroupOutput")
    output_node.location = (600, 0)
    # Add a Geometry input socket to the node group's interface
    geo_input = geo_tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    # Add a Geometry output socket to the node group's interface
    geo_output = geo_tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    # Add the Mesh to Points node
    mesh_to_points_node = geo_tree.nodes.new(type="GeometryNodeMeshToPoints")
    mesh_to_points_node.location = (0, 0)
    mesh_to_points_node.inputs["Radius"].default_value = point_radius
    # Add the Set Material node
    set_material_node = geo_tree.nodes.new(type="GeometryNodeSetMaterial")
    set_material_node.location = (300, 0)
    # Create a new material if it doesn't exist
    if not bpy.data.materials.get(material_name):
        mat = bpy.data.materials.new(name=material_name)
        mat.use_nodes = True
    else:
        mat = bpy.data.materials[material_name]
    set_material_node.inputs["Material"].default_value = mat
    # Connect the nodes
    geo_tree.links.new(input_node.outputs["Geometry"], mesh_to_points_node.inputs["Mesh"])
    geo_tree.links.new(mesh_to_points_node.outputs["Points"], set_material_node.inputs["Geometry"])
    geo_tree.links.new(set_material_node.outputs["Geometry"], output_node.inputs["Geometry"])
    print(f"Geometry node tree created and linked for {pcd_obj.name}")
    return geo_tree

def read_ply_vertices(filename):
    pcd = o3d.io.read_point_cloud(filename)
    vertices = np.asarray(pcd.points)
     
    return vertices
# Example usage:
## object file name etc
# model to use 
obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 

obj_file_name = obj_list[3]
gender = gender_list[3]

input_dir = 'input/A_pose/'  # Directory containing the input OBJ file

## for mri
obj_file_name ='test.ply'  # Example: '3DScan_009_03_mesh_open_high_clean'

input_dir = "input/MRI_data/" # Directory containing the input OBJ file

obj_file_name = "pilot_3DScan.obj"
input_dir = "input/pilot_3DScan"

## for standup position 
obj_file_name = "mri_freev.ply"
#obj_file_name = "body_male_crouch.ply"
input_dir = "input/" # Directory containing the input OBJ file

input_dir = 'input/colored_meshes'
obj_file_name = "s02_Grab_3_person0_frame0.ply"
obj_file_name  = "s04_Grab_5_person0_frame0.ply"
# Specify the gender for the body model
gender = 'female'  # Options: 'male', 'female', 'neutral'



# ## partial scan 
# obj_file_name = '3DScan_118_03_mesh_open_legs.obj'
# input_dir = "input/partial_scan/" 

config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)

segmentation_file = config.template_segmentation
colors_file = config.colors_file 
# Load faces
faces = np.load(config.smpl_faces)


#available_segmentation_keys = ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot', 'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightArm', 'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 'rightForeArm', 'neck', 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips']

if __name__ == "__main__":
    # Define parts to exclude
    exclude_parts =None# ['rightHand', 'leftHand','leftHandIndex1','rightHandIndex1']
    
    # Example usage
    #obj = visualize_smpl_exclude_parts(config,  exclude_parts=exclude_parts,show_skeleton=False)
    
    # plain point cloud 

    obj = visualize_plain(config, exclude_parts=exclude_parts,as_point_cloud=True)
    
    #obj = visualize_smpl(config, show_skeleton=True
    # Alternative: include only specific parts
    include_parts =  ['leftUpLeg', 'leftArm']
    
    #obj = visualize_smpl_include_parts(config, include_parts, show_skeleton=False)
    
    # Alternative: show complete model with skeleton
    # obj = visualize_smpl_with_skeleton(config, show_skeleton=True)
    
    print("SMPL mesh visualization completed!")