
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
        self.correspondence_file = os.path.join(object_dir, "correspondence.npy")
        self.correspondence_file_smpl = os.path.join(object_dir, "correspondence_smpl.npy")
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
def apply_distance_colors_to_mesh(obj, normalized_distances):
    """
    Apply color based on normalized distances to mesh vertices
    
    Args:
        obj: Blender mesh object
        normalized_distances: Array of normalized distances (0-1) for each vertex
    """
    import bmesh
    
    # Ensure we're in object mode first
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='OBJECT')
    
    # Remove geometry nodes modifier temporarily if it exists
    geo_mod = None
    for mod in obj.modifiers:
        if mod.type == 'NODES':
            geo_mod = mod
            obj.modifiers.remove(mod)
            break
    
    # Create bmesh from mesh (don't enter edit mode)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    
    # Create vertex color layer - use standard name "Col"
    if "Col" not in bm.loops.layers.color:
        color_layer = bm.loops.layers.color.new("Col")
    else:
        color_layer = bm.loops.layers.color["Col"]
    
    # Apply colors to each vertex
    for face in bm.faces:
        for loop in face.loops:
            vertex_idx = loop.vert.index
            if vertex_idx < len(normalized_distances):
                # Map distance to heat map color (blue → green → red)
                distance = normalized_distances[vertex_idx]
                color = get_heatmap_color(distance)
                loop[color_layer] = color
    
    # Update mesh and stay in object mode
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    
    # Re-add geometry nodes modifier if it was there
    if geo_mod:
        new_geo_mod = obj.modifiers.new(name="GeometryNodes", type='NODES')
        new_geo_mod.node_group = geo_mod.node_group
    
    # Update material to use vertex colors - fix node type
    if not obj.data.materials:
        # Create material if none exists
        mat = bpy.data.materials.new(name="HeatMap_Material")
        obj.data.materials.append(mat)
    else:
        mat = obj.data.materials[0]
    
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    
    # Add nodes for vertex color display - use modern node
    color_node = nodes.new(type='ShaderNodeVertexColor')
    color_node.layer_name = "Col"
    
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    output = nodes.new(type='ShaderNodeOutputMaterial')
    
    # Connect nodes
    mat.node_tree.links.new(color_node.outputs['Color'], bsdf.inputs['Base Color'])
    mat.node_tree.links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])

def get_heatmap_color(value):
    """
    Convert normalized value (0-1) to classic heat map color: Blue → Green → Red
    Returns (R, G, B, A) tuple
    """
    value = max(0.0, min(1.0, value))
    
    if value < 0.5:
        # Blue to Green (0.0 to 0.5)
        r = 0.0
        g = value * 2.0  # 0 to 1
        b = 1.0 - (value * 2.0)  # 1 to 0
    else:
        # Green to Red (0.5 to 1.0)
        r = (value - 0.5) * 2.0  # 0 to 1
        g = 1.0 - ((value - 0.5) * 2.0)  # 1 to 0
        b = 0.0
    
    return (r, g, b, 1.0)

def visualize_heatmap(config, normalized_distances, as_point_cloud=False, point_radius=0.005):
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
    

    segmentation_file = config.template_segmentation
    faces_file = config.smpl_faces
    
    # Clear scene (except cameras and lights)
    clear_scene_except_cameras_lights()
    
    # Load SMPL vertices
    vertices =  np.load(config.smpl_vertices) #"for_figure3.npy" #
    
    
    # Load segmentation data
    with open(segmentation_file, 'r') as f:
        segmentation = json.load(f)
    print(f"Loaded segmentation with {len(segmentation)} body parts")
    
    # Load faces using numpy load
    faces = np.load(faces_file)
    print(f"Loaded faces data with {len(faces)} faces")
    
     
    
    # Create a new mesh
    mesh_name = "SMPL_Mesh"
    mesh_data = bpy.data.meshes.new(mesh_name)
    mesh_data.from_pydata(vertices.tolist(), [], faces.tolist())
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
    
   
    # Set up point cloud visualization if requested
    #if as_point_cloud:
     #   setup_geometry_nodes_for_pcd(obj, "PCDMaterial", point_radius)
    
    # Apply distance-based coloring
    apply_distance_colors_to_mesh(obj, normalized_distances)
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
 

def load_attributes(config):
     
    # Load segmentation data
    with open(config.template_segmentation, 'r') as f:
        segmentation = json.load(f)
    
    print(f"Loaded segmentation with {len(segmentation)} body parts")
    # Load faces using numpy load
    faces = np.load(config.smpl_faces)
    print(f"Loaded faces data with {len(faces)} faces")  
    # load colors
     
    return segmentation, faces 

def compute_point_wise_chamfer_normalized(config):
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
    aligned_vertices = np.load(config.aligned_vertices)
    smpl_vertices = np.load(config.smpl_vertices)
    
    # Load correspondence and rearrange aligned vertices
    correspondence = np.load(config.correspondence_file_smpl)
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

# ----------------- CONFIGURATION -----------------
# Set these paths to your files
# Specify the input directory where the point cloud files are located
input_dir = 'input/colored_meshes'
obj_file_name = "s02_Grab_3_person0_frame0.ply"
obj_file_name  = "s04_Grab_5_person0_frame0.ply"
obj_file_name = "s03_Handshake_9_person0_frame0.ply"
# Specify the gender for the body model
gender = 'neutral'  # Options: 'male', 'female', 'neutral'


 

config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)

segmentation, faces = load_attributes(config)

smpl_vertices = config.smpl_vertices
normalized_distances = compute_point_wise_chamfer_normalized(config)


visualize_heatmap(config, normalized_distances, as_point_cloud=True, point_radius=0.005)