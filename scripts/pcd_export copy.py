import bpy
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

def setup_paths(person_id, pose_id):
    """
    Setup paths for a given person and pose WITHOUT importing torch-dependent code.
    This is a lightweight version for Blender visualization only.
    
    Args:
        person_id: Person identifier (e.g., 'subject_01')
        pose_id: Pose identifier (e.g., '01', '02')
        
    Returns:
        Dictionary with paths for input files, output directory, gender, etc.
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # Try to infer gender and structure from person_id
    gender = 'female' if 'F' in person_id.upper() else 'male'
    
    return {
        'obj_file_name': f'{person_id}_{pose_id}.obj',
        'input_dir': 'inputs',
        'output_dir': 'results',
        'gender': gender,
        'project_root': project_root,
        'support_dir': os.path.join(project_root, 'support_data'),
    }


class Config:
    """
    Lightweight configuration class for Blender visualization.
    Does NOT import torch or heavy dependencies.
    """
    
    def __init__(self, obj_file_name, input_dir, output_dir=None, gender='male', model_name='smplh'):
        """Initialize lightweight config for Blender."""
        # Base path setup
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        
        # Key directories
        self.support_dir = os.path.join(project_root, 'support_data')
        self.input_dir = os.path.join(project_root, input_dir)
        self.results_dir = os.path.join(project_root, output_dir if output_dir else 'results')
        self.html_folder = os.path.join(project_root, 'utils_html')
        
        # File information
        self.file_name = obj_file_name
        self.obj_file = os.path.join(self.input_dir, obj_file_name)
        
        # Model settings
        self.subject_gender = gender
        self.model_name = model_name
        
        # Setup result paths
        os.makedirs(self.results_dir, exist_ok=True)
        self._setup_result_paths(obj_file_name)
    
    def _setup_result_paths(self, obj_file_name):
        """Setup paths for result files."""
        base_name = os.path.splitext(obj_file_name)[0]
        self.object_dir = os.path.join(self.results_dir, base_name)
        os.makedirs(self.object_dir, exist_ok=True)
        
        # Result file paths
        self.registered_vertices = os.path.join(self.object_dir, "vertices.npy")
        self.smpl_vertices = os.path.join(self.object_dir, "smpl_vertices.npy")
        self.aligned_vertices = os.path.join(self.object_dir, "aligned_vertices.npy")
        self.parameter_file = os.path.join(self.object_dir, "parameters.pt")
        self.transformation_path = os.path.join(self.object_dir, "transformation.json")
        self.correspondence_file = os.path.join(self.object_dir, "correspondence.npy")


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
    
    # Add interface sockets
    geo_tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    geo_tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    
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
    geo_tree.links.new(input_node.outputs["Geometry"], mesh_to_points.inputs["Mesh"])
    geo_tree.links.new(mesh_to_points.outputs["Points"], set_material.inputs["Geometry"])
    geo_tree.links.new(set_material.outputs["Geometry"], output_node.inputs["Geometry"])
    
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
    
    # Adjust display settings for better visualization
    obj.display_type = 'WIRE'  # Show as wireframe in Object mode
    
    # Make point size more visible
    # Note: To actually see points clearly, in viewport options enable "Vertices" under Overlays
    obj.show_in_front = True
    
    print(f"Created editable point cloud with {len(vertices)} vertices")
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

  

# Function to load config from job list by line number
def load_config_from_line(line_number):
    """
    Load config from a specific line in the job list.
    
    Args:
        line_number: Line number (1-indexed) in job_list_sorted_by_error.txt
        
    Returns:
        config: Config object for that job
    """
    with open("./scripts/job_list_sorted_by_error.txt", "r") as file:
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

def load_vertices_for_visualization(config):
    """
    Load vertex data for visualization in Blender without using torch.
    This is a lightweight replacement for smpl_in_original_frame that doesn't require
    torch, trimesh, or other heavy dependencies.
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (transformed_smpl_vertices, original_registered_vertices)
        or (None, None) if files don't exist
    """
    try:
        # Check if result files exist
        if not os.path.exists(config.registered_vertices):
            print(f"Warning: {config.registered_vertices} does not exist")
            return None, None
        
        if not os.path.exists(config.smpl_vertices):
            print(f"Warning: {config.smpl_vertices} does not exist")
            return None, None
        
        # Load the registered vertices (original frame)
        original_registered_vertices = np.load(config.registered_vertices)
        print(f"Loaded original registered vertices: {original_registered_vertices.shape}")
        
        # Load SMPL vertices
        smpl_vertices = np.load(config.smpl_vertices)
        print(f"Loaded SMPL vertices: {smpl_vertices.shape}")
        
        # Try to apply transformation if it exists
        smpl_transformed_vertices = smpl_vertices.copy()
        
        if os.path.exists(config.transformation_path):
            with open(config.transformation_path, 'r') as f:
                transformation = json.load(f)
            print(f"Loaded transformation from {config.transformation_path}")
            smpl_transformed_vertices = apply_inverse_transformation(
                smpl_vertices, transformation, transform_UI=False
            )
        
        # Align centroids
        if len(smpl_transformed_vertices) > 0 and len(original_registered_vertices) > 0:
            smpl_centroid = np.mean(smpl_transformed_vertices, axis=0)
            original_centroid = np.mean(original_registered_vertices, axis=0)
            smpl_transformed_vertices = smpl_transformed_vertices - smpl_centroid + original_centroid
        
        return smpl_transformed_vertices, original_registered_vertices
        
    except Exception as e:
        print(f"Error loading vertices for visualization: {e}")
        return None, None



# ============= Main Execution Code for Blender =============

# Example: Load a configuration and visualize point clouds
# Uncomment and modify as needed for your workflow

# LINE_NUMBER = 1  # Change this to load different jobs from the list
# config = load_config_from_line(LINE_NUMBER)

# if config is not None:
#     # Load vertices without torch dependency
#     vertices1, vertices2 = load_vertices_for_visualization(config)
#     
#     if vertices1 is not None and vertices2 is not None:
#         # Create colors for visualization
#         colors1 = np.ones((len(vertices1), 4)) * np.array([0, 0, 1, 0.5])  # Blue
#         colors2 = np.ones((len(vertices2), 4)) * np.array([1, 0, 0, 0.5])  # Red
#         
#         # Visualize in Blender
#         obj_list = visualize_point_clouds(
#             [vertices1, vertices2], 
#             [colors1, colors2], 
#             point_radius=0.01
#         )
#     else:
#         print("Failed to load vertex data")
# else:
#     print("Failed to load configuration")
