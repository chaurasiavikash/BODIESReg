
import bpy
import numpy as np
import json
import os
import random
import math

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
# Configuration parameters
class Config:
    """Configuration class to hold all parameters."""
    def __init__(self,obj_file_name,gender,model_name):
        # Paths
        self.support_dir = '../support_data/'
        self.A_pose_dir = '../support_data/A_pose/'
        self.sit_pose_dir = '../support_data/sit_pose/'


        self.results_dir = '../results/'
        
        self.html_folder = '../utils_html/'
        
        self.amass_npz_fname = os.path.join(self.support_dir, 'github_data/dmpl_sample.npz')
        
        # Model parameters
        self.num_betas = 16  # Number of body shape parameters
        self.num_dmpls = 8   # Number of DMPL parameters
        self.subject_gender = gender  # Gender for the body model
        self.model_name = model_name  # Model name (e.g., 'smpl', 'smplx', 'smplh')
        
        # Optimization parameters
        self.learning_rate = 0.01
        self.iterations = {
            'first_stage': 3000,     # Initial quick optimization
            'second_stage': 10000 # Detailed optimization
        }
        
          
        
        self.file_name =  obj_file_name# self.file_options[0]  # Change index to select different file
        self.ply_file = f"{self.support_dir}{self.file_name}.ply"

        #file_index = 0
        self.obj_file =  f"{self.support_dir}{obj_file_name}.obj"    ## 0, 4
        self.obj_file =  f"{self.A_pose_dir}{obj_file_name}.obj"    ## 0, 4
        self.obj_file =  f"{self.sit_pose_dir}{obj_file_name}.obj"    ## 0, 4
        

        ## for pose correction
        self.vposer_expr_dir = '../support_data/downloads/vposer_v2_05'
        self.vposer_body_model_dir =    '../support_data/body_models/smplh/female/model.npz'
        self.vposer_body_model_dir =  f"{self.support_dir}/body_models/{self.model_name}/{self.subject_gender}/model.npz"
        
        self.downsampled_file =  f"{self.support_dir}{obj_file_name}_downsample.obj"    ## 0, 4
        # for saving results   
        self.parameter_file = f"{self.results_dir}{obj_file_name}_parameters.pt"
        self.correspondence_file = f"{self.results_dir}{obj_file_name}_correspondence.npy"
        self.error_file = f"{self.results_dir}{obj_file_name}_error.png"
        self.joints_original_path = f"{self.results_dir}{obj_file_name}_joints_original.json"
        self.joints_smpl_path = f"{self.results_dir}{obj_file_name}_joints_smpl.json"
        self.registered_vertices = f"{self.results_dir}{obj_file_name}_vertices.npy"
        self.smpl_vertices =  f"{self.results_dir}{obj_file_name}_smpl_vertices.npy"
        self.segmentation = f"{self.results_dir}{obj_file_name}_segmentation.json"
        self.segmentation_reduced = f"{self.results_dir}{obj_file_name}_segmentation_reduced.json"

        # Frame selection
        self.fID =  0 # Frame ID to use from the motion sequence
        
        # Parameters to optimize in different stages
        self.to_optimize = {
            'first_stage': [ 'root_orient', 'pose_body', 'betas', 'trans','pose_hand', 'dmpls'],
            'second_stage': ['betas']  # Focus on shape parameters in second stage
        }

## registration process beings
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 


# obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_03_mesh_open",
#             "3DScan_010_03_mesh_open","3DScan_009_03_mesh_open"]

# gender_list = ["male", "male","female","female"] 

import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(1,2):
    # Start timing this iteration
    iter_start_time = time.time()
    
    i = 3
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender =  gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.A_pose_dir}{obj_file_name}.obj"


## segmentation and json file same for all files
segmentation_file = "smpl_vert_segmentation.json"
colors_file = "smpl_part_colors.json"  # File to save/load colors


vertices_file = config.smpl_vertices
joints_file = config.joints_smpl_path  # The joints file you created


# Joint visualization settings
joint_radius = 0.02  # Size of joint spheres
bone_radius = 0.01   # Thickness of bone cylinders
joint_color = (1.0, 1.0, 0.0, 1.0)  # Yellow
bone_color = (0.8, 0.8, 0.8, 1.0)    # Light gray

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

# ----------------- UTILITY FUNCTIONS -----------------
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

def create_joint_sphere(location, radius, name):
    """Create a sphere to represent a joint"""
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=location)
    joint_obj = bpy.context.active_object
    joint_obj.name = f"Joint_{name}"
    
    # Create material for joint
    mat = bpy.data.materials.new(name=f"Joint_Material_{name}")
    mat.use_nodes = False
    mat.diffuse_color = joint_color
    joint_obj.data.materials.append(mat)
    
    return joint_obj

def create_bone_cylinder(start_loc, end_loc, radius, name):
    """Create a cylinder between two joints to represent a bone"""
    # Calculate direction vector
    direction = np.array(end_loc) - np.array(start_loc)
    length = np.linalg.norm(direction)
    
    if length < 1e-6:  # Avoid zero-length bones
        return None
    
    # Create the cylinder
    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius, 
        depth=length,
        location=(0, 0, 0)
    )
    bone_obj = bpy.context.active_object
    bone_obj.name = f"Bone_{name}"
    
    # Create material for bone
    mat = bpy.data.materials.new(name=f"Bone_Material_{name}")
    mat.use_nodes = False
    mat.diffuse_color = bone_color
    bone_obj.data.materials.append(mat)
    
    # Position and rotate the cylinder
    # First, move to the midpoint
    midpoint = (np.array(start_loc) + np.array(end_loc)) / 2
    bone_obj.location = midpoint
    
    # Calculate rotation to align with the direction vector
    # Z is the direction along the cylinder's length
    z_axis = direction / length
    
    # Find a perpendicular vector for the local x-axis
    if abs(z_axis[0]) < abs(z_axis[1]):
        x_axis = np.array([1, 0, 0])
    else:
        x_axis = np.array([0, 1, 0])
    
    x_axis = x_axis - z_axis * np.dot(x_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    
    # Y axis is the cross product of Z and X
    y_axis = np.cross(z_axis, x_axis)
    
    # Create rotation matrix
    rotation_matrix = np.column_stack((x_axis, y_axis, z_axis)).T
    
    # Convert to Euler angles
    from mathutils import Matrix
    matrix = Matrix(rotation_matrix.tolist())
    bone_obj.rotation_euler = matrix.to_euler()
    
    return bone_obj

# ----------------- MAIN SCRIPT -----------------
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

# Load SMPL vertices
vertices = np.load(vertices_file)
print(f"Loaded {len(vertices)} vertices")

# Load segmentation data
with open(segmentation_file, 'r') as f:
    segmentation = json.load(f)
    
print(f"Loaded segmentation with {len(segmentation)} body parts")

# Load faces
faces = np.load("smpl_faces.npy")

# Load joints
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
mesh_data.from_pydata(vertices.tolist(), [], faces.tolist())
mesh_data.update()

# Create a new object with the mesh
obj = bpy.data.objects.new("SMPL_Object", mesh_data)

# Link the object to the scene
scene = bpy.context.scene
scene.collection.objects.link(obj)

# Set origin to geometry and move to world origin
# After setting the origin to geometry, get the object's location
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
# Store original location before setting origin
original_location = obj.location.copy()
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
# Calculate the translation applied
translation_offset = obj.location - original_location
# Move to world origin
obj.location = (0, 0, 0)


print(f"Applied translation offset: {translation_offset}")

# Create materials for each body part
part_names = list(segmentation.keys())

# Load or generate colors
colors = load_or_generate_colors(part_names, colors_file)


transparency = 0.8
# Create materials for each body part
for i, part_name in enumerate(part_names):
    # Create a new material
    mat = bpy.data.materials.new(name=f"Material_{part_name}")
    mat.use_nodes = False  # Use simple material for better compatibility
    mat.diffuse_color = (colors[i][0], colors[i][1], colors[i][2], transparency)
    
    #mat.blend_method = 'BLEND'  # This is the key line to add
    #mat.blend_method = 'BLEND'
    
    # Fix backface issues
    #mat.use_backface_culling = False  # Don't cull backfaces
    #mat.show_transparent_back = True  # Show transparency on backfaces too
    # Create a vertex group for this part
    vg = obj.vertex_groups.new(name=part_name)
    vg.add(segmentation[part_name], 1.0, 'REPLACE')
    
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
        part_verts = set(segmentation[part_name])
        
        # Count how many vertices of this face are in this part
        vert_count = sum(1 for v in poly.vertices if v in part_verts)
        
        if vert_count > best_count:
            best_count = vert_count
            best_part = part_idx
    
    if best_part is not None:
        poly.material_index = best_part
        assigned = True
    
    # If no matching part was found, assign to first material
    if not assigned:
        poly.material_index = 0

# Create a collection for the skeleton
# Modify the joint creation section of your code to avoid collection errors






# Create a collection for the skeleton
skeleton_collection = bpy.data.collections.new("Skeleton")
bpy.context.scene.collection.children.link(skeleton_collection)

# Create joints (spheres)
joint_objects = []
for i, pos in enumerate(joint_positions):
    joint_name = smpl_keypoint_names[i]
    
    # First save the current active collection
    current_collection = bpy.context.view_layer.active_layer_collection.collection
    
    # Set skeleton collection as active
    for layer_collection in bpy.context.view_layer.layer_collection.children:
        if layer_collection.name == skeleton_collection.name:
            bpy.context.view_layer.active_layer_collection = layer_collection
            break
    
    # Create the sphere directly in the active collection (which is now the skeleton collection)
    # Apply the same translation offset to the joint position
    # since we are moving the mesh to the origin, we need to adjust the position of the joints as well by translation_offset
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
        
        ## adjust midpoint since we moved the body mesh to the origin
        midpoint_adjusted = midpoint - np.array([translation_offset.x, translation_offset.y, translation_offset.z])
        bone_obj.location = midpoint_adjusted 
        
        # Scale to match length
        bone_obj.scale = (1.0, 1.0, length)
        
        # Calculate rotation to align with direction
        if abs(direction[2]) < 0.999:  # Not already aligned with Z
            # Convert to quaternion for proper alignment
            from mathutils import Vector, Quaternion
            up = Vector((0, 0, 1))
            dir_vec = Vector(direction) / length
            axis = up.cross(dir_vec)
            angle = up.angle(dir_vec)
            bone_obj.rotation_euler = Quaternion(axis, angle).to_euler()

print("SMPL mesh created with segmented body parts colored and skeleton visualization added!")