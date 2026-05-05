import bpy
import os
import sys 
import mathutils
import open3d as o3d
from mathutils import Vector

sys.path.append("/home/vikash/.conda/envs/arap_bodies/lib/python3.10/site-packages")   ## path of your virtual environment path 

## this is how we can find path of the virtual environment    python -c "import site; print(site.getsitepackages())"
 
# # move default blender python interpreter
# mv /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python_backup

# # replace it with your venv
# ln -s /home/vikash/.conda/envs/arap_bodies /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python

# # checck blender path 
# blender --python-expr "import sys; print(sys.executable)"

# # restore the default python interpretor 

# rm /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python
# mv /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python_backup /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python

 

# Paths to the template and target OBJ files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "../template")
TARGET_DIR = os.path.join(BASE_DIR, "../target")
REGISTER_DIR = os.path.join(BASE_DIR, "../registration")

CORRESPONDENCE_DIR = os.path.join(BASE_DIR, "../correspondence")

  
 
fileStr = "pelvis"


template_file = "template_" + fileStr + ".obj"
target_file   = "target_"  + fileStr  + ".obj"
registered_file = "registered_" + fileStr + ".obj"
downsampled_file = "downsampled_" + target_file

correspondence_file = "correspondence_" + fileStr + ".txt"
 
 

TEMPLATE_PATH = os.path.join(TEMPLATE_DIR, template_file)
TARGET_PATH = os.path.join(TARGET_DIR, target_file)
REGISTERED_PATH = os.path.join(REGISTER_DIR, registered_file)

 
DOWNSAMPLE_PATH = os.path.join(REGISTER_DIR, downsampled_file)
 
CORRESPONDENCE_PATH = os.path.join(CORRESPONDENCE_DIR, correspondence_file)
  
# Clear existing objects 


def translate_template_to_match_z(template_obj, target_obj):
    """
    Translate the template object along the Z-axis so that its max Z value coincides with the max Z value of the target object.

    Args:
        template_obj (bpy.types.Object): Blender object for the template.
        target_obj (bpy.types.Object): Blender object for the target.
    """
    # Extract the Z-coordinates of the template and target vertices
    template_z_values = np.array([v.co.z for v in template_obj.data.vertices])
    target_z_values = np.array([v.co.z for v in target_obj.data.vertices])

    # Find the max Z values for the template and target
    template_max_z = np.max(template_z_values)
    target_max_z = np.max(target_z_values)

    # Compute the translation required to align the max Z values
    translation_z = target_max_z - template_max_z

    # Apply the translation to the template object
    template_obj.location.z += 2.5*translation_z

def load_obj_in_blender(filepath ):
    """
    Load an OBJ file into Blender, assign a material with the specified color, 
    and enable edge visualization with black edges.

    Args:
        filepath (str): Path to the OBJ file.
        color (tuple): RGBA color for the material.

    Returns:
        bpy.types.Object: The imported object.
    """
    # Import the OBJ file
    bpy.ops.wm.obj_import(filepath=filepath)
    obj = bpy.context.selected_objects[0]  # Get the imported object
 

    return obj

 

def create_point_cloud_from_obj(filepath, indices, name = "point_cloud"):
    """
    Load an OBJ file using Open3D, extract specified vertices, and create a point cloud.

    Args:
        filepath (str): Path to the OBJ file.
        indices (list or np.ndarray): List of vertex indices to extract.

    Returns:
        bpy.types.Object: A Blender object representing the point cloud.
    """
    # Load the OBJ file in Open3D
    mesh = o3d.io.read_triangle_mesh(filepath)
    vertices = np.asarray(mesh.vertices)

    # Extract the vertices at the specified indices
    selected_vertices = vertices[indices]

    # Create a point cloud in Blender
    #name = "PointCloud"
    point_cloud_data = bpy.data.meshes.new(name)
    point_cloud_object = bpy.data.objects.new(name, point_cloud_data)

    # Add the vertices to the mesh
    verts = [Vector(v) for v in selected_vertices]
    edges = []  # No edges for point cloud
    faces = []  # No faces for point cloud
    point_cloud_data.from_pydata(verts, edges, faces)

    # Link the object to the scene
    bpy.context.collection.objects.link(point_cloud_object)

    return point_cloud_object

def corresponding_indices(correspondences, num_points=100):
     

    max_ind = len(correspondences[:, 0])

 
 
    if num_points > max_ind:  # Ensure that the number of points does not exceed the template mesh length
        num_points = max_ind - 1
         

    shift_indices = int(max_ind * 0.0)  # Shifting indices to visualize different parts of the mesh

    if shift_indices + num_points >= max_ind:
        shift_indices = max_ind - num_points 
        

    template_indices, target_indices = correspondences[shift_indices:shift_indices + num_points, 0], \
                                        correspondences[shift_indices:shift_indices + num_points, 1]
    
    
 
    return template_indices, target_indices


## copy location and rotation 

import bpy

def copy_transformations(source_obj, target_obj):
    """
    Copy the rotation and location from one Blender object to another.

    Args:
        source_obj (bpy.types.Object): The source object (e.g., OBJ mesh).
        target_obj (bpy.types.Object): The target object (e.g., point cloud).
    """
    # Copy location
    target_obj.location = source_obj.location

    # Copy rotation
    target_obj.rotation_euler = source_obj.rotation_euler

    # Optionally, apply the transformations if needed
    bpy.context.view_layer.objects.active = target_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=False)

    print(f"Transformations copied from {source_obj.name} to {target_obj.name}.")

import math
def scale_object_and_point_cloud(mesh_obj, pcd_obj, target_length=0.05, rotation_degrees=0):
    """
    Scale both a mesh object and its corresponding point cloud object such that
    the maximum dimension of the mesh equals the target length. Then, rotate both
    objects by a given degree about the Z-axis.

    Args:
        mesh_obj (bpy.types.Object): The mesh object to scale.
        pcd_obj (bpy.types.Object): The corresponding point cloud object to scale.
        target_length (float): Desired maximum dimension for the mesh.
        rotation_degrees (float): Degrees to rotate both objects about the Z-axis.

    Returns:
        tuple: (scaled_mesh_obj, scaled_pcd_obj)
    """
    # Get the mesh object's bounding box in local coordinates
    bbox_coords = [mathutils.Vector(corner) for corner in mesh_obj.bound_box]
    bbox_min = mathutils.Vector(map(min, zip(*bbox_coords)))
    bbox_max = mathutils.Vector(map(max, zip(*bbox_coords)))
    bbox_extent = bbox_max - bbox_min

    # Compute the scaling factor
    max_dimension = max(bbox_extent)
    scale_factor = target_length / max_dimension

    # Apply scaling directly to the mesh data
    for vertex in mesh_obj.data.vertices:
        vertex.co *= scale_factor

    # Apply scaling to the point cloud vertices
    for vertex in pcd_obj.data.vertices:
        vertex.co *= scale_factor

    #
    # Step 1: Move the origin of the mesh to its geometry

    ## move mesh to origin and pcd obj accordingly
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY')
    
    # Step 2: Save the current location of the mesh
    loc_mesh_obj = mesh_obj.location.copy()

    # Step 3: Move the mesh to the global origin
    mesh_obj.location = Vector((0, 0, 0))

    # Step 4: Translate the point cloud by the negative of the mesh's original location
    pcd_obj.location -= loc_mesh_obj
 
    # align axes 
    #mesh_obj, pcd_obj = align_object_to_global_axes(mesh_obj,pcd_obj)

    # Step 5: Rotate both objects about the Z-axis by the specified degrees
    # rotation_degrees = 45
    # if rotation_degrees != 0:
    #     # Convert degrees to radians
    #     rotation_radians = math.radians(rotation_degrees)
        
    #     # Define the rotation matrix about Z-axis
    #     rotation_matrix = mathutils.Matrix.Rotation(rotation_radians, 4, 'Z')

    #     # Rotate the mesh object
    #     for vertex in mesh_obj.data.vertices:
    #         vertex.co = rotation_matrix @ vertex.co

    #     # # Rotate the point cloud object
    #     # for vertex in pcd_obj.data.vertices:
    #     #     vertex.co = rotation_matrix @ vertex.co

    #     # Rotate the point cloud object
    #     pcd_obj.rotation_euler.z += rotation_radians

    return mesh_obj, pcd_obj



def scale_object(mesh_obj , target_length=0.05):
    """
    Scale both a mesh object and its corresponding point cloud object such that
    the maximum dimension of the mesh equals the target length.

    Args:
        mesh_obj (bpy.types.Object): The mesh object to scale.
        pcd_obj (bpy.types.Object): The corresponding point cloud object to scale.
        target_length (float): Desired maximum dimension for the mesh.

    Returns:
        tuple: (scaled_mesh_obj, scaled_pcd_obj)
    """
    # Get the mesh object's bounding box in local coordinates
    bbox_coords = [mathutils.Vector(corner) for corner in mesh_obj.bound_box]
    bbox_min = mathutils.Vector(map(min, zip(*bbox_coords)))
    bbox_max = mathutils.Vector(map(max, zip(*bbox_coords)))
    bbox_extent = bbox_max - bbox_min

    # Compute the scaling factor
    max_dimension = max(bbox_extent)
    scale_factor = target_length / max_dimension

    # Apply scaling directly to the mesh data
    for vertex in mesh_obj.data.vertices:
        vertex.co *= scale_factor

    

    #
    # Step 1: Move the origin of the mesh to its geometry

    ## move mesh to origin and pcd obj accordingly
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY')
    
     
    # Step 3: Move the mesh to the global origin
    mesh_obj.location = Vector((0, 0, 0))

     
    # align axes 
    #mesh_obj, pcd_obj = align_object_to_global_axes(mesh_obj,pcd_obj)

    return mesh_obj 



import numpy as np
from mathutils import Matrix, Vector
from math import acos, pi


def align_object_to_global_axes(obj, cloud_obj):
    """
    Align a mesh object such that its principal axes align with the global coordinate system.
    The most dominant direction aligns with the Z-axis.

    Args:
        obj (bpy.types.Object): The mesh object to align.
        cloud_obj (bpy.types.Object): The point cloud object to align with the mesh.

    Returns:
        tuple: The aligned mesh object and point cloud object.
    """
    # Step 1: Calculate the principal directions (PCA)
    vertices = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    center = Vector(np.mean(vertices, axis=0))
    centered_vertices = vertices - np.array(center)
    covariance_matrix = np.cov(centered_vertices.T)
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    principal_axes = eigenvectors[:, sorted_indices]  # Dominant directions

    # Dominant axis: Z-axis in local space
    dominant_axis = Vector(principal_axes[:, 0])  # Most dominant direction
    z_global = Vector((0, 0, 1))

    # Step 2: Compute rotation angle and axis
    angle_to_z = acos(dominant_axis.dot(z_global) / (dominant_axis.length * z_global.length))
    rotation_axis = dominant_axis.cross(z_global).normalized()

    # Step 3: Apply rotation to align the dominant direction with the Z-axis
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    bpy.ops.transform.rotate(value=angle_to_z, orient_axis=rotation_axis)

    # Step 4: Apply the same rotation to the cloud object
    bpy.context.view_layer.objects.active = cloud_obj
    cloud_obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    bpy.ops.transform.rotate(value=angle_to_z, orient_axis=rotation_axis)

    # Deselect objects
    obj.select_set(False)
    cloud_obj.select_set(False)

    return obj, cloud_obj



 
def compute_gap_and_translate(obj1, obj2, pcd_obj1, pcd_obj2, registered_obj, target_obj2, scale_factor=1.5):
    """
    Compute the gap between two objects and translate the second object.

    Args:
        obj1 (bpy.types.Object): The first object.
        obj2 (bpy.types.Object): The second object.
        scale_factor (float): Multiplier for the gap distance.

    Returns:
        float: The computed gap.
    """
    # Get bounding boxes in world coordinates
    bbox1_coords = [obj1.matrix_world @ mathutils.Vector(corner) for corner in obj1.bound_box]
    bbox2_coords = [obj2.matrix_world @ mathutils.Vector(corner) for corner in obj2.bound_box]

    bbox1_min = mathutils.Vector(map(min, zip(*bbox1_coords)))
    bbox1_max = mathutils.Vector(map(max, zip(*bbox1_coords)))
    bbox2_min = mathutils.Vector(map(min, zip(*bbox2_coords)))
    bbox2_max = mathutils.Vector(map(max, zip(*bbox2_coords)))

    # Compute extents
    bbox1_extent = bbox1_max - bbox1_min
    bbox2_extent = bbox2_max - bbox2_min
    max_extent = max(max(bbox1_extent), max(bbox2_extent))

    # Compute gap and translate the second object
    gap = (scale_factor * max_extent)*.5
    #gap = 0
    obj1.location.x -= gap
    pcd_obj1.location.x -= gap

    obj2.location.x += gap*0
    pcd_obj2.location.x += gap*0
    registered_obj.location.x += 1*gap
    target_obj2.location.x += 1*gap

    return obj1, obj2, pcd_obj1, pcd_obj2, registered_obj,target_obj2





def load_obj_with_material(obj, color=(0, 0, 1, 1)):
    
    
    # Create a material with the specified color
    mat = bpy.data.materials.new(name="BlueMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color  # RGBA
    
    # Assign the material to the object
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    
    return obj
 
import bpy
import bpy

def setup_geometry_nodes_for_pcd(pcd_obj, material_name="PCDMaterial", point_radius=0.05):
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




def create_basic_geometry_nodes(obj):
    """
    Create a basic geometry node setup for the given object.
    Includes a Group Input node, Group Output node, and a link between them.

    Args:
        obj (bpy.types.Object): The object to which the geometry node setup will be applied.
    """
    # Add a Geometry Nodes modifier to the object
    geo_nodes_mod = obj.modifiers.new(name="GeometryNodes", type='NODES')

    # Create a new geometry node tree
    geo_tree = bpy.data.node_groups.new(name=f"{obj.name}_BasicGeoTree", type='GeometryNodeTree')
    geo_nodes_mod.node_group = geo_tree

    # Add the Group Input node
    input_node = geo_tree.nodes.new(type="NodeGroupInput")
    input_node.location = (-300, 0)

    # Add the Group Output node
    output_node = geo_tree.nodes.new(type="NodeGroupOutput")
    output_node.location = (300, 0)

    # Add a Geometry input socket to the node group's interface
    geo_input = geo_tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    
    # Add a Geometry output socket to the node group's interface
    geo_output = geo_tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    # Link the Group Input to the Group Output
    geo_tree.links.new(input_node.outputs["Geometry"], output_node.inputs["Geometry"])

    print(f"Basic geometry node tree created and linked for {obj.name}")



 
  
import bmesh
from mathutils import Color

import bpy
import bmesh


def assign_vertex_color_based_on_index(obj, material_name="VertexIndexMaterial"):
#def assign_colors_based_on_vertex_index(obj, material_name="VertexIndexMaterial"):
    """
    Assign colors to an object based on the vertex index using a Color Attribute.
    The scalar array is normalized between 0 and 1 and mapped to colors via a Color Attribute.

    Args:
        obj (bpy.types.Object): The object to assign colors to.
        material_name (str): The name of the material to assign.
    """
    if obj.type != 'MESH':
        raise ValueError("Object must be a mesh")

    # Ensure we are in object mode
    bpy.ops.object.mode_set(mode='OBJECT')

    # Get the mesh data
    mesh = obj.data

    # Create or retrieve a custom vertex attribute
    attribute_name = "vertex_index_norm"
    if attribute_name not in mesh.attributes:
        color_attribute = mesh.attributes.new(name=attribute_name, type='FLOAT', domain='POINT')
    else:
        color_attribute = mesh.attributes[attribute_name]

    # Total number of vertices
    total_vertices = len(mesh.vertices)

    # Assign normalized index values to the custom attribute
    normalized_indices = [i / (total_vertices - 1) for i in range(total_vertices)]
    color_attribute.data.foreach_set("value", normalized_indices)

    # Create or retrieve the material
    mat = bpy.data.materials.get(material_name) or bpy.data.materials.new(name=material_name)
    mat.use_nodes = True
    obj.data.materials.clear()  # Clear existing materials
    obj.data.materials.append(mat)

    # Set up the material to use the color attribute
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear existing nodes
    nodes.clear()

    # Add necessary nodes
    output_node = nodes.new(type='ShaderNodeOutputMaterial')
    output_node.location = (600, 0)

    principled_bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    principled_bsdf.location = (300, 0)

    attribute_node = nodes.new(type='ShaderNodeAttribute')
    attribute_node.attribute_name = attribute_name
    attribute_node.location = (0, 100)

    color_ramp = nodes.new(type='ShaderNodeValToRGB')
    color_ramp.location = (150, 100)
    color_ramp.color_ramp.interpolation = 'LINEAR'

    # Modify the Color Ramp to have 3 elements: Blue -> Green -> Red
    color_ramp.color_ramp.elements[0].position = 0.0
    color_ramp.color_ramp.elements[0].color = (0, 0, 1, 1)  # Blue


    color_ramp.color_ramp.elements.new(0.500)
    color_ramp.color_ramp.elements[1].color = (0, 1, 0, 1)  # Blue

     
    color_ramp.color_ramp.elements[2].position = 1.0
    color_ramp.color_ramp.elements[2].color = (1, 0, 0, 1)  # Red

    # Link the nodes
    links.new(attribute_node.outputs['Fac'], color_ramp.inputs['Fac'])
    links.new(color_ramp.outputs['Color'], principled_bsdf.inputs['Base Color'])
    links.new(principled_bsdf.outputs['BSDF'], output_node.inputs['Surface'])

    print(f"Color based on vertex index assigned to {obj.name}. Material: {material_name}")

# Example Usage
# Ensure an object is selected
 
# Example usage:
# obj = bpy.context.active_object
# assign_vertex_color_based_on_index(obj)

# Example Usage
# Ensure an object is selected
 
# Example usage 

# Example usage
# Assuming you have a point cloud object selected in the scene:
 
# Example usage 
 

##############################################################################################################
##############################################################################################################

#######################   utils done 

##############################################################################################################
##############################################################################################################

temp = np.loadtxt(CORRESPONDENCE_PATH, dtype=int)

num_points =  len(temp[:,0])#100

print(f"unit template indices {len(np.unique(temp[:,0]))}")
print(f"unit target indices {len(np.unique(temp[:,1]))}")

template_indices, target_indices = corresponding_indices(np.loadtxt(CORRESPONDENCE_PATH, dtype=int),num_points)

print(f"number of points in the correspondence file {num_points}")

# template object 
#TEMPLATE_PATH = REGISTERED_PATH
template_obj = load_obj_in_blender(TEMPLATE_PATH)
template_pcd_object = create_point_cloud_from_obj(TEMPLATE_PATH,template_indices, "template_pcd")
copy_transformations(template_obj,template_pcd_object)
scale_object_and_point_cloud(template_obj, template_pcd_object, target_length=2)

# target object 

target_obj = load_obj_in_blender(TARGET_PATH)

target_pcd_object = create_point_cloud_from_obj(TARGET_PATH, target_indices,"target_pcd")
copy_transformations(target_obj,target_pcd_object)
scale_object_and_point_cloud(target_obj, target_pcd_object, target_length=2)



# registered object
registered_obj = load_obj_in_blender(REGISTERED_PATH)
scale_object(registered_obj,  target_length=2)

# registered object
target_obj2 = load_obj_in_blender(TARGET_PATH)
scale_object(target_obj2,  target_length=2)

## moving objects to create a gap between them 
compute_gap_and_translate(template_obj,target_obj, template_pcd_object, target_pcd_object, registered_obj, target_obj2, scale_factor=1.5)


## objects have been assigned proper locations. now let us work on assigning material and nodes
translate_template_to_match_z(registered_obj, target_obj2)

## template 

load_obj_with_material(template_obj,color=(1,1 ,1, 1))
load_obj_with_material(target_obj,color=(1,1,1, 1))

load_obj_with_material(registered_obj,color=(0,0,1, .5))
load_obj_with_material(target_obj2,color=(1,1,1, .5))




## asign pcd with nodes
assign_vertex_color_based_on_index(template_pcd_object, material_name="VertexColorMaterial" )
assign_vertex_color_based_on_index(target_pcd_object, material_name="VertexColorMaterial" )
 
#create_basic_geometry_nodes(template_pcd_object)
setup_geometry_nodes_for_pcd(template_pcd_object, material_name="VertexColorMaterial", point_radius=0.02)
setup_geometry_nodes_for_pcd(target_pcd_object, material_name="VertexColorMaterial", point_radius=0.02)



import bpy
import os
import sys 
import mathutils
import open3d as o3d
from mathutils import Vector

sys.path.append("/home/vikash/.conda/envs/arap_bodies/lib/python3.10/site-packages")   ## path of your virtual environment path 

## this is how we can find path of the virtual environment    python -c "import site; print(site.getsitepackages())"
 
# # move default blender python interpreter
# mv /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python_backup

# # replace it with your venv
# ln -s /home/vikash/.conda/envs/arap_bodies /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python

# # checck blender path 
# blender --python-expr "import sys; print(sys.executable)"

# # restore the default python interpretor 

# rm /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python
# mv /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python_backup /home/vikash/Downloads/blender-4.2.3-linux-x64/4.2/python

 

# Paths to the template and target OBJ files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "../template")
TARGET_DIR = os.path.join(BASE_DIR, "../target")
REGISTER_DIR = os.path.join(BASE_DIR, "../registration")

CORRESPONDENCE_DIR = os.path.join(BASE_DIR, "../correspondence")

  
 
fileStr =  "pelvis"#"femur_l_002"#"male_femur_left"


template_file = "template_" + fileStr + ".obj"
target_file   = "target_"  + fileStr  + ".obj"
registered_file = "registered_" + fileStr + ".obj"
downsampled_file = "downsampled_" + target_file

correspondence_file = "correspondence" + fileStr + ".txt"
 
 

TEMPLATE_PATH = os.path.join(TEMPLATE_DIR, template_file)
TARGET_PATH = os.path.join(TARGET_DIR, target_file)
REGISTERED_PATH = os.path.join(REGISTER_DIR, registered_file)

 
DOWNSAMPLE_PATH = os.path.join(REGISTER_DIR, downsampled_file)
 
CORRESPONDENCE_PATH = os.path.join(CORRESPONDENCE_DIR, correspondence_file)
  
# Clear existing objects 



def load_obj_in_blender(filepath ):
    """
    Load an OBJ file into Blender, assign a material with the specified color, 
    and enable edge visualization with black edges.

    Args:
        filepath (str): Path to the OBJ file.
        color (tuple): RGBA color for the material.

    Returns:
        bpy.types.Object: The imported object.
    """
    # Import the OBJ file
    bpy.ops.wm.obj_import(filepath=filepath)
    obj = bpy.context.selected_objects[0]  # Get the imported object
 

    return obj

import bpy
import numpy as np

def align_template_to_target(template_obj, target_obj):
    """
    Aligns the template object to the target object in Blender using the provided alignment logic.

    Args:
        template_obj (bpy.types.Object): Blender object for the template.
        target_obj (bpy.types.Object): Blender object for the target.

    Returns:
        bpy.types.Object: Aligned template object.
    """
    
    def get_vertices(obj):
        """Extract vertices of the Blender object as a numpy array."""
        return np.array([v.co for v in obj.data.vertices])

    def set_vertices(obj, vertices):
        """Set vertices of the Blender object from a numpy array."""
        for i, v in enumerate(obj.data.vertices):
            v.co = vertices[i]

    def translate_to_origin(obj):
        """Translate the object so that its centroid is at the origin."""
        vertices = get_vertices(obj)
        centroid = np.mean(vertices, axis=0)
        translated_vertices = vertices - centroid
        set_vertices(obj, translated_vertices)

    def compute_principal_axes_and_centroid(obj):
        """Compute the principal axes and centroid of the object."""
        vertices = get_vertices(obj)
        centroid = np.mean(vertices, axis=0)
        centered_vertices = vertices - centroid
        covariance_matrix = np.cov(centered_vertices.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
        sorted_indices = np.argsort(eigenvalues)[::-1]
        principal_axes = eigenvectors[:, sorted_indices]
        return principal_axes, centroid

    def align_to_reference_axes(obj, principal_axes, reference_axes=None):
        """Align an object to the reference axes."""
        vertices = get_vertices(obj)
        alignment_matrix = np.eye(3)
        alignment_matrix[:, 2] = principal_axes[:, 0]  # Dominant axis -> Z-axis
        alignment_matrix[:, 1] = principal_axes[:, 1]  # Second dominant axis -> Y-axis
        alignment_matrix[:, 0] = np.cross(alignment_matrix[:, 1], alignment_matrix[:, 2])  # Orthogonalize
        if reference_axes is not None:
            for i in range(3):
                if np.dot(principal_axes[:, i], reference_axes[:, i]) < 0:
                    alignment_matrix[:, i] *= -1
        aligned_vertices = (vertices - np.mean(vertices, axis=0)) @ alignment_matrix
        set_vertices(obj, aligned_vertices)

    def scale_object(template_obj, target_obj):
        """Scale the template object to match the target object dimensions."""
        template_vertices = get_vertices(template_obj)
        target_vertices = get_vertices(target_obj)
        template_diag = np.linalg.norm(template_vertices.max(axis=0) - template_vertices.min(axis=0))
        target_diag = np.linalg.norm(target_vertices.max(axis=0) - target_vertices.min(axis=0))
        scaling_factor = target_diag / template_diag
        scaled_vertices = template_vertices * scaling_factor
        set_vertices(template_obj, scaled_vertices)

    def align_third_axis(template_obj, target_axes, template_axes):
        """Align the third dominant axis of the template object to the target."""
        dominant_axis = template_axes[:, 0]
        template_third_axis = template_axes[:, 1]
        target_third_axis = target_axes[:, 1]
        template_proj = template_third_axis - np.dot(template_third_axis, dominant_axis) * dominant_axis
        target_proj = target_third_axis - np.dot(target_third_axis, dominant_axis) * dominant_axis
        template_proj /= np.linalg.norm(template_proj)
        target_proj /= np.linalg.norm(target_proj)
        dot_product = np.dot(template_proj, target_proj)
        angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
        cross = np.cross(template_proj, target_proj)
        if np.dot(cross, dominant_axis) < 0:
            angle = -angle
        rotation_matrix = np.eye(3)
        ux, uy, uz = dominant_axis
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        rotation_matrix = np.array([
            [cos_angle + ux**2 * (1 - cos_angle), ux * uy * (1 - cos_angle) - uz * sin_angle, ux * uz * (1 - cos_angle) + uy * sin_angle],
            [uy * ux * (1 - cos_angle) + uz * sin_angle, cos_angle + uy**2 * (1 - cos_angle), uy * uz * (1 - cos_angle) - ux * sin_angle],
            [uz * ux * (1 - cos_angle) - uy * sin_angle, uz * uy * (1 - cos_angle) + ux * sin_angle, cos_angle + uz**2 * (1 - cos_angle)]
        ])
        vertices = get_vertices(template_obj)
        rotated_vertices = vertices @ rotation_matrix.T
        set_vertices(template_obj, rotated_vertices)

    # Step 1: Translate both objects to the origin
    translate_to_origin(template_obj)
    translate_to_origin(target_obj)

    # Step 2: Align both objects to Open3D axes
    target_axes, _ = compute_principal_axes_and_centroid(target_obj)
    template_axes, _ = compute_principal_axes_and_centroid(template_obj)
    align_to_reference_axes(target_obj, target_axes)
    align_to_reference_axes(template_obj, template_axes, target_axes)

    # Step 3: Scale template to match the target
    #scale_object(template_obj, target_obj)

    # Step 4: Align the third axis of the template to the target
    #align_third_axis(template_obj, target_axes, template_axes)

    # Step 5: Return the aligned template
    return template_obj

def translate_template_to_match_z(template_obj, target_obj):
    """
    Translate the template object along the Z-axis so that its max Z value coincides with the max Z value of the target object.

    Args:
        template_obj (bpy.types.Object): Blender object for the template.
        target_obj (bpy.types.Object): Blender object for the target.
    """
    # Extract the Z-coordinates of the template and target vertices
    template_z_values = np.array([v.co.z for v in template_obj.data.vertices])
    target_z_values = np.array([v.co.z for v in target_obj.data.vertices])

    # Find the max Z values for the template and target
    template_max_z = np.max(template_z_values)
    target_max_z = np.max(target_z_values)

    # Compute the translation required to align the max Z values
    translation_z = target_max_z - template_max_z

    # Apply the translation to the template object
    template_obj.location.z += 2*translation_z


def create_point_cloud_from_obj(filepath, indices, name = "point_cloud"):
    """
    Load an OBJ file using Open3D, extract specified vertices, and create a point cloud.

    Args:
        filepath (str): Path to the OBJ file.
        indices (list or np.ndarray): List of vertex indices to extract.

    Returns:
        bpy.types.Object: A Blender object representing the point cloud.
    """
    # Load the OBJ file in Open3D
    mesh = o3d.io.read_triangle_mesh(filepath)
    vertices = np.asarray(mesh.vertices)

    # Extract the vertices at the specified indices
    selected_vertices = vertices[indices]

    # Create a point cloud in Blender
    #name = "PointCloud"
    point_cloud_data = bpy.data.meshes.new(name)
    point_cloud_object = bpy.data.objects.new(name, point_cloud_data)

    # Add the vertices to the mesh
    verts = [Vector(v) for v in selected_vertices]
    edges = []  # No edges for point cloud
    faces = []  # No faces for point cloud
    point_cloud_data.from_pydata(verts, edges, faces)

    # Link the object to the scene
    bpy.context.collection.objects.link(point_cloud_object)

    return point_cloud_object

def corresponding_indices(correspondences, num_points=100):
     

    max_ind = len(correspondences[:, 0])

 
 
    if num_points > max_ind:  # Ensure that the number of points does not exceed the template mesh length
        num_points = max_ind - 1
         

    shift_indices = int(max_ind * 0.0)  # Shifting indices to visualize different parts of the mesh

    if shift_indices + num_points >= max_ind:
        shift_indices = max_ind - num_points 
        

    template_indices, target_indices = correspondences[shift_indices:shift_indices + num_points, 0], \
                                        correspondences[shift_indices:shift_indices + num_points, 1]
    
    
 
    return template_indices, target_indices


## copy location and rotation 

import bpy

def copy_transformations(source_obj, target_obj):
    """
    Copy the rotation and location from one Blender object to another.

    Args:
        source_obj (bpy.types.Object): The source object (e.g., OBJ mesh).
        target_obj (bpy.types.Object): The target object (e.g., point cloud).
    """
    # Copy location
    target_obj.location = source_obj.location

    # Copy rotation
    target_obj.rotation_euler = source_obj.rotation_euler

    # Optionally, apply the transformations if needed
    bpy.context.view_layer.objects.active = target_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=False)

    print(f"Transformations copied from {source_obj.name} to {target_obj.name}.")

def scale_object_and_point_cloud(mesh_obj, pcd_obj, target_length=0.05):
    """
    Scale both a mesh object and its corresponding point cloud object such that
    the maximum dimension of the mesh equals the target length.

    Args:
        mesh_obj (bpy.types.Object): The mesh object to scale.
        pcd_obj (bpy.types.Object): The corresponding point cloud object to scale.
        target_length (float): Desired maximum dimension for the mesh.

    Returns:
        tuple: (scaled_mesh_obj, scaled_pcd_obj)
    """
    # Get the mesh object's bounding box in local coordinates
    bbox_coords = [mathutils.Vector(corner) for corner in mesh_obj.bound_box]
    bbox_min = mathutils.Vector(map(min, zip(*bbox_coords)))
    bbox_max = mathutils.Vector(map(max, zip(*bbox_coords)))
    bbox_extent = bbox_max - bbox_min

    # Compute the scaling factor
    max_dimension = max(bbox_extent)
    scale_factor = target_length / max_dimension

    # Apply scaling directly to the mesh data
    for vertex in mesh_obj.data.vertices:
        vertex.co *= scale_factor

    # Apply scaling to the point cloud vertices
    for vertex in pcd_obj.data.vertices:
        vertex.co *= scale_factor

    #
    # Step 1: Move the origin of the mesh to its geometry

    ## move mesh to origin and pcd obj accordingly
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY')
    
    # Step 2: Save the current location of the mesh
    loc_mesh_obj = mesh_obj.location.copy()

    # Step 3: Move the mesh to the global origin
    mesh_obj.location = Vector((0, 0, 0))

    # Step 4: Translate the point cloud by the negative of the mesh's original location
    pcd_obj.location -= loc_mesh_obj
 
    # align axes 
    #mesh_obj, pcd_obj = align_object_to_global_axes(mesh_obj,pcd_obj)

    return mesh_obj, pcd_obj


def scale_object(mesh_obj , target_length=0.05):
    """
    Scale both a mesh object and its corresponding point cloud object such that
    the maximum dimension of the mesh equals the target length.

    Args:
        mesh_obj (bpy.types.Object): The mesh object to scale.
        pcd_obj (bpy.types.Object): The corresponding point cloud object to scale.
        target_length (float): Desired maximum dimension for the mesh.

    Returns:
        tuple: (scaled_mesh_obj, scaled_pcd_obj)
    """
    # Get the mesh object's bounding box in local coordinates
    bbox_coords = [mathutils.Vector(corner) for corner in mesh_obj.bound_box]
    bbox_min = mathutils.Vector(map(min, zip(*bbox_coords)))
    bbox_max = mathutils.Vector(map(max, zip(*bbox_coords)))
    bbox_extent = bbox_max - bbox_min

    # Compute the scaling factor
    max_dimension = max(bbox_extent)
    scale_factor = target_length / max_dimension

    # Apply scaling directly to the mesh data
    for vertex in mesh_obj.data.vertices:
        vertex.co *= scale_factor

    

    #
    # Step 1: Move the origin of the mesh to its geometry

    ## move mesh to origin and pcd obj accordingly
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY')
    
     
    # Step 3: Move the mesh to the global origin
    mesh_obj.location = Vector((0, 0, 0))

     
    # align axes 
    #mesh_obj, pcd_obj = align_object_to_global_axes(mesh_obj,pcd_obj)

    return mesh_obj 



import numpy as np
from mathutils import Matrix, Vector
from math import acos, pi


def align_object_to_global_axes(obj, cloud_obj):
    """
    Align a mesh object such that its principal axes align with the global coordinate system.
    The most dominant direction aligns with the Z-axis.

    Args:
        obj (bpy.types.Object): The mesh object to align.
        cloud_obj (bpy.types.Object): The point cloud object to align with the mesh.

    Returns:
        tuple: The aligned mesh object and point cloud object.
    """
    # Step 1: Calculate the principal directions (PCA)
    vertices = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    center = Vector(np.mean(vertices, axis=0))
    centered_vertices = vertices - np.array(center)
    covariance_matrix = np.cov(centered_vertices.T)
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    principal_axes = eigenvectors[:, sorted_indices]  # Dominant directions

    # Dominant axis: Z-axis in local space
    dominant_axis = Vector(principal_axes[:, 0])  # Most dominant direction
    z_global = Vector((0, 0, 1))

    # Step 2: Compute rotation angle and axis
    angle_to_z = acos(dominant_axis.dot(z_global) / (dominant_axis.length * z_global.length))
    rotation_axis = dominant_axis.cross(z_global).normalized()

    # Step 3: Apply rotation to align the dominant direction with the Z-axis
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    bpy.ops.transform.rotate(value=angle_to_z, orient_axis=rotation_axis)

    # Step 4: Apply the same rotation to the cloud object
    bpy.context.view_layer.objects.active = cloud_obj
    cloud_obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
    bpy.ops.transform.rotate(value=angle_to_z, orient_axis=rotation_axis)

    # Deselect objects
    obj.select_set(False)
    cloud_obj.select_set(False)

    return obj, cloud_obj



 
def compute_gap_and_translate(obj1, obj2, pcd_obj1, pcd_obj2, registered_obj, scale_factor=1.5):
    """
    Compute the gap between two objects and translate the second object.

    Args:
        obj1 (bpy.types.Object): The first object.
        obj2 (bpy.types.Object): The second object.
        scale_factor (float): Multiplier for the gap distance.

    Returns:
        float: The computed gap.
    """
    # Get bounding boxes in world coordinates
    bbox1_coords = [obj1.matrix_world @ mathutils.Vector(corner) for corner in obj1.bound_box]
    bbox2_coords = [obj2.matrix_world @ mathutils.Vector(corner) for corner in obj2.bound_box]

    bbox1_min = mathutils.Vector(map(min, zip(*bbox1_coords)))
    bbox1_max = mathutils.Vector(map(max, zip(*bbox1_coords)))
    bbox2_min = mathutils.Vector(map(min, zip(*bbox2_coords)))
    bbox2_max = mathutils.Vector(map(max, zip(*bbox2_coords)))

    # Compute extents
    bbox1_extent = bbox1_max - bbox1_min
    bbox2_extent = bbox2_max - bbox2_min
    max_extent = max(max(bbox1_extent), max(bbox2_extent))

    # Compute gap and translate the second object
    gap = (scale_factor * max_extent)*.4
    #gap = 0
    obj1.location.x -= gap
    pcd_obj1.location.x -= gap

    obj2.location.x += gap
    pcd_obj2.location.x += gap
    registered_obj.location.x += gap

    return obj1, obj2, pcd_obj1, pcd_obj2, registered_obj





def load_obj_with_material(obj, color=(0, 0, 1, 1)):
    
    
    # Create a material with the specified color
    mat = bpy.data.materials.new(name="BlueMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color  # RGBA
    
    # Assign the material to the object
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    
    return obj
 
import bpy
import bpy

def setup_geometry_nodes_for_pcd(pcd_obj, material_name="PCDMaterial", point_radius=0.05):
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




def create_basic_geometry_nodes(obj):
    """
    Create a basic geometry node setup for the given object.
    Includes a Group Input node, Group Output node, and a link between them.

    Args:
        obj (bpy.types.Object): The object to which the geometry node setup will be applied.
    """
    # Add a Geometry Nodes modifier to the object
    geo_nodes_mod = obj.modifiers.new(name="GeometryNodes", type='NODES')

    # Create a new geometry node tree
    geo_tree = bpy.data.node_groups.new(name=f"{obj.name}_BasicGeoTree", type='GeometryNodeTree')
    geo_nodes_mod.node_group = geo_tree

    # Add the Group Input node
    input_node = geo_tree.nodes.new(type="NodeGroupInput")
    input_node.location = (-300, 0)

    # Add the Group Output node
    output_node = geo_tree.nodes.new(type="NodeGroupOutput")
    output_node.location = (300, 0)

    # Add a Geometry input socket to the node group's interface
    geo_input = geo_tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    
    # Add a Geometry output socket to the node group's interface
    geo_output = geo_tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    # Link the Group Input to the Group Output
    geo_tree.links.new(input_node.outputs["Geometry"], output_node.inputs["Geometry"])

    print(f"Basic geometry node tree created and linked for {obj.name}")



 
  
import bmesh
from mathutils import Color

import bpy
import bmesh


def assign_vertex_color_based_on_index(obj, material_name="VertexIndexMaterial"):
#def assign_colors_based_on_vertex_index(obj, material_name="VertexIndexMaterial"):
    """
    Assign colors to an object based on the vertex index using a Color Attribute.
    The scalar array is normalized between 0 and 1 and mapped to colors via a Color Attribute.

    Args:
        obj (bpy.types.Object): The object to assign colors to.
        material_name (str): The name of the material to assign.
    """
    if obj.type != 'MESH':
        raise ValueError("Object must be a mesh")

    # Ensure we are in object mode
    bpy.ops.object.mode_set(mode='OBJECT')

    # Get the mesh data
    mesh = obj.data

    # Create or retrieve a custom vertex attribute
    attribute_name = "vertex_index_norm"
    if attribute_name not in mesh.attributes:
        color_attribute = mesh.attributes.new(name=attribute_name, type='FLOAT', domain='POINT')
    else:
        color_attribute = mesh.attributes[attribute_name]

    # Total number of vertices
    total_vertices = len(mesh.vertices)

    # Assign normalized index values to the custom attribute
    normalized_indices = [i / (total_vertices - 1) for i in range(total_vertices)]
    color_attribute.data.foreach_set("value", normalized_indices)

    # Create or retrieve the material
    mat = bpy.data.materials.get(material_name) or bpy.data.materials.new(name=material_name)
    mat.use_nodes = True
    obj.data.materials.clear()  # Clear existing materials
    obj.data.materials.append(mat)

    # Set up the material to use the color attribute
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear existing nodes
    nodes.clear()

    # Add necessary nodes
    output_node = nodes.new(type='ShaderNodeOutputMaterial')
    output_node.location = (600, 0)

    principled_bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    principled_bsdf.location = (300, 0)

    attribute_node = nodes.new(type='ShaderNodeAttribute')
    attribute_node.attribute_name = attribute_name
    attribute_node.location = (0, 100)

    color_ramp = nodes.new(type='ShaderNodeValToRGB')
    color_ramp.location = (150, 100)
    color_ramp.color_ramp.interpolation = 'LINEAR'

    # Modify the Color Ramp to have 3 elements: Blue -> Green -> Red
    color_ramp.color_ramp.elements[0].position = 0.0
    color_ramp.color_ramp.elements[0].color = (0, 0, 1, 1)  # Blue


    #color_ramp.color_ramp.elements.new(0.500)
    #color_ramp.color_ramp.elements[1].color = (0, 1, 0, 1)  # Blue

     
    color_ramp.color_ramp.elements[1].position = 1.0
    color_ramp.color_ramp.elements[1].color = (1, 0, 0, 1)  # Red

    # Link the nodes
    links.new(attribute_node.outputs['Fac'], color_ramp.inputs['Fac'])
    links.new(color_ramp.outputs['Color'], principled_bsdf.inputs['Base Color'])
    links.new(principled_bsdf.outputs['BSDF'], output_node.inputs['Surface'])

    print(f"Color based on vertex index assigned to {obj.name}. Material: {material_name}")

# Example Usage
# Ensure an object is selected
 
# Example usage:
# obj = bpy.context.active_object
# assign_vertex_color_based_on_index(obj)

# Example Usage
# Ensure an object is selected
 
# Example usage 

# Example usage
# Assuming you have a point cloud object selected in the scene:
 
# Example usage 
 

##############################################################################################################
##############################################################################################################

#######################   utils done 

##############################################################################################################
##############################################################################################################
 

target_obj = load_obj_in_blender(TARGET_PATH)

 
scale_object(target_obj,  target_length=2)



# registered object
registered_obj = load_obj_in_blender(REGISTERED_PATH)

scale_object(registered_obj,  target_length=2)

translate_template_to_match_z(registered_obj, target_obj)
## objects have been assigned proper locations. now let us work on assigning material and nodes


## template 

load_obj_with_material(target_obj,color=(1,1,1, .3))
load_obj_with_material(registered_obj,color=(1,0,0, .5))

 