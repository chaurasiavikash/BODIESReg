
import bpy
import os

# Path to your PLY file
ply_path = r"/home/vikash/Documents/FastReg/results/3DScan_118_03_mesh_open_smpl_object.ply"

# Clear existing objects
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Import the PLY file
bpy.ops.import_mesh.ply(filepath=ply_path)

# Get the imported object
obj = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = obj

# Create a new material
mat = bpy.data.materials.new(name="VertexColorMaterial")
mat.use_nodes = True
nodes = mat.node_tree.nodes

# Clear default nodes
for node in nodes:
    nodes.remove(node)

# Create attribute node for vertex colors
attr_node = nodes.new(type='ShaderNodeAttribute')
attr_node.attribute_name = "Col"  # "Col" is the default vertex color attribute name

# Create principled BSDF node
bsdf_node = nodes.new(type='ShaderNodeBsdfPrincipled')
bsdf_node.inputs["Specular"].default_value = 0.0
bsdf_node.inputs["Roughness"].default_value = 0.9

# Create output node
output_node = nodes.new(type='ShaderNodeOutputMaterial')

# Connect nodes
mat.node_tree.links.new(attr_node.outputs["Color"], bsdf_node.inputs["Base Color"])
mat.node_tree.links.new(bsdf_node.outputs["BSDF"], output_node.inputs["Surface"])

# Assign material to object
if obj.data.materials:
    obj.data.materials[0] = mat
else:
    obj.data.materials.append(mat)

# Set to material preview
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        for space in area.spaces:
            if space.type == 'VIEW_3D':
                space.shading.type = 'MATERIAL'

print("Vertex color material set up successfully!")
