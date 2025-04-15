
import bpy
import os
import addon_utils

# File to import
file_path = r"colored_model.glb"

# Enable required addons based on file type
if ".glb" == ".ply":
    addon_utils.enable("io_mesh_ply", default_set=True)
elif ".glb" in [".glb", ".gltf"]:
    addon_utils.enable("io_scene_gltf2", default_set=True)

# Clear existing objects
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Import the file based on its extension
try:
    if ".glb" == ".ply":
        bpy.ops.import_mesh.ply(filepath=file_path)
    elif ".glb" in [".glb", ".gltf"]:
        bpy.ops.import_scene.gltf(filepath=file_path)
    elif ".glb" == ".obj":
        bpy.ops.import_scene.obj(filepath=file_path)
    else:
        print("Unsupported file extension: .glb")
except Exception as e:
    print("Import error: " + str(e))
    # Try generic import as fallback
    try:
        bpy.ops.wm.import_file(filepath=file_path)
    except:
        print("Generic import also failed")

# Try to get the imported object
if len(bpy.context.selected_objects) > 0:
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    
    # Create material to display vertex colors
    mat = bpy.data.materials.new(name="VertexColorMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    
    # Clear default nodes
    for node in nodes:
        nodes.remove(node)
    
    # Create attribute node for vertex colors
    attr_node = nodes.new(type='ShaderNodeAttribute')
    
    # Try different attribute names for vertex colors
    color_attributes = ["Col", "COLOR", "color", "Colors", "colors", "RGB", "RGBA"]
    
    # Try to find the correct attribute name
    found_attribute = False
    if hasattr(obj.data, "color_attributes") and len(obj.data.color_attributes) > 0:
        # Blender 3.2+ with named attributes
        attr_names = [attr.name for attr in obj.data.color_attributes]
        print("Found color attributes: " + str(attr_names))
        if len(obj.data.color_attributes) > 0:
            attr_node.attribute_name = obj.data.color_attributes[0].name
            found_attribute = True
    
    if not found_attribute:
        # Try common attribute names
        for attr_name in color_attributes:
            attr_node.attribute_name = attr_name
            if attr_node.outputs["Color"].is_linked or True:  # Force try all names
                print("Using color attribute: " + attr_name)
                break
    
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
                    
    print("Material setup complete")
else:
    print("No objects were imported")

print("Script completed")
