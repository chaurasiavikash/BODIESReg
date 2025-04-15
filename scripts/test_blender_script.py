import bpy
import os
import addon_utils

# First, make sure the PLY import addon is enabled
addon_utils.enable("io_mesh_ply", default_set=True)

# Path to your PLY file
ply_path = r"/home/vikash/Documents/FastReg/results/3DScan_118_03_mesh_open_smpl_object.ply"

# Clear existing objects
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Import the PLY file
try:
    bpy.ops.import_mesh.ply(filepath=ply_path)
    print("PLY file imported successfully")
except Exception as e:
    print(f"Error importing PLY: {e}")
    
    # Alternative method: Try to use the built-in importer
    try:
        bpy.ops.wm.obj_import(filepath=ply_path)
        print("Used alternative import method")
    except:
        # If that fails too, try to manually create a mesh from the PLY file
        print("Attempting manual PLY import...")
        try:
            import numpy as np
            
            # Function to read PLY file manually
            def read_ply(file_path):
                vertices = []
                faces = []
                vertex_colors = []
                
                with open(file_path, 'rb') as f:
                    # Read header
                    line = f.readline().decode('utf-8').strip()
                    if line != "ply":
                        raise ValueError("Not a PLY file")
                    
                    format_line = f.readline().decode('utf-8').strip()
                    # Check if binary or ASCII format
                    is_binary = "binary" in format_line
                    
                    # Read header to find element counts
                    vertex_count = 0
                    face_count = 0
                    in_vertex_props = False
                    has_colors = False
                    
                    while True:
                        line = f.readline().decode('utf-8').strip()
                        if line == "end_header":
                            break
                        
                        tokens = line.split()
                        if len(tokens) < 2:
                            continue
                        
                        if tokens[0] == "element" and tokens[1] == "vertex":
                            vertex_count = int(tokens[2])
                            in_vertex_props = True
                        elif tokens[0] == "element" and tokens[1] == "face":
                            face_count = int(tokens[2])
                            in_vertex_props = False
                        elif tokens[0] == "property" and in_vertex_props:
                            if tokens[2] in ["red", "r", "diffuse_red"]:
                                has_colors = True
                    
                    # Now read the data
                    if is_binary:
                        # For binary files, we'd need more complex parsing
                        print("Binary PLY not supported in this script")
                        return None, None, None
                    else:
                        # For ASCII files
                        for i in range(vertex_count):
                            line = f.readline().decode('utf-8').strip()
                            values = line.split()
                            
                            # First 3 values are XYZ
                            vertices.append([float(values[0]), float(values[1]), float(values[2])])
                            
                            # If we have colors, they're usually the next 3 values (RGB)
                            if has_colors and len(values) >= 6:
                                vertex_colors.append([float(values[3])/255.0, float(values[4])/255.0, float(values[5])/255.0])
                        
                        for i in range(face_count):
                            line = f.readline().decode('utf-8').strip()
                            values = line.split()
                            
                            # First value is the number of vertices in the face
                            count = int(values[0])
                            if count == 3:  # Only handle triangles
                                faces.append([int(values[1]), int(values[2]), int(values[3])])
                
                return np.array(vertices), np.array(faces), np.array(vertex_colors) if has_colors else None
            
            # Read the PLY file
            vertices, faces, vertex_colors = read_ply(ply_path)
            
            if vertices is not None:
                # Create a new mesh
                mesh = bpy.data.meshes.new("ImportedMesh")
                obj = bpy.data.objects.new("ImportedObject", mesh)
                
                # Link object to scene
                bpy.context.collection.objects.link(obj)
                
                # Create mesh from vertices and faces
                mesh.from_pydata(vertices.tolist(), [], faces.tolist())
                mesh.update()
                
                # If we have vertex colors, add them
                if vertex_colors is not None:
                    if not mesh.vertex_colors:
                        mesh.vertex_colors.new(name="Col")
                    
                    color_layer = mesh.vertex_colors["Col"]
                    
                    for poly in mesh.polygons:
                        for idx, loop_idx in enumerate(poly.loop_indices):
                            vertex_idx = poly.vertices[idx]
                            color_layer.data[loop_idx].color = vertex_colors[vertex_idx].tolist() + [1.0]  # RGBA
                
                # Select the object
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)
                
                print("Manually imported PLY file")
        except Exception as e:
            print(f"Manual import failed: {e}")
            print("Please manually import the PLY file using 'File > Import > Stanford PLY'")
            print("Make sure the PLY import addon is enabled in Edit > Preferences > Add-ons")

# Try to get the imported object
try:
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
except Exception as e:
    print(f"Error setting up material: {e}")
    print("Make sure an object was successfully imported before running the material setup part of the script")

print("Script completed")