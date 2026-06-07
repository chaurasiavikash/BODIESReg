import bpy
import os
import sys
import json
import bmesh

def apply_vertex_colors_directly(obj, color_file_path):
    """
    Apply vertex colors directly using bmesh for more precise control.
    
    Args:
        obj: Blender mesh object
        color_file_path: Path to JSON color file
    """
    if not os.path.exists(color_file_path):
        print(f"Error: Color file not found: {color_file_path}")
        return False
    
    try:
        # Load the color data
        with open(color_file_path, 'r') as f:
            color_data = json.load(f)
        
        colors = color_data.get('colors', [])
        print(f"Loaded {len(colors)} colors from {color_file_path}")
        
        # Get the mesh data
        mesh = obj.data
        
        # Ensure we have a color layer
        if not mesh.vertex_colors:
            mesh.vertex_colors.new(name="Col")
        color_layer = mesh.vertex_colors["Col"]
        
        # Create bmesh for better control
        bm = bmesh.new()
        bm.from_mesh(mesh)
        
        # Create a color attribute layer if it doesn't exist
        if 'Col' not in bm.loops.layers.color:
            color_attr = bm.loops.layers.color.new('Col')
        else:
            color_attr = bm.loops.layers.color['Col']
        
        # Assign colors to vertices
        print(f"Assigning colors to {len(bm.verts)} vertices")
        for face in bm.faces:
            for loop in face.loops:
                vert_idx = loop.vert.index
                # Only assign color if the vertex index is within range
                if vert_idx < len(colors):
                    # Color is RGB, add alpha (1.0)
                    color = colors[vert_idx] + [1.0] if len(colors[vert_idx]) == 3 else colors[vert_idx]
                    loop[color_attr] = color
        
        # Update the mesh
        bm.to_mesh(mesh)
        bm.free()
        
        mesh.update()
        print(f"Successfully applied vertex colors to {obj.name}")
        return True
    
    except Exception as e:
        print(f"Error applying vertex colors: {e}")
        return False

def set_up_material_for_vertex_colors(obj):
    """Set up a material that will display vertex colors correctly."""
    # Create a material if needed
    if not obj.data.materials:
        mat = bpy.data.materials.new(name=f"VertexColor_{obj.name}")
        obj.data.materials.append(mat)
    else:
        mat = obj.data.materials[0]
    
    # Configure the material to use vertex colors
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    
    # Clear existing nodes
    nodes.clear()
    
    # Add the necessary nodes for vertex color display
    output = nodes.new(type='ShaderNodeOutputMaterial')
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    vert_color = nodes.new(type='ShaderNodeVertexColor')
    vert_color.layer_name = "Col"  # The name of the vertex color layer
    
    # Position nodes
    output.location = (300, 0)
    bsdf.location = (0, 0)
    vert_color.location = (-300, 0)
    
    # Connect nodes
    links.new(vert_color.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    
    # Set material settings for better color display
    mat.blend_method = 'OPAQUE'
    
    print(f"Set up material {mat.name} to display vertex colors")
    return mat

def import_obj_with_colors(obj_path, colors_path):
    """
    Import an OBJ file and apply vertex colors from a JSON file.
    
    Args:
        obj_path: Path to the OBJ file
        colors_path: Path to the JSON color file
    """
    # Check if the files exist
    if not os.path.exists(obj_path):
        print(f"Error: OBJ file not found: {obj_path}")
        return False
    
    if not os.path.exists(colors_path):
        print(f"Error: Color file not found: {colors_path}")
        return False
    
    print(f"Importing OBJ file: {obj_path}")
    
    # Clear existing objects
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Import the OBJ file
    try:
        # Try newer import method first
        try:
            bpy.ops.wm.obj_import(filepath=obj_path)
        except AttributeError:
            # Fall back to legacy method
            bpy.ops.import_scene.obj(filepath=obj_path)
        
        print(f"Successfully imported {obj_path}")
    except Exception as e:
        print(f"Error importing OBJ file: {e}")
        return False
    
    # Process imported objects
    for obj in bpy.context.selected_objects:
        if obj.type == 'MESH':
            print(f"Processing mesh object: {obj.name}")
            
            # Set origin to geometry center
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
            
            # Move to world origin (0,0,0)
            obj.location = (0, 0, 0)
            
            # Scale down to 0.002
            obj.scale = (0.002, 0.002, 0.002)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            
            # Recalculate normals
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.mesh.normals_make_consistent(inside=False)
            bpy.ops.object.mode_set(mode='OBJECT')
            
            # Apply vertex colors
            apply_vertex_colors_directly(obj, colors_path)
            
            # Set up material for vertex colors
            set_up_material_for_vertex_colors(obj)
    
    # Set up viewport to show vertex colors
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
                    space.shading.color_type = 'VERTEX'
    
    print("Setup complete!")
    return True

# Main execution
if __name__ == "__main__":
    # Parse command line arguments
    obj_path = None
    colors_path = None
    
    if len(sys.argv) > 4:
        for i in range(4, len(sys.argv)):
            if i == 4:
                obj_path = sys.argv[i]
            elif i == 5:
                colors_path = sys.argv[i]
    
    # Use default paths if not provided
    if not obj_path:
        obj_list = ['3DScan_118_01_mesh_open.obj', "3DScan_107_01_x2_mesh_open.obj",
                    "3DScan_010_01_mesh_open.obj", "3DScan_009_01_mesh_open.obj"]
        obj_file_name = obj_list[0]
        input_dir = 'input/A_pose/'

        
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        input_dir = os.path.join(project_root, input_dir)
        obj_path = os.path.join(input_dir, obj_file_name)
    
    if not colors_path:
        base_name = os.path.splitext(os.path.basename(obj_path))[0]
        colors_path = os.path.join(os.path.dirname(obj_path), f"{base_name}_colors.json")
    
    print(f"OBJ Path: {obj_path}")
    print(f"Colors Path: {colors_path}")
    
    # Import and process
    import_obj_with_colors(obj_path, colors_path)