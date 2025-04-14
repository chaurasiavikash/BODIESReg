from utils_main import *
from utils_pose_correction import *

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


## registration process beings
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 


obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_03_mesh_open",
            "3DScan_010_03_mesh_open","3DScan_009_03_mesh_open"]

gender_list = ["male", "male","female","female"] 

import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(1,2):
    # Start timing this iteration
    iter_start_time = time.time()
    
    i = 0
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender =  gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.sit_pose_dir}{obj_file_name}.obj"

 
import numpy as np
import open3d as o3d

import numpy as np
import open3d as o3d
import os

def create_and_save_colored_mesh(vertices, faces, colors, output_path):
    """
    Create a colored mesh from vertices, faces, and colors and save it as an OBJ file with MTL.
    
    Args:
        vertices (np.ndarray): Array of shape (N, 3) containing vertex coordinates
        faces (np.ndarray): Array of shape (M, 3) containing face indices
        colors (np.ndarray): Array of shape (N, 3) containing RGB colors (range 0-1)
        output_path (str): Path to save the OBJ file
    
    Returns:
        o3d.geometry.TriangleMesh: The created mesh object
    """
    # Create a new triangle mesh
    mesh = o3d.geometry.TriangleMesh()
    
    # Set the vertices and faces
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    
    # Ensure colors are in the correct range (0-1)
    if colors.max() > 1.0:
        print("Normalizing colors from [0-255] to [0-1] range")
        colors = colors / 255.0
    
    # Set the vertex colors
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    
    # Compute normals
    mesh.compute_vertex_normals()
    
    # Check if colors are properly set
    if not mesh.has_vertex_colors():
        print("Warning: Colors were not properly set on the mesh")
    else:
        print(f"Mesh has {len(np.asarray(mesh.vertex_colors))} vertex colors")
    
    # Direct method using Open3D
    print(f"Saving mesh to {output_path}")
    success = o3d.io.write_triangle_mesh(
        output_path, 
        mesh, 
        write_vertex_colors=True,
        write_triangle_uvs=True
    )
    
    if success:
        print(f"Successfully saved mesh to {output_path}")
        
        # Let's also create an alternative PLY file which often preserves colors better
        ply_path = os.path.splitext(output_path)[0] + ".ply"
        ply_success = o3d.io.write_triangle_mesh(ply_path, mesh, write_ascii=False, compressed=False)
        if ply_success:
            print(f"Also saved mesh as PLY to {ply_path} (colors may display better)")
    else:
        print(f"Failed to save mesh to {output_path}")
    
    # Manual approach for creating OBJ with per-vertex colors
    # This works better in some cases where the standard Open3D export doesn't show colors
    if not success or True:  # Always do this as a backup
        try:
            base_path = os.path.splitext(output_path)[0]
            obj_path = base_path + "_manual.obj"
            mtl_path = base_path + "_manual.mtl"
            mtl_name = os.path.basename(base_path) + "_manual"
            
            # Create materials file
            with open(mtl_path, 'w') as mtl_file:
                mtl_file.write(f"newmtl material0\n")
                mtl_file.write(f"Ka 1.000000 1.000000 1.000000\n")
                mtl_file.write(f"Kd 1.000000 1.000000 1.000000\n")
                mtl_file.write(f"Ks 0.000000 0.000000 0.000000\n")
                mtl_file.write(f"Tr 1.000000\n")
                mtl_file.write(f"illum 1\n")
                mtl_file.write(f"Ns 0.000000\n")
            
            verts = np.asarray(mesh.vertices)
            vert_colors = np.asarray(mesh.vertex_colors)
            faces = np.asarray(mesh.triangles)
            
            with open(obj_path, 'w') as obj_file:
                # Reference MTL file
                obj_file.write(f"mtllib {os.path.basename(mtl_path)}\n")
                
                # Write vertices with colors
                for i in range(len(verts)):
                    v = verts[i]
                    c = vert_colors[i]
                    obj_file.write(f"v {v[0]} {v[1]} {v[2]} {c[0]} {c[1]} {c[2]}\n")
                
                # Start using material
                obj_file.write(f"usemtl material0\n")
                
                # Write faces (OBJ is 1-indexed)
                for f in faces:
                    obj_file.write(f"f {f[0]+1} {f[1]+1} {f[2]+1}\n")
            
            print(f"Manually created OBJ file with vertex colors at {obj_path}")
            print(f"Note: Not all OBJ viewers support vertex colors. Try MeshLab to see vertex colors.")
        except Exception as e:
            print(f"Error creating manual OBJ file: {e}")
    
    return mesh

def verify_colors_on_mesh(mesh):
    """
    Verify and print information about colors on a mesh.
    
    Args:
        mesh: Open3D mesh object
    """
    print("\nColor verification:")
    print(f"Has vertex colors: {mesh.has_vertex_colors()}")
    
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
        print(f"Number of colors: {len(colors)}")
        print(f"Color range: min={colors.min()}, max={colors.max()}")
        print(f"Sample colors (first 5): {colors[:5]}")
    
    if len(mesh.vertices) == 0:
        print("Warning: Mesh has no vertices!")
    else:
        print(f"Number of vertices: {len(mesh.vertices)}")
    
    if len(mesh.triangles) == 0:
        print("Warning: Mesh has no faces!")
    else:
        print(f"Number of faces: {len(mesh.triangles)}")

 
import numpy as np
import open3d as o3d
import os

def create_and_save_blender_compatible_mesh(vertices, faces, colors, output_path):
    """
    Create a colored mesh from vertices, faces, and colors that will display properly in Blender.
    
    Args:
        vertices (np.ndarray): Array of shape (N, 3) containing vertex coordinates
        faces (np.ndarray): Array of shape (M, 3) containing face indices
        colors (np.ndarray): Array of shape (N, 3) containing RGB colors (range 0-1)
        output_path (str): Path to save the OBJ file (without extension)
    
    Returns:
        o3d.geometry.TriangleMesh: The created mesh object
    """
    # Create a new triangle mesh
    mesh = o3d.geometry.TriangleMesh()
    
    # Set the vertices and faces
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    
    # Ensure colors are in the correct range (0-1)
    if colors.max() > 1.0:
        print("Normalizing colors from [0-255] to [0-1] range")
        colors = colors / 255.0
    
    # Set the vertex colors
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    
    # Compute normals for better visualization
    mesh.compute_vertex_normals()
    
    # OPTION 1: Save as PLY (Best for Blender)
    # ----------------------------------------
    ply_path = output_path + ".ply"
    print(f"Saving mesh as PLY for Blender: {ply_path}")
    success_ply = o3d.io.write_triangle_mesh(
        ply_path, 
        mesh, 
        write_ascii=False, 
        compressed=False, 
        write_vertex_colors=True
    )
    
    if success_ply:
        print(f"Successfully saved PLY mesh for Blender: {ply_path}")
        print("IMPORT INSTRUCTIONS FOR BLENDER:")
        print("1. In Blender, go to File -> Import -> Stanford PLY")
        print("2. Navigate to and select your .ply file")
        print("3. In the import options, check 'Use Point Cloud Vertices' to import color data")
        print("4. Import the file and you should see the colored mesh")
    
    # OPTION 2: Create Blender-compatible OBJ with material per vertex color
    # ---------------------------------------------------------------------
    try:
        # We'll create a separate material for each vertex to maintain vertex colors
        # This is memory intensive but works for models that aren't too large
        obj_path = output_path + "_blender.obj"
        mtl_path = output_path + "_blender.mtl"
        mtl_name = os.path.basename(output_path)
        
        verts = np.asarray(mesh.vertices)
        vert_colors = np.asarray(mesh.vertex_colors)
        faces = np.asarray(mesh.triangles)
        
        # Create materials file with a unique material for each vertex color
        with open(mtl_path, 'w') as mtl_file:
            for i, color in enumerate(vert_colors):
                mtl_file.write(f"newmtl color_{i}\n")
                mtl_file.write(f"Ka {color[0]} {color[1]} {color[2]}\n")
                mtl_file.write(f"Kd {color[0]} {color[1]} {color[2]}\n")
                mtl_file.write(f"Ks 0.000000 0.000000 0.000000\n")
                mtl_file.write(f"d 1.000000\n")
                mtl_file.write(f"illum 1\n\n")
        
        # Create OBJ file
        with open(obj_path, 'w') as obj_file:
            # Reference MTL file
            obj_file.write(f"mtllib {os.path.basename(mtl_path)}\n")
            
            # Write vertices
            for v in verts:
                obj_file.write(f"v {v[0]} {v[1]} {v[2]}\n")
            
            # Write texture coordinates (not used, but sometimes needed)
            for i in range(len(verts)):
                obj_file.write(f"vt 0.0 0.0\n")
            
            # Write vertex normals
            normals = np.asarray(mesh.vertex_normals)
            for n in normals:
                obj_file.write(f"vn {n[0]} {n[1]} {n[2]}\n")
            
            # Write faces with appropriate material references
            current_mat = None
            for face in faces:
                # We could use a material per face based on the average color of vertices
                # But for simplicity, we'll use the color of the first vertex in the face
                mat_idx = face[0]
                if current_mat != f"color_{mat_idx}":
                    obj_file.write(f"usemtl color_{mat_idx}\n")
                    current_mat = f"color_{mat_idx}"
                
                # OBJ is 1-indexed
                # Format is f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3
                obj_file.write(f"f {face[0]+1}/{face[0]+1}/{face[0]+1} "
                              f"{face[1]+1}/{face[1]+1}/{face[1]+1} "
                              f"{face[2]+1}/{face[2]+1}/{face[2]+1}\n")
        
        print(f"Created Blender-compatible OBJ file at: {obj_path}")
        print("Note: This method creates a large MTL file with many materials")
        print("IMPORT INSTRUCTIONS FOR OBJ:")
        print("1. In Blender, go to File -> Import -> Wavefront (.obj)")
        print("2. Select your _blender.obj file")
        print("3. Make sure 'Material' options are enabled in the import dialog")
        
    except Exception as e:
        print(f"Error creating Blender-compatible OBJ: {e}")
    
    # OPTION 3: Save as GLTF/GLB (Modern format that preserves vertex colors well)
    # ---------------------------------------------------------------------------
    try:
        from io_mesh_gltf import export_gltf
        gltf_path = output_path + ".glb"
        export_gltf(mesh, gltf_path)
        print(f"Saved mesh as GLB: {gltf_path}")
        print("IMPORT INSTRUCTIONS FOR GLB:")
        print("1. In Blender, go to File -> Import -> glTF 2.0 (.glb/.gltf)")
        print("2. Select your .glb file")
    except ImportError:
        print("Skipping GLTF/GLB export as dependencies are not installed")
    
    return mesh, ply_path

def create_vertex_color_material_in_blender(ply_path):
    """
    Generate Python script that can be run in Blender to create a material 
    that displays vertex colors.
    
    Args:
        ply_path (str): Path to the PLY file
    
    Returns:
        str: Path to the generated Python script
    """
    script_path = os.path.splitext(ply_path)[0] + "_blender_script.py"
    
    with open(script_path, 'w') as f:
        f.write("""
import bpy
import os

# Path to your PLY file
ply_path = r"{0}"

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
""".format(os.path.abspath(ply_path).replace("\\", "\\\\")))
    
    print(f"Created Blender Python script at: {script_path}")
    print("INSTRUCTIONS TO USE THE SCRIPT:")
    print("1. Open Blender")
    print("2. Go to the 'Scripting' workspace tab")
    print("3. Click 'Open' and select the generated Python script")
    print("4. Click the 'Run Script' button (or press Alt+P)")
    print("5. The script will import your PLY and set up materials to show vertex colors")
    
    return script_path

# Example usage:
"""
# Load your data
original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
original_vertices = np.asarray(original_mesh.vertices)
original_colors = np.asarray(original_mesh.vertex_colors)

# Get the subset using correspondence
correspondence = np.load(config.correspondence_file)
smpl_vertices = np.load(config.smpl_vertices)
faces = np.load(config.faces_file)
smpl_colors = original_colors[correspondence]

# Create Blender-compatible mesh files

"""

def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    


    print("shape parameters", body_params['betas'])

    print("trans parameters", body_params['trans'])
      #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file
  
    
     ## loading mesh
     

    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 

    aligned_input_vertices, original_vertices,original_colors, transformed_mesh, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

    
     

    
    ### load saved data 

    ## saving files for the next steps 
    correspondence = np.load(config.correspondence_file)
    optimized_params = torch.load(config.parameter_file)
    
    smpl_vertices = np.load(config.smpl_vertices)
    smpl_colors = original_colors[correspondence]
    
    print(smpl_colors)
    # create obj 
    #create_and_save_colored_mesh(smpl_vertices,faces,smpl_colors,config.smpl_object)
    mesh, ply_path = create_and_save_blender_compatible_mesh(
    smpl_vertices,
    faces,
    smpl_colors,
    os.path.splitext(config.smpl_object)[0]  # Remove any extension
)

    # Generate Blender script for easy setup
    script_path = create_vertex_color_material_in_blender(ply_path)

if __name__ == "__main__":
    main()
 

 