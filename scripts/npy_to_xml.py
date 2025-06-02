
from utils_python.utils_repose import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *


model_name = 'smplh'

def npy_to_ply(input_file, output_file, binary=False):
    """
    Convert a point cloud from NumPy (.npy) to PLY format.
    
    Parameters:
    - input_file: path to the input .npy file
    - output_file: path to the output PLY file
    - binary: whether to save in binary format (default is ASCII)
    """
    # Load the point cloud data
    point_cloud = np.load(input_file)
    
    # Determine if color information is available
    has_color = point_cloud.shape[1] >= 6
    
    # Extract coordinates and colors
    points = point_cloud[:, 0:3].astype(np.float32)
    colors = point_cloud[:, 3:6].astype(np.uint8) if has_color else None
    
    num_points = points.shape[0]
    
    # Write to PLY file
    with open(output_file, 'w' if not binary else 'wb') as f:
        # Write header
        f.write("ply\n")
        f.write("format {} 1.0\n".format("binary_little_endian" if binary else "ascii"))
        f.write("element vertex {}\n".format(num_points))
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        
        if has_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        
        f.write("end_header\n")
        
        # Write data
        if binary:
            # For binary format, we need to create a structured array
            if has_color:
                dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), 
                         ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
                data = np.zeros(num_points, dtype=dtype)
                data['x'] = points[:, 0]
                data['y'] = points[:, 1]
                data['z'] = points[:, 2]
                data['red'] = colors[:, 0]
                data['green'] = colors[:, 1]
                data['blue'] = colors[:, 2]
            else:
                dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
                data = np.zeros(num_points, dtype=dtype)
                data['x'] = points[:, 0]
                data['y'] = points[:, 1]
                data['z'] = points[:, 2]
            
            data.tofile(f)
        else:
            # ASCII format
            for i in range(num_points):
                line = "{} {} {}".format(points[i, 0], points[i, 1], points[i, 2])
                if has_color:
                    line += " {} {} {}".format(colors[i, 0], colors[i, 1], colors[i, 2])
                f.write(line + "\n")
    
    print(f"Converted {input_file} to {output_file}")

import numpy as np
import os

def npy_to_vtk(input_file, output_file, data_name="PointCloud"):
    """
    Convert a point cloud from NumPy (.npy) to VTK (.vtk) legacy format.
    
    Parameters:
    - input_file: path to the input .npy file
    - output_file: path to the output .vtk file
    - data_name: name for the dataset in the VTK file
    """
    # Load the point cloud data
    point_cloud = np.load(input_file)
    
    # Determine if color information is available
    has_color = point_cloud.shape[1] >= 6
    
    # Extract coordinates and colors
    points = point_cloud[:, 0:3]
    num_points = points.shape[0]
    
    colors = None
    if has_color:
        colors = point_cloud[:, 3:6].astype(np.uint8)
    
    # Write to VTK file
    with open(output_file, 'w') as f:
        # Write VTK header
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"{data_name} exported from NumPy\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        
        # Write points
        f.write(f"POINTS {num_points} float\n")
        for i in range(num_points):
            f.write(f"{points[i, 0]} {points[i, 1]} {points[i, 2]}\n")
        
        # Write vertices (each point is a vertex)
        f.write(f"VERTICES {num_points} {num_points * 2}\n")
        for i in range(num_points):
            f.write(f"1 {i}\n")
        
        # Write point data (colors)
        if has_color:
            f.write(f"POINT_DATA {num_points}\n")
            f.write("COLOR_SCALARS RGB 3\n")
            for i in range(num_points):
                # Normalize colors to [0,1] range for VTK
                r = colors[i, 0] / 255.0
                g = colors[i, 1] / 255.0
                b = colors[i, 2] / 255.0
                f.write(f"{r} {g} {b}\n")
    
    print(f"Converted {input_file} to {output_file}")

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import os

def vtk_to_npy(input_file, output_file, include_colors=True, include_normals=True):
    """
    Convert a VTK file to NumPy (.npy) format.
    
    Parameters:
    - input_file: path to the input .vtk file
    - output_file: path to the output .npy file
    - include_colors: whether to include color data if available
    - include_normals: whether to include normal data if available
    
    Returns:
    - True if conversion was successful, False otherwise
    """
    # Check if the input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist.")
        return False
    
    # Read the VTK file
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(input_file)
    reader.Update()
    
    # Get the polydata
    polydata = reader.GetOutput()
    if polydata is None:
        print(f"Error: Could not read {input_file} as polydata.")
        return False
    
    # Get the points
    points = polydata.GetPoints()
    if points is None:
        print(f"Error: No points found in {input_file}.")
        return False
    
    # Convert points to NumPy array
    points_data = vtk_to_numpy(points.GetData())
    num_points = points_data.shape[0]
    print(f"Found {num_points} points in the VTK file.")
    
    # Initialize a list to store all attributes
    attributes = [points_data]
    attribute_names = ['x', 'y', 'z']
    
    # Get color data if available and requested
    if include_colors:
        point_data = polydata.GetPointData()
        if point_data:
            # Check for RGB or RGBA colors
            rgb_colors = point_data.GetArray("RGB")
            if rgb_colors is None:
                rgb_colors = point_data.GetArray("Colors")
            if rgb_colors is None:
                rgb_colors = point_data.GetScalars()
            
            if rgb_colors is not None:
                colors_data = vtk_to_numpy(rgb_colors)
                
                # Handle different color formats
                if colors_data.ndim == 1:  # If we have scalar values
                    # Convert to RGB by using the scalar as grayscale
                    colors_data = np.column_stack((colors_data, colors_data, colors_data))
                
                # Ensure we have 3 components (RGB)
                if colors_data.shape[1] >= 3:
                    attributes.append(colors_data[:, :3])
                    attribute_names.extend(['r', 'g', 'b'])
                    print(f"Added RGB color data with shape {colors_data[:, :3].shape}")
    
    # Get normal data if available and requested
    if include_normals:
        point_data = polydata.GetPointData()
        if point_data:
            normals = point_data.GetNormals()
            if normals is not None:
                normals_data = vtk_to_numpy(normals)
                attributes.append(normals_data)
                attribute_names.extend(['nx', 'ny', 'nz'])
                print(f"Added normal data with shape {normals_data.shape}")
    
    # Check if we have any additional attributes
    if len(attributes) == 1:
        # Just XYZ points, reshape to Nx3
        final_data = points_data
    else:
        # Combine all attributes
        final_data = np.column_stack(attributes)
    
    # Save to NumPy file
    np.save(output_file, final_data)
    print(f"Converted {input_file} to {output_file}")
    print(f"Output shape: {final_data.shape}")
    print(f"Attributes: {attribute_names}")
    
    return True

# Example usage


# Example usage:
# vertices1 = np.load('point_cloud1.npy')
# vertices2 = np.load('point_cloud2.npy') 
# obj_list = visualize_point_clouds([vertices1, vertices2], [(1,0,0,1), (0,0,1,1)], point_radius=0.01)

# Example usage:
## object file name etc
# model to use 
obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_03_mesh_open"]

gender_list = ["male", "male","female","female"] 

obj_file_name = obj_list[3]
gender = gender_list[3]

input_dir = 'input/A_pose/'  # Directory containing the input OBJ file

# ## for mri
# obj_file_name ='test.ply'  # Example: '3DScan_009_03_mesh_open_high_clean'

# input_dir = "input/MRI_data/" # Directory containing the input OBJ file


## for standup position 
#obj_file_name = "mri_freev.ply"
#input_dir = "input/" # Directory containing the input OBJ file
# ## partial scan 
# obj_file_name = '3DScan_118_03_mesh_open_legs.obj'
# input_dir = "input/partial_scan/" 
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)
 
 

file1_folder = "test"
file2_folder = "pilot_3DScan"
     

vertices1_npy =  os.path.join(config.results_dir,  file1_folder, 'smpl_vertices.npy') 
vertices2_npy = os.path.join(config.results_dir,  file2_folder, 'smpl_vertices.npy')

 
# ## aligning before converting to vtk 
# aligner = VertexAlignerGUI(np.load(vertices1_npy), np.load(vertices2_npy) )
    
#     # Run the GUI and get the aligned vertices
# aligned_input_vertices, transformation_UI = aligner.run()

# save_vertices_numpy(aligned_input_vertices, vertices2_npy)

## now convert to vtk format 

vertices1_vtk_path =  os.path.join(config.results_dir,  file1_folder, 'MRI_smpl_vertices.vtk') 
vertices2_vtk_path =  os.path.join(config.results_dir,  file2_folder, '3DScan_smpl_vertices.vtk') 

npy_to_vtk(vertices1_npy, vertices1_vtk_path)
npy_to_vtk(vertices2_npy, vertices2_vtk_path)




## visualize LDDMM registered vertices

registered_vtk = os.path.join(config.results_dir,  file2_folder, '3DScan_smpl_vertices_regsitered.vtk')
registered_npy = os.path.join(config.results_dir,  file2_folder, '3DScan_smpl_vertices_regsitered.npy')

vtk_to_npy(registered_vtk, registered_npy)

## now align the registered vertices with the original vertices 
#aligner = VertexAlignerGUI(np.load(vertices1_npy), np.load(vertices1_npy) )
    
    # Run the GUI and get the aligned vertices
#aligned_input_vertices, transformation_UI = aligner.run()
visualize_two_point_clouds_plain(np.load(vertices1_npy), np.load(registered_npy) ) 