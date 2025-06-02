import open3d as o3d
import numpy as np
import os
import argparse
import json

def extract_vertex_colors(input_obj_path, output_color_path=None):
    """
    Extract vertex colors from an OBJ file using Open3D and save them to a file.
    
    Args:
        input_obj_path (str): Path to the input OBJ file
        output_color_path (str, optional): Path to save the color data
            If None, uses the same name as the input file with .colors.json extension
            
    Returns:
        bool: True if successful, False otherwise
    """
    # Check if the file exists
    if not os.path.isfile(input_obj_path):
        print(f"Error: Input file not found: {input_obj_path}")
        return False
    
    # Set default output path if not provided
    if output_color_path is None:
        output_dir = os.path.dirname(input_obj_path)
        base_name = os.path.splitext(os.path.basename(input_obj_path))[0]
        output_color_path = os.path.join(output_dir, f"{base_name}.colors.json")
    
    try:
        # Load the mesh with Open3D
        print(f"Loading mesh: {input_obj_path}")
        mesh = o3d.io.read_triangle_mesh(input_obj_path)
        
        # Check if the mesh has vertex colors
        if not mesh.has_vertex_colors():
            print(f"Mesh does not have vertex colors. Will try to extract them another way.")
            
            # Try to read vertex colors directly from the OBJ file
            # This is a fallback in case Open3D doesn't detect the colors
            colors = extract_vertex_colors_from_obj(input_obj_path)
            
            if colors is None or len(colors) == 0:
                print("Could not extract vertex colors.")
                return False
                
            # Convert the colors to numpy array for saving
            color_array = np.array(colors)
        else:
            # Get vertex colors as a numpy array
            print(f"Mesh has {len(mesh.vertices)} vertices with colors")
            color_array = np.asarray(mesh.vertex_colors)
        
        # Save the color data to a file
        print(f"Saving vertex colors to: {output_color_path}")
        save_colors_to_file(output_color_path, color_array)
        
        print(f"Successfully extracted and saved vertex colors.")
        return True
        
    except Exception as e:
        print(f"Error extracting vertex colors: {e}")
        return False

def extract_vertex_colors_from_obj(obj_file_path):
    """
    Manually extract vertex colors from an OBJ file.
    This is a fallback method if Open3D doesn't detect colors.
    """
    vertex_colors = []
    
    try:
        with open(obj_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line.startswith('v '):
                    continue
                
                parts = line.split()
                if len(parts) >= 7:  # v x y z r g b
                    try:
                        r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
                        # Normalize to 0-1 range if needed
                        if r > 1 or g > 1 or b > 1:
                            r, g, b = r/255, g/255, b/255
                        vertex_colors.append([r, g, b])
                    except (ValueError, IndexError):
                        continue
    
    except Exception as e:
        print(f"Error manually extracting vertex colors: {e}")
    
    return vertex_colors

def save_colors_to_file(output_path, color_array):
    """
    Save color data to a file in JSON format.
    
    Args:
        output_path (str): Path to save the data
        color_array (numpy.ndarray): Array of color values
    """
    # Convert to standard Python list for JSON serialization
    color_list = color_array.tolist()
    
    # Save to a JSON file
    with open(output_path, 'w') as f:
        json.dump({
            'num_vertices': len(color_list),
            'colors': color_list
        }, f)



obj_list = ['3DScan_118_01_mesh_open.obj', "3DScan_107_01_x2_mesh_open.obj",
                "3DScan_010_01_mesh_open.obj", "3DScan_009_01_mesh_open.obj"]
gender_list = ["male", "male", "female", "female"] 
obj_file_name = obj_list[0]
input_dir = 'input/A_pose/'  # Directory containing the input OBJ file
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
input_dir = os.path.join(project_root, input_dir)

obj_path = os.path.join(input_dir, obj_file_name)
colors_path = os.path.join(input_dir, f"{obj_file_name.split('.')[0]}_colors.json")
extract_vertex_colors(obj_path , colors_path)