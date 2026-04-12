
import os
import sys
import numpy as np

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_slrum import *
 

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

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

# Example usage: Load config from line number (change this to desired line)
LINE_NUMBER = 1  # Change this to the line number you want to process
config = load_config_from_line(LINE_NUMBER)


# specifiy the path of the input mesh 
 
def main(config):
    # Load model
    bm, faces = load_body_model(config)
    

    # There are two versions of the registered mesh, one is in the smpl coordinate system and other one is in the original coordinate system. 
    
    # we first load the quantities in the smpl coordinate system, and then we will transform them to the original coordinate system using the transformation obtained from the UI.
    
    smpl_parameters = torch.load(config.parameter_file)
    
    print("################################")
    print("smpl parameters loaded from ", config.parameter_file)
    print("################################")
    # now creating smpl mesh by feeding the registered smpl parameters to the smpl model.
     
    body_output = bm(**smpl_parameters)

    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    smpl_vertices = body_mesh.vertices
   
     
    ## now load the aligned input mesh in the smpl coordinate system and compare the registered smpl_version with the aligned input mesh in the smpl coordinate system. 
    aligned_input_vertices = np.load(config.aligned_vertices)
    error = np.loadtxt(config.v2v_error_path)
    correspondence = np.load(config.correspondence_path, dtype=int)
    
    print("################################")
    #visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices)
    visualize_correspondence_quality(smpl_vertices, aligned_input_vertices, correspondence, output_path="correspondence_quality.png",verbose=True)

 

if __name__ == "__main__":
    main(config)