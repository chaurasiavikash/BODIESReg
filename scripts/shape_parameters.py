from utils_main import *
from utils_pose_correction import *

import os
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
    
    i = 0
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender =  gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.A_pose_dir}{obj_file_name}.obj"

 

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

        
    ### load saved data 

    ## saving files for the next steps  
    optimized_params = torch.load(config.parameter_file)
    
    smpl_vertices = np.load(os.path.join('../results/', f'{obj_file_name}_smpl_vertices.npy'))
     

    ## manipulating shape parameters 

    



    ## visualize the original smpl vertices 


    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  10.  smpl body for the original body')
    print("################################") 
     # Find correspondence

    
    
    # ## scaling the shape parameter size 
    # # Only scale the first beta parameter (overall size)
    # scale_multiplier = .001  # Use the scale factor from your transformation
    # print("scale multiplier", scale_multiplier)
    # original_betas = optimized_params['betas'].clone()
    # original_betas[0, 0] = original_betas[0, 0] * scale_multiplier  # Scale only the first parameter
    # optimized_params['betas'] = original_betas

    # original_dmpls = optimized_params['dmpls'].clone()
    # original_dmpls[0, 0] = original_dmpls[0, 0] * scale_multiplier  # Scale only the first parameter
    # optimized_params['dmpls'] = original_dmpls
    
     
     

    ## checking the meshcape metadata 

    # Check lengths of optimized parameter keys
    pose_length = optimized_params['pose_body'].shape[1] if 'pose_body' in optimized_params else 0
    pose_hand = optimized_params['pose_hand'].shape[1] if 'trans' in optimized_params else 0
    dmpls_length = optimized_params['dmpls'].shape[1] if 'trans' in optimized_params else 0
    shape_length = optimized_params['betas'].shape[1] if 'betas' in optimized_params else 0
    trans_length = optimized_params['trans'].shape[1] if 'trans' in optimized_params else 0

    print(f"Current parameter lengths:")
    print(f"pose_body: {pose_length}")
    print(f"pose_hand: {pose_hand}")
    print(f"dmpls: {dmpls_length}")
    print(f"trans: {trans_length}")
    print(f"betas: {shape_length}")
  

    # Load the JSON metadata
    import json
     
    # Get the absolute path of your script and print current directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"Script directory: {script_dir}")
    print(f"Current working directory: {os.getcwd()}")

    # List all files in the directory
    print("Files in script directory:")
    for file in sorted(os.listdir(script_dir)):
        file_path = os.path.join(script_dir, file)
        file_size = os.path.getsize(file_path) if os.path.isfile(file_path) else "directory"
        print(f"  {file} - {file_size} bytes")

    # Define the json path and check its attributes
    json_path = os.path.join(script_dir, 'metadata.json')
    print(f"\nChecking file: {json_path}")

    if os.path.exists(json_path):
        # Check file size
        size = os.path.getsize(json_path)
        print(f"File size: {size} bytes")

        # Check file permissions
        print(f"File readable: {os.access(json_path, os.R_OK)}")
        print(f"File writable: {os.access(json_path, os.W_OK)}")

        # Try to read the first few bytes
        try:
            with open(json_path, 'rb') as f:
                first_bytes = f.read(20)
                print(f"First bytes: {first_bytes}")
        except Exception as e:
            print(f"Error reading first bytes: {e}")

        # Try to load as JSON with explicit encoding
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                content = f.read()
                print(f"File starts with: {content[:50]}...")

                # Reset file pointer and try to load as JSON
                metadata = json.loads(content)
                print("Successfully loaded JSON")
                print(f"Keys in JSON: {list(metadata.keys())}")
        except Exception as e:
            print(f"Error reading/parsing file: {e}")
    else:
        print(f"File does not exist")

    # Instead of trying to load the file multiple times, let's create it with the content
    # you've provided if it doesn't exist or is empty
    try:
        should_create_file = not os.path.exists(json_path) or os.path.getsize(json_path) == 0

        if should_create_file:
            print("\nCreating metadata.json with your content...")

            # The content you provided (first few lines for brevity)
            metadata_content = """
    {
        "asset_id": "3e1cabb8-0abf-11ee-9aec-56d92a60f926",
        "asset_type": "alignment",
        /* ... rest of your JSON content ... */
    }
    """
            # Write the file
            with open(json_path, 'w', encoding='utf-8') as f:
                f.write(metadata_content.strip())

            print(f"Created metadata.json file")
    except Exception as e:
        print(f"Error creating file: {e}")


    # Create a copy of optimized_params to modify
    new_params = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in optimized_params.items()}

    # Get the device of the original parameters
    device = optimized_params['betas'].device if 'betas' in optimized_params else torch.device('cpu')

    # Extract and copy JSON parameters to optimized_params
    if 'pose_parameters' in metadata and 'pose_body' in optimized_params and pose_length > 0:
        json_pose = np.array(metadata['pose_parameters'])
        # Take only the first pose_length values
        pose_values = json_pose[:pose_length] if len(json_pose) >= pose_length else json_pose
        # Reshape to match original tensor
        new_params['pose_body'][0, :len(pose_values)] = torch.tensor(pose_values, device=device)
        print(f"Copied {len(pose_values)} pose parameters from JSON")

    if 'shape_parameters' in metadata and 'betas' in optimized_params and shape_length > 0:
        json_shape = np.array(metadata['shape_parameters'])
        # Take only the first shape_length values
        shape_values = json_shape[:shape_length] if len(json_shape) >= shape_length else json_shape
        # Reshape to match original tensor
        new_params['betas'][0, :len(shape_values)] = torch.tensor(shape_values, device=device)
        print(f"Copied {len(shape_values)} shape parameters from JSON")

    if 'trans_parameters' in metadata and 'trans' in optimized_params and trans_length > 0:
        json_trans = np.array(metadata['trans_parameters'])
        # Take only the first trans_length values
        trans_values = json_trans[:trans_length] if len(json_trans) >= trans_length else json_trans
        # Reshape to match original tensor
        new_params['trans'][0, :len(trans_values)] = torch.tensor(trans_values, device=device)
        print(f"Copied {len(trans_values)} translation parameters from JSON")

        
     
   ## lenght of parameters in the json file
    # Check lengths of parameters in the json file
    print('Length of parameters in meshcape')
    pose_length = len(metadata['pose_parameters']) if 'pose_parameters' in metadata else 0
    shape_length = len(metadata['shape_parameters']) if 'shape_parameters' in metadata else 0
    trans_length = len(metadata['trans_parameters']) if 'trans_parameters' in metadata else 0
    
    print(f"JSON parameter lengths:")
    print(f"pose_parameters: {pose_length}")
    print(f"shape parameters: {shape_length}")
    print(f"trans parameters: {trans_length}")
        


    # # Generate mesh with optimized parameters
    body_output = bm(**new_params)
    optimized_mesh = trimesh.Trimesh(
            vertices=c2c(body_output.v[0]), 
            faces=faces, 
            vertex_colors=np.tile(colors['red'], (6890, 1))
        )

    modified_vertices = optimized_mesh.vertices
    

    visualize_two_point_clouds_stable(modified_vertices, smpl_vertices,shift_distance=0)
    
if __name__ == "__main__":
    main()
 

 
 