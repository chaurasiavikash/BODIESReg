from utils_python.utils_mri import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *

# ----------------------
# User Inputs
# ----------------------
 
# Specify the input OBJ file (without extension) located in the support_data directory
obj_file_name ='test.ply'  # Example: '3DScan_009_03_mesh_open_high_clean'

input_dir = "input/MRI_data/" # Directory containing the input OBJ file
output_dir = 'results'
# Specify the gender for the body model
gender = 'male'  # Options: 'male', 'female', 'neutral'

 
# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 3000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling =None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir,output_dir=output_dir, gender=gender, model_name=model_name)

# specifiy the path of the input mesh 
def copy_params(params_1, params_2, copy_keys):
    """
    Copy parameter values from params_1 to params_2 for the specified keys.
    
    Args:
        params_1 (dict): Source parameter dictionary containing torch tensors
        params_2 (dict): Target parameter dictionary to be modified
        copy_keys (str or list): Key or list of keys to copy from params_1 to params_2
    
    Returns:
        dict: Modified params_2 with values copied from params_1
    """
    # Convert single key to list for consistent handling
    if isinstance(copy_keys, str):
        copy_keys = [copy_keys]
    
    # Verify all keys exist in both dictionaries
    for key in copy_keys:
        if key not in params_1:
            raise KeyError(f"Key '{key}' not found in source params_1")
        if key not in params_2:
            raise KeyError(f"Key '{key}' not found in target params_2")
    
    # Copy values for each specified key
    for key in copy_keys:
        # Create a deep copy to ensure no shared references
        params_2[key] = params_1[key].clone().detach()
        
        # Print information about the copied values
        print(f"Copied '{key}' from params_1 to params_2")
        print(f"  Shape: {params_1[key].shape}")
        
    return params_2


def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
 
    ## substituting pose parameters of mri optimized params to the 3d scan registered mesh 
    file1_folder = "test"
    
    file2_folder = "pilot_3DScan"
     

    params_1_path = os.path.join(config.results_dir,  file1_folder, 'parameters.pt')
    params_2_path = os.path.join(config.results_dir,  file2_folder, 'parameters.pt')

    params_1 = torch.load(params_1_path)
    params_2 = torch.load(params_2_path)
    
    print("keys available in params_1: ", params_1.keys())
    print("keys available in params_2: ", params_2.keys())
 
   
    ## create two point clouds to check how they look like 
    # load custom model with correct shape and body parameters

    bm = load_custom_model(config,params_1)
    body_output = bm(**params_1)
    
    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    mri_vertices = body_mesh.vertices

    ## 3d scan vertices 
    bm = load_custom_model(config,params_2)
    body_output = bm(**params_2)
    
    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    scanned_vertices = body_mesh.vertices

    visualize_two_point_clouds_plain(mri_vertices, scanned_vertices )
    
    
    # reposing and visualizing scanned data

    copy_keys = ['root_orient', 'pose_body', 'pose_hand', 'trans'  ]
    #reposed_params_2 = copy_params(params_1, params_2, copy_keys)

    params_2['root_orient'] = params_1['root_orient']
    params_2['pose_body'] = params_1['pose_body']
    params_2['pose_hand'] = params_1['pose_hand']
    params_2['trans'] = params_1['trans']
    ## 3d scan vertices 
    bm = load_custom_model(config,params_2)
    body_output = bm(**params_2)
    
    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    reposed_scanned_vertices = body_mesh.vertices

    visualize_two_point_clouds_plain(mri_vertices, reposed_scanned_vertices)

    ## saving the reposed parameters and vertices 
    params_path = os.path.join(config.results_dir,  file1_folder, '_reposed_parameters.pt')
    vertices_path = os.path.join(config.results_dir,  file2_folder, 'reposed_vertices.npy')

    torch.save(params_2, params_path)
    save_vertices_numpy(reposed_scanned_vertices, vertices_path)
    
   
if __name__ == "__main__":
    main()