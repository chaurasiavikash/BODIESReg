from utils_python.utils_repose import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *

# ----------------------
# User Inputs
# ----------------------
 
# Specify the input OBJ file (without extension) located in the support_data directory
obj_file_name ='test.ply'  # Example: '3DScan_009_03_mesh_open_high_clean'

input_dir = "input/MRI_data/" # Directory containing the input OBJ file
# Specify the gender for the body model
gender = 'male'  # Options: 'male', 'female', 'neutral'


# obj_file_name = "pilot_3DScan.obj"
# input_dir = "input/pilot_3DScan"
# gender = 'male'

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
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)

# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    

    #bm, body_params, smpl_vertices0 = load_MRI_parameters(config)

    # body_params = torch.load(config.parameter_file)
    # body_output = bm(**body_params)
    # optimized_mesh = trimesh.Trimesh(
    #     vertices=c2c(body_output.v[0]), 
    #     faces=faces, 
    #     vertex_colors=np.tile(colors['red'], (6890, 1))
    # )
    # smpl_vertices = optimized_mesh.vertices

    # visualize_two_point_clouds_plain(smpl_vertices0,smpl_vertices)

    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

 

    
    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 

    ## load saved aligned 3d scan 
    ## save transformed 3d scan 
    base_name = os.path.splitext("pilot_3DScan.obj")[0]
    # Create a dedicated folder for this object
    object_dir = os.path.join(config.results_dir, base_name)
    file_path = os.path.join(object_dir,  'scaled_input.npy')
     
    smpl_vertices0 = np.load(file_path)

    aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # Run the GUI and get the aligned vertices
    aligned_input_vertices, transformation_UI = aligner.run()

    ## save transformed 3d scan 
    base_name = os.path.splitext(obj_file_name)[0]
    # Create a dedicated folder for this object
    object_dir = os.path.join(config.results_dir, base_name)
    file_path = os.path.join(object_dir,  'scaled_input.npy')
    save_vertices_numpy(aligned_input_vertices ,file_path )
     
   
if __name__ == "__main__":
    main()