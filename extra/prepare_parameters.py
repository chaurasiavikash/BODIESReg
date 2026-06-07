from utils_python.utils_partial_scan import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *

# ----------------------
# User Inputs
# ----------------------
# # model to use 
obj_list = ['3DScan_118_03_mesh_open_legs.obj',"3DScan_107_03_mesh_open_legs.obj",
            "3DScan_010_03_mesh_open_legs.obj","3DScan_009_03_mesh_open_legs.obj"]

gender_list = ["male", "male","female","female"] 

segmentation_indices = None
## available segmentation keys
#available_segmentation_keys = ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot', 'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightArm', 'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 'rightForeArm', 'neck', 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips']

def get_segmentation_indices(config, segmentation_keys=None):
    """
    Load segmentation indices based on specified body parts and determine registration mode.
    
    Args:
        config (Config): Configuration object containing file paths
        segmentation_keys (list, optional): List of body part keys to include in segmentation
                                          Default is None (no segmentation)
        desired_resolution (int, optional): Desired resolution parameter. Default is 10000
        
    Returns:
        tuple: (segmentation_indices, register, select_correspondence)
            - segmentation_indices: Array of vertex indices for the specified body parts or None
            - register: Registration mode ('full' or 'partial')
            - select_correspondence: Boolean indicating if correspondence selection is needed
    """
    segmentation_indices = None
    
    # Default segmentation keys if none provided
    if segmentation_keys is None:
        segmentation_keys = [
            'leftLeg', 
            'leftToeBase',
            'leftFoot',
            'leftUpLeg',
            'rightLeg',  
            'rightToeBase',
            'rightFoot',
            'rightUpLeg',
            'hips'
        ]
    
    # Load segmentation indices from file if keys are specified
    if segmentation_keys:
        try:
            with open(config.segmentation, 'r') as f:
                segmentation_dict = json.load(f)
                
                # Initialize an empty list to store all indices
                segmentation_indices = []
                
                # Loop through each key and collect indices
                for key in segmentation_keys:
                    if key in segmentation_dict:
                        segmentation_indices.extend(segmentation_dict[key])
                    else:
                        print(f"Warning: Key '{key}' not found in segmentation dictionary")
                
                # Remove duplicates if any vertices appear in multiple body parts
                segmentation_indices = np.unique(segmentation_indices)
                
                print(f"Loaded {len(segmentation_indices)} vertices for segmentation")
                
        except Exception as e:
            print(f"Failed to load segmentation indices: {e}")
            segmentation_indices = None
    
    # Set correspondence selection and registration mode based on segmentation
    if segmentation_indices is not None and len(segmentation_indices) > 0:
        select_correspondence = False
        register = 'full'
        print(f"Using full registration with {len(segmentation_indices)} segmented vertices")
    else:
        select_correspondence = True
        register = 'partial'
        print("Using partial registration with correspondence selection")
    
    return segmentation_indices, register, select_correspondence





 
# Specify the input OBJ file (without extension) located in the support_data directory
obj_file_name ='3DScan_118_01_mesh_open_hands.obj'  # Example: '3DScan_009_03_mesh_open_high_clean'

input_dir = "input/partial_scan/" # Directory containing the input OBJ file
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
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)



segmentation_indices, register, select_correspondence = get_segmentation_indices(config)

segmentation_indices = None
desired_resolution = 10000

if segmentation_indices is not None:
    select_correspondence = False
    register = 'full'
else:
    select_correspondence = True
    register ='partial'
# specifiy the path of the input mesh 
 
def main(segmentation_indices):
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    

    if segmentation_indices is None:
        segmentation_indices = np.array(range(len(smpl_vertices0)))

    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh, transformation_params = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0[segmentation_indices], desired_resolution=desired_resolution)
 
   
   

    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # Run the GUI and get the aligned vertices
    aligned_input_vertices, transformation_UI = aligner.run()

     
    transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation_UI)

    ## saving transformations 
    save_transformations(transformation_params, transformation_UI, filename="./transformations.json")
    ## correctign translation 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        body_params, 
        bm, 
         ['trans' ], 
         segmentation_indices=segmentation_indices,
        num_iterations= 300  ,#config.iterations['first_stage'], 
        learning_rate=0.1
    )

    ## establishing correspondence for rotation after pose estimation 
    # # Generate mesh with optimized parameters
    body_output = bm(**body_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

      
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Pose editing ')
    print("################################") 

    smpl_vertices = optimized_mesh.vertices
    smpl_landmarks = create_smpl_dictionary(body_output)

    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices= aligned_input_vertices,
        smpl_landmarks=smpl_landmarks 
    )
    

    # Now edited_landmarks contains the updated joint positions
    print("Edited joint positions:")
    for idx, point in edited_landmarks['points'].items():
        print(f"Joint {idx}: {point}")



    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
    estimate_pose_and_update_body_params_LBFGS,
    edited_landmarks,
    optimized_params,
   config,
    device=comp_device
    )
    
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices

     

    if(verbose):

        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices, verbose=verbose)

    

     # establish correspondence manually 
    
    print("################################")
    print('Step  5.  Establish index correspondence between the input mesh and the template mesh ')
    print("################################") 
    
    if select_correspondence:
        selector = CorrespondenceSelector(aligned_input_vertices, smpl_vertices)
        correspondences = selector.run()
  
        ### 6. Optimize the full body parameters to align the input mesh to the template mesh
        
        # register key for partial or full registration 
        
    else:
        correspondences = None
        
     

main(segmentation_indices)