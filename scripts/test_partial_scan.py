#from utils_main import *
from utils_partial_scan import *
from utils_pose_correction import *
from utils_pose_editor import *
#from utils_transformation_gui  import *
## inputs 
obj_file_name = "3DScan_010_01_mesh_open"# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'female'  ## choose between "male", "female", and "neutral"

# model to use 

 
model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"

## debug mode true or false

num_iterations = 3000

num_iterations_correspondence = 1000
num_iterations_pose = 1000
downsampling = None    
#downsampling = 100000




def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    #temp_params = torch.load('MRI_optimized_params.pth')
     
    #body_params['pose_body'] = temp_params['pose_body']
     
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

    #aligned_input_vertices, original_vertices, transformed_mesh,transformation_1 = load_align_and_transform_mesh(config, smpl_vertices0)
    
    aligned_input_vertices, original_vertices, _, transformed_mesh, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0[segmentation_indices], desired_resolution=desired_resolution)
 
    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 

    
     

    # # ##
    # optimized_params = optimize_body_parameters(aligned_input_vertices,  
    #     body_params, 
    #     bm, 
    #      [ 'root_orient' ], 
    #      segmentation_indices,
    #     num_iterations= 1500  ,#config.iterations['first_stage'], 
    #     learning_rate=0.1
    # )
     
     
    ## 

    optimized_params = body_params
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )


    smpl_vertices = optimized_mesh.vertices
    
     
    # hard coded rotation 
    angle_degrees = 0
    axis = np.array([0, 0, 1])  # Rotate around the y-axis
    if(i==1):

         aligned_input_vertices  =rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)
    if(i==3):

         aligned_input_vertices  =rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)

    if(debug):
       
        aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices  )
    
    # # Run the GUI and get the aligned vertices
        aligned_input_vertices, transformation_UI = aligner.run()

     
    # transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation_UI)

       

    ## UI for pose correction
    print("################################")
    print('Step  4.  Apply the pose correction using the UI')
  
    
 
#    # Launch the interactive editor
    if (edit_joints):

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
        estimate_pose_and_update_body_params_LBFGS_test,
        edited_landmarks,
        optimized_params,
        config.vposer_expr_dir,
        bm,#config.vposer_body_model_dir,
        device=comp_device
        )

        if(debug):
            # # Generate mesh with optimized parameters
            body_output = bm(**optimized_params)
            optimized_mesh = trimesh.Trimesh(
                vertices=c2c(body_output.v[0]), 
                faces=faces, 
                vertex_colors=np.tile(colors['red'], (6890, 1))
            )

            smpl_vertices = optimized_mesh.vertices
            visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0.3)

    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        segmentation_indices,
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
        learning_rate=0.05
    )
    
    

    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices[segmentation_indices]
    
 
    #torch.save(optimized_params, config.optimized_params_file)
    # shapes after full optimization 
    print('shapes after full optimization')
    #visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices  ,output_path=f'../results/{obj_file_name}.png')

    ## establishing correspondence and fintuning and refitting 

    ### 7. Establish index correspondence between the input mesh and the template mesh 
    print("################################")
    print('Step  7.  Establish index correspondence between the input mesh and the template mesh ')
    print("################################") 

    dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    ### post processing
    # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    
    
    ## extracting the corresponding vertices on the original mesh
    target_vertices = dense_aligned_input_vertices[correspondence]


    ## 8. Optimize the full body parameters to align the input mesh to the template mesh using the correspondence
    print("################################")
    print('Step  8.  Optimize the full body parameters to align the input mesh to the template mesh using the correspondence')
    print("################################") 
    optimized_params = finetune_optimized_body_parameters(target_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        segmentation_indices,
        num_iterations= 1000  ,#config.iterations['first_stage'], 
        learning_rate=0.005
    )

    
   # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    

    smpl_vertices = optimized_mesh.vertices[segmentation_indices]

 



    if(debug):
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0.3)


    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  9.  Evaluate the quality of the correspondence')
    print("################################") 
     # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    # Assuming 'correspondence' is your correspondence array
    
    ## saving files for the next steps 
    np.save(config.correspondence_file, correspondence)
    
     
     
    
 

    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    #smpl_to_original(bm,optimized_params,smpl_vertices, original_target_vertices, correspondence,transformation,config,debug)
  
    if(debug):
        visualize_two_point_clouds_plain(original_target_vertices, smpl_vertices,shift_distance=0.3)
 


    print("Correspondence saved as correspondence.npy")
    # Evaluate quality
    # distances = evaluate_correspondence_quality(
    #     smpl_vertices, 
    #     aligned_input_vertices, 
    #     correspondence
    # )
    
    # Visualize quality
    visualize_correspondence_quality(
        smpl_vertices, 
        dense_aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, debug = debug
    )

    ## visualize registration 


  
 
 

## registration process beings
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


# model to use 
obj_list = ['3DScan_118_01_mesh_open_hands.obj',
            "3DScan_107_01_x2_mesh_open_hands.obj",
            "3DScan_010_01_mesh_open_hands.obj",
            "3DScan_009_01_mesh_open_hands.obj"]

gender_list = ["male", "male","female","female"] 

# # model to use 
obj_list = ['3DScan_118_03_mesh_open_legs.obj',"3DScan_107_03_mesh_open_legs.obj",
            "3DScan_010_03_mesh_open_legs.obj","3DScan_009_03_mesh_open_legs.obj"]

gender_list = ["male", "male","female","female"] 
## available segmentation keys
#available_segmentation_keys = ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot', 'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightArm', 'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 'rightForeArm', 'neck', 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips']


segmentation_keys = ['leftLeg', 
                    'leftToeBase',
                    'leftFoot',
                    'leftUpLeg',
                    'rightLeg',  # Fixed typo from "reftLeg" 
                    'rightToeBase',
                    'rightFoot',
                    'rightUpLeg',
                    'hips'] 


# segmentation_keys = ['rightHand',
#                    'rightForeArm']
with open('smpl_vert_segmentation.json', 'r') as f:
    segmentation_dict = json.load(f)
    
    # Initialize an empty list to store all indices
    segmentation_indices = []
    
    # Loop through each key and collect indices
    for key in segmentation_keys:
        if key in segmentation_dict:
            segmentation_indices.extend(segmentation_dict[key])
        else:
            print(f"Warning: Key '{key}' not found in segmentation dictionary")
    
    # Optional: remove duplicates if any vertices appear in multiple body parts
    segmentation_indices = np.unique(segmentation_indices)


desired_resolution = 10000


import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in  range(0,1) :
    # Start timing this iteration
    iter_start_time = time.time()
    
    i = 1
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender =  gender_list[i]
    # Initialize configuration
     
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.partial_scan_dir}{obj_file_name}"

    debug = True
    edit_joints = True
    main()
