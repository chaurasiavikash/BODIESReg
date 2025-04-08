from utils_main import *
from utils_pose_correction  import *

## inputs 
obj_file_name =  "3DScan_118_01_mesh_open"#"3DScan_107_01_x2_mesh_open"# '3DScan_009_01_mesh_open'# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'male'  ## choose between "male", "female", and "neutral"

model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"





## debug mode true or false
debug = True
num_iterations = 7000
downsampling = None    
#downsampling = 100000


## registration process beings

def cleanup_gpu_memory():
    # Delete all variables that might be holding tensors
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) or (hasattr(obj, 'data') and torch.is_tensor(obj.data)):
                del obj
        except:
            pass
    
    # Run garbage collection
    gc.collect()
    
    # Clear CUDA cache
    torch.cuda.empty_cache()
    
    # Print memory stats
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU memory cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# Use this after your optimization
cleanup_gpu_memory()


def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)

    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_data =load_and_align_mesh(config, smpl_vertices0, input_file=config.obj_file,   return_transform=True) 
    
    aligned_input_vertices = aligned_data[0]
    transform_params = aligned_data[1]
    
 
    # Transform the original mesh (skip visualization)
    transformed_mesh = transform_obj_without_visualization(
        config.obj_file, 
        transform_params 
    )


    aligned_input_vertices,transformation = mass_preserving_scale(aligned_input_vertices, smpl_vertices0)
    transformed_mesh = apply_transformation_to_mesh(transformed_mesh,transformation)

    # if(gender=="male"):
    #     axis = np.array([0,0,1])
    #     angle_degrees = 180

    #     transformed_mesh,_ = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
    #     aligned_input_vertices  = rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)

    

    ## correctign translation 
    body_params = optimize_body_parameters(aligned_input_vertices,  
        body_params, 
        bm, 
         ['trans' ], 
        num_iterations= 500  ,#config.iterations['first_stage'], 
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

     


    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    # aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # # Run the GUI and get the aligned vertices
    # aligned_input_vertices, transformation = aligner.run()

     
    # transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation)

 
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Create mesh projections for pose detection using media pipe ')
    print("################################") 
    projection_info = create_mesh_projections(
        transformed_mesh, 
        obj_file_name,
        output_dir= '../results',
        resolution=1200, 
       add_calibration=True
    )
 
 
    # # Estimate pose using projection info
    
    
    smpl_landmarks = estimate_pose_from_point_cloud(
        aligned_input_vertices, 
        projection_info,
        output_dir='../results',
       debug=debug
    )
    



    
    ### first optimzing pose  
    
    #### 5. Optimize smpl keyjoints  to landmarks detected in step 4
    print("################################")
    print('Step   5.  Optimize smpl keyjoints  to landmarks detected in step 4')
    print("################################") 
    # optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
    #     body_params, 
    #     bm, 
    #    [ 'root_orient','trans', 'pose_body'],#config.to_optimize['first_stage'], # 
    #     num_iterations= num_iterations,#config.iterations['first_stage'], 
    #     learning_rate=0.01
    # )
    

    optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
       body_params, 
        bm, 
       [  'root_orient'],#
        num_iterations= 500,#config.iterations['first_stage'], 
        learning_rate=0.01
    )
 
 
    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
    estimate_pose_and_update_body_params_LBFGS,
    smpl_landmarks,
    optimized_params,
    config.vposer_expr_dir,
    bm,#config.vposer_body_model_dir,
    device=comp_device
    )
    
    # Clear PyTorch cache
    cleanup_gpu_memory()
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )

    smpl_vertices = optimized_mesh.vertices
    

     

    if(debug):

        visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices,output_path=f'../results/{obj_file_name}.png')

    


    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
        learning_rate=0.005
    )
    
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
  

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
    
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    smpl_vertices = optimized_mesh.vertices
  
    if(debug):
        visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices,shift_distance=0.3)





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
    np.save(config.correspondence_file, correspondence)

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


    # Visualize the correspondence
    visualize_sparse_to_dense_correspondence(
        smpl_vertices0,
        dense_aligned_input_vertices,
        correspondence,
        m=15,  # Number of points to highlight
        shift_distance=1.0, debug = debug  # Distance to separate the point clouds
    )
  




    ## saving the output 
    
    save_input_file = os.path.join('../results/',   f'{obj_file_name}_input_vertices')
    save_smpl_file = os.path.join('../results/', f'{obj_file_name}_smpl_vertices')

    save_vertices_numpy(aligned_input_vertices,save_input_file)
    save_vertices_numpy(smpl_vertices ,save_smpl_file)
    



# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 


import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(len(obj_list)):
    # Start timing this iteration
    iter_start_time = time.time()
    
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender = gender_list[i]
    # Initialize configuration
    debug=False
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.A_pose_dir}{obj_file_name}.obj"
    main()
    
    # End timing and record
    iter_end_time = time.time()
    elapsed_time = iter_end_time - iter_start_time
    execution_times.append(elapsed_time)
    
    print(f"Time taken for {obj_file_name}: {elapsed_time:.2f} seconds")

# Print summary statistics
total_time = time.time() - total_start_time
print("\n################################")
print("Execution Summary:")
print(f"Total time: {total_time:.2f} seconds")
print(f"Average time per item: {sum(execution_times)/len(execution_times):.2f} seconds")
print(f"Fastest: {min(execution_times):.2f} seconds")
print(f"Slowest: {max(execution_times):.2f} seconds")

# Print individual times
print("\nIndividual processing times:")
for i, t in enumerate(execution_times):
    print(f"{obj_list[i]}: {t:.2f} seconds")
