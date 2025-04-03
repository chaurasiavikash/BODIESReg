from utils_main import *
from utils_gui  import *

original_directory = os.getcwd()
## inputs 
## inputs 
obj_file_name = 'test_obj'# '3DScan_009_03_mesh_open_high_clean'  ## file name without extension
gender = 'male'  ## choose between "male", "female", and "neutral"

# model to use 

 
model_name = "smplh"  ## choose between "smpl", smplx, and "smplh"

## debug mode true or false
debug = True
num_iterations = 1
downsampling = None    
#downsampling = 100000


## registration process beings
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, body_mesh, smpl_vertices0 = load_amass_parameters(config, bm)

    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file

    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_data =load_and_align_mesh(config, smpl_vertices0, input_file=config.obj_file, return_transform=True) 
    
    aligned_input_vertices = aligned_data[0]
    transform_params = aligned_data[1]
    
 
    # Transform the original mesh (skip visualization)
    transformed_mesh = transform_obj_without_visualization(
        config.obj_file, 
        transform_params 
    )


    aligned_input_vertices,transformation = mass_preserving_scale(aligned_input_vertices, smpl_vertices0)
    transformed_mesh = apply_transformation_to_mesh(transformed_mesh,transformation)


 
    
    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    # Align the point clouds
    aligned_input_vertices, transformation = align_point_clouds(
        aligned_input_vertices, 
        smpl_vertices0, 
        config.html_folder
    )
    
    os.chdir(original_directory)
     

    transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation)

 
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
    optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
        body_params, 
        bm, 
       [ 'root_orient','trans', 'pose_body'],#config.to_optimize['first_stage'], # 
        num_iterations= num_iterations,#config.iterations['first_stage'], 
        learning_rate=0.01
    )
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )

    smpl_vertices = optimized_mesh.vertices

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
    
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    smpl_vertices = optimized_mesh.vertices
  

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
        output_path=config.error_file
    )

    ## visualize registration 


    # Visualize the correspondence
    visualize_sparse_to_dense_correspondence(
        smpl_vertices0,
        dense_aligned_input_vertices,
        correspondence,
        m=15,  # Number of points to highlight
        shift_distance=1.0  # Distance to separate the point clouds
    )
  




    ## saving the output 
    
    save_input_file = os.path.join('../results/',   f'{obj_file_name}_input_vertices')
    save_smpl_file = os.path.join('../results/', f'{obj_file_name}_smpl_vertices')

    save_vertices_numpy(aligned_input_vertices,save_input_file)
    save_vertices_numpy(smpl_vertices ,save_smpl_file)
   
     





   
if __name__ == "__main__":
    main()