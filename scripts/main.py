from utils_main import *


## inputs 
obj_file_name = 'test_obj'#'3DScan_009_03_mesh_open_high_clean'
gender = 'male'  ## choose between "male", "female", and "neutral"

# model to use 

# model = 'smpl' ## choose between "smpl", smplx, and "smplh"

model_name = "smplh"
# Initialize configuration
config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)


## debug mode true or false
debug = False

def main():
    # Load model
    bm, faces = load_body_model(config)
    
    # Load parameters
    body_params, body_mesh, smpl_vertices0 = load_amass_parameters(config, bm)

    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')
    
    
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



    # #visualize_two_point_clouds_stable(smpl_vertices0, aligned_input_vertices)
    # ## translation 
    # amount = 0
    # direction = np.array([1,0,0])
    # aligned_input_vertices, transform_params = translate_aligned_points(aligned_input_vertices, transform_params, direction, amount)

      
    
    
    # # Create the GUI
    aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # Run the GUI and get the aligned vertices
    aligned_input_vertices, transformation = aligner.run()

    # # Now use aligned_vertices for visualization
    #visualize_two_point_clouds_stable(smpl_vertices0, aligned_input_vertices)
    # print("shape of the alinged input vertices", aligned_input_vertices.shape )
  
    
     

    # # # ## rotations etc 
    # axis = np.array([0,1,0])
    # angle_degrees = 180

    # transformed_mesh,_ = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
    # aligned_input_vertices  = rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)
    
    # # ## rotations etc 
    # axis = np.array([0,0,1])
    # angle_degrees = 180

    # transformed_mesh,_ = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
    # aligned_input_vertices  = rotate_vertices_around_centroid(aligned_input_vertices, axis, angle_degrees)
   
    # ## final scaling 
    
    

    # aligned_input_vertices = downsample_vertices(transformed_mesh,len(smpl_vertices0))
    # axis = np.array([0,0,1])
    # angle_degrees = 180
    # transformed_mesh,aligned_input_vertices = rotate_mesh_around_centroid(transformed_mesh, axis, angle_degrees)
     

    transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation)

    ## saving transformed mesh for final registration 
    # Method 1: Save as OBJ (most common and compatible format)
    #o3d.io.write_triangle_mesh("sit_transformed_mesh.obj", transformed_mesh)
   # o3d.io.write_triangle_mesh(f"{config.results_dir}{config.file_name}_transformed_mesh", transformed_mesh)
    #visualize_and_analyze_mesh_pointcloud(transformed_mesh, aligned_input_vertices) 

    #visualize_two_point_clouds_stable(smpl_vertices0, aligned_input_vertices)

    print('checking if ui transformation is applied to the mes')


    #visualize_two_point_clouds_stable(smpl_vertices0, np.asarray(transformed_mesh.vertices))
    
    #visualize_two_point_clouds_stable(smpl_vertices0, np.asarray(transformed_mesh.vertices))
    # Create projections
    # front_image_path, side_image_path = create_mesh_projections(
    #     transformed_mesh, 
    #     output_dir="projections",
    #     resolution=1200
    # )
    #transformed_mesh = translate_mesh_to_origin(transformed_mesh)
    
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

    optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
        body_params, 
        bm, 
       [ 'root_orient','trans', 'pose_body'],#config.to_optimize['first_stage'], # 
        num_iterations=1,#config.iterations['first_stage'], 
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

    



    ### now optimizing full
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= 1  ,#config.iterations['first_stage'], 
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
  


    ## saving the output 
    
    save_input_file = os.path.join('../results/',   f'{obj_file_name}_input_vertices')
    save_smpl_file = os.path.join('../results/', f'{obj_file_name}_smpl_vertices')

    save_vertices_numpy(aligned_input_vertices,save_input_file)
    save_vertices_numpy(smpl_vertices ,save_smpl_file)
   
     
    visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices,shift_distance=0.3)
 

    aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    ### post processing
    # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        aligned_input_vertices,
        scale_factor=50.0
    )
    

    # Assuming 'correspondence' is your correspondence array
    np.save(config.correspondence_file, correspondence)

    print("Correspondence saved as correspondence.npy")
    # Evaluate quality
    distances = evaluate_correspondence_quality(
        smpl_vertices, 
        aligned_input_vertices, 
        correspondence
    )
    
    # Visualize quality
    visualize_correspondence_quality(
        smpl_vertices, 
        aligned_input_vertices, 
        correspondence,
        output_path=config.error_file
    )

    ## visualize registration 


    # Visualize the correspondence
    visualize_sparse_to_dense_correspondence(
        smpl_vertices0,
        aligned_input_vertices,
        correspondence,
        m=15,  # Number of points to highlight
        shift_distance=1.0  # Distance to separate the point clouds
    )
  





   
if __name__ == "__main__":
    main()