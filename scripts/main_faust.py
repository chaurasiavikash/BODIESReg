
import os
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_faust import *
from utils_python.utils_pose_correction import *
 

def main(config):
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    #vertices = np.load(config.smpl_vertices)
    #visualize_point_cloud_plain(vertices) ## for presentation
    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')

    print("template prepared")
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh, original_faces, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)
    
    #visualize_two_point_clouds_plain(aligned_input_vertices, np.asarray(transformed_mesh.vertices)) 

    print("aligned mesh prepared")
    print("################################")
    print("centroid of the aligned vertices: ",np.mean(aligned_input_vertices,axis=0))
    print("centroid of the aligned mesh: ",np.mean(np.asarray(transformed_mesh.vertices),axis=0))
  
    save_vertices_numpy(aligned_input_vertices ,config.aligned_vertices)
   
    ## correctign translation 
    body_params = optimize_body_parameters(aligned_input_vertices,  
        body_params, 
        bm, 
         ['trans' ], 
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

     


    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Create mesh projections for pose detection using media pipe ')
    print("################################") 
 


    # # Create mesh projections for pose detection using media pipe
 

    projection_info = create_mesh_projections(
        transformed_mesh, 
        original_faces, 
        output_dir= config.object_dir,
        resolution=1200, 
       add_calibration=True
    )
 
 
    # # Estimate pose using projection info
    
    
    smpl_landmarks = estimate_pose_from_point_cloud(config,
        aligned_input_vertices, 
        projection_info, 
       verbose=verbose
    )
    



    
    ### first optimzing pose  
    
    #### 5. Optimize smpl keyjoints  to landmarks detected in step 4
    print("################################")
    print('Step   5.  Optimize smpl keyjoints  to landmarks detected in step 4')
    print("################################") 
    
 
    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
        body_params,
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

        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,verbose=verbose)

    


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

    #smpl_vertices = optimized_mesh.vertices
  
    if(verbose):
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0, verbose=verbose)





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
    ## saving correspondences between smpl and original vertices
     



    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence
    


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]

    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config,  verbose=verbose)
  
 

    print("Correspondence saved as correspondence.npy")
   
    # Visualize quality
    visualize_correspondence_quality(
        smpl_vertices, 
        dense_aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )


### main function completed, now we define the input output dirs and file names etc and call the main funciton 

smpl_dir = '/home/vikash/Documents/FastReg/input/MPI-FAUST/training/registrations/'  # Directory containing the input OBJ file
obj_file_name ="tr_reg_088.ply"#'3DScan_118_03_mesh_open.obj'  # Example: '3DScan_009_03_mesh_open_high_clean'

input_dir ='/home/vikash/Documents/FastReg/input/MPI-FAUST/training/scans/'
 
## load and check if the registered mesh has same origin as the ply






output_dir = "/home/vikash/Documents/FastReg/results/MPI-FAUST/training"


# Specify the gender for the body model
gender = 'neutral'  # Options: 'male', 'female', 'neutral'

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'
 

# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 1000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling = None#100000  # Target number of points after downsampling (None for no downsampling)


config = Config(obj_file_name=obj_file_name, input_dir=input_dir,smpl_dir=smpl_dir, output_dir = output_dir,gender=gender, model_name=model_name)

def load_original_and_smpl(config):
    ##
    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    original_vertices = np.asarray(original_mesh.vertices)
    smpl_mesh = o3d.io.read_triangle_mesh(config.registered_smpl_file)
    smpl_vertices = np.asarray(smpl_mesh.vertices)
    return   original_vertices,  smpl_vertices


original_vertices, smpl_vertices = load_original_and_smpl(config)


visualize_two_point_clouds_plain(original_vertices, smpl_vertices)
main(config)  # Assuming main() is your processing function



## for batch processing 
discovery = discover_mesh_files(input_dir, verbose=True)  ## discover all the files in a given folder 
input_dir = "/home/vikash/Documents/FastReg/input/colored_meshes/"
# Output will show:
# 📁 Scanning directory: /path/to/your/mesh/files/
# 🔍 Found 25 mesh files:
#    .obj: 10 files
#    .ply: 8 files
#    .stl: 3 files
#    .gltf: 2 files
#    .glb: 2 files

## use forloop or slurm protocol 
# count = 0
# for mesh_file in discovery['files']:
#     count = count+1  
#     if count>10:    ## stop the loop after 10 iterations
#         print("loop stopped")
#         break
#     obj_file_name = os.path.basename(mesh_file)
#     config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir = output_dir,gender=gender, model_name=model_name)

#     main(config) 
