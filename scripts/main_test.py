
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'   # GPU 0 occupied, use GPU 1 (free)
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
#from utils_python.utils_slrum import *
 

# Specify the body model to use
model_name = 'smplx'  # Options: 'smpl', 'smplx', 'smplh'

# ── Paths (mirror main_CHI3D.py) ─────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'
SORTED_LIST_PATH    = '/home/vikash/Documents/imar_project/processed_files_sorted_by_max_joint_error.txt'

model_name = 'smplx'  # Options: 'smpl', 'smplx', 'smplh'   
MODEL_NAME = model_name

config = None
num_iterations = 3000  # Number of registration iterations
downsampling = None

def load_config_from_line(line_number):
    """
    Load config from a specific line in processed_files_sorted_by_error.txt.
    Each line is an OBJ file name (with or without .obj extension).

    Args:
        line_number: Line number (1-indexed) in processed_files_sorted_by_error.txt

    Returns:
        config: Config object for that job, or None on failure
    """
    if not os.path.exists(SORTED_LIST_PATH):
        print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
        return None

    with open(SORTED_LIST_PATH, "r") as f:
        for i, line in enumerate(f, start=1):
            if i == line_number:
                obj_file_name = line.strip()
                if not obj_file_name.endswith('.obj'):
                    obj_file_name += '.obj'

                print(f"Loading job from line {line_number}: {obj_file_name}")

                try:
                    cfg = Config(
                        obj_file_name=obj_file_name,
                        input_dir=INPUT_DIR,
                        output_dir=OUTPUT_DIR,
                        gender=GENDER,
                        model_name=MODEL_NAME
                    )
                    return cfg
                except Exception as e:
                    print(f"Error creating config for {obj_file_name}: {e}")
                    return None
 
    return None

 

# specifiy the path of the input mesh 
 
def main():
    # Load model
    verbose = True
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
    aligned_input_vertices, original_vertices, _, transformed_mesh,original_faces, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

 
    

    ## correcting translation
    # body_params = optimize_body_parameters(aligned_input_vertices,
    #     body_params,
    #     bm,
    #     ['trans' ],
    #     num_iterations= 300  ,#config.iterations['first_stage'],
    #     learning_rate=0.1
    # )

    # ## establishing correspondence for rotation after pose estimation 
    # # # Generate mesh with optimized parameters
    # body_output = bm(**body_params)
    # optimized_mesh = trimesh.Trimesh(
    #     vertices=c2c(body_output.v[0]), 
    #     faces=faces, 
    #     vertex_colors=np.tile(colors['red'], (6890, 1))
    # )
    # smpl_vertices = optimized_mesh.vertices
   
    smpl_vertices = smpl_vertices0
     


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
         body_params, 
         bm, 
         config.to_optimize['first_stage'], 
         num_iterations= num_iterations,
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
  
 
     
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    
 
    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  9.  Evaluate the quality of the correspondence')
    print("################################") 
     # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        aligned_input_vertices,
        scale_factor=50.0
    )
    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=False)
    
    visualize_correspondence_quality(
        smpl_vertices, 
         aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )
 
LINE_NUMBER = 657 # 1-indexed line in processed_files_sorted_by_error.txt

config = load_config_from_line(LINE_NUMBER)
   
 
if __name__ == "__main__":
    main()

 