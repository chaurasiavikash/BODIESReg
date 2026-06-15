"""
FastReg Pipeline - Auto Mode

Automatic mesh registration with projection-based pose estimation.

Configure settings below, then run:
    python scripts/main.py
"""

import os
import sys

def configure_preimport_threads():
    thread_mode = os.getenv("FASTREG_THREAD_MODE", "safe").lower()
    if thread_mode == "max":
        return
    if thread_mode == "balanced":
        thread_count = str(min(4, os.cpu_count() or 1))
    else:
        thread_count = "1"

    for env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(env_name, thread_count)


configure_preimport_threads()

# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from utils_python.utils_main import *


# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Body model type
MODEL_NAME = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "s03_Kick_17_person0_frame0.obj"  # Example OBJ file name (without path)
GENDER = "neutral"

# Pipeline settings
VERBOSE = True  # Show intermediate steps
NUM_ITERATIONS = 300  # Registration iterations
DOWNSAMPLING = None  # None uses the hardware-aware runtime default
 
config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 
# def main():
#     # Load config
  
#     if VERBOSE:
#         print(f"Config loaded: {config.obj_file}")

#     # Run pipeline in auto mode
#     run_pipeline(
#         mode='auto',
#         verbose=VERBOSE,
#         config=config,
#         num_iterations=NUM_ITERATIONS,
#         downsampling=DOWNSAMPLING
#     )


# if __name__ == "__main__":
#     main()
 
def main():
    runtime_config = make_runtime_config()
    torch_thread_count = apply_runtime_thread_settings(runtime_config)
    print_runtime_config(runtime_config)
    print(f"  torch_threads: {torch_thread_count}")

    # Load model
    verbose = True
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    

    # loading input data with Open3D only
    original_mesh, original_vertices, original_faces = load_mesh_open3d(config.obj_file)

    downsampling = runtime_config.downsampling if DOWNSAMPLING is None else DOWNSAMPLING
    if downsampling is not None and len(original_vertices) > downsampling:
        aligned_input_vertices = downsample_original_vertices(
            original_mesh,
            config,
            len(original_vertices),
            downsampling
        )
    else:
        aligned_input_vertices = original_vertices
    transformed_mesh = original_mesh
    smpl_vertices = smpl_vertices0
    transformation = None
 


    
    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
         body_params, 
         bm, 
         config.to_optimize['first_stage'], 
         num_iterations=NUM_ITERATIONS,
         learning_rate=0.005,
         runtime_config=runtime_config
     )
#     optimized_params = optimize_body_parameters_decaying(
#     aligned_input_vertices,
#     body_params,
#     bm,
#     config.to_optimize['first_stage'],
#     num_iterations=num_iterations,
#     learning_rate=0.02,
#     num_stages=5,
#     param_weight_bases={
#         'betas':     10.0,
#         'pose_body': 1.0e-5,
#         'pose_hand': 1.0e-5,
#     },
#     data_weight_base=800.0,
# )
    
    
    # Generate optimized vertices with Open3D-only mesh handling.
    body_output = bm(**optimized_params)
    optimized_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['red'])
    smpl_vertices = open3d_mesh_vertices(optimized_mesh)
  
 
     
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
    original_target_vertices = aligned_input_vertices[correspondence]
    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=False)
    
    visualize_correspondence_quality(
        smpl_vertices, 
         aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )
 
 
if __name__ == "__main__":
    main()
