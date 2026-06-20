"""
FastReg Pipeline - Auto Mode

Automatic mesh registration with projection-based pose estimation.

Configure settings below, then run:
    python scripts/main.py
"""

import os
import sys
import trimesh
# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils_python.utils_main import *
from utils_python.utils_pose_editor import * 
from utils_python.utils_aligner import *
from utils_python.utils_pose_correction import *
try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline

# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Body model type
MODEL_NAME = 'smpl'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "s04_HoldingHands_3_person1_frame0.obj"  # Example OBJ file name (without path)
GENDER = "neutral"
MODE = "auto"  # 'auto' for automatic registration, 'manual' for step-by-step control
# Pipeline settings
VERBOSE = False  # Show intermediate steps
NUM_ITERATIONS = 200  # Step 6 total registration iterations
NUM_ADAM_ITERATIONS = 100  # Remaining Step 6 iterations use LBFGS
FINE_TUNE_ITERATIONS = 100  # Step 8 correspondence fine-tuning iterations
DOWNSAMPLING = None  # Point count (None = no downsampling)
 
config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 

def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    body_output = bm(**body_params)
    smpl_landmarks = create_smpl_dictionary(body_output)

    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices=smpl_vertices0,
        smpl_landmarks=smpl_landmarks
    )
    cleanup_gui_resources("pose editor", sleep_seconds=0.2)

    
    print("Edited joint positions:")
    for idx, point in edited_landmarks['points'].items():
        print(f"  Joint {idx}: {point}")

    
    print("################################")
    print('Step 5. Optimizing with edited landmarks')
    print("################################")

    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        edited_landmarks,
        body_params,
        config,
        device=comp_device
    )
    
    torch.save(optimized_params, os.path.join(OUTPUT_DIR, "custom_params.pt"))
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )


    custom_vertices = optimized_mesh.vertices
     
    visualize_two_point_clouds_plain(smpl_vertices0, custom_vertices ) 

if __name__ == "__main__":
    main()
 

 