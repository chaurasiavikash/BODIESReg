"""
FastReg Pipeline - Auto Mode

Automatic mesh registration with projection-based pose estimation.

Configure settings below, then run:
    python scripts/main.py
"""

import os
import sys

# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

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
MODE = "auto"  # 'auto' for automatic registration, 'manual' for step-by-step control
# Pipeline settings
VERBOSE =  True  # Show intermediate steps
NUM_ITERATIONS = 300  # Step 6 total registration iterations
NUM_ADAM_ITERATIONS = 100  # Remaining Step 6 iterations use LBFGS
FINE_TUNE_ITERATIONS = 100  # Step 8 correspondence fine-tuning iterations
DOWNSAMPLING = None  # Point count (None = no downsampling)
 
CUSTOM_PARAMETERS =  "./results/s03_Kick_17_person0_frame0/parameters.pt"  # Set to True to run custom pose creation instead of full pipeline
CUSTOM_TRANSFORMATION = "./results/s03_Kick_17_person0_frame0/transformation.json"  # Set to True to run custom transformation instead of full pipeline
CUSTOM_TRANSFORMATION_UI = None  # "./results/s03_Kick_17_person0_frame0/transformation_UI.json"  # Set to True to run custom transformation UI instead of full pipeline
 
if MODE == "manual" and "FASTREG_DEVICE" not in os.environ:
    os.environ["FASTREG_DEVICE"] = "cpu"
    os.environ["FASTREG_DISABLE_MPS"] = "1"
    os.environ.setdefault("FASTREG_THREAD_MODE", "safe")

from utils_python.utils_main import *


try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline

config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 
def main():
    # Load config
  
    print("################################")
    # Run pipeline in manual mode
    run_pipeline(
        mode=MODE,
        verbose=VERBOSE,
        config=config,
        num_iterations=NUM_ITERATIONS,
        adam_iterations=NUM_ADAM_ITERATIONS,
        lbfgs_iterations=max(0, NUM_ITERATIONS - NUM_ADAM_ITERATIONS),
        fine_tune_iterations=FINE_TUNE_ITERATIONS,
        custom_parameters=CUSTOM_PARAMETERS,
        custom_transformation=CUSTOM_TRANSFORMATION,
        custom_transformation_UI=CUSTOM_TRANSFORMATION_UI
    )


if __name__ == "__main__":
    main()
    
