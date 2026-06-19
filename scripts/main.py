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

from utils_python.utils_main import *
 

try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline

# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Body model type
MODEL_NAME = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "s04_HoldingHands_3_person1_frame0.obj"  # Example OBJ file name (without path)
GENDER = "neutral"
MODE = "manual"  # 'auto' for automatic registration, 'manual' for step-by-step control
# Pipeline settings
VERBOSE = True  # Show intermediate steps
NUM_ITERATIONS = 500  # Step 6 total registration iterations
NUM_ADAM_ITERATIONS = 10  # Remaining Step 6 iterations use LBFGS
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
    # Load config
  
    if VERBOSE:
        print(f"Config loaded: {config.obj_file}")

    # Run pipeline in manual mode
    run_pipeline(
        mode=MODE,
        verbose=VERBOSE,
        config=config,
        num_iterations=NUM_ITERATIONS,
        adam_iterations=NUM_ADAM_ITERATIONS,
        lbfgs_iterations=max(0, NUM_ITERATIONS - NUM_ADAM_ITERATIONS),
        fine_tune_iterations=FINE_TUNE_ITERATIONS,
        downsampling=DOWNSAMPLING
    )


if __name__ == "__main__":
    main()
    
