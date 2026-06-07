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
sys.path.insert(0, project_root)

from utils_python.utils_main import *
from pipeline_runner import run_pipeline


# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Body model type
MODEL_NAME = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "/scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_01/"
OUTPUT_DIR = "/scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_01_registered/"
OBJ_FILE_NAME = "3DScan_002_01_mesh_open.obj"
GENDER = "female"

# Pipeline settings
VERBOSE = True  # Show intermediate steps
NUM_ITERATIONS = 3000  # Registration iterations
DOWNSAMPLING = None  # Point count (None = no downsampling)

# Job selection (if using job list)
USE_JOB_LIST = False
JOB_LINE_NUMBER = 1  # Line in job_list_sorted_by_error.txt

# ──────────────────────────────────────────────────────────────────────────────


def load_config_from_line(line_number):
    """Load config from job list by line number."""
    with open("./scripts/job_list_sorted_by_error.txt", "r") as file:
        for i, line in enumerate(file, start=1):
            if i == line_number:
                person_id, pose_id = line.strip().split(",")
                try:
                    paths = setup_paths(person_id, pose_id)
                    return Config(
                        obj_file_name=paths['obj_file_name'],
                        input_dir=paths['input_dir'],
                        output_dir=paths['output_dir'],
                        gender=paths['gender'],
                        model_name=MODEL_NAME
                    )
                except Exception as e:
                    print(f"Error loading line {line_number}: {e}")
                    return None
    return None


def main():
    # Load config
    if USE_JOB_LIST:
        config = load_config_from_line(JOB_LINE_NUMBER)
        if config is None:
            print("Failed to load config from job list")
            return
    else:
        config = Config(
            obj_file_name=OBJ_FILE_NAME,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME
        )

    if VERBOSE:
        print(f"Config loaded: {config.obj_file}")

    # Run pipeline in auto mode
    run_pipeline(
        mode='auto',
        verbose=VERBOSE,
        config=config,
        num_iterations=NUM_ITERATIONS,
        downsampling=DOWNSAMPLING
    )


if __name__ == "__main__":
    main()
