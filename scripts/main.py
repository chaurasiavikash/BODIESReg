# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
BODIESReg main registration script.

Edit USER CONFIGURATION below, then run:
    python scripts/main.py

Common use:
    1. Put scan mesh files in INPUT_DIR.
    2. Choose OBJ_FILE_NAME for one scan, or leave it empty to process all files in INPUT_DIR.
    3. Choose MODE = "auto" for automatic registration or MODE = "manual" for GUI-assisted registration.
    4. Optional: provide saved parameters/transformations for fast batch processing in one scanner coordinate system.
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

# Body model family.
# Options:
#   "smpl"  - body only
#   "smplh" - body + hands
#   "smplx" - body + hands + face
MODEL_NAME = 'smplh'

# Input/output folders.
# INPUT_DIR should contain mesh files such as .obj, .ply, .stl, .off, .gltf, or .glb.
# OUTPUT_DIR receives one result folder per scan, named from mesh filename.
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"

# Scan filename inside INPUT_DIR.
# Use one filename, for example:
#   OBJ_FILE_NAME = "subject01.obj"
# Leave empty to process every non-hidden file in INPUT_DIR sequentially:
#   OBJ_FILE_NAME = ""
OBJ_FILE_NAME = "colored_data.obj"

# Input scan coordinate unit.
# Use "auto" to infer meters, centimeters, or millimeters from robust body extent.
# Set "m", "cm", or "mm" to override automatic detection.
INPUT_UNIT = "auto"

# Body model gender.
# Must match available model folder under support_data/body_models.
# Common options: "neutral", "male", "female".
GENDER = "neutral"

# Registration mode.
#   "auto"   - projection-based automatic pose estimate, no GUI selection
#   "manual" - GUI vertex aligner, pose editor, and correspondence selector
MODE = "auto"

# Show intermediate point-cloud visualizations and extra progress output.
VERBOSE = False

# Step 6 optimizer budget.
# NUM_ITERATIONS is total Step 6 iterations.
# First NUM_ADAM_ITERATIONS use Adam.
# Remaining iterations use LBFGS:
#   LBFGS iterations = max(0, NUM_ITERATIONS - NUM_ADAM_ITERATIONS)
# For Adam-only behavior, set NUM_ADAM_ITERATIONS = NUM_ITERATIONS.
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450

# Step 8 dense-correspondence fine-tuning iterations.
# Increase for final publication-quality polish. Decrease for quick tests.
FINE_TUNE_ITERATIONS = 1000

# Point count for registration.
# None means use runtime default from hardware profile.
# Use an integer such as 10000 for fixed downsampling.
DOWNSAMPLING = None

# Optional saved SMPL parameters.
# Use None for initialization from the body model's static rest pose:
#   CUSTOM_PARAMETERS = None
# Use path to a saved parameters.pt to start from an existing registration:
#   CUSTOM_PARAMETERS = "./results/example/parameters.pt"
CUSTOM_PARAMETERS =   None#"./results/s03_Kick_17_person0_frame0/parameters.pt"

# Optional saved original-to-SMPL transform.
# Use None to calculate Step 2 alignment from current scan:
#   CUSTOM_TRANSFORMATION = None
# Use path to a saved transformation.json for fast batch processing when scans share coordinate system:
#   CUSTOM_TRANSFORMATION = "./results/example/transformation.json"
CUSTOM_TRANSFORMATION = None #"./results/s03_Kick_17_person0_frame0/transformation.json"

# Optional saved UI transform from manual vertex aligner.
# Use None if no manual UI transform should be reused.
# If provided, transformation order is:
#   transformation first, then transformation_UI.
CUSTOM_TRANSFORMATION_UI = None  # Example: "./results/example/transformation_UI.json"
 
 

if MODE == "manual" and "BODIESREG_DEVICE" not in os.environ:
    os.environ["BODIESREG_DEVICE"] = "cpu"    # "auto", "cuda", or "mps" can be used for hardware experiments.
    os.environ["BODIESREG_DISABLE_MPS"] = "1"
    os.environ.setdefault("BODIESREG_THREAD_MODE", "safe")         # "safe", "balanced", or "max".

from utils_python.utils_config import Config

import time
start_time = time.time()

try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline

config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME,
        input_unit=INPUT_UNIT,
    ) 
def main(config):
    """Run one registration job from the user configuration above."""
    print("################################")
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

    if OBJ_FILE_NAME == "":
        # Empty OBJ_FILE_NAME means sequential batch mode. Multiprocessing lives in batch_processor.py.
        for file in sorted(os.listdir(INPUT_DIR)):
            file_path = os.path.join(INPUT_DIR, file)
            if file.startswith(".") or not os.path.isfile(file_path):
                continue
            print(f"Processing mesh: {file}")
            config = Config(
                obj_file_name=file,
                input_dir=INPUT_DIR,
                output_dir=OUTPUT_DIR,
                gender=GENDER,
                model_name=MODEL_NAME,
                input_unit=INPUT_UNIT,
            )
            main(config)
    else:
        config = Config(
            obj_file_name=OBJ_FILE_NAME,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME,
            input_unit=INPUT_UNIT,
        )
        main(config)

    end_time = time.time()
    print(f"Total execution time: {end_time - start_time:.2f} seconds")
