"""
FastReg Pipeline - Manual Mode

Interactive mesh registration with GUI-based pose editing.

Configure settings below, then run:
    python scripts/main_gui.py
"""

import os
import sys

# Add project root to path for imports (to find utils_python)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from utils_python.utils_main import *
try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# Dataset paths (IMAR/BODIES)
INPUT_DIR = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered_manual'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER = 'neutral'
MODEL_NAME = 'smplx'

IMAR_DIR = os.path.dirname(PROCESSED_FILES_LOG)
SORTED_LIST_PATH = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error.txt')

# Pipeline settings
VERBOSE = True  # Show intermediate steps
NUM_ITERATIONS = 30  # Registration iterations
DOWNSAMPLING = None  # Point count (None = no downsampling)

# Job selection
JOB_LINE_NUMBER = 477  # Line in processed_files_sorted_by_error.txt

# ──────────────────────────────────────────────────────────────────────────────


def load_config_from_line(line_number):
    """Load config from job list by line number."""
    if not os.path.exists(SORTED_LIST_PATH):
        print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
        return None

    with open(SORTED_LIST_PATH, "r") as f:
        for i, line in enumerate(f, start=1):
            if i == line_number:
                obj_file_name = line.strip()
                if not obj_file_name.endswith('.obj'):
                    obj_file_name += '.obj'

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

    print(f"Line {line_number} not found in {SORTED_LIST_PATH}")
    return None


def main():
    # Load config
    config = load_config_from_line(JOB_LINE_NUMBER)
    if config is None:
        print("Failed to load config from job list")
        return

    if VERBOSE:
        print(f"Config loaded: {config.obj_file}")

    # Run pipeline in manual mode
    run_pipeline(
        mode='manual',
        verbose=VERBOSE,
        config=config,
        num_iterations=NUM_ITERATIONS,
        downsampling=DOWNSAMPLING
    )


if __name__ == "__main__":
    main()
