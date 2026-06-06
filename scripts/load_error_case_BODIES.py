
import os
import sys
import numpy as np

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_correspondence_visualizer import *

# ── BODIES dataset paths ────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/FastReg/input/sit_pose/'
OUTPUT_DIR          = '/home/vikash/Documents/FastReg/results/'
PROCESSED_FILES_LOG = '/home/vikash/Documents/FastReg/input/sit_pose/processed_files.txt'
GENDER              = 'male'
MODEL_NAME          = 'smplh'

SORTED_LIST_PATH = PROCESSED_FILES_LOG

# ──────────────────────────────────────────────────────────────────────────────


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

    print(f"Line {line_number} not found in {SORTED_LIST_PATH}")
    return None


# ----------------------
# User Inputs
# ----------------------
LINE_NUMBER = 6 # 1-indexed line in processed_files_sorted_by_error.txt

config = load_config_from_line(LINE_NUMBER)

# Specify the body model to use
model_name = MODEL_NAME  # Options: 'smpl', 'smplx', 'smplh'


def main(config):
    smpl_transformed_vertices    = np.load(config.transformed_smpl_vertices)
    original_registered_vertices = np.load(config.registered_vertices)

    print(f"Input vertices : {original_registered_vertices.shape}")
    print(f"SMPL  vertices : {smpl_transformed_vertices.shape}")

    # Derive output path next to the results for this scan
    base_name    = os.path.splitext(config.file_name)[0]
    output_html  = os.path.join(config.object_dir, base_name + '_viewer.html')

    from utils_python.generate_viewer_html import generate_correspondence_viewer
    generate_correspondence_viewer(
        smpl_vertices = smpl_transformed_vertices,
        scan_vertices = original_registered_vertices,
        output_path   = output_html,
        auto_open     = True,
    )



if __name__ == "__main__":
    config = load_config_from_line(LINE_NUMBER)
    if config is not None:
        main(config)
