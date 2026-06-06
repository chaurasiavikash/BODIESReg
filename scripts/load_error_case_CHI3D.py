
import os
import sys
import numpy as np

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
IMAR_DIR            = '/home/vikash/Documents/imar_project'
SORTED_LIST_PATH    = os.path.join(IMAR_DIR, 'processed_files_sorted_by_max_joint_error.txt')
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'
# ─────────────────────────────────────────────────────────────────────────────

# ── Change this to inspect a different case ───────────────────────────────────
LINE_NUMBER = 600 # 1 = worst error, last line = best error
# ─────────────────────────────────────────────────────────────────────────────

def load_config_from_line(line_number):
    """Load Config for the file at line_number in the error-sorted list."""
    if not os.path.exists(SORTED_LIST_PATH):
        print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
        print("Run error_analysis.py first.")
        return None

    with open(SORTED_LIST_PATH, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]

    total = len(lines)
    if line_number < 1 or line_number > total:
        print(f"ERROR: line_number {line_number} out of range (1–{total})")
        return None

    obj_file_name = lines[line_number - 1]
    print(f"Loading line {line_number}/{total}: {obj_file_name}")

    config = Config(
        obj_file_name=obj_file_name,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    )
    return config


def main(config):
    
   
    # ── Load aligned input and correspondence ─────────────────────────────────
    aligned_input_vertices = np.load(config.aligned_vertices)
    smpl_vertices = np.load(config.smpl_vertices)
    correspondence         = np.load(config.correspondence_aligned_smpl).astype(int)
   
    ## input point cloud
    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    original_vertices = np.asarray(original_mesh.vertices)
    original_faces = np.asarray(original_mesh.triangles)
    # Load model

    ## load correspondence and rearrange the original vertices 
    #original_vertices  = original_vertices[np.load(config.correspondence_original_smpl)]

    # registered point cloud in original frame

    smpl_transformed_vertices = np.load(config.transformed_smpl_vertices)

    original_registered_vertices = np.load(config.registered_vertices)
    ## visualization in the original frame
    visualize_two_point_clouds_stable(original_registered_vertices, smpl_transformed_vertices,m = 20, shift_distance=0.5)

    ## visualization in the SMPL frame
    #visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices,  m = 20, shift_distance=0.5)


if __name__ == "__main__":
    config = load_config_from_line(LINE_NUMBER)
    if config is not None:
        main(config)
