
import os
import sys
import numpy as np

from utils_python.utils_main_backup import *
from utils_python.utils_pose_correction import *

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
IMAR_DIR            = '/home/vikash/Documents/imar_project'
SORTED_LIST_PATH    = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error.txt')
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'
# ─────────────────────────────────────────────────────────────────────────────

# ── Change this to inspect a different case ───────────────────────────────────
LINE_NUMBER = 1   # 1 = worst error, last line = best error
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
    # Load body model
    bm, faces = load_body_model(config)

    # ── Load registered SMPL parameters and rebuild mesh ─────────────────────
    smpl_parameters = torch.load(config.parameter_file)
    print(f"SMPL parameters loaded from {config.parameter_file}")

    body_output = bm(**smpl_parameters)
    faces       = c2c(bm.f)
    num_verts   = c2c(body_output.v[0]).shape[0]

    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]),
        faces=faces,
        vertex_colors=np.tile(colors['grey'], (num_verts, 1))
    )
    smpl_vertices = body_mesh.vertices

    # ── Load aligned input and correspondence ─────────────────────────────────
    aligned_input_vertices = np.load(config.aligned_vertices)
    correspondence         = np.load(config.correspondence_aligned_smpl).astype(int)

    print(f"SMPL vertices       : {smpl_vertices.shape}")
    print(f"Aligned input verts : {aligned_input_vertices.shape}")
    print(f"Correspondence      : {correspondence.shape}")

    # ── Visualize correspondence quality ──────────────────────────────────────
    out_path = os.path.join(config.object_dir, "correspondence_quality_inspect.png")
    visualize_correspondence_quality(
        smpl_vertices,
        aligned_input_vertices,
        correspondence,
        output_path=out_path,
        verbose=True
    )
    print(f"Visualization saved → {out_path}")


if __name__ == "__main__":
    config = load_config_from_line(LINE_NUMBER)
    if config is not None:
        main(config)
