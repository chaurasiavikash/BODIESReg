"""
post_processor.py
=================
Entry-point script for per-subject post-processing.

Edit the USER SETTINGS block below to choose which quantities to compute
and whether to show debug visualisations.
"""

import numpy as np
import json
import os
import time

import open3d as o3d

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_postProcessor import (
    calculate_segment_lengths,
    calculate_segment_volumes,
    calculate_cross_sections,
)


# ─────
# USER SETTINGS
# ─────────

# Choose any combination of: "lengths", "volumes", "cross_sections"
COMPUTE_QUANTITIES = [  "cross_sections"]
COMPUTE_QUANTITIES = ["lengths", "volumes", "cross_sections"]


# Set True to show 3-D + 2-D debug plots for each cross-section measurement
VISUALIZE = True

# ── Cross-section requests ────────────────────────────────────────────────────
# Define exactly which segments to cut, at which positions, and how to
# interpret the distance value:
#   key_measure = "relative"  →  distance is a fraction 0-1 along the segment
#   key_measure = "absolute"  →  distance is in the same raw unit as the mesh
#
# Each segment entry may have multiple distances → one result per entry.
#
CROSS_SECTION_REQUESTS = {
    "leftLeg":      {"distances": [  0.50 ], "key_measure": "relative"},
    "rightLeg":     {"distances": [  0.50 ], "key_measure": "relative"},
    "leftArm":      {"distances": [  0.50 ], "key_measure": "relative"},
    "rightForeArm": {"distances": [  0.50 ], "key_measure": "relative"},
    "spine1":       {"distances": [  0.50 ], "key_measure": "relative"}
}

# CROSS_SECTION_REQUESTS = {
#     "leftUpLeg":    {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "rightUpLeg":   {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "leftLeg":      {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "rightLeg":     {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "leftArm":      {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "rightArm":     {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "leftForeArm":  {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "rightForeArm": {"distances": [0.25, 0.50, 0.75], "key_measure": "relative"},
#     "spine1":       {"distances": [0.50],              "key_measure": "relative"},
#     "spine2":       {"distances": [0.50],              "key_measure": "relative"},
# }

# # ─────────────
# # Dataset / config paths  (IMAR / BODIES)
# # ─────────────────────────────────────────

# INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
# OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered_manual'
# PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
# GENDER              = 'neutral'
# MODEL_NAME          = 'smplx'
# SEGMENTATION_JSON   = '/home/vikash/Documents/imar_project/smplx_vert_segmentation.json'
# IMAR_DIR            = os.path.dirname(PROCESSED_FILES_LOG)
# SORTED_LIST_PATH    = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error.txt')


# def load_config_from_line(line_number):
#     """
#     Build a Config for the OBJ at the given 1-indexed line of
#     processed_files_sorted_by_error.txt.
#     """
#     if not os.path.exists(SORTED_LIST_PATH):
#         print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
#         return None

#     with open(SORTED_LIST_PATH, "r") as f:
#         for i, line in enumerate(f, start=1):
#             if i == line_number:
#                 obj_file_name = line.strip()
#                 if not obj_file_name.endswith('.obj'):
#                     obj_file_name += '.obj'
#                 print(f"Loading job from line {line_number}: {obj_file_name}")
#                 try:
#                     cfg = Config(
#                         obj_file_name=obj_file_name,
#                         input_dir=INPUT_DIR,
#                         output_dir=OUTPUT_DIR,
#                         gender=GENDER,
#                         model_name=MODEL_NAME,
#                     )
#                     return cfg
#                 except Exception as e:
#                     print(f"Error creating config for {obj_file_name}: {e}")
#                     return None

#     print(f"Line {line_number} not found in {SORTED_LIST_PATH}")
#     return None



# ── BODIES dataset paths ────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/FastReg/input/sit_pose/'
OUTPUT_DIR          = '/home/vikash/Documents/FastReg/results/'
PROCESSED_FILES_LOG = '/home/vikash/Documents/FastReg/input/sit_pose/processed_files.txt'
SEGMENTATION_JSON   = '/home/vikash/Documents/FastReg/support_data/json_files/smpl_vert_segmentation.json'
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

#config.transformed_smpl_vertices

# 
# Main
# ─────────────

def main(cfg):
    registered_vertices = np.load(cfg.registered_vertices)
    original_vertices   = np.asarray(
        o3d.io.read_triangle_mesh(cfg.obj_file).vertices
    )

    joints_path         = cfg.joints_original_path
    body_parts_path     = cfg.body_parts_joints_path
    segmentation_path   = cfg.template_segmentation
    output_path         = cfg.processed_data          # object_dir/processed_data.json

    print(f"\nOutput → {output_path}")

    # ── cm (Lengths) ──
    if "lengths" in COMPUTE_QUANTITIES:
        lengths_cm, unit = calculate_segment_lengths(
            joints_path, output_path
        )
        with open(output_path) as f:
            _d = json.load(f)
        print(f"  Detected input unit : {unit}")
      

    # ── cm³ (Volumes) ───────────────────────────────────
    if "volumes" in COMPUTE_QUANTITIES:
        vols = calculate_segment_volumes(
            registered_vertices, segmentation_path, output_path
        )
        print(f"  Volumes computed for {len(vols)} segments  (cm³)")

    # ── Cross-section areas (cm²) ────────────────────────────────────────────
    if "cross_sections" in COMPUTE_QUANTITIES:
        areas = calculate_cross_sections(
            original_vertices=original_vertices,
            registered_vertices=registered_vertices,
            joints_json_path=joints_path,
            body_parts_joints_json_path=body_parts_path,
            segmentation_json_path=segmentation_path,
            output_json_path=output_path,
            cross_section_requests=CROSS_SECTION_REQUESTS,
            visualize=VISUALIZE,
        )
        print(f"  Cross-sections computed for {len(areas)} locations  (cm²)")

    print(f"\nAll results saved to: {output_path}")


# ────────
# Run
# ──────────────────────

LINE_NUMBER = 1   # 1-indexed line in processed_files_sorted_by_error.txt

config = load_config_from_line(LINE_NUMBER)
config.template_segmentation = SEGMENTATION_JSON

t0 = time.time()
main(config)
print(f"\nDone in {time.time() - t0:.2f} s")
