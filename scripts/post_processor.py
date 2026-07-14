# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
post_processor.py
=================
Entry-point script for per-subject post-processing.

Edit the USER SETTINGS block below to choose which quantities to compute
and whether to show debug visualisations.
"""

import os
import sys
import json
import time

# Add project root to path for imports when running as:
#     python scripts/post_processor.py
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np

from utils_python.utils_config import Config
from utils_python.utils_mesh import load_o3d_mesh_vertices_safe
from utils_python.utils_postProcessor import (
    calculate_segment_lengths,
    calculate_segment_volumes,
    calculate_cross_sections,
)


# ─────
# USER SETTINGS
# ─────────

# Choose any combination of: "lengths", "volumes", "cross_sections".
COMPUTE_QUANTITIES = ["lengths", "volumes", "cross_sections"]


# Set True to show 3-D + 2-D debug plots for each cross-section measurement
VISUALIZE = True

# Cross-section requests
# Define exactly which segments to cut, at which positions, and how to
# interpret the distance value:
#   key_measure = "relative" means distance is a fraction 0-1 along the segment
#   key_measure = "absolute" means distance is in the same raw unit as the mesh
#
# Each segment entry may have multiple distances, one result per entry.
#
CROSS_SECTION_REQUESTS = {
    "leftLeg":      {"distances": [  0.50 ], "key_measure": "relative"},
    "rightLeg":     {"distances": [  0.50 ], "key_measure": "relative"},
    "leftArm":      {"distances": [  0.50 ], "key_measure": "relative"},
    "rightForeArm": {"distances": [  0.50 ], "key_measure": "relative"},
    "spine1":       {"distances": [  0.50 ], "key_measure": "relative"}
}

# Example with multiple cross-section positions per segment.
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

# Body model type
MODEL_NAME = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Paths (adjust to your dataset)
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "colored_data.obj"  # Example OBJ file name (without path)
GENDER = "neutral"
SEGMENTATION_JSON   = './support_data/json_files/smpl_vert_segmentation.json'
 
config = Config(
        obj_file_name=OBJ_FILE_NAME,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    ) 

def main(cfg):
    """Compute selected measurements from one registered result folder."""
    registered_vertices = np.load(cfg.registered_vertices)
    _, original_vertices, _, _ = load_o3d_mesh_vertices_safe(cfg.obj_file)

    joints_path         = cfg.joints_original_path
    segmentation_path   = cfg.template_segmentation
    output_path         = cfg.processed_data          # object_dir/processed_data.json

    print(f"\nOutput: {output_path}")

    # Lengths, cm.
    if "lengths" in COMPUTE_QUANTITIES:
        lengths_cm, unit = calculate_segment_lengths(
            joints_path, output_path
        )
        with open(output_path) as f:
            _d = json.load(f)
        print(f"  Detected input unit : {unit}")
      

    # Volumes, cm^3.
    if "volumes" in COMPUTE_QUANTITIES:
        vols = calculate_segment_volumes(
            registered_vertices, segmentation_path, output_path
        )
        print(f"  Volumes computed for {len(vols)} segments  (cm^3)")

    # Cross-section areas, cm^2.
    if "cross_sections" in COMPUTE_QUANTITIES:
        areas = calculate_cross_sections(
            original_vertices=original_vertices,
            registered_vertices=registered_vertices,
            joints_json_path=joints_path,
            segmentation_json_path=segmentation_path,
            output_json_path=output_path,
            cross_section_requests=CROSS_SECTION_REQUESTS,
            visualize=VISUALIZE,
        )
        print(f"  Cross-sections computed for {len(areas)} locations  (cm^2)")

    print(f"\nAll results saved to: {output_path}")


# ────────
# Run
# ──────────────────────
 
config.template_segmentation = SEGMENTATION_JSON

t0 = time.time()
main(config)
print(f"\nDone in {time.time() - t0:.2f} s")
