# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Child-process entry point for manual GUI tools.
"""

import os
import pickle
import sys

os.environ["BODIESREG_DEVICE"] = "cpu"
os.environ["BODIESREG_DISABLE_MPS"] = "1"
os.environ["BODIESREG_THREAD_MODE"] = "safe"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np


def _run_vertex_aligner(input_path, output_path):
    from utils_python.utils_aligner import VertexAlignerGUI, cleanup_gui_resources

    data = np.load(input_path)
    downsample_voxel = float(data["downsample_voxel"][0])
    if np.isnan(downsample_voxel):
        downsample_voxel = None

    aligner = VertexAlignerGUI(
        data["source_vertices"],
        data["target_vertices"],
        downsample_voxel=downsample_voxel,
    )
    try:
        working_vertices, transformation = aligner.run()
    finally:
        cleanup_gui_resources("vertex aligner worker", sleep_seconds=0.1)

    with open(output_path, "wb") as f:
        pickle.dump({
            "working_vertices": working_vertices,
            "transformation": transformation,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)


def _run_pose_editor(input_path, output_path):
    from utils_python.utils_pose_editor import edit_smpl_joints

    with open(input_path, "rb") as f:
        data = pickle.load(f)

    edited_landmarks = edit_smpl_joints(
        point_cloud_vertices=data["point_cloud_vertices"],
        smpl_landmarks=data["smpl_landmarks"],
    )

    with open(output_path, "wb") as f:
        pickle.dump({"edited_landmarks": edited_landmarks}, f, protocol=pickle.HIGHEST_PROTOCOL)


def _run_correspondence_selector(input_path, output_path):
    from utils_python.utils_vertex_selection import CorrespondenceSelector

    data = np.load(input_path)
    selector = CorrespondenceSelector(data["aligned_input_vertices"], data["smpl_vertices"])
    correspondences = selector.run()

    with open(output_path, "wb") as f:
        pickle.dump({"correspondences": correspondences}, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    """Dispatch one manual GUI command."""
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python -m utils_python.utils_gui_worker command input output")

    command, input_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]
    if command == "vertex_aligner":
        _run_vertex_aligner(input_path, output_path)
    elif command == "pose_editor":
        _run_pose_editor(input_path, output_path)
    elif command == "correspondence_selector":
        _run_correspondence_selector(input_path, output_path)
    else:
        raise SystemExit(f"Unknown GUI worker command: {command}")


if __name__ == "__main__":
    main()
