# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Subprocess helpers for manual GUI tools.
"""

import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _safe_gui_env():
    env = os.environ.copy()
    env.update({
        "BODIESREG_DEVICE": "cpu",
        "BODIESREG_DISABLE_MPS": "1",
        "BODIESREG_THREAD_MODE": "safe",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    if platform.system().lower() == "linux":
        gui_backend = env.get("BODIESREG_GUI_BACKEND", "auto").lower()
        use_x11 = gui_backend == "x11" or (
            gui_backend == "auto" and env.get("WAYLAND_DISPLAY") and env.get("DISPLAY")
        )
        if use_x11 and env.get("DISPLAY"):
            # Open3D's Filament GUI can segfault on some Wayland sessions.
            # Prefer X11/XWayland for manual GUI workers when available.
            env.pop("WAYLAND_DISPLAY", None)
            env["XDG_SESSION_TYPE"] = "x11"
    return env


def _stop_process(process):
    """Stop a GUI worker that left native Linux GUI threads running."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3.0)


def _run_gui_worker(command, input_path, output_path):
    log_path = f"{output_path}.log"
    with open(log_path, "w") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "utils_python.utils_gui_worker", command, input_path, output_path],
            cwd=_project_root(),
            env=_safe_gui_env(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        try:
            while process.poll() is None and not os.path.exists(output_path):
                time.sleep(0.05)

            if os.path.exists(output_path) and process.poll() is None:
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    print(
                        f"GUI worker '{command}' saved its result but did not exit; "
                        "terminating lingering Linux GUI process."
                    )
                    _stop_process(process)
            else:
                process.wait()
        except BaseException:
            _stop_process(process)
            raise

    if process.returncode != 0 and not os.path.exists(output_path):
        details = ""
        if os.path.exists(log_path):
            with open(log_path, "r") as log_file:
                details = log_file.read().strip()
        if len(details) > 2500:
            details = details[-2500:]
        raise RuntimeError(
            f"Manual GUI worker '{command}' crashed with exit code {process.returncode}.\n"
            f"Child process output:\n{details}"
        )

    if not os.path.exists(output_path):
        raise RuntimeError(f"Manual GUI worker '{command}' closed without writing output.")


def run_vertex_aligner_subprocess(source_vertices, target_vertices, downsample_voxel=None):
    """Run Open3D vertex aligner in an isolated process."""
    print("Starting vertex aligner")
    with tempfile.TemporaryDirectory(prefix="bodiesreg_vertex_aligner_") as tmp_dir:
        input_path = os.path.join(tmp_dir, "input.npz")
        output_path = os.path.join(tmp_dir, "output.pkl")
        voxel_value = np.nan if downsample_voxel is None else float(downsample_voxel)
        np.savez_compressed(
            input_path,
            source_vertices=np.asarray(source_vertices, dtype=np.float64),
            target_vertices=np.asarray(target_vertices, dtype=np.float64),
            downsample_voxel=np.asarray([voxel_value], dtype=np.float64),
        )
        _run_gui_worker("vertex_aligner", input_path, output_path)
        with open(output_path, "rb") as f:
            result = pickle.load(f)
    return result["working_vertices"], result["transformation"]


def run_pose_editor_subprocess(point_cloud_vertices, smpl_landmarks):
    """Run Matplotlib pose editor in an isolated process."""
    print("Starting pose editor")
    with tempfile.TemporaryDirectory(prefix="bodiesreg_pose_editor_") as tmp_dir:
        input_path = os.path.join(tmp_dir, "input.pkl")
        output_path = os.path.join(tmp_dir, "output.pkl")
        with open(input_path, "wb") as f:
            pickle.dump({
                "point_cloud_vertices": np.asarray(point_cloud_vertices, dtype=np.float64),
                "smpl_landmarks": smpl_landmarks,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        _run_gui_worker("pose_editor", input_path, output_path)
        with open(output_path, "rb") as f:
            result = pickle.load(f)
    return result["edited_landmarks"]


def run_correspondence_selector_subprocess(aligned_input_vertices, smpl_vertices):
    """Run Matplotlib correspondence selector in an isolated process."""
    print("Starting correspondence selector")
    with tempfile.TemporaryDirectory(prefix="bodiesreg_correspondence_selector_") as tmp_dir:
        input_path = os.path.join(tmp_dir, "input.npz")
        output_path = os.path.join(tmp_dir, "output.pkl")
        np.savez_compressed(
            input_path,
            aligned_input_vertices=np.asarray(aligned_input_vertices, dtype=np.float64),
            smpl_vertices=np.asarray(smpl_vertices, dtype=np.float64),
        )
        _run_gui_worker("correspondence_selector", input_path, output_path)
        with open(output_path, "rb") as f:
            result = pickle.load(f)
    return result["correspondences"]
