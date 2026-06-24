# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Standalone smoke test for the Open3D vertex aligner.

Usage:
    python -m scripts.smoke_vertex_aligner
"""

import argparse
import os
import sys

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils_python.utils_aligner import VertexAlignerGUI


def _rotation_matrix_xyz(rx, ry, rz):
    """Build XYZ rotation matrix for synthetic aligner test data."""
    rx_mat = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)],
    ])
    ry_mat = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])
    rz_mat = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1],
    ])
    return rz_mat @ ry_mat @ rx_mat


def make_body_like_cloud(num_points, noise):
    """Create a deterministic, body-shaped point cloud without model files."""
    rng = np.random.default_rng(7)
    parts = [
        (0.38, np.array([0.0, 0.0, 1.05]), np.array([0.18, 0.10, 0.38])),
        (0.16, np.array([-0.09, 0.0, 0.42]), np.array([0.055, 0.055, 0.38])),
        (0.16, np.array([0.09, 0.0, 0.42]), np.array([0.055, 0.055, 0.38])),
        (0.11, np.array([-0.31, 0.0, 1.05]), np.array([0.055, 0.05, 0.33])),
        (0.11, np.array([0.31, 0.0, 1.05]), np.array([0.055, 0.05, 0.33])),
        (0.08, np.array([0.0, 0.0, 1.62]), np.array([0.09, 0.075, 0.11])),
    ]

    chunks = []
    remaining = num_points
    for index, (fraction, center, scale) in enumerate(parts):
        count = remaining if index == len(parts) - 1 else int(num_points * fraction)
        remaining -= count
        chunk = rng.normal(size=(count, 3)) * scale + center
        chunks.append(chunk)

    cloud = np.vstack(chunks)
    cloud += rng.normal(scale=noise, size=cloud.shape)
    return cloud


def make_source_from_target(target):
    """Create misaligned source cloud with known scale, rotation, and translation."""
    centroid = target.mean(axis=0)
    rotation = _rotation_matrix_xyz(np.radians(6), np.radians(-4), np.radians(8))
    source = (target - centroid) * 0.94 + centroid
    source = (source - centroid) @ rotation.T + centroid
    source += np.array([0.12, -0.06, 0.05])
    return source


def parse_args():
    """Read smoke-test options from command line."""
    parser = argparse.ArgumentParser(description="Run only the Open3D vertex aligner.")
    parser.add_argument("--points", type=int, default=10000)
    parser.add_argument("--noise", type=float, default=0.004)
    parser.add_argument("--downsample-voxel", type=float, default=None)
    return parser.parse_args()


def main():
    """Launch the vertex aligner on synthetic data and print returned transform."""
    args = parse_args()
    target = make_body_like_cloud(args.points, args.noise)
    source = make_source_from_target(target)

    aligner = VertexAlignerGUI(
        source,
        target,
        downsample_voxel=args.downsample_voxel,
    )
    aligned_vertices, transformation = aligner.run()

    print("Aligned vertices shape:", aligned_vertices.shape)
    print("Transformation:")
    print("  translation:", transformation["translation"])
    print("  rotation:", transformation["rotation"])
    print("  scale:", transformation["scale"])


if __name__ == "__main__":
    main()
