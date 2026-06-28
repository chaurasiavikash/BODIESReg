# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Increase triangle-mesh resolution using Open3D midpoint subdivision.

Edit USER CONFIGURATION, then run:
    python extra/mesh_upsampler.py

Subdivision adds vertices on the existing surface. It does not recover geometric
detail missing from the input mesh.
"""

from pathlib import Path
import sys

import open3d as o3d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_python.utils_mesh import (
    load_o3d_mesh_vertices_safe,
    upsample_triangle_mesh,
)


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------

INPUT_MESH_PATH = "./results/custom1/custom_pose.obj"
OUTPUT_OBJ_PATH = "./data/custom_pose_upsampled.obj"
TARGET_VERTICES = 20000


def load_triangle_mesh(path):
    """Load a triangle mesh supported by Open3D."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input mesh not found: {path}")

    mesh, _, _, _ = load_o3d_mesh_vertices_safe(str(path))
    if not mesh.has_triangles():
        raise ValueError(
            "Input contains no triangle faces. Surface subdivision requires a mesh, not a point cloud."
        )
    return mesh


def save_obj(mesh, path):
    """Save triangle mesh as OBJ."""
    path = Path(path)
    if path.suffix.lower() != ".obj":
        raise ValueError(f"OUTPUT_OBJ_PATH must end with .obj: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_normals=True):
        raise RuntimeError(f"Open3D could not write output mesh: {path}")


def main():
    """Load, upsample, and save one triangle mesh."""
    mesh = load_triangle_mesh(INPUT_MESH_PATH)
    input_vertices = len(mesh.vertices)
    input_triangles = len(mesh.triangles)

    upsampled_mesh = upsample_triangle_mesh(mesh, TARGET_VERTICES)
    save_obj(upsampled_mesh, OUTPUT_OBJ_PATH)

    print(f"Input: {INPUT_MESH_PATH}")
    print(f"  vertices: {input_vertices}")
    print(f"  triangles: {input_triangles}")
    print(f"Output: {OUTPUT_OBJ_PATH}")
    print(f"  requested vertices: {TARGET_VERTICES}")
    print(f"  saved vertices: {len(upsampled_mesh.vertices)}")
    print(f"  saved triangles: {len(upsampled_mesh.triangles)}")


if __name__ == "__main__":
    main()
