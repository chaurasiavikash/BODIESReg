# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Export vertices stored in a NumPy `.npy` file to common geometry formats.

Edit USER CONFIGURATION, then run:
    python extra/npy_exporter.py

OBJ and PLY can store point clouds from vertices alone. STL needs mesh faces,
so provide `FACES_NPY_PATH` when exporting STL.
"""

from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------

INPUT_NPY_PATH = "./results/s04_Push_9_person1_frame0/transformed_smpl_vertices.npy"
OUTPUT_PATH = "./data/colorless_data.obj"

# Options: "obj", "ply", "stl"
# If None, inferred from OUTPUT_PATH suffix.
OUTPUT_FORMAT =  "obj"

# Optional. Needed for STL and for mesh OBJ/PLY output.
# Expected shape: (F, 3), zero-based face indices.
FACES_NPY_PATH = "./data/smpl_faces.npy"  # Optional. Needed for STL and for mesh OBJ/PLY output.


# ---------------------------------------------------------------------------
# EXPORTERS
# ---------------------------------------------------------------------------

def load_vertices(path):
    """Load vertex array with shape (N, 3)."""
    vertices = np.load(path)
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected vertices with shape (N, 3), got {vertices.shape}")
    return vertices


def load_faces(path):
    """Load optional triangular faces with shape (F, 3)."""
    if path is None:
        return None
    faces = np.load(path)
    faces = np.asarray(faces, dtype=int)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected faces with shape (F, 3), got {faces.shape}")
    return faces


def write_obj(path, vertices, faces=None):
    """Write OBJ point cloud or triangular mesh."""
    with open(path, "w") as f:
        f.write(f"# vertices: {len(vertices)}\n")
        if faces is not None:
            f.write(f"# faces: {len(faces)}\n")

        for vertex in vertices:
            f.write(f"v {vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")

        if faces is not None:
            f.write("\n")
            for face in faces:
                f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")


def write_ply(path, vertices, faces=None):
    """Write ASCII PLY point cloud or triangular mesh."""
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if faces is not None:
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")

        for vertex in vertices:
            f.write(f"{vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")

        if faces is not None:
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def triangle_normal(v0, v1, v2):
    """Return unit normal for one triangle."""
    normal = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(normal)
    if norm == 0:
        return np.zeros(3)
    return normal / norm


def write_stl(path, vertices, faces):
    """Write ASCII STL mesh. STL cannot store point clouds."""
    if faces is None:
        raise ValueError("STL export needs FACES_NPY_PATH because STL stores triangles, not points.")

    with open(path, "w") as f:
        f.write("solid bodiesreg_export\n")
        for face in faces:
            v0, v1, v2 = vertices[face]
            normal = triangle_normal(v0, v1, v2)
            f.write(f"  facet normal {normal[0]:.8e} {normal[1]:.8e} {normal[2]:.8e}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {v0[0]:.8e} {v0[1]:.8e} {v0[2]:.8e}\n")
            f.write(f"      vertex {v1[0]:.8e} {v1[1]:.8e} {v1[2]:.8e}\n")
            f.write(f"      vertex {v2[0]:.8e} {v2[1]:.8e} {v2[2]:.8e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid bodiesreg_export\n")


def export_npy_vertices(input_npy_path, output_path, output_format=None, faces_npy_path=None):
    """Export one `.npy` vertex file to OBJ, PLY, or STL."""
    input_npy_path = Path(input_npy_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_format = (output_format or output_path.suffix.lstrip(".")).lower()
    vertices = load_vertices(input_npy_path)
    faces = load_faces(faces_npy_path)

    if output_format == "obj":
        write_obj(output_path, vertices, faces)
    elif output_format == "ply":
        write_ply(output_path, vertices, faces)
    elif output_format == "stl":
        write_stl(output_path, vertices, faces)
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    print(f"Exported {len(vertices)} vertices to: {output_path}")
    if faces is not None:
        print(f"Included {len(faces)} faces")


def main():
    """Run exporter from user configuration."""
    export_npy_vertices(
        input_npy_path=INPUT_NPY_PATH,
        output_path=OUTPUT_PATH,
        output_format=OUTPUT_FORMAT,
        faces_npy_path=FACES_NPY_PATH,
    )


if __name__ == "__main__":
    main()
