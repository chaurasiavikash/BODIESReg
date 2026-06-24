# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Open3D mesh helpers, colors, and tensor-to-numpy conversion utilities.
"""

import os

import numpy as np
import open3d as o3d


def c2c(tensor):
    """Convert torch tensor or numpy array to CPU numpy array."""
    if isinstance(tensor, np.ndarray): return tensor
    return tensor.detach().cpu().numpy()


#from body_visualizer.tools.vis_tools import colors


colors = {
    'pink': [.6, .0, .4],
    'purple': [.9, .7, .7],
    'cyan': [.7, .75, .5],
    'red': [1.0, 0.0, 0.0],

    'green': [.0, 1., .0],
    'yellow': [1., 1., 0],
    'brown': [.5, .2, .1],
    'brown-light': [0.654, 0.396, 0.164],
    'blue': [.0, .0, 1.],

    'offwhite': [.8, .9, .9],
    'white': [1., 1., 1.],
    'orange': [1., .2, 0],

    'grey': [.7, .7, .7],
    'grey-blue': [0.345, 0.580, 0.713],
    'black': np.zeros(3),
    'white': np.ones(3),

    'yellowg': [0.83, 1, 0],
}


def make_o3d_triangle_mesh(vertices, faces=None, vertex_color=None):
    """Create an Open3D triangle mesh from numpy or torch vertices."""
    mesh = o3d.geometry.TriangleMesh()
    vertices = np.asarray(c2c(vertices), dtype=np.float64)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)

    if faces is not None:
        faces = np.asarray(c2c(faces), dtype=np.int32)
        if faces.size:
            mesh.triangles = o3d.utility.Vector3iVector(faces)

    if vertex_color is not None:
        color = np.asarray(vertex_color, dtype=np.float64)
        if color.ndim == 1:
            color = np.tile(color, (len(vertices), 1))
        mesh.vertex_colors = o3d.utility.Vector3dVector(color[:, :3])

    if len(mesh.triangles) > 0:
        mesh.compute_vertex_normals()

    return mesh




def open3d_mesh_vertices(mesh):
    """Return Open3D mesh vertices as float32 numpy array."""
    return np.asarray(mesh.vertices, dtype=np.float32)


def downsample_mesh(file_path, target_num_vertices, output_path=None):
    """
    Downsample a mesh using Open3D to approximately the target number of vertices.

    Parameters:
    -----------
    file_path : str
        Path to the input .obj mesh file
    target_num_vertices : int
        Target number of vertices after downsampling
    output_path : str, optional
        Path to save the downsampled mesh. If None, saves in the same directory as input file

    Returns:
    --------
    str
        Path to the saved downsampled mesh file
    """
    # Validate input file
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")

    mesh = o3d.io.read_triangle_mesh(file_path, enable_post_processing=False)
    if mesh.is_empty():
        raise ValueError(f"Open3D could not load mesh: {file_path}")

    original_vertices = len(mesh.vertices)
    print(f"Original mesh vertices: {original_vertices}")

    if original_vertices > target_num_vertices and len(mesh.triangles) > 0:
        target_triangles = max(target_num_vertices * 2, 4)
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
    elif original_vertices > target_num_vertices:
        pcd = o3d.geometry.PointCloud()
        pcd.points = mesh.vertices
        voxel_size = 0.01 * (original_vertices / target_num_vertices) ** (1 / 3)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        mesh = make_o3d_triangle_mesh(np.asarray(pcd.points))

    decimated_vertices = len(mesh.vertices)
    print(f"After Open3D downsampling: {decimated_vertices} vertices")

    # Determine output path
    if output_path is None:
        # Create output filename
        base_name = os.path.splitext(file_path)[0]
        output_path = f"{base_name}_decimated_{decimated_vertices}verts.obj"

    o3d.io.write_triangle_mesh(output_path, mesh)

    print(f"Downsampled mesh saved to: {output_path}")

    return output_path
