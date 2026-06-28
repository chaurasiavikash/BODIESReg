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


def load_o3d_mesh_vertices_safe(file_path):
    """
    Load mesh or point cloud data into an Open3D TriangleMesh plus arrays.

    Faces and colors are optional. OBJ vertex-only point clouds are parsed
    directly because Open3D's triangle loader can reject them.
    """
    extension = str(file_path).split('.')[-1].lower()
    supported = ['obj', 'ply', 'stl', 'off', 'gltf', 'glb']
    if extension not in supported:
        raise ValueError(f"Unsupported file format: {extension}")

    original_colors = None

    if extension == 'obj' and not _obj_has_faces(file_path):
        original_vertices, original_colors = _load_obj_vertices_and_colors(file_path)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(original_vertices)
        original_faces = np.empty((0, 3), dtype=np.int32)
        if original_colors is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
        print("Loaded OBJ as vertex-only point cloud")
    else:
        mesh = o3d.io.read_triangle_mesh(file_path)
        original_vertices = np.asarray(mesh.vertices)
        original_faces = np.asarray(mesh.triangles)

    if len(original_vertices) == 0 and extension == 'obj':
        original_vertices, original_colors = _load_obj_vertices_and_colors(file_path)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(original_vertices)
        original_faces = np.empty((0, 3), dtype=np.int32)
        if original_colors is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
        print("Loaded OBJ as vertex-only point cloud")
    elif len(original_vertices) == 0:
        point_cloud = o3d.io.read_point_cloud(file_path)
        original_vertices = np.asarray(point_cloud.points)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(original_vertices)
        original_faces = np.empty((0, 3), dtype=np.int32)
        if point_cloud.has_colors():
            original_colors = np.asarray(point_cloud.colors)
            mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
            print(f"Loaded {extension} as colored point cloud")
        elif len(original_vertices) > 0:
            print(f"Loaded {extension} as colorless point cloud")

    if len(original_vertices) == 0:
        raise ValueError(
            f"Could not load vertices from {file_path}. "
            "File may be empty or unsupported by Open3D."
        )

    if mesh.has_vertex_colors() and original_colors is None:
        original_colors = np.asarray(mesh.vertex_colors)

    return mesh, original_vertices, original_faces, original_colors


def _obj_has_faces(obj_file):
    """Return True when OBJ contains face records."""
    with open(obj_file, "r") as f:
        for line in f:
            if line.startswith("f "):
                return True
    return False


def _load_obj_vertices_and_colors(obj_file):
    """Load vertex-only OBJ files that Open3D triangle loader may reject."""
    vertices = []
    colors = []
    has_colors = False

    with open(obj_file, "r") as f:
        for line in f:
            if not line.startswith("v "):
                continue
            values = line.strip().split()
            if len(values) < 4:
                continue
            vertices.append([float(values[1]), float(values[2]), float(values[3])])
            if len(values) >= 7:
                colors.append([float(values[4]), float(values[5]), float(values[6])])
                has_colors = True
            else:
                colors.append([0.5, 0.5, 0.5])

    vertices = np.asarray(vertices, dtype=float)
    if has_colors:
        colors = np.asarray(colors, dtype=float)
        if np.max(colors) > 1.0:
            colors = colors / 255.0
        colors = np.clip(colors, 0.0, 1.0)
    else:
        colors = None

    return vertices, colors


def upsample_triangle_mesh(mesh, target_num_vertices):
    """Increase triangle-mesh density to approximately the target vertex count."""
    if not mesh.has_vertices():
        raise ValueError("Input mesh contains no vertices.")
    if not mesh.has_triangles():
        raise ValueError(
            "Input contains no triangle faces. Surface subdivision requires a mesh, not a point cloud."
        )

    target_num_vertices = int(target_num_vertices)
    current_vertices = len(mesh.vertices)

    if target_num_vertices <= 0:
        raise ValueError("Target vertex count must be greater than zero.")
    if target_num_vertices < current_vertices:
        raise ValueError(
            f"Target vertex count ({target_num_vertices}) is below input count ({current_vertices})."
        )

    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    while len(mesh.vertices) < target_num_vertices:
        mesh = mesh.subdivide_midpoint(number_of_iterations=1)

    # Subdivision grows in discrete levels. Decimation brings an oversampled
    # level close to the requested vertex count.
    if len(mesh.vertices) > target_num_vertices:
        triangle_ratio = len(mesh.triangles) / len(mesh.vertices)
        target_triangles = max(4, round(target_num_vertices * triangle_ratio))
        mesh = mesh.simplify_quadric_decimation(target_triangles)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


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

    mesh, _, _, _ = load_o3d_mesh_vertices_safe(file_path)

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
