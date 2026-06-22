import numpy as np
import open3d as o3d


# Import the modules globally
def c2c(tensor):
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
    return np.asarray(mesh.vertices, dtype=np.float32)
