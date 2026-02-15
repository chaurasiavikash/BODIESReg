import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree

def remove_geometry_by_reference(full_scan_path, reference_path, output_path, distance_threshold=5.0):
    """
    Remove geometry from full_scan that is close to reference geometry.
    
    Parameters:
    -----------
    full_scan_path : str
        Path to the full scan (human + stool + footrest)
    reference_path : str
        Path to the reference geometry to remove (stool + footrest)
    output_path : str
        Path to save the cleaned mesh
    distance_threshold : float
        Maximum distance (in mesh units) to consider a vertex as part of the reference geometry.
        Adjust based on your mesh scale (mm, cm, m).
    """
    
    # Load meshes
    print(f"Loading full scan: {full_scan_path}")
    full_mesh = o3d.io.read_triangle_mesh(full_scan_path)
    
    print(f"Loading reference geometry: {reference_path}")
    reference_mesh = o3d.io.read_triangle_mesh(reference_path)
    
    # Get vertices as numpy arrays
    full_vertices = np.asarray(full_mesh.vertices)
    reference_vertices = np.asarray(reference_mesh.vertices)
    
    print(f"Full scan vertices: {len(full_vertices)}")
    print(f"Reference vertices: {len(reference_vertices)}")
    
    # Build KD-tree from reference vertices for fast nearest neighbor search
    print("Building spatial index...")
    tree = cKDTree(reference_vertices)
    
    # Find distance from each full scan vertex to nearest reference vertex
    print("Computing distances...")
    distances, _ = tree.query(full_vertices, k=1)
    
    # Create mask: keep vertices that are FAR from reference geometry
    keep_mask = distances > distance_threshold
    
    vertices_to_remove = np.sum(~keep_mask)
    print(f"Vertices to remove: {vertices_to_remove}")
    print(f"Vertices to keep: {np.sum(keep_mask)}")
    
    # Get faces and filter them
    faces = np.asarray(full_mesh.triangles)
    
    # A face is kept only if ALL its vertices are kept
    face_mask = np.all(keep_mask[faces], axis=1)
    
    print(f"Faces to remove: {np.sum(~face_mask)}")
    print(f"Faces to keep: {np.sum(face_mask)}")
    
    # Create new mesh with only kept vertices and faces
    # First, we need to reindex the vertices
    kept_vertex_indices = np.where(keep_mask)[0]
    
    # Create mapping from old vertex index to new vertex index
    old_to_new = np.full(len(full_vertices), -1, dtype=int)
    old_to_new[kept_vertex_indices] = np.arange(len(kept_vertex_indices))
    
    # Filter and reindex faces
    kept_faces = faces[face_mask]
    new_faces = old_to_new[kept_faces]
    
    # Create new mesh
    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(full_vertices[keep_mask])
    new_mesh.triangles = o3d.utility.Vector3iVector(new_faces)
    
    # Copy vertex colors if they exist
    if full_mesh.has_vertex_colors():
        colors = np.asarray(full_mesh.vertex_colors)
        new_mesh.vertex_colors = o3d.utility.Vector3dVector(colors[keep_mask])
    
    # Copy vertex normals if they exist
    if full_mesh.has_vertex_normals():
        normals = np.asarray(full_mesh.vertex_normals)
        new_mesh.vertex_normals = o3d.utility.Vector3dVector(normals[keep_mask])
    
    # Compute normals if not present
    new_mesh.compute_vertex_normals()
    
    # Optional: remove small disconnected components (cleanup)
    print("Removing small disconnected components...")
    triangle_clusters, cluster_n_triangles, cluster_area = (
        new_mesh.cluster_connected_triangles()
    )
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    
    # Keep only the largest cluster (assuming it's the human body)
    # Or keep clusters above a certain size threshold
    largest_cluster_idx = cluster_n_triangles.argmax()
    triangles_to_keep = triangle_clusters == largest_cluster_idx
    
    new_mesh.remove_triangles_by_mask(~triangles_to_keep)
    new_mesh.remove_unreferenced_vertices()
    
    # Save
    print(f"Saving cleaned mesh to: {output_path}")
    o3d.io.write_triangle_mesh(output_path, new_mesh)
    
    print("Done!")
    
    return new_mesh


def visualize_before_after(full_scan_path, reference_path, cleaned_mesh):
    """
    Visualize the original, reference, and cleaned meshes side by side.
    """
    full_mesh = o3d.io.read_triangle_mesh(full_scan_path)
    reference_mesh = o3d.io.read_triangle_mesh(reference_path)
    
    # Compute normals for visualization
    full_mesh.compute_vertex_normals()
    reference_mesh.compute_vertex_normals()
    
    # Color the meshes for distinction
    full_mesh.paint_uniform_color([0.7, 0.7, 0.7])  # Gray
    reference_mesh.paint_uniform_color([1.0, 0.0, 0.0])  # Red
    cleaned_mesh.paint_uniform_color([0.0, 0.7, 0.0])  # Green
    
    # Offset meshes for side-by-side view
    # Get bounding box to calculate offset
    bbox = full_mesh.get_axis_aligned_bounding_box()
    offset = bbox.get_extent()[0] * 1.5  # Use X extent for offset
    
    # Translate meshes
    reference_mesh.translate([offset, 0, 0])
    cleaned_mesh.translate([offset * 2, 0, 0])
    
    # Visualize
    print("Visualizing: Original (gray) | Reference to remove (red) | Cleaned (green)")
    o3d.visualization.draw_geometries(
        [full_mesh, reference_mesh, cleaned_mesh],
        window_name="Before and After Comparison"
    )


# Example usage
if __name__ == "__main__":
    # Paths - adjust these to your files
      
    full_scan = "/scratch/vchaurasia/SkinMeshes/003/3DScan_003/3DScan_003_03/full.obj"
    chair_footrest = "/scratch/vchaurasia/SkinMeshes/003/3DScan_003/3DScan_003_03/3DScan_003_03_mesh_open.obj"
    output = "/scratch/vchaurasia/SkinMeshes/003/3DScan_003/3DScan_003_03/cleaned_human.obj"
    
    # Distance threshold in your mesh units
    # If your mesh is in mm, try 5-10
    # If in meters, try 0.005-0.01
    threshold = 5.0  # Adjust based on your mesh scale!
    
    # Process
    cleaned = remove_geometry_by_reference(
        full_scan, 
        chair_footrest, 
        output, 
        distance_threshold=threshold
    )
    
    # Visualize
    visualize_before_after(full_scan, chair_footrest, cleaned)