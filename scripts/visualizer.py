
import open3d as o3d
import numpy as np
import time
import os

# Load the point clouds
target_vertices = np.load("target_vertices.npy")
working_vertices = np.load("working_vertices.npy")

# Create point clouds
target_cloud = o3d.geometry.PointCloud()
target_cloud.points = o3d.utility.Vector3dVector(target_vertices)
target_cloud.paint_uniform_color([1, 0, 0])  # Red

working_cloud = o3d.geometry.PointCloud()
working_cloud.points = o3d.utility.Vector3dVector(working_vertices)
working_cloud.paint_uniform_color([0, 0, 1])  # Blue

# Create visualizer
vis = o3d.visualization.Visualizer()
vis.create_window("Point Cloud Alignment")
vis.add_geometry(target_cloud)
vis.add_geometry(working_cloud)

# Main loop
last_modified = os.path.getmtime("working_vertices.npy")
running = True

while running:
    vis.poll_events()
    vis.update_renderer()
    
    # Check if working vertices file has been updated
    current_modified = os.path.getmtime("working_vertices.npy")
    if current_modified > last_modified:
        try:
            updated_vertices = np.load("working_vertices.npy")
            working_cloud.points = o3d.utility.Vector3dVector(updated_vertices)
            vis.update_geometry(working_cloud)
            last_modified = current_modified
        except Exception as e:
            print(f"Error updating: {e}")
    
    # Check for exit signal
    if os.path.exists("exit_visualization.signal"):
        running = False
        break
    
    time.sleep(0.1)

vis.destroy_window()
os.remove("target_vertices.npy")
os.remove("working_vertices.npy")
os.remove("exit_visualization.signal")
