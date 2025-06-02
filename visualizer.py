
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

working_cloud = o3d.geometry.PointCloud()
working_cloud.points = o3d.utility.Vector3dVector(working_vertices)

# Downsample point clouds for efficiency (adjust voxel_size based on your data)
# voxel_size = 0.05  # Larger voxel_size reduces more points
# target_cloud = target_cloud.voxel_down_sample(voxel_size)
# working_cloud = working_cloud.voxel_down_sample(voxel_size)

# Set colors with transparency effect
transparency = 1  # 0.0 (fully transparent) to 1.0 (fully opaque)
target_color = [1.0, 0.0, 0.0]  # Red for target
working_color = [0.0, 0.0, 1.0]  # Blue for working
# Blend with white to simulate transparency
#target_color = [c * transparency + (1 - transparency) for c in target_color]
#working_color = [c * transparency + (1 - transparency) for c in working_color]

target_cloud.paint_uniform_color(target_color)
working_cloud.paint_uniform_color(working_color)

# Create coordinate frame/triad to show XYZ directions
coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=0.1, origin=[0, 0, 0]
)

# Create visualizer
vis = o3d.visualization.Visualizer()
vis.create_window("Point Cloud Alignment", width=1280, height=900)  # Smaller window for low-compute
vis.add_geometry(target_cloud)
vis.add_geometry(working_cloud)
vis.add_geometry(coordinate_frame)

# Optimize rendering options for low-compute
render_option = vis.get_render_option()
render_option.point_size = 1.5  # Small point size for faster rendering
render_option.background_color = np.array([0.9, 0.9, 0.9])  # Light gray background
render_option.show_coordinate_frame = False  # Disable extra coordinate frame for simplicity


# Function to set standard views
def set_view(view_direction, vis):
    view_control = vis.get_view_control()
    if view_direction == "x":
        # Look along X-axis
        view_control.set_front([1, 0, 0])
        view_control.set_up([0, 0, 1])
    elif view_direction == "y":
        # Look along Y-axis
        view_control.set_front([0, 1, 0])
        view_control.set_up([0, 0, 1])
    elif view_direction == "z":
        # Look along Z-axis
        view_control.set_front([0, 0, 1])
        view_control.set_up([0, 1, 0])
    elif view_direction == "free":
        # Set to a default free view (isometric-like)
        view_control.set_front([1, 1, 1])
        view_control.set_up([0, 0, 1])
    # Reset bounding box to make sure we see all objects
    view_control.set_zoom(0.8)

# Main loop
last_modified = os.path.getmtime("working_vertices.npy")
running = True

# Set initial view
set_view("free", vis)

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
    
    # Check for view direction changes
    view_file = "view_direction.txt"
    if os.path.exists(view_file):
        try:
            with open(view_file, 'r') as f:
                view_direction = f.read().strip()
            set_view(view_direction, vis)
            # Remove the file after processing
            os.remove(view_file)
        except Exception as e:
            print(f"Error changing view: {e}")
    
    # Check for exit signal
    if os.path.exists("exit_visualization.signal"):
        running = False
        break
    
    time.sleep(0.1)

vis.destroy_window()
os.remove("target_vertices.npy")
os.remove("working_vertices.npy")
if os.path.exists("view_direction.txt"):
    os.remove("view_direction.txt")
if os.path.exists("exit_visualization.signal"):
    os.remove("exit_visualization.signal")
