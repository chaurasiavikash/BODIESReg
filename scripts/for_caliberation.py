import torch
import open3d as o3d
import numpy as np

# Load the .pth file
data = torch.load('sample000153.input.pth')

# Extract the point cloud from 'pcl_data'
if isinstance(data, dict) and 'pcl_data' in data:
    points = data['pcl_data']
else:
    raise ValueError("Cannot find 'pcl_data' in dict.")

# Convert to numpy array (ensure shape [N, 3])
points_np = points.cpu().numpy()
if points_np.shape[1] != 3:
    raise ValueError(f"Expected point cloud shape [N, 3], got {points_np.shape}")

# Create Open3D point cloud and visualize
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points_np)
o3d.visualization.draw_geometries([pcd])
