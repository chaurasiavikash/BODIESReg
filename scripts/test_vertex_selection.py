import numpy as np
from utils_vertex_selection import *
#from point_correspondence_selector import select_point_correspondences

# Load your point clouds (example)
cloud1 = np.random.rand(100 , 3)  # Your first point cloud
cloud2 = np.random.rand(100 , 3)  # Your second point cloud

 ## loading input mesh
#cloud1 = np.load('MRI_test_vertices.npy')
#cloud2 = np.load('smpl_test_vertices.npy')
# Run the correspondence selector
result = select_point_correspondences(cloud1, cloud2)

# The result contains the correspondences and transformation data
print(f"Selected {len(result['correspondences'])} point pairs")
print(result)