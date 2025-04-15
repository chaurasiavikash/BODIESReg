



import numpy as np
from scipy.spatial import Delaunay
import json
import os



from utils_main import *
from utils_pose_correction  import *
 

import numpy as np
import json
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import json
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D




import numpy as np
from scipy.spatial import KDTree

  
def map_to_high_resolution(coarse_vertices, high_res_vertices, coarse_indices, padding=0.05, debug=False):
    """
    Maps coarse vertices to high-resolution vertices using spatial x,y,z masks.
    
    Parameters:
    -----------
    coarse_vertices : numpy.ndarray
        Coarse registered vertices
    high_res_vertices : numpy.ndarray
        Original high-resolution vertices
    coarse_indices : list or numpy.ndarray
        Indices of vertices in the coarse mesh for this segment
    padding : float
        Padding factor to expand the bounding box (as fraction of size)
    debug : bool
        Whether to print debug information
    
    Returns:
    --------
    tuple
        (high_res_indices, high_res_segment_vertices)
    """
    start_time = time.time()
    
    # Extract vertices for the body part in coarse mesh
    coarse_segment_vertices = coarse_vertices[coarse_indices]
    
    if debug:
        print(f"Coarse segment vertices: {coarse_segment_vertices.shape}")
        segment_time = time.time()
        print(f"Time to extract segment: {segment_time - start_time:.2f} seconds")
    
    # Find the bounding box of the coarse segment with padding
    mins = np.min(coarse_segment_vertices, axis=0)
    maxs = np.max(coarse_segment_vertices, axis=0)
    
    # Calculate padding amount based on size of bounding box
    size = maxs - mins
    padding_amount = size * padding
    
    # Apply padding to the bounding box
    padded_mins = mins - padding_amount
    padded_maxs = maxs + padding_amount
    
    if debug:
        print(f"Bounding box: min={mins}, max={maxs}")
        print(f"Padded bounding box: min={padded_mins}, max={padded_maxs}")
    
    # Create masks for each dimension
    mask_x = (high_res_vertices[:, 0] >= padded_mins[0]) & (high_res_vertices[:, 0] <= padded_maxs[0])
    mask_y = (high_res_vertices[:, 1] >= padded_mins[1]) & (high_res_vertices[:, 1] <= padded_maxs[1])
    mask_z = (high_res_vertices[:, 2] >= padded_mins[2]) & (high_res_vertices[:, 2] <= padded_maxs[2])
    
    # Combine masks to find vertices inside the bounding box
    combined_mask = mask_x & mask_y & mask_z
    
    # Get high-res indices and vertices
    high_res_indices = np.where(combined_mask)[0]
    high_res_segment_vertices = high_res_vertices[high_res_indices]
    
    if debug:
        print(f"High-res segment vertices: {high_res_segment_vertices.shape}")
        print(f"Time to find high-res vertices: {time.time() - start_time:.2f} seconds")
    
    return high_res_indices, high_res_segment_vertices

def visualize_segmentation_comparison(registered_vertices, original_vertices, segmentation_json_path, 
                                    padding=0.05, num_segments=None,
                                    specific_segments=None, downsample_factor=10, figsize=(18, 12)):
    """
    Visualizes low and high resolution segmentations side by side with matching colors.
    
    Parameters:
    -----------
    registered_vertices : numpy.ndarray
        Low-resolution registered vertices (e.g., 6890 vertices)
    original_vertices : numpy.ndarray
        High-resolution original vertices (e.g., 1 million vertices)
    segmentation_json_path : str
        Path to the JSON file containing segmentation indices
    padding : float
        Padding factor for bounding box (as fraction of size)
    num_segments : int or None
        Number of segments to visualize (None for all)
    specific_segments : list or None
        List of specific segment names to visualize (None for random selection)
    downsample_factor : int
        Factor to downsample high-resolution segments for visualization
    figsize : tuple
        Figure size for the plot
    """
    # Load segmentation data
    with open(segmentation_json_path, 'r') as f:
        segmentation = json.load(f)
    
    # Get list of all segments
    all_segments = list(segmentation.keys())
    
    # Determine which segments to visualize
    if specific_segments is not None:
        # Verify that all specified segments exist
        for segment in specific_segments:
            if segment not in all_segments:
                raise ValueError(f"Segment '{segment}' not found in segmentation file")
        segments_to_visualize = specific_segments
    elif num_segments is not None:
        # Randomly select a subset of segments
        num_to_select = min(num_segments, len(all_segments))
        segments_to_visualize = random.sample(all_segments, num_to_select)
    else:
        # Visualize all segments
        segments_to_visualize = all_segments
    
    # Create a dictionary to store high-res indices for each segment
    segment_high_res_indices = {}
    
    # Create a colormap for segments (excluding very light colors)
    colors = list(mcolors.CSS4_COLORS.values())
    # Filter out very light colors 
    colors = [c for c in colors if sum(mcolors.to_rgb(c)) < 2.7]  # Exclude colors that are too light
    
    # Create figure with two subplots (side by side)
    fig = plt.figure(figsize=figsize)
    
    # Low-resolution subplot (left)
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.set_title('Low Resolution Segmentation')
    
    # High-resolution subplot (right)
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.set_title('High Resolution Segmentation')
    
    # Process each segment
    print(f"Processing {len(segments_to_visualize)} segments...")
    
    for i, segment_name in enumerate(segments_to_visualize):
        print(f"Processing segment {i+1}/{len(segments_to_visualize)}: {segment_name}")
        
        # Get indices for this segment
        segment_indices = segmentation[segment_name]
        
        # Map to high-resolution
        high_res_indices, high_res_vertices = map_to_high_resolution(
            registered_vertices,
            original_vertices,
            segment_indices,
            padding=padding,
            debug=False
        )
        
        # Store the high-res indices
        segment_high_res_indices[segment_name] = high_res_indices
        
        # Downsample for visualization if needed
        high_res_vertices_vis = high_res_vertices
        
        # Select color for this segment (consistent between plots)
        color = colors[i % len(colors)]
        
        # Plot low-resolution segment
        ax1.scatter(
            registered_vertices[segment_indices, 0],
            registered_vertices[segment_indices, 1],
            registered_vertices[segment_indices, 2],
            c=color,
            s=10,
            alpha=0.8,
            label=segment_name
        )
        
        # Plot high-resolution segment
        ax2.scatter(
            high_res_vertices_vis[:, 0],
            high_res_vertices_vis[:, 1],
            high_res_vertices_vis[:, 2],
            c=color,
            s=2,
            alpha=0.8
        )
    
    # Set view limits - use global min/max for consistent scale across subplots
    min_x = min(np.min(registered_vertices[:, 0]), np.min(original_vertices[:, 0]))
    max_x = max(np.max(registered_vertices[:, 0]), np.max(original_vertices[:, 0]))
    min_y = min(np.min(registered_vertices[:, 1]), np.min(original_vertices[:, 1]))
    max_y = max(np.max(registered_vertices[:, 1]), np.max(original_vertices[:, 1]))
    min_z = min(np.min(registered_vertices[:, 2]), np.min(original_vertices[:, 2]))
    max_z = max(np.max(registered_vertices[:, 2]), np.max(original_vertices[:, 2]))
    
    # Add some padding
    padding = 0.05 * max(max_x - min_x, max_y - min_y, max_z - min_z)
    
    for ax in [ax1, ax2]:
        ax.set_xlim(min_x - padding, max_x + padding)
        ax.set_ylim(min_y - padding, max_y + padding)
        ax.set_zlim(min_z - padding, max_z + padding)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=0, azim=0)  # Set initial view angle
        ax.set_aspect('equal')  # Set equal aspect ratio
    # Add a single legend
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=min(5, len(segments_to_visualize)))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # Make room for the legend
    plt.show()
    
    return segment_high_res_indices



##
def visualize_segmentation_comparison_superimpose(registered_vertices, original_vertices, segmentation_json_path, 
                                    padding=0.05, num_segments=None,
                                    specific_segments=None, downsample_factor=10, figsize=(18, 12)):
    """
    Visualizes low and high resolution segmentations side by side with matching colors.
    
    Parameters:
    -----------
    registered_vertices : numpy.ndarray
        Low-resolution registered vertices (e.g., 6890 vertices)
    original_vertices : numpy.ndarray
        High-resolution original vertices (e.g., 1 million vertices)
    segmentation_json_path : str
        Path to the JSON file containing segmentation indices
    padding : float
        Padding factor for bounding box (as fraction of size)
    num_segments : int or None
        Number of segments to visualize (None for all)
    specific_segments : list or None
        List of specific segment names to visualize (None for random selection)
    downsample_factor : int
        Factor to downsample high-resolution segments for visualization
    figsize : tuple
        Figure size for the plot
    """
    # Load segmentation data
    with open(segmentation_json_path, 'r') as f:
        segmentation = json.load(f)
    
    # Get list of all segments
    all_segments = list(segmentation.keys())
    
    # Determine which segments to visualize
    if specific_segments is not None:
        # Verify that all specified segments exist
        for segment in specific_segments:
            if segment not in all_segments:
                raise ValueError(f"Segment '{segment}' not found in segmentation file")
        segments_to_visualize = specific_segments
    elif num_segments is not None:
        # Randomly select a subset of segments
        num_to_select = min(num_segments, len(all_segments))
        segments_to_visualize = random.sample(all_segments, num_to_select)
    else:
        # Visualize all segments
        segments_to_visualize = all_segments
    
    # Create a dictionary to store high-res indices for each segment
    segment_high_res_indices = {}
    
    # Create a colormap for segments (excluding very light colors)
    colors = list(mcolors.CSS4_COLORS.values())
    # Filter out very light colors 
    colors = [c for c in colors if sum(mcolors.to_rgb(c)) < 2.7]  # Exclude colors that are too light
    
    # Create figure with two subplots (side by side)
    fig = plt.figure(figsize=figsize)
    
    # Low-resolution subplot (left)
    ax  = fig.add_subplot(111, projection='3d')
    
     
    
    # Process each segment
    print(f"Processing {len(segments_to_visualize)} segments...")
    
    for i, segment_name in enumerate(segments_to_visualize):
        print(f"Processing segment {i+1}/{len(segments_to_visualize)}: {segment_name}")
        
        # Get indices for this segment
        segment_indices = segmentation[segment_name]
        
        # Map to high-resolution
        high_res_indices, high_res_vertices = map_to_high_resolution(
            registered_vertices,
            original_vertices,
            segment_indices,
            padding=padding,
            debug=False
        )
        
        # Store the high-res indices
        segment_high_res_indices[segment_name] = high_res_indices
        
        # Downsample for visualization if needed
        high_res_vertices_vis = high_res_vertices
        
        # Select color for this segment (consistent between plots)
        color = colors[i % len(colors)]
        
        # Plot high-resolution segment first (as background)
        ax.scatter(
            high_res_vertices_vis[:, 0],
            high_res_vertices_vis[:, 1],
            high_res_vertices_vis[:, 2],
            c='red',
            s=2,  # Smaller points for high-res mesh
            alpha=0.005,  # Very transparent
            label='High-res'
        )

        # Plot low-resolution segment on top
        ax.scatter(
            registered_vertices[segment_indices, 0],
            registered_vertices[segment_indices, 1],
            registered_vertices[segment_indices, 2],
            c='blue',  # Use a contrasting color
            s=10,  # Larger points for better visibility
            alpha=1.0,  # Fully opaque
            edgecolors='black',  # Add black outline
            linewidth=0.5,  # Thin outline
            label=segment_name
        )

    
    # Set view limits - use global min/max for consistent scale across subplots
    min_x = min(np.min(registered_vertices[:, 0]), np.min(original_vertices[:, 0]))
    max_x = max(np.max(registered_vertices[:, 0]), np.max(original_vertices[:, 0]))
    min_y = min(np.min(registered_vertices[:, 1]), np.min(original_vertices[:, 1]))
    max_y = max(np.max(registered_vertices[:, 1]), np.max(original_vertices[:, 1]))
    min_z = min(np.min(registered_vertices[:, 2]), np.min(original_vertices[:, 2]))
    max_z = max(np.max(registered_vertices[:, 2]), np.max(original_vertices[:, 2]))
    
    # Add some padding
    padding = 0.05 * max(max_x - min_x, max_y - min_y, max_z - min_z)
    
    ax.set_xlim(min_x - padding, max_x + padding)
    ax.set_ylim(min_y - padding, max_y + padding)
    ax.set_zlim(min_z - padding, max_z + padding)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_aspect('equal')  # Set auto aspect ratio
    ax.view_init(elev=30, azim=45)  # Try different viewing angles    ax.set_aspect('equal')  # Set equal aspect ratio
     
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # Make room for the legend
    plt.show()
    
    return segment_high_res_indices
 
def main():
    # Load model
    bm, faces = load_body_model(config)
     
    # Load original vertices
     
    original_vertices = np.asarray(o3d.io.read_triangle_mesh(config.obj_file).vertices)
    # loading registred vertices 
    registered_vertices = np.load(config.registered_vertices)
    
 
    # # Visualize all segments with default padding (5%)
    # high_res_indices = visualize_segmentation_comparison(
    #     registered_vertices,
    #     original_vertices,
    #     "smpl_vert_segmentation.json",
    #     padding = 0.000
    # )

    # Or visualize with custom padding and specific segments
    high_res_indices = visualize_segmentation_comparison_superimpose(
        registered_vertices,
        original_vertices,
        "smpl_vert_segmentation.json",
        padding=0.0,  # 10% padding
        specific_segments=["rightLeg", "leftLeg" ]
    )
     


# model to use 

obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_03_mesh_open",
            "3DScan_010_03_mesh_open","3DScan_009_03_mesh_open"]

gender_list = ["male", "male","female","female"] 

# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 

model_name = 'smplh'
import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(0,1):#range(len(obj_list)):
    # Start timing this iteration
    iter_start_time = time.time()
    
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender = gender_list[i]
    # Initialize configuration
    debug=False
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.A_pose_dir}{obj_file_name}.obj"

    main()
    
    # End timing and record
    iter_end_time = time.time()
    elapsed_time = iter_end_time - iter_start_time
    execution_times.append(elapsed_time)
    
    print(f"Time taken for {obj_file_name}: {elapsed_time:.2f} seconds")

# Print summary statistics
total_time = time.time() - total_start_time
print("\n################################")
print("Execution Summary:")
print(f"Total time: {total_time:.2f} seconds")
print(f"Average time per item: {sum(execution_times)/len(execution_times):.2f} seconds")
print(f"Fastest: {min(execution_times):.2f} seconds")
print(f"Slowest: {max(execution_times):.2f} seconds")

# Print individual times
print("\nIndividual processing times:")
for i, t in enumerate(execution_times):
    print(f"{obj_list[i]}: {t:.2f} seconds")
