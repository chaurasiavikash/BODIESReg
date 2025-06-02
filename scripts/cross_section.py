



import numpy as np
from scipy.spatial import Delaunay
import json
import os



from utils_python.utils_main import *
from utils_python.utils_pose_correction  import *
 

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
# Example usage
 
    # Example call:
    # refined_vertices, info = get_refined_vertices(
    #     coarse_vertices,         # Coarse vertices from segmentation
    #     original_vertices,       # Original high-resolution vertices
    #     method="hybrid",         # Use hybrid method
    #     expansion_factor=0.05,   # 5% expansion of bounding box
    #     k_nearest=10             # 10 nearest neighbors per coarse vertex
    # )
    # print(f"Refined {info['coarse_vertex_count']} coarse vertices into {info['refined_vertex_count']} refined vertices")
   

def calculate_cross_section(body_part, joints_json_path, body_parts_to_joints_json_path, 
                           segmentation_json_path, original_vertices, registered_vertices, distance, 
                           key_measure="relative", debug=False):
    """
    Calculate the cross-section area of a body part at a specified distance.
    
    Parameters:
    -----------
    body_part : str
        The name of the body part to calculate cross-section for
    joints_json_path : str
        Path to the JSON file containing joint coordinates
    body_parts_to_joints_json_path : str
        Path to the JSON file mapping body parts to terminal joints
    segmentation_json_path : str
        Path to the JSON file containing segmentation indices
    registered_vertices : numpy.ndarray
        Array of registered vertices for the full mesh
    distance : float
        Distance from joint1 where to calculate cross-section
        If key_measure="relative", this is a fraction of the segment length (0.0 to 1.0)
        If key_measure="absolute", this is a distance in cm
    key_measure : str
        "relative" or "absolute" to determine how to interpret the distance parameter
    debug : bool
        If True, visualize the cross-section and vertices
    
    Returns:
    --------
    dict
        Dictionary containing cross-section area and related information
    """
    # Load segmentation indices
    with open(segmentation_json_path, 'r') as f:
        segmentation = json.load(f)
    
    # Check if body part exists in segmentation file
    if body_part not in segmentation:
        available_keys = list(segmentation.keys())
        error_msg = f"Body part '{body_part}' not found in segmentation file. Available keys are: {available_keys}"
        raise ValueError(error_msg)
    
    # Get indices for the specified body part
    indices = segmentation[body_part]
    
    # Extract vertices for the body part
    #vertices = registered_vertices[indices]
    
    _, vertices = map_to_high_resolution(registered_vertices, original_vertices, indices, padding=0.05, debug=False)
    # Load body parts to joints mapping
    with open(body_parts_to_joints_json_path, 'r') as f:
        body_parts_to_joints = json.load(f)
    
    # Ensure the body part exists in the mapping
    if body_part not in body_parts_to_joints:
        error_msg = f"Body part '{body_part}' not found in body_parts_to_joints mapping."
        raise ValueError(error_msg)
    
    # Get joint1 and joint2 for the body part
    joint1_name = body_parts_to_joints[body_part]["joint1"]
    joint2_name = body_parts_to_joints[body_part]["joint2"]
    
    if joint1_name is None:
        error_msg = f"Joint1 is None for body part '{body_part}'. Cannot calculate direction vector."
        raise ValueError(error_msg)
    
    # Load joints data
    with open(joints_json_path, 'r') as f:
        joints_data = json.load(f)
    
    # Get coordinates for joint1
    if joint1_name not in joints_data:
        error_msg = f"Joint '{joint1_name}' not found in joints file. Available joints: {list(joints_data.keys())}"
        raise ValueError(error_msg)
    
    joint1_coords = np.array(joints_data[joint1_name])
    
    # Handle case where joint2 is None (endpoint body parts)
    if joint2_name is None:
        # For terminal body parts, try to estimate a direction based on the vertices
        # Find the vertex furthest from joint1
        distances = np.sqrt(np.sum((vertices - joint1_coords)**2, axis=1))
        furthest_vertex_idx = np.argmax(distances)
        joint2_coords = vertices[furthest_vertex_idx]
        print(f"Note: Joint2 is None for '{body_part}'. Using furthest vertex as reference.")
    else:
        # Get coordinates for joint2
        if joint2_name not in joints_data:
            error_msg = f"Joint '{joint2_name}' not found in joints file. Available joints: {list(joints_data.keys())}"
            raise ValueError(error_msg)
        joint2_coords = np.array(joints_data[joint2_name])
    
    # Calculate direction vector from joint1 to joint2
    direction_vector = joint2_coords - joint1_coords
    segment_length = np.linalg.norm(direction_vector)
    unit_vector = direction_vector / segment_length
    
    # Calculate the position where to measure the cross-section
    if key_measure == "relative":
        # Ensure distance is between 0 and 1
        if distance < 0 or distance > 1:
            raise ValueError("For relative measurement, distance must be between 0 and 1.")
        position = joint1_coords + distance * direction_vector
    elif key_measure == "absolute":
        # Convert distance to the same unit as the mesh if needed
        # This assumes distance is in cm and needs to be adjusted based on your units
        position = joint1_coords + distance * unit_vector
    else:
        raise ValueError("key_measure must be either 'relative' or 'absolute'.")
    
    # Define thickness for cross-section plane (adjust based on mesh density)
    # This creates a slab rather than a perfect plane to capture enough vertices
    epsilon = segment_length * 0.02  # 2% of segment length as default thickness
    
    # Find vertices near the cross-section plane
    # Project each vertex onto the line defined by unit_vector
    vertex_to_joint1 = vertices - joint1_coords
    projections = np.dot(vertex_to_joint1, unit_vector)
    
    # Calculate distance from the target position along the unit vector
    distances_from_target = np.abs(projections - np.dot(position - joint1_coords, unit_vector))
    
    # Select vertices within epsilon distance from the plane
    cross_section_mask = distances_from_target < epsilon
    cross_section_vertices = vertices[cross_section_mask]
    
    # If we don't have enough vertices, increase epsilon
    if len(cross_section_vertices) < 3:
        print(f"Warning: Not enough vertices found with epsilon={epsilon}. Increasing epsilon.")
        epsilon = segment_length * 0.05  # Try with 5%
        cross_section_mask = distances_from_target < epsilon
        cross_section_vertices = vertices[cross_section_mask]
        
        if len(cross_section_vertices) < 3:
            raise ValueError("Not enough vertices found for cross-section calculation even with increased epsilon.")
    
    # Project cross-section vertices onto the plane perpendicular to the unit vector
    # Create a coordinate system on the plane
    # Find two orthogonal vectors in the plane
    if np.abs(unit_vector[0]) < np.abs(unit_vector[1]) and np.abs(unit_vector[0]) < np.abs(unit_vector[2]):
        # If x component is smallest
        tangent1 = np.array([0, -unit_vector[2], unit_vector[1]])
    elif np.abs(unit_vector[1]) < np.abs(unit_vector[0]) and np.abs(unit_vector[1]) < np.abs(unit_vector[2]):
        # If y component is smallest
        tangent1 = np.array([-unit_vector[2], 0, unit_vector[0]])
    else:
        # If z component is smallest
        tangent1 = np.array([-unit_vector[1], unit_vector[0], 0])
    
    tangent1 = tangent1 / np.linalg.norm(tangent1)
    tangent2 = np.cross(unit_vector, tangent1)
    
    # Project vertices onto the plane
    projected_vertices_2d = np.zeros((len(cross_section_vertices), 2))
    for i, vertex in enumerate(cross_section_vertices):
        # Vector from position to vertex
        v = vertex - position
        # Project onto tangent vectors
        projected_vertices_2d[i, 0] = np.dot(v, tangent1)
        projected_vertices_2d[i, 1] = np.dot(v, tangent2)
    
    # Calculate cross-section area using convex hull
    try:
        hull = ConvexHull(projected_vertices_2d)
        cross_section_area = hull.volume  # In 2D, .volume is the area
    except Exception as e:
        print(f"Error calculating convex hull: {e}")
        # Fallback: estimate area using minimum bounding rectangle
        min_coords = np.min(projected_vertices_2d, axis=0)
        max_coords = np.max(projected_vertices_2d, axis=0)
        cross_section_area = (max_coords[0] - min_coords[0]) * (max_coords[1] - min_coords[1])
        print("Used bounding rectangle as fallback for area calculation.")
    
    # Create result dictionary
    result = {
        "body_part": body_part,
        "joint1": joint1_name,
        "joint2": joint2_name,
        "segment_length": segment_length,
        "measurement_position": position.tolist(),
        "distance": distance,
        "key_measure": key_measure,
        "cross_section_area": cross_section_area,
        "num_vertices_used": len(cross_section_vertices)
    }
    
    # Debug visualization if requested
    if debug:
        visualize_cross_section(
            vertices, cross_section_vertices, 
            joint1_coords, joint2_coords, 
            position, unit_vector, tangent1, tangent2,
            projected_vertices_2d, hull if 'hull' in locals() else None,
            body_part, full_body_vertices=registered_vertices
        )
    
    return result

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def visualize_cross_section(vertices, cross_section_vertices, 
                           joint1, joint2, position, unit_vector, 
                           tangent1, tangent2, projected_vertices_2d,
                           hull, body_part, full_body_vertices=None):
    """
    Visualize the body part, cross-section, and relevant landmarks.
    
    Parameters:
    -----------
    vertices : numpy.ndarray
        Original vertices of the body part
    cross_section_vertices : numpy.ndarray
        Vertices selected for cross-section calculation
    joint1, joint2 : numpy.ndarray
        Coordinates of the terminal joints
    position : numpy.ndarray
        Position where cross-section is calculated
    unit_vector, tangent1, tangent2 : numpy.ndarray
        Vectors defining the cross-section plane
    projected_vertices_2d : numpy.ndarray
        2D projections of cross-section vertices
    hull : scipy.spatial.ConvexHull or None
        Convex hull of the projected vertices
    body_part : str
        Name of the body part
    full_body_vertices : numpy.ndarray or None
        Full body mesh vertices for context
    """
    # Create figure with two subplots (3D view and 2D cross-section)
    fig = plt.figure(figsize=(15, 7))
    
    # 3D view of the body part and cross-section
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Plot full body if provided (with low alpha for context)
    if full_body_vertices is not None:
        # Downsample for performance if there are too many vertices
        if len(full_body_vertices) > 5000:
            step = len(full_body_vertices) // 5000
            downsampled_vertices = full_body_vertices[::step]
        else:
            downsampled_vertices = full_body_vertices
            
        ax1.scatter(downsampled_vertices[:, 0], downsampled_vertices[:, 1], downsampled_vertices[:, 2], 
                   color='gray', alpha=0.3, s=1, label='Full body')
    
    # Plot all vertices of the body part with higher visibility
    ax1.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
               color='blue', alpha=0.7, s=5, label='Body part vertices')
    
    # Plot cross-section vertices with high visibility
    ax1.scatter(cross_section_vertices[:, 0], cross_section_vertices[:, 1], cross_section_vertices[:, 2], 
               color='red', s=10, alpha=1.0, label='Cross-section vertices')
    
    # Plot joint1 and joint2
    ax1.scatter(joint1[0], joint1[1], joint1[2], color='blue', s=100, label='Joint 1')
    ax1.scatter(joint2[0], joint2[1], joint2[2], color='green', s=100, label='Joint 2')
    
    # Plot position where cross-section is measured
    ax1.scatter(position[0], position[1], position[2], color='purple', s=100, label='Cross-section position')
    
    # Plot the direction vector
    arrow_length = np.linalg.norm(joint2 - joint1) * 0.2
    ax1.quiver(position[0], position[1], position[2],
              unit_vector[0] * arrow_length, unit_vector[1] * arrow_length, unit_vector[2] * arrow_length,
              color='black', label='Direction vector')
    
    # Visualize the cross-section plane as a translucent rectangle
    # This will make the cross-section region much more visible
    plane_size = max_range = np.array([
        vertices[:, 0].max() - vertices[:, 0].min(),
        vertices[:, 1].max() - vertices[:, 1].min(),
        vertices[:, 2].max() - vertices[:, 2].min()
    ]).max() * 0.5
    
    # Create corners of the plane
    corners = np.array([
        position + tangent1 * plane_size + tangent2 * plane_size,
        position + tangent1 * plane_size - tangent2 * plane_size,
        position - tangent1 * plane_size - tangent2 * plane_size,
        position - tangent1 * plane_size + tangent2 * plane_size
    ])
    
    # Plot the plane
    ax1.add_collection3d(Poly3DCollection([corners], alpha=0.2, color='orange', 
                        edgecolor='red', linewidth=2))
    
    # Set labels and title
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'3D View of {body_part} with Cross-section')
    ax1.legend()
    
    # Make axes equal for better visualization
    # Use the body part vertices for axis scaling if no full body, otherwise use full body
    scaling_vertices = full_body_vertices if full_body_vertices is not None else vertices
    
    max_range = np.array([
        scaling_vertices[:, 0].max() - scaling_vertices[:, 0].min(),
        scaling_vertices[:, 1].max() - scaling_vertices[:, 1].min(),
        scaling_vertices[:, 2].max() - scaling_vertices[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (scaling_vertices[:, 0].max() + scaling_vertices[:, 0].min()) * 0.5
    mid_y = (scaling_vertices[:, 1].max() + scaling_vertices[:, 1].min()) * 0.5
    mid_z = (scaling_vertices[:, 2].max() + scaling_vertices[:, 2].min()) * 0.5
    
    ax1.set_xlim(mid_x - max_range, mid_x + max_range)
    ax1.set_ylim(mid_y - max_range, mid_y + max_range)
    ax1.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Add grid lines for better spatial perception
    ax1.grid(True)
    
    # 2D view of the cross-section
    ax2 = fig.add_subplot(122)
    
    # Plot projected vertices
    ax2.scatter(projected_vertices_2d[:, 0], projected_vertices_2d[:, 1], 
               color='red', s=20, label='Projected vertices')
    
    # Plot convex hull with thick, visible line
    if hull is not None:
        for simplex in hull.simplices:
            ax2.plot(projected_vertices_2d[simplex, 0], projected_vertices_2d[simplex, 1], 
                    'k-', linewidth=3)
        
        # Fill the hull with semi-transparent color
        hull_points = projected_vertices_2d[hull.vertices]
        ax2.fill(hull_points[:, 0], hull_points[:, 1], alpha=0.3, color='red')
    
    # Set labels and title
    ax2.set_xlabel('Tangent 1')
    ax2.set_ylabel('Tangent 2')
    ax2.set_title(f'2D Cross-section of {body_part}')
    ax2.grid(True)
    ax2.axis('equal')
    
    # Add area calculation to the 2D plot if hull exists
    if hull is not None:
        area = hull.volume  # In 2D, .volume is the area
        ax2.text(0.05, 0.95, f"Area: {area:.2f} square units", 
                transform=ax2.transAxes, fontsize=12, 
                bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.show()
 

 
def main():
    # Load model
    bm, faces = load_body_model(config)
     
    # Load original vertices
     
    original_vertices = np.asarray(o3d.io.read_triangle_mesh(config.obj_file).vertices)
    # loading registred vertices 
    registered_vertices = np.load(config.registered_vertices)
    
    visualize_two_point_clouds_plain(original_vertices, registered_vertices,shift_distance=200)
    ## segment length estimation 
    joints_json_path  = config.joints_original_path
    body_parts_json_path = config.body_parts_joints_path
    smpl_vert_segmentation_json_path = config.template_segmentation  

    result = calculate_cross_section(
        "leftForeArm", 
        joints_json_path, 
        body_parts_json_path, 
        smpl_vert_segmentation_json_path, 
        original_vertices,
        registered_vertices,
        0.5,  # Measure at 50% of segment length
        key_measure="relative", 
        debug=True
    )
    print(f"Cross-section area: {result['cross_section_area']} square units")


# model to use 

obj_list = ['3DScan_118_03_mesh_open.obj',"3DScan_107_03_mesh_open.obj",
            "3DScan_010_03_mesh_open.obj","3DScan_009_03_mesh_open.obj"]

gender_list = ["male", "male","female","female"] 

# model to use 
obj_list = ['3DScan_118_01_mesh_open.obj',"3DScan_107_01_x2_mesh_open.obj",
            "3DScan_010_01_mesh_open.obj","3DScan_009_01_mesh_open.obj"]

gender_list = ["male", "male","female","female"] 

model_name = 'smplh'
import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(1,2):#range(len(obj_list)):
    # Start timing this iteration
    iter_start_time = time.time()
    
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender = gender_list[i]
    # Initialize configuration
    debug= True
    input_dir = 'input/A_pose'
    config = Config(obj_file_name=obj_file_name, input_dir = input_dir,gender=gender, model_name=model_name)
   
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
