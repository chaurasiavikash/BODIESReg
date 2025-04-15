



import numpy as np
from scipy.spatial import Delaunay
import json
import os



from utils_main import *
from utils_pose_correction  import *
 

import numpy as np
import json
from scipy.spatial.distance import euclidean

def calculate_segment_lengths(joints_json_path, output_json_path,head_tip):
    """
    Calculate the lengths of skeletal segments between connected joints,
    detect the unit of measurement, and save the results.
    
    Parameters:
    -----------
    joints_json_path : str
        Path to the JSON file containing joint coordinates
    output_json_path : str
        Path to save the output JSON file with segment lengths
    
    Returns:
    --------
    tuple
        (segment_lengths, unit_of_measurement)
    """
    # Define SMPL-H kinematic tree (parent-child relationships)
    kinematic_tree = [
        -1,    # 0: pelvis (root, no parent)
        0,     # 1: left_hip
        0,     # 2: right_hip
        0,     # 3: spine1
        1,     # 4: left_knee
        2,     # 5: right_knee
        3,     # 6: spine2
        4,     # 7: left_ankle
        5,     # 8: right_ankle
        6,     # 9: spine3
        7,     # 10: left_foot
        8,     # 11: right_foot
        9,     # 12: neck
        12,    # 13: left_collar
        12,    # 14: right_collar
        12,    # 15: head
        13,    # 16: left_shoulder
        14,    # 17: right_shoulder
        16,    # 18: left_elbow
        17,    # 19: right_elbow
        18,    # 20: left_wrist
        19     # 21: right_wrist
    ]
    
    # Joint names for better keys in the output
    joint_names = [
        "pelvis", "left_hip", "right_hip", "spine1", 
        "left_knee", "right_knee", "spine2", 
        "left_ankle", "right_ankle", "spine3", 
        "left_foot", "right_foot", "neck", 
        "left_collar", "right_collar", "head", 
        "left_shoulder", "right_shoulder", "left_elbow", 
        "right_elbow", "left_wrist", "right_wrist"
    ]
    
    # Load joint coordinates
    with open(joints_json_path, 'r') as f:
        joints_data = json.load(f)
    
    # Map joint names to their positions in the kinematic tree
    joint_to_index = {name: i for i, name in enumerate(joint_names)}
    
    # Create a numpy array to store joint coordinates in the correct order
    joints = np.zeros((len(joint_names), 3))
    
    # Fill in the array with joint coordinates
    for joint_name, coords in joints_data.items():
        if joint_name in joint_to_index:
            index = joint_to_index[joint_name]
            joints[index] = coords
    
    # Calculate all segment lengths
    segment_lengths = {}
    
    # List to store key segments for unit detection
    key_segments_lengths = []
    
    for child_idx in range(1, len(kinematic_tree)):  # Skip root
        parent_idx = kinematic_tree[child_idx]
        if parent_idx == -1:  # Skip if no parent
            continue
            
        # Calculate Euclidean distance between parent and child joint
        length = euclidean(joints[parent_idx], joints[child_idx])
        
        # Create a meaningful segment name
        segment_name = f"{joint_names[parent_idx]}_to_{joint_names[child_idx]}"
        segment_lengths[segment_name] = length
        
        # Store key segment lengths for unit detection
        if (joint_names[parent_idx] == "left_hip" and joint_names[child_idx] == "left_knee") or \
           (joint_names[parent_idx] == "left_knee" and joint_names[child_idx] == "left_ankle") or \
           (joint_names[parent_idx] == "right_hip" and joint_names[child_idx] == "right_knee") or \
           (joint_names[parent_idx] == "right_knee" and joint_names[child_idx] == "right_ankle"):
            key_segments_lengths.append(length)
    
    # Detect unit of measurement based on average leg segment length
    # If no key segments were found, use the first available segment
    if not key_segments_lengths and segment_lengths:
        key_segments_lengths = [next(iter(segment_lengths.values()))]
    
    # Ensure we have at least one segment to work with
    if key_segments_lengths:
        avg_leg_segment = np.mean(key_segments_lengths)
        
        # Reference values for an average adult (in meters)
        # Upper leg (hip to knee): ~0.45m, Lower leg (knee to ankle): ~0.43m
        avg_leg_segment_reference = 0.44  # in meters
        
        # Determine unit based on order of magnitude
        if avg_leg_segment > 10:  # Likely in millimeters
            unit = "mm"
            conversion_factor = 0.001  # mm to m
        elif avg_leg_segment > 1:  # Likely in centimeters
            unit = "cm"
            conversion_factor = 0.01  # cm to m
        else:  # Likely already in meters
            unit = "m"
            conversion_factor = 1.0
    else:
        # Default to millimeters if we couldn't determine from segments
        unit = "mm"
        conversion_factor = 0.001
    
    # Convert all segment lengths to meters for standardization
    segment_lengths_meters = {key: value * conversion_factor for key, value in segment_lengths.items()}
    
    # Create output dictionary with both original and standardized values
    output_data = {
        "original_unit": unit,
        "segment_lengths_original": segment_lengths,
        "segment_lengths_meters": segment_lengths_meters,
        "height_estimate": calculate_height_estimate(joints,  conversion_factor, joint_names, joints_data,head_tip)
    }
    
    # Save to JSON
    with open(output_json_path, 'w') as f:
        json.dump(output_data, f, indent=4)
    
    return segment_lengths, unit

def calculate_height_estimate(joints,  conversion_factor, joint_names, joints_data,head_tip):
    """
    Estimate the height of the person based on joint positions using a comprehensive
    approach that measures lower body and upper body segments separately.
    
    Parameters:
    -----------
    joints : numpy.ndarray
        Array of joint positions
    kinematic_tree : list
        List defining parent-child relationships
    conversion_factor : float
        Factor to convert to meters
    joint_names : list
        List of joint names
    joints_data : dict
        Original joints data with potential additional points like "tip"
    
    Returns:
    --------
    dict
        Dictionary with height estimate and component measurements
    """
    # Calculate lower body height (average of left and right lower limbs)
    
    # Left lower limb
    left_hip_idx = joint_names.index("left_hip")
    left_knee_idx = joint_names.index("left_knee")
    left_ankle_idx = joint_names.index("left_ankle")
    
    left_hip_to_knee = euclidean(joints[left_hip_idx], joints[left_knee_idx])
    left_knee_to_ankle = euclidean(joints[left_knee_idx], joints[left_ankle_idx])
    left_lower = left_hip_to_knee + left_knee_to_ankle
    
    # Right lower limb
    right_hip_idx = joint_names.index("right_hip")
    right_knee_idx = joint_names.index("right_knee")
    right_ankle_idx = joint_names.index("right_ankle")
    
    right_hip_to_knee = euclidean(joints[right_hip_idx], joints[right_knee_idx])
    right_knee_to_ankle = euclidean(joints[right_knee_idx], joints[right_ankle_idx])
    right_lower = right_hip_to_knee + right_knee_to_ankle
    
    # Average lower body height
    lower_body_height = (left_lower + right_lower) / 2
    
    # Calculate upper body height
    
    # Midpoint of hips
    mid_hips = (joints[left_hip_idx] + joints[right_hip_idx]) / 2
    
    # Get indices for spine joints
    pelvis_idx = joint_names.index("pelvis")
    spine1_idx = joint_names.index("spine1")
    spine2_idx = joint_names.index("spine2")
    spine3_idx = joint_names.index("spine3")
    neck_idx = joint_names.index("neck")
    head_idx = joint_names.index("head")
    
    # Calculate each segment length in the upper body chain
    mid_to_pelvis = euclidean(mid_hips, joints[pelvis_idx])
    pelvis_to_spine1 = euclidean(joints[pelvis_idx], joints[spine1_idx])
    spine1_to_spine2 = euclidean(joints[spine1_idx], joints[spine2_idx])
    spine2_to_spine3 = euclidean(joints[spine2_idx], joints[spine3_idx])
    spine3_to_neck = euclidean(joints[spine3_idx], joints[neck_idx])
    neck_to_head = euclidean(joints[neck_idx], joints[head_idx])
    
    # Check if tip is available in the joints data
    tip_coords = np.array(head_tip)
    head_to_tip = euclidean(joints[head_idx], tip_coords)
    
    # Sum upper body segments
    upper_body_height = (
        mid_to_pelvis + 
        pelvis_to_spine1 + 
        spine1_to_spine2 + 
        spine2_to_spine3 + 
        spine3_to_neck + 
        neck_to_head + 
        head_to_tip
    )
    
    # Total height
    total_height = (lower_body_height + upper_body_height) * conversion_factor
    
    # Return detailed height information
    return {
        "total_height_meters": total_height,
        "lower_body_meters": lower_body_height * conversion_factor,
        "upper_body_meters": upper_body_height * conversion_factor,
        "components": {
            "left_hip_to_knee_meters": left_hip_to_knee * conversion_factor,
            "left_knee_to_ankle_meters": left_knee_to_ankle * conversion_factor,
            "right_hip_to_knee_meters": right_hip_to_knee * conversion_factor,
            "right_knee_to_ankle_meters": right_knee_to_ankle * conversion_factor,
            "mid_to_pelvis_meters": mid_to_pelvis * conversion_factor,
            "pelvis_to_spine1_meters": pelvis_to_spine1 * conversion_factor,
            "spine1_to_spine2_meters": spine1_to_spine2 * conversion_factor,
            "spine2_to_spine3_meters": spine2_to_spine3 * conversion_factor,
            "spine3_to_neck_meters": spine3_to_neck * conversion_factor,
            "neck_to_head_meters": neck_to_head * conversion_factor,
            "head_to_tip_meters": head_to_tip * conversion_factor
        }
    }
 


###### volume calculation 
def calculate_segment_volumes(vertices, segments_json_path, output_json_path):
    """
    Calculate the volume of each body segment using tetrahedralization.
    
    Parameters:
    -----------
    vertices : numpy.ndarray
        Nx3 array of vertices for the full body mesh
    segments_json_path : str
        Path to the JSON file containing segment indices
    output_json_path : str
        Path to save the output JSON file with segment volumes
    
    Returns:
    --------
    dict
        Dictionary with segment names as keys and their volumes as values
    """
    # Load the existing lengths JSON file
    with open(output_json_path, 'r') as f:
        lengths_data = json.load(f)
    # Get the original unit from the lengths data
    original_unit = lengths_data.get("original_unit", "mm")  # Default to mm if not found

    # Derive the volume unit based on the original unit
    volume_unit = f"{original_unit}^3"
    # Load segment indices for volume calculation
    with open(segments_json_path, 'r') as f:
        segments = json.load(f)

    # Initialize volumes dictionary
    segment_volumes = {}

    # Process each segment
    for segment_name, indices in segments.items():
        # Extract segment vertices
        segment_vertices = vertices[indices]

        # Calculate volume for the segment
        volume = calculate_volume_tetrahedralization(segment_vertices)

        # Store in results
        segment_volumes[segment_name] = volume

    # Add the volumes to the existing lengths data
    
    lengths_data["volume_unit"] = volume_unit
    lengths_data["segment_volumes"] = segment_volumes

    # Save the updated data back to the lengths JSON file
    with open(output_json_path, 'w') as f:
        json.dump(lengths_data, f, indent=4)

    return segment_volumes

def calculate_volume_tetrahedralization(points):
    """
    Calculate volume of a point cloud using tetrahedralization.
    
    Parameters:
    -----------
    points : numpy.ndarray
        Nx3 array of points
    
    Returns:
    --------
    float
        Volume of the segment
    """
    # Check if we have enough points
    if len(points) < 4:
        return 0.0
    
    # Create a closed mesh by adding a centroid point
    centroid = np.mean(points, axis=0)
    
    # Perform Delaunay tetrahedralization
    try:
        tetra = Delaunay(points)
        
        # Calculate volume of each tetrahedron
        total_volume = 0.0
        
        for simplex in tetra.simplices:
            # Get the four vertices of the tetrahedron
            p1 = points[simplex[0]]
            p2 = points[simplex[1]]
            p3 = points[simplex[2]]
            p4 = points[simplex[3]]
            
            # Calculate volume using scalar triple product
            # V = (1/6) * |dot(p1-p4, cross(p2-p4, p3-p4))|
            v1 = p2 - p1
            v2 = p3 - p1
            v3 = p4 - p1
            volume = abs(np.dot(v1, np.cross(v2, v3))) / 6.0
            
            total_volume += volume
        
        return total_volume
    except Exception as e:
        # If tetrahedralization fails, fall back to convex hull approximation
        # This is a simpler approach but less accurate for non-convex shapes
        from scipy.spatial import ConvexHull
        hull = ConvexHull(points)
        return hull.volume

def handle_open_segments(points, is_proximal=True, is_distal=True):
    """
    Handle open segments by capping the ends.
    This function can be called before calculate_volume_tetrahedralization
    to ensure closed meshes.
    
    Parameters:
    -----------
    points : numpy.ndarray
        Nx3 array of points
    is_proximal : bool
        Whether the segment has an open proximal end (e.g., where a limb meets the torso)
    is_distal : bool
        Whether the segment has an open distal end (e.g., at the ankle for the leg)
    
    Returns:
    --------
    numpy.ndarray
        Array of points with added cap points
    """
    # This is a simplified approach - in a real implementation, 
    # you would need to identify boundary points and fit appropriate caps
    
    # Get the principal axis (assuming it's along the longest dimension)
    pca_axis = np.argmax(np.max(points, axis=0) - np.min(points, axis=0))
    
    # Sort points along this axis
    sorted_indices = np.argsort(points[:, pca_axis])
    sorted_points = points[sorted_indices]
    
    # Get boundary points (proximal and distal ends)
    proximal_points = sorted_points[:10]  # Take first 10 points as proximal boundary
    distal_points = sorted_points[-10:]   # Take last 10 points as distal boundary
    
    # Calculate centroids of boundaries
    proximal_centroid = np.mean(proximal_points, axis=0)
    distal_centroid = np.mean(distal_points, axis=0)
    
    # Add centroids as capping points if the ends are open
    capped_points = points.copy()
    if is_proximal:
        capped_points = np.vstack((capped_points, proximal_centroid))
    if is_distal:
        capped_points = np.vstack((capped_points, distal_centroid))
    
    return capped_points

 

## code for vertices visualization with indices 
import numpy as np
import plotly.graph_objs as go
import plotly.io as pio

class MeshVertexVisualizer:
    def __init__(self, vertices, colors=None):
        """
        Initialize the mesh vertex visualizer
        
        Parameters:
        -----------
        vertices : numpy.ndarray
            Array of 3D vertices with shape (n_vertices, 3)
        colors : numpy.ndarray, optional
            Array of colors for vertices. If None, defaults to red.
        """
        # Ensure vertices are a numpy array
        self.vertices = np.asarray(vertices)
        
        # Set up colors
        if colors is None:
            # Default to red if no colors provided
            colors = np.full((len(vertices), 3), [255, 0, 0])
        
        self.colors = colors
    
    def visualize(self, title="3D Vertex Visualization", 
                  opacity=0.8, 
                  point_size=1, 
                  hover_template=None):
        """
        Create an interactive 3D scatter plot of vertices
        
        Parameters:
        -----------
        title : str, optional
            Title of the visualization
        opacity : float, optional
            Opacity of the points (0-1)
        point_size : int, optional
            Size of the points
        hover_template : str, optional
            Custom hover template for additional information
        """
        # Prepare hover template
        if hover_template is None:
            hover_template = (
                "<b>Vertex Index</b>: %{customdata[0]}<br>"
                "<b>X</b>: %{x:.4f}<br>"
                "<b>Y</b>: %{y:.4f}<br>"
                "<b>Z</b>: %{z:.4f}<extra></extra>"
            )
        
        # Create scatter plot
        scatter = go.Scatter3d(
            x=self.vertices[:, 0],
            y=self.vertices[:, 1],
            z=self.vertices[:, 2],
            mode='markers',
            marker=dict(
                size=point_size,
                color=[f'rgb({c[0]},{c[1]},{c[2]})' for c in self.colors],
                opacity=opacity
            ),
            customdata=np.column_stack((
                np.arange(len(self.vertices)),  # Add vertex indices
                self.vertices
            )),
            hovertemplate=hover_template
        )
        
        # Create layout
        layout = go.Layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z'
            )
        )
        
        # Create figure
        fig = go.Figure(data=[scatter], layout=layout)
        
        # Configure for interactive use
        fig.update_layout(
            margin=dict(l=0, r=0, b=0, t=30)
        )
        
        # Show the plot
        fig.show()
    
    def save_visualization(self, filename, title="3D Vertex Visualization"):
        """
        Save the visualization to an HTML file
        
        Parameters:
        -----------
        filename : str
            Path to save the HTML file
        title : str, optional
            Title of the visualization
        """
        # Create scatter plot
        scatter = go.Scatter3d(
            x=self.vertices[:, 0],
            y=self.vertices[:, 1],
            z=self.vertices[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=[f'rgb({c[0]},{c[1]},{c[2]})' for c in self.colors],
                opacity=1.0
            ),
            customdata=np.column_stack((
                np.arange(len(self.vertices)),  # Add vertex indices
                self.vertices
            )),
            hovertemplate=(
                "<b>Vertex Index</b>: %{customdata[0]}<br>"
                "<b>X</b>: %{x:.4f}<br>"
                "<b>Y</b>: %{y:.4f}<br>"
                "<b>Z</b>: %{z:.4f}<extra></extra>"
            )
        )
        
        # Create layout
        layout = go.Layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z'
            )
        )
        
        # Create figure
        fig = go.Figure(data=[scatter], layout=layout)
        
        # Save to HTML
        pio.write_html(fig, file=filename, auto_open=False)

# Utility functions for loading vertices
def load_vertices_from_mesh(mesh_path):
    """
    Load vertices from a mesh file
    
    Parameters:
    -----------
    mesh_path : str
        Path to the mesh file (e.g., .obj, .ply)
    
    Returns:
    --------
    numpy.ndarray
        Array of vertices
    """
    import trimesh
    
    # Load mesh using trimesh
    mesh = trimesh.load_mesh(mesh_path)
    
    # Return vertices
    return mesh.vertices
 
# Troubleshooting Notes:
# 1. If you encounter OpenGL issues, you might need to:
#    - Install appropriate OpenGL drivers
#    - Use software rendering: export MESA_GL_VERSION_OVERRIDE=3.3
#    - Install additional OpenGL libraries
# 2. For CUDA-related Open3D visualizations, ensure CUDA is properly set up
# 3. Try alternative visualization methods if issues persist
## registration process beings


import json

def create_body_parts_to_joints_mapping(output_json_path):
    """
    Create a mapping dictionary between body parts and their terminal joints.
    
    Parameters:
    -----------
    output_json_path : str
        Path to save the output JSON file
    
    Returns:
    --------
    dict
        Dictionary mapping body parts to terminal joints
    """
    # Create the mapping dictionary
    body_parts_to_joints = {
        # Legs (knee as joint 1 as requested)
        "rightUpLeg": {"joint1": "right_knee", "joint2": "right_hip"},
        "rightLeg": {"joint1": "right_ankle", "joint2": "right_knee"},
        "leftUpLeg": {"joint1": "left_knee", "joint2": "left_hip"},
        "leftLeg": {"joint1": "left_ankle", "joint2": "left_knee"},
        
        # Feet
        "rightFoot": {"joint1": "right_foot", "joint2": "right_ankle"},
        "leftFoot": {"joint1": "left_foot", "joint2": "left_ankle"},
        
        # Toe bases (connecting to feet)
        "rightToeBase": {"joint1": "right_foot", "joint2": None},  # Toe base is at the end
        "leftToeBase": {"joint1": "left_foot", "joint2": None},    # Toe base is at the end
        
        # Arms (shoulder as joint 1 as mentioned)
        "rightArm": {"joint1": "right_shoulder", "joint2": "right_elbow"},
        "leftArm": {"joint1": "left_shoulder", "joint2": "left_elbow"},
        
        # Forearms
        "rightForeArm": {"joint1": "right_elbow", "joint2": "right_wrist"},
        "leftForeArm": {"joint1": "left_elbow", "joint2": "left_wrist"},
        
        # Hands
        "rightHand": {"joint1": "right_wrist", "joint2": None},  # Hand is at the end
        "leftHand": {"joint1": "left_wrist", "joint2": None},    # Hand is at the end
        
        # Fingers (connected to hands)
        "rightHandIndex1": {"joint1": "right_wrist", "joint2": None},
        "leftHandIndex1": {"joint1": "left_wrist", "joint2": None},
        
        # Spine sections
        "spine": {"joint1": "pelvis", "joint2": "spine1"},
        "spine1": {"joint1": "spine1", "joint2": "spine2"},
        "spine2": {"joint1": "spine2", "joint2": "spine3"},
        
        # Torso
        "hips": {"joint1": "pelvis", "joint2": None},
        
        # Shoulders
        "rightShoulder": {"joint1": "right_collar", "joint2": "right_shoulder"},
        "leftShoulder": {"joint1": "left_collar", "joint2": "left_shoulder"},
        
        # Neck and head
        "neck": {"joint1": "spine3", "joint2": "neck"},
        "head": {"joint1": "neck", "joint2": "head"}
    }
    
    # Save the mapping to a JSON file
    with open(output_json_path, 'w') as f:
        json.dump(body_parts_to_joints, f, indent=4)
    
    return body_parts_to_joints

 

def cleanup_gpu_memory():
    # Delete all variables that might be holding tensors
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) or (hasattr(obj, 'data') and torch.is_tensor(obj.data)):
                del obj
        except:
            pass
    
    # Run garbage collection
    gc.collect()
    
    # Clear CUDA cache
    torch.cuda.empty_cache()
    
    # Print memory stats
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU memory cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# Use this after your optimization
cleanup_gpu_memory()


def main():
    # Load model
    bm, faces = load_body_model(config)

    # loading registred vertices 
    registered_vertices = np.load(config.registered_vertices)
    

    mapping = create_body_parts_to_joints_mapping("body_parts_to_joints.json")
    #load json file
    with open('smpl_vert_segmentation.json', 'r') as f:
        data = json.load(f)

    print('keys in the segmentation json file:', data.keys())
    # ## visualizing vertices for indexing
    # # Create and visualize
    # visualizer = MeshVertexVisualizer(registered_vertices )
        
    #     # Visualize
    # visualizer.visualize(
    #         title="Sample Vertex Visualization",
    #         point_size=1,
    #         opacity=0.5
    #     )
 

    ## segment length estimation 
    joints_json_path  = config.joints_original_path
    processed_data_json_path = config.processed_data
    
    
    
    #load json file
    with open(joints_json_path, 'r') as f:
        data = json.load(f)

    print('keys in the segmentation json file:', data.keys())
    # segment volume estimation 
    segmentation_json = 'smpl_vert_segmentation.json'
     
    head_tip = registered_vertices[250]
    lengths, unit = calculate_segment_lengths(joints_json_path,  processed_data_json_path,head_tip)
    print(f"Detected unit: {unit}")
    print(f"Segment lengths saved to segment_lengths.json")


    calculate_segment_volumes(registered_vertices, segmentation_json, processed_data_json_path)
    
 

# model to use 
obj_list = ['3DScan_118_03_mesh_open',"3DScan_107_03_mesh_open",
            "3DScan_010_03_mesh_open","3DScan_009_03_mesh_open"]

gender_list = ["male", "male","female","female"] 

model_name = 'smplh'
import time

# Track total execution time
total_start_time = time.time()
execution_times = []

for i in range(2,3):#range(len(obj_list)):
    # Start timing this iteration
    iter_start_time = time.time()
    
    print("################################")
    print(f'processing {obj_list[i]}')
    obj_file_name = obj_list[i]
    gender = gender_list[i]
    # Initialize configuration
    debug=False
    config = Config(obj_file_name=obj_file_name, gender=gender, model_name=model_name)
    config.obj_file =  f"{config.sit_pose_dir}{obj_file_name}.obj"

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
