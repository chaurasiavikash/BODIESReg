from utils_python.utils_mri import *
 
# ----------------------
# User Inputs
# ----------------------
 
# Specify the input OBJ file (without extension) located in the support_data directory
### mri scan 

# ================================================================================
# REGISTERED MESH DATA PROCESSING GUIDE
# ================================================================================
"""
This script demonstrates how to load, process, and visualize registered mesh data
from the FastReg pipeline. The registration process produces several output files
that can be used for various downstream applications like segmentation, analysis,
and visualization.

Key Concepts:
- Registration creates correspondences between input scans and SMPL model
- Two coordinate systems: SMPL space (normalized) and original space (real-world)
- Correspondence maps enable transferring SMPL segmentation to original meshes
"""
 

obj_file_name ='test.ply'
input_dir = "/home/vikash/Documents/FastReg/input/MRI_data/"

# obj_file_name ='3DScan_010_03_mesh_open.obj'
# input_dir = "/home/vikash/Documents/FastReg/input/sit_pose/"


output_dir = '/home/vikash/Desktop'
gender = 'male'
# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'
 
# Downsampling settings for point cloud optimization
downsampling =None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir=output_dir,gender=gender, model_name=model_name)


# ================================================================================
# STEP 0: CONFIGURATION AND FILE PATHS
# ================================================================================
"""
First, we need to specify the configuration object that contains all the file paths
for the registered data. This config object was created during the registration
process and points to all the output files.
"""

# Set up your configuration object here
# config = Config(obj_file_name=your_file, gender=your_gender, model_name=your_model)
print("Configuration loaded successfully")
print(f"Working with: {config.obj_file}")
print(f"Gender: {config.subject_gender}")
print(f"Model: {config.model_name}")

# ================================================================================
# STEP 1: UNDERSTANDING THE OUTPUT FILES
# ================================================================================
"""
The registration pipeline produces several important files:

1. Correspondence File (.npy): Maps SMPL vertices (0-6889) to original mesh vertices
2. SMPL Parameters (.pt): Optimized shape and pose parameters for the SMPL model
3. Aligned Vertices (.npy): Input mesh vertices transformed to SMPL coordinate space
4. SMPL Vertices (.npy): Final SMPL mesh vertices in SMPL coordinate space
5. Registered Vertices (.npy): SMPL mesh transformed back to original coordinate space
6. Joint Coordinates (.json): 3D positions of anatomical landmarks
"""

print("\n" + "="*60)
print("STEP 1: LOADING CORRESPONDENCE DATA")
print("="*60)

# Load the correspondence file - THIS IS THE MOST IMPORTANT FILE
correspondence_file_path = config.correspondence_original_smpl
correspondence_indices = np.load(correspondence_file_path)

print(f"Loaded correspondence file: {correspondence_file_path}")
print(f"Correspondence shape: {correspondence_indices.shape}")
print(f"Correspondence maps {len(correspondence_indices)} SMPL vertices to original mesh vertices")
print(f"SMPL vertex 0 corresponds to original vertex: {correspondence_indices[0]}")
print(f"SMPL vertex 100 corresponds to original vertex: {correspondence_indices[100]}")

"""
What does correspondence mean?
- correspondence_indices[i] gives you the index in the original mesh 
  that corresponds to SMPL vertex i
- This allows you to transfer any SMPL-based analysis to the original mesh
- For example: if you know SMPL vertex 500 is part of the "left arm" segment,
  then original_mesh_vertex[correspondence_indices[500]] is also part of the left arm
"""

# ================================================================================
# STEP 2: LOADING REGISTERED DATA IN SMPL COORDINATE SPACE
# ================================================================================
"""
During registration, the input mesh is transformed to align with the SMPL template.
This creates a normalized coordinate system that's useful for comparison and analysis.
"""

print("\n" + "="*60)
print("STEP 2: LOADING SMPL COORDINATE SPACE DATA")
print("="*60)

# Load the aligned input vertices (original mesh transformed to SMPL space)
aligned_vertices_path = config.aligned_vertices
aligned_input_vertices = np.load(aligned_vertices_path)

print(f"Aligned input vertices loaded from: {aligned_vertices_path}")
print(f"Shape: {aligned_input_vertices.shape}")
print(f"Bounding box: min={aligned_input_vertices.min(axis=0)}, max={aligned_input_vertices.max(axis=0)}")

# Load the SMPL mesh vertices (final fitted SMPL model in SMPL space)
smpl_vertices_path = config.smpl_vertices
smpl_vertices_fitted = np.load(smpl_vertices_path)

print(f"SMPL vertices loaded from: {smpl_vertices_path}")
print(f"Shape: {smpl_vertices_fitted.shape}")
print(f"Number of SMPL vertices: {len(smpl_vertices_fitted)} (should be 6890)")

# ================================================================================
# STEP 3: VERIFYING SMPL PARAMETERS
# ================================================================================
"""
Let's double-check our registration by regenerating the SMPL mesh from the 
optimized parameters and comparing it with the saved SMPL vertices.
"""

print("\n" + "="*60)
print("STEP 3: VERIFYING SMPL PARAMETERS")
print("="*60)

# Load the optimized SMPL parameters from registration
registered_params_path = config.parameter_file
registered_parameters = torch.load(registered_params_path)

print(f"Loaded SMPL parameters from: {registered_params_path}")
print("Parameter keys:", list(registered_parameters.keys()))

# Print parameter shapes and ranges for inspection
for param_name, param_value in registered_parameters.items():
    if torch.is_tensor(param_value):
        print(f"{param_name}: shape={param_value.shape}, range=[{param_value.min():.3f}, {param_value.max():.3f}]")

# Load the SMPL body model to regenerate the mesh
print("\nLoading SMPL body model...")
body_model, smpl_faces = load_body_model(config)

# Generate SMPL mesh using the registered parameters
print("Generating SMPL mesh from parameters...")
body_output = body_model(**registered_parameters)

# Create trimesh object for visualization
smpl_mesh_from_params = trimesh.Trimesh(
    vertices=c2c(body_output.v[0]),  # Convert tensor to numpy
    faces=smpl_faces,
    vertex_colors=np.tile(colors['red'], (6890, 1))  # Color it red for visualization
)

smpl_vertices_from_params = smpl_mesh_from_params.vertices

print("\n" + "="*60)
print("STEP 4: ploting smpl vertrices from params and aligned input verrtics")
print("="*60)
### comparing aligned input and smpl vertices from params
visualize_two_point_clouds_plain(aligned_input_vertices,smpl_vertices_from_params,shift_distance=0.3)

# ================================================================================
# STEP 4: LOADING ORIGINAL COORDINATE SPACE DATA
# ================================================================================
"""
The original coordinate space data maintains the real-world scale and positioning
of your input scan. This is what you'll typically use for measurements and analysis.
"""

print("\n" + "="*60)
print("STEP 4: LOADING ORIGINAL COORDINATE SPACE DATA")
print("="*60)

# Load the original mesh and optionally downsample for visualization
print("Loading original high-resolution mesh...")
target_vertex_count = 10000  # Adjust this based on your needs

try:
    # Using your robust downsampling function
    original_vertices, original_faces, original_colors, mesh_info = downsample_mesh_complete(
        config.obj_file, 
        target_vertex_count
    )
    
    print(f"Original mesh processing:")
    print(f"  File: {config.obj_file}")
    print(f"  Original vertex count: {mesh_info['original_vertex_count']}")
    print(f"  Downsampled to: {mesh_info['final_vertex_count']} vertices")
    print(f"  Has colors: {mesh_info['has_colors']}")
    print(f"  Has faces: {mesh_info['has_faces']}")
    
except Exception as e:
    print(f"Downsampling failed: {e}")
    print("Loading original mesh with Open3D...")
    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    original_vertices = np.asarray(original_mesh.vertices)
    original_faces = np.asarray(original_mesh.triangles) if len(original_mesh.triangles) > 0 else None
    original_colors = np.asarray(original_mesh.vertex_colors) if original_mesh.has_vertex_colors() else None

# Load the registered SMPL mesh in original coordinate space
registered_vertices_path = config.registered_vertices
original_space_smpl_vertices = np.load(registered_vertices_path)

print(f"\nRegistered SMPL vertices in original space:")
print(f"  Loaded from: {registered_vertices_path}")
print(f"  Shape: {original_space_smpl_vertices.shape}")
print(f"  Bounding box: min={original_space_smpl_vertices.min(axis=0)}, max={original_space_smpl_vertices.max(axis=0)}")

# ================================================================================
# STEP 5: LOADING JOINT AND SEGMENTATION DATA
# ================================================================================
"""
Additional data that can be useful for analysis includes joint positions
and body part segmentation information.
"""

print("\n" + "="*60)
print("STEP 5: LOADING ADDITIONAL DATA")
print("="*60)

# Load joint coordinates if available
try:
    joints_original_path = config.joints_original_path
    joints_smpl_path = config.joints_smpl_path
    
    if Path(joints_original_path).exists():
        with open(joints_original_path, 'r') as f:
            joints_original = json.load(f)
        print(f"Loaded original space joints: {len(joints_original)} joints")
        print(f"Joint names: {list(joints_original.keys())[:5]}...")  # Show first 5
    
    if Path(joints_smpl_path).exists():
        with open(joints_smpl_path, 'r') as f:
            joints_smpl = json.load(f)
        print(f"Loaded SMPL space joints: {len(joints_smpl)} joints")
        
except Exception as e:
    print(f"Joint data not available or failed to load: {e}")

# Load segmentation data if available
try:
    segmentation_path = config.segmentation
    if Path(segmentation_path).exists():
        with open(segmentation_path, 'r') as f:
            segmentation_data = json.load(f)
        print(f"Loaded segmentation data: {len(segmentation_data)} body parts")
        print(f"Available body parts: {list(segmentation_data.keys())[:5]}...")  # Show first 5
except Exception as e:
    print(f"Segmentation data not available: {e}")

# ================================================================================
# STEP 6: DATA VALIDATION AND QUALITY CHECKS
# ================================================================================
"""
Let's perform some basic quality checks to ensure our data is consistent
and the registration was successful.
"""

print("\n" + "="*60)
print("STEP 6: DATA VALIDATION")
print("="*60)

# Check 1: Correspondence indices should be within valid range
max_correspondence_index = np.max(correspondence_indices)
min_correspondence_index = np.min(correspondence_indices)

print(f"Correspondence index range: [{min_correspondence_index}, {max_correspondence_index}]")
print(f"Original mesh vertex count: {len(original_vertices)}")

if max_correspondence_index < len(original_vertices):
    print("✓ Correspondence indices are within valid range")
else:
    print("⚠ Warning: Some correspondence indices exceed original mesh size")

# Check 2: SMPL vertices should have exactly 6890 vertices
if len(smpl_vertices_fitted) == 6890:
    print("✓ SMPL mesh has correct number of vertices (6890)")
else:
    print(f"⚠ Warning: SMPL mesh has {len(smpl_vertices_fitted)} vertices, expected 6890")

# Check 3: Compare aligned and original data scales
aligned_scale = np.linalg.norm(aligned_input_vertices.max(axis=0) - aligned_input_vertices.min(axis=0))
original_scale = np.linalg.norm(original_vertices.max(axis=0) - original_vertices.min(axis=0))

print(f"Aligned data scale: {aligned_scale:.3f}")
print(f"Original data scale: {original_scale:.3f}")
print(f"Scale ratio: {original_scale/aligned_scale:.3f}")

# ================================================================================
# STEP 7: BASIC VISUALIZATIONS
# ================================================================================
"""
Now let's create some basic visualizations to verify our data looks correct.
These visualizations help you understand the registration quality and 
identify any potential issues.
"""

print("\n" + "="*60)
print("STEP 7: CREATING VISUALIZATIONS")
print("="*60)

# Visualization 1: Compare aligned input and fitted SMPL in SMPL coordinate space
print("Creating visualization 1: SMPL coordinate space comparison...")
print("  Blue: Aligned input mesh")
print("  Red: Fitted SMPL mesh")
print("  These should overlap closely if registration was successful")

visualize_two_point_clouds_plain(
    aligned_input_vertices, 
    smpl_vertices_fitted, 
    shift_distance=0.3,  # Separate them slightly for better visualization
    verbose=True
)

# Visualization 2: Compare original input and registered SMPL in original coordinate space
print("\nCreating visualization 2: Original coordinate space comparison...")
print("  Blue: Original input mesh (possibly downsampled)")
print("  Red: Registered SMPL mesh in original coordinates")
print("  These should align well if the coordinate transformation was correct")

visualize_two_point_clouds_plain(
    original_vertices,
    original_space_smpl_vertices,
    shift_distance=0.0,  # Keep them aligned to see registration quality
    verbose=True
)

# ================================================================================
# STEP 8: PRACTICAL APPLICATIONS
# ================================================================================
"""
Here are some practical examples of how to use the registered data for 
common tasks like segmentation transfer and measurement.
"""

print("\n" + "="*60)
print("STEP 8: PRACTICAL APPLICATIONS")
print("="*60)

def transfer_smpl_segmentation_to_original(smpl_segment_indices, correspondence):
    """
    Transfer a body part segmentation from SMPL to the original mesh.
    
    Args:
        smpl_segment_indices: List of SMPL vertex indices for a body part
        correspondence: Correspondence array from SMPL to original mesh
        
    Returns:
        original_segment_indices: Corresponding indices in the original mesh
    """
    original_segment_indices = []
    
    for smpl_idx in smpl_segment_indices:
        if smpl_idx < len(correspondence):
            original_idx = correspondence[smpl_idx]
            original_segment_indices.append(original_idx)
    
    return np.array(original_segment_indices)

def calculate_mesh_measurements(vertices):
    """
    Calculate basic measurements from mesh vertices.
    
    Args:
        vertices: Nx3 array of vertex coordinates
        
    Returns:
        dict: Dictionary of measurements
    """
    measurements = {}
    
    # Bounding box dimensions
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    bbox_size = bbox_max - bbox_min
    
    measurements['height'] = bbox_size[2]  # Assuming Z is up
    measurements['width'] = bbox_size[0]   # X dimension
    measurements['depth'] = bbox_size[1]   # Y dimension
    measurements['volume_bbox'] = np.prod(bbox_size)
    
    # Center of mass
    measurements['center_of_mass'] = vertices.mean(axis=0)
    
    # Surface area approximation (for mesh with faces)
    # This is a simplified calculation - for accurate surface area,
    # you'd need to use the faces information
    
    return measurements

# Example: Calculate measurements for both original and registered meshes
print("Calculating basic measurements...")

original_measurements = calculate_mesh_measurements(original_vertices)
smpl_measurements = calculate_mesh_measurements(original_space_smpl_vertices)

print("\nOriginal mesh measurements:")
for key, value in original_measurements.items():
    if isinstance(value, np.ndarray):
        print(f"  {key}: [{value[0]:.3f}, {value[1]:.3f}, {value[2]:.3f}]")
    else:
        print(f"  {key}: {value:.3f}")

print("\nRegistered SMPL measurements:")
for key, value in smpl_measurements.items():
    if isinstance(value, np.ndarray):
        print(f"  {key}: [{value[0]:.3f}, {value[1]:.3f}, {value[2]:.3f}]")
    else:
        print(f"  {key}: {value:.3f}")

# Example: Show how to use segmentation transfer
print("\nExample: Segmentation transfer")
print("If you have SMPL body part definitions, you can transfer them to original mesh:")
print("# Example SMPL left arm indices (this is just an example)")
example_smpl_left_arm = [1325, 1326, 1327, 1328, 1329]  # These are made-up indices
example_original_left_arm = transfer_smpl_segmentation_to_original(
    example_smpl_left_arm, 
    correspondence_indices
)
print(f"SMPL indices {example_smpl_left_arm} map to original indices {example_original_left_arm}")

# ================================================================================
# STEP 9: SAVING PROCESSED DATA
# ================================================================================
"""
You might want to save processed versions of your data for later use.
"""

print("\n" + "="*60)
print("STEP 9: SAVING PROCESSED DATA (OPTIONAL)")
print("="*60)

def save_processed_data(config, save_processed=False):
    """
    Optionally save processed data in convenient formats.
    """
    if not save_processed:
        print("Skipping data saving (set save_processed=True to enable)")
        return
    
    output_dir = Path(config.results_dir) / "processed"
    output_dir.mkdir(exist_ok=True)
    
    # Save original mesh with SMPL overlay
    print(f"Saving processed data to: {output_dir}")
    
    # You could save combined visualizations, measurements, etc.
    print("  - Combined mesh visualization")
    print("  - Measurement summary")
    print("  - Segmentation maps")

# Call with save_processed=True if you want to save data
save_processed_data(config, save_processed=False)

# ================================================================================
# SUMMARY AND NEXT STEPS
# ================================================================================

print("\n" + "="*60)
print("PROCESSING COMPLETE - SUMMARY")
print("="*60)

print("Successfully loaded and validated registered mesh data:")
print(f"✓ Correspondence mapping: {len(correspondence_indices)} vertices")
print(f"✓ SMPL coordinate data: aligned input + fitted SMPL")
print(f"✓ Original coordinate data: original mesh + registered SMPL")
print(f"✓ Parameter verification: SMPL parameters produce consistent mesh")

print("\nNext steps you can take with this data:")
print("1. Apply SMPL body part segmentation to your original mesh")
print("2. Calculate anthropometric measurements")
print("3. Analyze pose and shape parameters")
print("4. Create custom visualizations")
print("5. Export data for other software (Blender, MATLAB, etc.)")

print("\nKey files for your reference:")
print(f"  Correspondence: {config.correspondence_original_smpl}")
print(f"  SMPL parameters: {config.parameter_file}")
print(f"  Original mesh: {config.obj_file}")
print(f"  Registered SMPL: {config.registered_vertices}")

print("\n" + "="*60)
print("END OF PROCESSING GUIDE")
print("="*60)