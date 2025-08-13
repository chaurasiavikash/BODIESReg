
import os
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_human3D import *
from utils_python.utils_pose_correction import *


# ----------------------
# User Inputs
# ----------------------
# model to use 
obj_list = ['3DScan_118_01_mesh_open',"3DScan_107_01_x2_mesh_open",
            "3DScan_010_01_mesh_open","3DScan_009_01_mesh_open"]

gender_list = ["male", "male","female","female"] 

# Specify the input OBJ file (without extension) located in the support_data directory
obj_file_name ="3DScan_009_03_mesh_open.obj"#'3DScan_118_03_mesh_open.obj'  # Example: '3DScan_009_03_mesh_open_high_clean'


input_dir = 'input/sit_pose/'  # Directory containing the input OBJ file

input_dir = 'input/colored_meshes'
obj_file_name = "s02_Grab_3_person0_frame0.ply"
obj_file_name  = "s04_Kick_16_person0_frame0.ply"
obj_file_name ="s04_Push_8_person1_frame0.ply"
# Specify the gender for the body model
gender = 'neutral'  # Options: 'male', 'female', 'neutral'

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'


# input_dir = 'input/sit_pose/'  # Directory containing the input OBJ file

# obj_list = ['3DScan_118_03_mesh_open.obj',"3DScan_107_03_x2_mesh_open.obj",
#             "3DScan_010_03_mesh_open.obj","3DScan_009_03_mesh_open.obj"]

# gender_list = ["male", "male","female","female"] 

# obj_file_name = obj_list[3]  # Select the first object from the list
# gender = gender_list[0]  # Select the corresponding

# Debug mode and iteration settings
verbose = 0  # Set to True for verbose output, False for silent
num_iterations = 6000  # Number of registration iterations

# Downsampling settings for point cloud optimization
downsampling = None#100000  # Target number of points after downsampling (None for no downsampling)

# ----------------------
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs

# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    
    #vertices = np.load(config.smpl_vertices)
    #visualize_point_cloud_plain(vertices) ## for presentation
    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')

    print("template prepared")
    ### downsampling the original mesh if requested 
    if(downsampling is not None):
        downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
        config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh, ply_faces, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)
    
    print("aligned mesh prepared")
    print("################################")
    print("centroid of the aligned vertices: ",np.mean(aligned_input_vertices,axis=0))
    print("centroid of the aligned mesh: ",np.mean(np.asarray(transformed_mesh.vertices),axis=0))
    ### 3.  Estimate the pose of the input mesh
    #aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # Run the GUI and get the aligned vertices
    # aligned_input_vertices, transformation_UI = aligner.run()
    
    # transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation_UI)

    save_vertices_numpy(aligned_input_vertices ,config.aligned_vertices)
   
    ## correctign translation 
    body_params = optimize_body_parameters(aligned_input_vertices,  
        body_params, 
        bm, 
         ['trans' ], 
        num_iterations= 300  ,#config.iterations['first_stage'], 
        learning_rate=0.1
    )

    ## establishing correspondence for rotation after pose estimation 
    # # Generate mesh with optimized parameters
    body_output = bm(**body_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    smpl_vertices = optimized_mesh.vertices

     


    ### 3. Apply the transformation to the mesh using the UI
    # # Create the GUI
    print("################################")
    print('Step  3.  Apply the transformation to the mesh using the UI')
    print("################################") 
    # aligner = VertexAlignerGUI(aligned_input_vertices, smpl_vertices0 )
    
    # # Run the GUI and get the aligned vertices
    # aligned_input_vertices, transformation = aligner.run()

     
    # transformed_mesh = apply_transformation_to_mesh_UI(transformed_mesh,transformation)

 
    ### 4. Create mesh projections for pose detection using media pipe 
    print("################################")
    print('Step   4.  Create mesh projections for pose detection using media pipe ')
    print("################################") 
 


    # # Create mesh projections for pose detection using media pipe
 

    projection_info = create_mesh_projections(
        transformed_mesh, 
        ply_faces, 
        output_dir= config.object_dir,
        resolution=1200, 
       add_calibration=True
    )
 
 
    # # Estimate pose using projection info
    
    
    smpl_landmarks = estimate_pose_from_point_cloud(config,
        aligned_input_vertices, 
        projection_info, 
       verbose=verbose
    )
    



    
    ### first optimzing pose  
    
    #### 5. Optimize smpl keyjoints  to landmarks detected in step 4
    print("################################")
    print('Step   5.  Optimize smpl keyjoints  to landmarks detected in step 4')
    print("################################") 
    # optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
    #     body_params, 
    #     bm, 
    #    [ 'root_orient','trans', 'pose_body'],#config.to_optimize['first_stage'], # 
    #     num_iterations= num_iterations,#config.iterations['first_stage'], 
    #     learning_rate=0.01
    # )
    

    # optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
    #    body_params, 
    #     bm, 
    #    [  'root_orient'],#
    #     num_iterations= 500,#config.iterations['first_stage'], 
    #     learning_rate=0.01
    # )
 
 
    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
        body_params,
       config,
        device=comp_device
        )
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )

    smpl_vertices = optimized_mesh.vertices
    

     

    if(verbose):

        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,verbose=verbose)

    


    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= num_iterations  ,#config.iterations['first_stage'], 
        learning_rate=0.005
    )
    
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
  

    ### 7. Establish index correspondence between the input mesh and the template mesh 
    print("################################")
    print('Step  7.  Establish index correspondence between the input mesh and the template mesh ')
    print("################################") 
    dense_aligned_input_vertices = np.asarray(transformed_mesh.vertices)
    ### post processing
    # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    
    
    ## extracting the corresponding vertices on the original mesh
    target_vertices = dense_aligned_input_vertices[correspondence]


    ## 8. Optimize the full body parameters to align the input mesh to the template mesh using the correspondence
    print("################################")
    print('Step  8.  Optimize the full body parameters to align the input mesh to the template mesh using the correspondence')
    print("################################") 
    optimized_params = finetune_optimized_body_parameters(target_vertices,  
        optimized_params, 
        bm, 
        config.to_optimize['first_stage'], 
        num_iterations= 1000  ,#config.iterations['first_stage'], 
        learning_rate=0.005
    )

    
   # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
    
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    #smpl_vertices = optimized_mesh.vertices
  
    if(verbose):
        visualize_two_point_clouds_plain(aligned_input_vertices, smpl_vertices,shift_distance=0, verbose=verbose)





    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  9.  Evaluate the quality of the correspondence')
    print("################################") 
     # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        dense_aligned_input_vertices,
        scale_factor=50.0
    )
    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(bm,optimized_params,smpl_vertices, original_target_vertices, correspondence,transformation,config,  verbose=verbose)
  
 

    print("Correspondence saved as correspondence.npy")
    # Evaluate quality
    # distances = evaluate_correspondence_quality(
    #     smpl_vertices, 
    #     aligned_input_vertices, 
    #     correspondence
    # )
    
    # Visualize quality
    visualize_correspondence_quality(
        smpl_vertices, 
        dense_aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )

    ## visualize registration 


    # Visualize the correspondence
    # visualize_sparse_to_dense_correspondence(
    #     smpl_vertices0,
    #     dense_aligned_input_vertices,
    #     correspondence,
    #     m=15,  # Number of points to highlight
    #     shift_distance=1.0, verbose = verbose  # Distance to separate the point clouds
    # )
  
 

## code for excluding parts for error calculations 
def filter_mesh_by_parts(vertices, faces, segmentation, included_parts=None, excluded_parts=None):
    """
    Filter mesh to only include vertices and faces from specified parts.
    
    Args:
        vertices: Original vertices array
        faces: Original faces array
        segmentation: Dictionary mapping part names to vertex indices
        included_parts: List of parts to include (if None, include all not in excluded_parts)
        excluded_parts: List of parts to exclude (if None, exclude none)
        
    Returns:
        new_vertices: Array of filtered vertices
        new_faces: Array of filtered faces with remapped indices
        vertex_map: Mapping from old vertex indices to new ones
    """
    
    

    # Determine which parts to include
    if included_parts is not None:
        parts_to_use = [part for part in included_parts if part in segmentation]
    elif excluded_parts is not None:
        parts_to_use = [part for part in segmentation.keys() if part not in excluded_parts]
    else:
        parts_to_use = list(segmentation.keys())
    
    # Create a set of all vertices to include
    included_vertices = set()
    for part in parts_to_use:
        if part in segmentation:
            included_vertices.update(segmentation[part])
    
    # Create a mapping from old vertex indices to new ones
    vertex_map = {}
    new_vertices = []
    
    for old_idx in sorted(included_vertices):
        vertex_map[old_idx] = len(new_vertices)
        new_vertices.append(vertices[old_idx])
    
    # Filter and remap faces
    new_faces = []
    for face in faces:
        # Check if all vertices in the face are included
        if all(v in included_vertices for v in face):
            # Remap vertex indices to the new indices
            new_face = [vertex_map[v] for v in face]
            new_faces.append(new_face)
    
    print(f"Original mesh: {len(vertices)} vertices, {len(faces)} faces")
    print(f"Filtered mesh: {len(new_vertices)} vertices, {len(new_faces)} faces")
    print(f"Removed: {len(vertices) - len(new_vertices)} vertices, {len(faces) - len(new_faces)} faces")
    
    return np.array(new_vertices), np.array(new_faces), vertex_map

 
    ## indices to exclude 
    # Set up file paths


import os
import glob
import time

input_dir = 'input/colored_meshes'

ply_folder = 'input/colored_meshes'
# Get all PLY files
ply_files = glob.glob(os.path.join(ply_folder, "*.ply"))
total_files = len(ply_files)

print(f"Found {total_files} PLY files to process")
print("="*60)

# Track processing statistics
start_time = time.time()
processed_count = 0
failed_count = 0
failed_files = []


## loading the predefined segmentation, colors, and faces 
segmentation_file ="support_data/json_files/smpl_vert_segmentation.json" 
colors_file       = "support_data/json_files/smpl_part_colors.json" 
faces_file        = "support_data/pretrained_models/smpl_faces.npy" 

test_obj = "s04_Push_8_person1_frame0.ply"
config = Config(obj_file_name=test_obj, input_dir=input_dir, gender=gender, model_name=model_name)

# Method 2: Save as text file with one distance per line
def save_error_txt(errors, filename):
    """
    Robust save function that handles both scalar values and arrays
    Works for: float, int, numpy scalars, arrays, lists
    """
    with open(filename, 'w') as f:
        # Check if it's a scalar value (single number)
        if np.isscalar(errors) or (hasattr(errors, 'shape') and errors.shape == ()):
            # Single value - write it directly
            f.write(f"{errors}\n")
        else:
            # Array/list of values - iterate through them
            try:
                for i, dist in enumerate(errors):
                    f.write(f"{dist}\n")
            except TypeError:
                # Fallback: if enumerate fails, treat as single value
                f.write(f"{errors}\n")
    
# Optional: Save the collected errors
def save_segment_errors(error_dict, output_dir):
    """Save segment-wise errors to files"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    for key, errors in error_dict.items():
        # Concatenate all errors for this segment across all files
        all_errors = np.concatenate(errors)
        
        # Save to file
        output_file = os.path.join(output_dir, f"{key}_chamfer_errors.txt")
        np.savetxt(output_file, all_errors)
        print(f"Saved {len(all_errors)} errors for {key} to {output_file}")
import json
def load_attributes(config):
     
    # Load segmentation data
    with open(config.template_segmentation, 'r') as f:
        segmentation = json.load(f)
    
    print(f"Loaded segmentation with {len(segmentation)} body parts")
    # Load faces using numpy load
    faces = np.load(config.smpl_faces)
    print(f"Loaded faces data with {len(faces)} faces")  
    # load colors
     
    return segmentation, faces 

segmentation, faces = load_attributes(config)


print(f"Loaded segmentation with {len(segmentation.keys())} body parts")

print("body parts names")
print(segmentation.keys())

 
# Load segmentation data
with open(config.template_segmentation, 'r') as f:
    segmentation = json.load(f)
    
print(f"Loaded segmentation with {len(segmentation)} body parts")
# Load faces using numpy load
faces = np.load(config.smpl_faces)
# load colors
#colors = np.load(config.smpl_colors)
# load faces
 
## files loaded for excluding parts
available_segmentation_keys = ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot',
 'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightArm', 
'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 'rightForeArm', 'neck',
 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips']
     
excluded_parts = []# ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot']

usable_keys = [key for key in available_segmentation_keys if key not in excluded_parts]



import os
import numpy as np

# Your existing code
text_file = os.path.join(input_dir, 'completed_human3D_files.txt')

# Read .ply file names from success_files.txt
ply_files = []
with open(text_file, 'r') as f:
    ply_files = [line.strip() for line in f if line.strip().endswith('.ply')]

# Total number of files
total_files = len(ply_files)

# Initialize list to store (filename, total_error) pairs
file_errors = []

print(f"Processing {total_files} files to compute total errors...")

# Process each .ply file name
for i, obj_file_name in enumerate(ply_files, 1):
    # Status header
    print(f"\n[{i}/{total_files}] Processing: {obj_file_name}")
    print(f"Progress: {i/total_files*100:.1f}% | Remaining: {total_files - i} files")
    
    try:
        config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)
        
        # Load errors
        print(f"Loading errors for: {config.obj_file}")
        vertex_error = 1000 * np.loadtxt(config.rms_error_file)  # distance in mm
        
        # Compute total error (sum of all vertex errors)
        total_error = np.sum(vertex_error)
        
        # Alternative metrics you might want to consider:
        # mean_error = np.mean(vertex_error)
        # max_error = np.max(vertex_error)
        # rms_error = np.sqrt(np.mean(vertex_error**2))
        
        # Store filename and total error
        file_errors.append((obj_file_name, total_error))
        
        print(f"  Total error: {total_error:.2f} mm")
        print(f"  Mean error: {np.mean(vertex_error):.2f} mm")
        print(f"  Max error: {np.max(vertex_error):.2f} mm")
        
    except Exception as e:
        print(f"  ERROR: Failed to process {obj_file_name}: {e}")
        # You might want to assign a very high error or skip this file
        file_errors.append((obj_file_name, float('inf')))

print(f"\nCompleted processing {len(file_errors)} files")

# Sort files by total error (ascending order - best to worst)
file_errors_sorted = sorted(file_errors, key=lambda x: x[1])

print(f"\nFiles sorted by registration quality (best to worst):")
print("="*60)

# Display results
for rank, (filename, total_error) in enumerate(file_errors_sorted, 1):
    if total_error == float('inf'):
        error_str = "FAILED"
    else:
        error_str = f"{total_error/6890:.2f} mm"
    
    print(f"Rank {rank:3d}: {filename:<40} |Per vertex Error: {error_str}")

# Save sorted filenames to file
output_file = os.path.join(input_dir, 'files_sorted_by_error.txt')
with open(output_file, 'w') as f:
    f.write("# Files sorted by total registration error (best to worst)\n")
    f.write("# Format: rank, filename, total_error_mm\n")
    for rank, (filename, total_error) in enumerate(file_errors_sorted, 1):
        if total_error == float('inf'):
            f.write(f"{rank}, {filename}, FAILED\n")
        else:
            f.write(f"{rank}, {filename}, {total_error:.2f}\n")

print(f"\nResults saved to: {output_file}")

# Extract just the filenames in sorted order
sorted_filenames = [filename for filename, _ in file_errors_sorted]

# Save just filenames (for easy loading later)
filenames_only_file = os.path.join(input_dir, 'files_sorted_by_error_names_only.txt')
with open(filenames_only_file, 'w') as f:
    for filename in sorted_filenames:
        f.write(f"{filename}\n")

print(f"Filenames only saved to: {filenames_only_file}")

# Print summary statistics
valid_errors = [error for _, error in file_errors_sorted if error != float('inf')]
if valid_errors:
    print(f"\nSummary Statistics:")
    print(f"  Best registration: {valid_errors[0]:.2f} mm")
    print(f"  Worst registration: {valid_errors[-1]:.2f} mm")
    print(f"  Mean total error: {np.mean(valid_errors):.2f} mm")
    print(f"  Median total error: {np.median(valid_errors):.2f} mm")
    print(f"  Failed files: {len(file_errors) - len(valid_errors)}")
    
    # Find files with particularly good/bad registrations
    q25 = np.percentile(valid_errors, 25)
    q75 = np.percentile(valid_errors, 75)
    
    excellent_files = [name for name, error in file_errors_sorted if error <= q25]
    poor_files = [name for name, error in file_errors_sorted if error >= q75]
    
    print(f"\nExcellent registrations (top 25%): {len(excellent_files)} files")
    print(f"Poor registrations (bottom 25%): {len(poor_files)} files")
    
    # Save these categories
    with open(os.path.join(input_dir, 'excellent_registrations.txt'), 'w') as f:
        for filename in excellent_files:
            f.write(f"{filename}\n")
    
    with open(os.path.join(input_dir, 'poor_registrations.txt'), 'w') as f:
        for filename in poor_files:
            f.write(f"{filename}\n")