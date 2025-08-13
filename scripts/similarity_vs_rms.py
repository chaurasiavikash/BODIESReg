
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
# Your existing code
text_file = os.path.join(input_dir, 'similarity_score_sorted_filenames_only.txt')

# Read .ply file names from success_files.txt
ply_files = []
with open(text_file, 'r') as f:
    ply_files = [line.strip() for line in f if line.strip().endswith('.ply')]

# Total number of files
total_files = len(ply_files)

# Initialize lists to store accurate and poor files
accurate_files = []
poor_files = []

# Process each .ply file name
error_dict = {key: [] for key in usable_keys}  # Initialize empty lists for each key

import matplotlib.pyplot as plt
import numpy as np

# Process each .ply file name
rms_list = []
similarity_list = []
file_data = []  # ADD THIS LINE - this was missing!

for i, obj_file_name in enumerate(ply_files, 1):
    # Status header
    print(f"\n[{i}/{total_files}] Processing: {obj_file_name}")
    print(f"Progress: {i/total_files*100:.1f}% | Remaining: {total_files - i} files")
    
    try:  # ADD ERROR HANDLING
        config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)
        
        # Load errors
        print(f"file name is {config.obj_file}")
        vertex_error = np.mean(1000 * np.loadtxt(config.rms_error_file))  # distance in mm

        smpl_vertices = np.load(config.smpl_vertices)
        scan_vertices = np.load(config.aligned_vertices)
        similarity_error = slice_orientation_similarity(smpl_vertices, scan_vertices)
        
        # Store data in all three formats
        rms_list.append(vertex_error)
        similarity_list.append(similarity_error)
        file_data.append((obj_file_name, vertex_error, similarity_error))  # ADD THIS LINE
        
        print(f"  RMS: {vertex_error:.2f}mm, Similarity: {similarity_error:.4f}")
        
    except Exception as e:
        print(f"  ERROR: Failed to process {obj_file_name}: {e}")
        continue

print(f"\nCompleted processing {len(file_data)} files")

# Convert to numpy arrays for analysis
rms_array = np.array(rms_list)
similarity_array = np.array(similarity_list)

# Adaptive thresholds based on data distribution
rms_median = np.median(rms_array)
rms_25th = np.percentile(rms_array, 25)
similarity_median = np.median(similarity_array)
similarity_25th = np.percentile(similarity_array, 25)

print(f"\nData Distribution Analysis:")
print(f"  RMS Error - Min: {np.min(rms_array):.2f}, 25th: {rms_25th:.2f}, Median: {rms_median:.2f}, Max: {np.max(rms_array):.2f}")
print(f"  Similarity - Min: {np.min(similarity_array):.4f}, 25th: {similarity_25th:.4f}, Median: {similarity_median:.4f}, Max: {np.max(similarity_array):.4f}")

# Method 1: Quadrant Analysis (Low RMS + Low Similarity)
print(f"\n=== METHOD 1: QUADRANT ANALYSIS ===")
quadrant_cases = []
for filename, rms, similarity in file_data:
    if rms <= rms_median and similarity <= similarity_median:
        # Create a "badness score" for ranking within this quadrant
        rms_norm = rms / rms_median  # Normalize by median
        sim_norm = similarity / similarity_median  # Normalize by median
        badness = rms_norm * (1 - sim_norm)  # Lower similarity = higher badness
        quadrant_cases.append((filename, rms, similarity, badness))

quadrant_cases.sort(key=lambda x: x[3], reverse=True)  # Sort by badness (worst first)
print(f"Found {len(quadrant_cases)} cases in 'Low RMS + Low Similarity' quadrant")

# Method 2: Bottom 25% in both metrics
print(f"\n=== METHOD 2: BOTTOM 25% INTERSECTION ===")
bottom25_cases = []
for filename, rms, similarity in file_data:
    if rms <= rms_25th and similarity <= similarity_25th:
        distance_from_ideal = np.sqrt((rms/rms_25th)**2 + ((1-similarity)/(1-similarity_25th))**2)
        bottom25_cases.append((filename, rms, similarity, distance_from_ideal))

bottom25_cases.sort(key=lambda x: x[3], reverse=True)
print(f"Found {len(bottom25_cases)} cases in bottom 25% of both metrics")

# Method 3: Rank-based approach
print(f"\n=== METHOD 3: RANK-BASED ANALYSIS ===")
from scipy.stats import rankdata

# Get ranks (1 = best, n = worst)
rms_ranks = rankdata(rms_array)  # Lower RMS = lower rank (better)
sim_ranks = rankdata(-similarity_array)  # Lower similarity = lower rank (worse)

rank_cases = []
for i, (filename, rms, similarity) in enumerate(file_data):
    combined_rank = rms_ranks[i] + sim_ranks[i]  # Both low = low combined rank
    rank_cases.append((filename, rms, similarity, combined_rank, rms_ranks[i], sim_ranks[i]))

rank_cases.sort(key=lambda x: x[3])  # Sort by combined rank (lowest first)
print(f"Rank-based analysis completed (lower combined rank = both metrics poor)")

# Method 4: Custom adaptive scoring
print(f"\n=== METHOD 4: ADAPTIVE BADNESS SCORE ===")
adaptive_cases = []
for filename, rms, similarity in file_data:
    # Normalize RMS to [0,1] where 0 = best RMS in dataset
    rms_norm = (rms - np.min(rms_array)) / (np.max(rms_array) - np.min(rms_array))
    
    # Similarity already [0,1], but invert so 0 = best similarity
    sim_norm = 1 - similarity
    
    # Combined badness: high when both are bad
    badness_score = rms_norm * sim_norm  # Product emphasizes when both are poor
    adaptive_cases.append((filename, rms, similarity, badness_score))

adaptive_cases.sort(key=lambda x: x[3], reverse=True)  # Sort by badness (worst first)
print(f"Adaptive scoring completed")

# Save results for all methods
methods = {
    "quadrant": (quadrant_cases, "Low RMS + Low Similarity Quadrant"),
    "bottom25": (bottom25_cases, "Bottom 25% Intersection"),
    "rank": (rank_cases, "Rank-based Analysis"),
    "adaptive": (adaptive_cases, "Adaptive Badness Score")
}

for method_name, (cases, description) in methods.items():
    if len(cases) == 0:
        print(f"\n⚠️  {description}: No cases found")
        continue
        
    filename = f"problematic_cases_{method_name}.txt"
    
    print(f"\n{description} - Top 10 cases:")
    with open(filename, 'w') as f:
        f.write(f"# {description}\n")
        f.write("# Cases demonstrating limitation of RMS-only evaluation\n")
        if method_name == "rank":
            f.write("# Format: filename, rms_error_mm, similarity_score, combined_rank, rms_rank, sim_rank\n")
        else:
            f.write("# Format: filename, rms_error_mm, similarity_score, score\n")
        f.write("-" * 80 + "\n")
        
        for i, case in enumerate(cases, 1):
            filename_case = case[0]
            rms = case[1]
            similarity = case[2]
            score = case[3]
            
            if method_name == "rank":
                rms_rank = case[4]
                sim_rank = case[5]
                f.write(f"{filename_case}, {rms:.3f}, {similarity:.6f}, {score:.1f}, {rms_rank:.1f}, {sim_rank:.1f}\n")
                if i <= 10:
                    print(f"  {i:2d}. {filename_case:<40} | RMS: {rms:.2f}mm (rank {rms_rank:.0f}) | Sim: {similarity:.4f} (rank {sim_rank:.0f}) | Combined: {score:.0f}")
            else:
                f.write(f"{filename_case}, {rms:.3f}, {similarity:.6f}, {score:.6f}\n")
                if i <= 10:
                    print(f"  {i:2d}. {filename_case:<40} | RMS: {rms:.2f}mm | Sim: {similarity:.4f} | Score: {score:.4f}")
    
    print(f"Saved to: {filename}")

# Create summary comparison
summary_file = "adaptive_analysis_summary.txt"
with open(summary_file, 'w') as f:
    f.write("# Adaptive Analysis Summary\n")
    f.write("# Multiple methods to identify cases where RMS and similarity disagree\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("DATA DISTRIBUTION:\n")
    f.write(f"RMS Error - Range: [{np.min(rms_array):.2f}, {np.max(rms_array):.2f}] mm\n")
    f.write(f"Similarity - Range: [{np.min(similarity_array):.4f}, {np.max(similarity_array):.4f}]\n")
    f.write(f"Correlation: {np.corrcoef(rms_array, similarity_array)[0,1]:.4f}\n\n")
    
    f.write("METHOD RESULTS:\n")
    for method_name, (cases, description) in methods.items():
        f.write(f"{description}: {len(cases)} cases found\n")
    
    f.write(f"\nRECOMMENDATION:\n")
    f.write(f"Use the method that finds the most meaningful cases for your analysis.\n")
    f.write(f"Quadrant analysis is most intuitive, rank-based is most robust.\n")

print(f"\nSummary saved to: {summary_file}")
print(f"\nCorrelation between RMS and Similarity: {np.corrcoef(rms_array, similarity_array)[0,1]:.4f}")
plt.figure(figsize=(10, 6))
plt.plot(rms_list, 'b-', linewidth=2)
plt.plot(similarity_list, 'g-', linewidth=2)
plt.axhline(y=10, color='r', linestyle='--', label='10mm threshold')
plt.xlabel('Index')
plt.ylabel('Chamfer Distance (mm)')
plt.title('Chamfer Distance vs Index')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show() 