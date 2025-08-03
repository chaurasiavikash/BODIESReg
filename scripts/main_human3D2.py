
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
num_iterations = 4000  # Number of registration iterations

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
  
# import os
# import glob
# import time
# import gc

# def aggressive_gpu_cleanup():
#     """Aggressive cleanup of GPU memory"""
#     # Delete all CUDA tensors
#     for obj in gc.get_objects():
#         try:
#             if torch.is_tensor(obj) and obj.is_cuda:
#                 del obj
#             elif hasattr(obj, 'data') and torch.is_tensor(obj.data) and obj.data.is_cuda:
#                 del obj
#         except:
#             pass
    
#     # Multiple rounds of cleanup
#     for _ in range(3):
#         gc.collect()
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()

# input_dir = 'input/colored_meshes'
# ply_folder = 'input/colored_meshes'
# # Get all PLY files
# ply_files = glob.glob(os.path.join(ply_folder, "*.ply"))
# total_files = len(ply_files)

# print(f"Found {total_files} PLY files to process")
# print("="*60)

# # Track processing statistics
# start_time = time.time()
# processed_count = 0
# failed_count = 0
# failed_files = []

# for i, ply_file_path in enumerate(ply_files, 1):
#     obj_file_name = os.path.basename(ply_file_path)
    
#     # Status header
#     print(f"\n[{i}/{total_files}] Processing: {obj_file_name}")
#     print(f"Progress: {i/total_files*100:.1f}% | Remaining: {total_files - i} files")
    
#     # Clean GPU memory BEFORE processing each file
#     aggressive_gpu_cleanup()
    
#     # Print GPU memory status before processing
#     if torch.cuda.is_available():
#         print(f"GPU memory before: {torch.cuda.memory_allocated() / 1e9:.3f} GB")
    
#     try:
#         # Your processing code
#         config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)
        
#         file_start_time = time.time()
#         main()
#         file_end_time = time.time()
        
#         # Success tracking
#         processed_count += 1
#         processing_time = file_end_time - file_start_time
        
#         print(f"✓ SUCCESS: {obj_file_name} (took {processing_time:.1f}s)")
        
#         # Time estimation
#         elapsed_time = time.time() - start_time
#         avg_time_per_file = elapsed_time / i
#         estimated_remaining_time = avg_time_per_file * (total_files - i)
        
#         print(f"📊 Status: {processed_count} done, {failed_count} failed, {total_files - i} remaining")
#         print(f"⏱️  ETA: {estimated_remaining_time/60:.1f} minutes remaining")
        
#     except Exception as e:
#         # Error tracking
#         failed_count += 1
#         failed_files.append(obj_file_name)
        
#         print(f"✗ FAILED: {obj_file_name}")
#         print(f"   Error: {str(e)}")
#         print(f"📊 Status: {processed_count} done, {failed_count} failed, {total_files - i} remaining")
    
#     finally:
#         # CRITICAL: Clean up after each file, whether success or failure
#         # Delete the config object explicitly
#         try:
#             del config
#         except:
#             pass
        
#         # Aggressive GPU cleanup after processing
#         aggressive_gpu_cleanup()
        
#         # Force Python to release memory to OS (Linux only)
#         try:
#             import ctypes
#             libc = ctypes.CDLL("libc.so.6")
#             libc.malloc_trim(0)
#         except:
#             pass
        
#         # Print GPU memory status after cleanup
#         if torch.cuda.is_available():
#             print(f"GPU memory after cleanup: {torch.cuda.memory_allocated() / 1e9:.3f} GB")
        
#         # Optional: Small delay to ensure cleanup completes
#         time.sleep(0.5)

# print("\n" + "="*60)
# print("🎉 PROCESSING COMPLETE!")
# print("="*60)

# # Final summary
# total_time = time.time() - start_time
# print(f"📈 Final Statistics:")
# print(f"   Total files: {total_files}")
# print(f"   Successfully processed: {processed_count}")
# print(f"   Failed: {failed_count}")
# print(f"   Success rate: {processed_count/total_files*100:.1f}%")
# print(f"   Total time: {total_time/60:.1f} minutes")
# print(f"   Average time per file: {total_time/total_files:.1f} seconds")

# if failed_files:
#     print(f"\n❌ Failed files:")
#     for failed_file in failed_files:
#         print(f"   - {failed_file}")
# else:
#     print(f"\n🎯 All files processed successfully!")









import os
import glob
import time
import torch
import ctypes
 
# Define paths
input_dir = 'input/colored_meshes'
ply_folder = 'input/colored_meshes'
unused_files_path = 'input/colored_meshes/unused_files.txt'
output_dir = 'input/colored_meshes'

# Batch processing parameters
initial_row = 200
final_row = 350

# Aggressive GPU cleanup function (assuming it's defined elsewhere or here)
def aggressive_gpu_cleanup():
    try:
        torch.cuda.empty_cache()
        import gc
        gc.collect()
    except:
        pass

# Read unused file names from unused_files.txtSS
try:
    with open(unused_files_path, 'r') as f:
        unused_files = [line.strip() for line in f if line.strip()]
    total_files = len(unused_files)
    print(f"Found {total_files} unused PLY files in {unused_files_path}")
except FileNotFoundError:
    print(f"Error: {unused_files_path} not found")
    exit(1)

# Ensure batch indices are valid
initial_row = max(0, initial_row)  # Ensure non-negative
final_row = min(final_row, total_files)  # Don't exceed available files
if initial_row >= total_files:
    print(f"Error: initial_row ({initial_row}) is greater than or equal to total files ({total_files})")
    exit(1)
if final_row <= initial_row:
    print(f"Error: final_row ({final_row}) must be greater than initial_row ({initial_row})")
    exit(1)

# Get the batch of files to process
batch_files = unused_files[initial_row:final_row]
batch_size = len(batch_files)
print(f"Processing {batch_size} files from index {initial_row} to {final_row-1}")
print("="*60)

# Track processing statistics
start_time = time.time()
processed_count = 0
failed_count = 0
failed_files = []
successful_files = []  # To track successful files in this batch

for i, obj_file_name in enumerate(batch_files, initial_row + 1):
    # Construct full path to the PLY file
    ply_file_path = os.path.join(ply_folder, obj_file_name)
    
    # Status header
    print(f"\n[{i}/{total_files}] Processing: {obj_file_name}")
    print(f"Progress: {i/total_files*100:.1f}% | Remaining: {total_files - i} files")
    
    # Clean GPU memory BEFORE processing each file
    aggressive_gpu_cleanup()
    
    # Print GPU memory status before processing
    if torch.cuda.is_available():
        print(f"GPU memory before: {torch.cuda.memory_allocated() / 1e9:.3f} GB")
    
    try:
        # Your processing code
        config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)
        
        file_start_time = time.time()
        main()  # Assuming main() is your processing function
        file_end_time = time.time()
        
        # Success tracking
        processed_count += 1
        processing_time = file_end_time - file_start_time
        successful_files.append(obj_file_name)
        
        print(f"✓ SUCCESS: {obj_file_name} (took {processing_time:.1f}s)")
        
        # Time estimation
        elapsed_time = time.time() - start_time
        avg_time_per_file = elapsed_time / (i - initial_row)
        estimated_remaining_time = avg_time_per_file * (batch_size - (i - initial_row))
        
        print(f"📊 Status: {processed_count} done, {failed_count} failed, {batch_size - (i - initial_row)} remaining in batch")
        print(f"⏱️  ETA: {estimated_remaining_time/60:.1f} minutes remaining for batch")
        
    except Exception as e:
        # Error tracking
        failed_count += 1
        failed_files.append(obj_file_name)
        
        print(f"✗ FAILED: {obj_file_name}")
        print(f"   Error: {str(e)}")
        print(f"📊 Status: {processed_count} done, {failed_count} failed, {batch_size - (i - initial_row)} remaining in batch")
    
    finally:
        # CRITICAL: Clean up after each file, whether success or failure
        # Delete the config object explicitly
        try:
            del config
        except:
            pass
        
        # Aggressive GPU cleanup after processing
        aggressive_gpu_cleanup()
        
        # Force Python to release memory to OS (Linux only)
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except:
            pass
        
        # Print GPU memory status after cleanup
        if torch.cuda.is_available():
            print(f"GPU memory after cleanup: {torch.cuda.memory_allocated() / 1e9:.3f} GB")
        
        # Optional: Small delay to ensure cleanup completes
        time.sleep(0.5)

# Save successful file names for this batch
os.makedirs(output_dir, exist_ok=True)
batch_successful_files_path = os.path.join(output_dir, f'successful_files_batch_{initial_row}_{final_row-1}.txt')
with open(batch_successful_files_path, 'w') as f:
    for file_name in successful_files:
        f.write(file_name + '\n')

print("\n" + "="*60)
print("🎉 BATCH PROCESSING COMPLETE!")
print("="*60)

# Final summary
total_time = time.time() - start_time
print(f"📈 Batch Statistics (indices {initial_row} to {final_row-1}):")
print(f"   Total files in batch: {batch_size}")
print(f"   Successfully processed: {processed_count}")
print(f"   Failed: {failed_count}")
print(f"   Success rate: {processed_count/batch_size*100:.1f}%")
print(f"   Total time: {total_time/60:.1f} minutes")
print(f"   Average time per file: {total_time/batch_size:.1f} seconds")
print(f"   Successful files saved to: {batch_successful_files_path}")

if failed_files:
    print(f"\n❌ Failed files in batch:")
    for failed_file in failed_files:
        print(f"   - {failed_file}")
else:
    print(f"\n🎯 All files in batch processed successfully!")