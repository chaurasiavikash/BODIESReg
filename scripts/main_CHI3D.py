

import os
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_main_backup import *
from utils_python.utils_pose_correction import *
#from utils_python.utils_slrum import *
 

# Specify the body model to use
model_name = 'smplx'  # Options: 'smpl', 'smplx', 'smplh'

# ── IMAR / BODIES dataset paths ───────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered_Apose_100'
OBJ_FILE_LIST       = os.environ.get('FASTREG_FILE_LIST',
                      '/home/vikash/Documents/imar_project/obj_file_list.txt')
PROCESSED_FILES_LOG = os.environ.get('FASTREG_PROCESSED_LOG',
                      '/home/vikash/Documents/imar_project/processed_files_Apose_100.txt')
GENDER              = 'neutral'   # change to 'male' / 'female' if needed
BATCH_SIZE          = 50          # number of files to process per run
num_iterations      = 3000        # optimisation iterations per file
# ─────────────────────────────────────────────────────────────────────────────
IMAR_DIR         = os.path.dirname(PROCESSED_FILES_LOG)
SORTED_LIST_PATH = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error_Apose_100.txt')
# Global config placeholder – will be set per file inside the batch loop


model_name = 'smplx'  # Options: 'smpl', 'smplx', 'smplh'   
MODEL_NAME = model_name

config = None


# def load_config_from_line(line_number):
#     """
#     Load config from a specific line in processed_files_sorted_by_error.txt.
#     Each line is an OBJ file name (with or without .obj extension).

#     Args:
#         line_number: Line number (1-indexed) in processed_files_sorted_by_error.txt

#     Returns:
#         config: Config object for that job, or None on failure
#     """
#     if not os.path.exists(SORTED_LIST_PATH):
#         print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
#         return None

#     with open(SORTED_LIST_PATH, "r") as f:
#         for i, line in enumerate(f, start=1):
#             if i == line_number:
#                 obj_file_name = line.strip()
#                 if not obj_file_name.endswith('.obj'):
#                     obj_file_name += '.obj'

#                 print(f"Loading job from line {line_number}: {obj_file_name}")

#                 try:
#                     cfg = Config(
#                         obj_file_name=obj_file_name,
#                         input_dir=INPUT_DIR,
#                         output_dir=OUTPUT_DIR,
#                         gender=GENDER,
#                         model_name=MODEL_NAME
#                     )
#                     return cfg
#                 except Exception as e:
#                     print(f"Error creating config for {obj_file_name}: {e}")
#                     return None

#     print(f"Line {line_number} not found in {SORTED_LIST_PATH}")
#     return None


# # ----------------------
# # User Inputs
# # ----------------------
# LINE_NUMBER = 477 # 1-indexed line in processed_files_sorted_by_error.txt

# config = load_config_from_line(LINE_NUMBER)

 


# specifiy the path of the input mesh 
 
def main():
    # Load model
    verbose = False
    bm, faces = load_body_model(config)
    

    ### 1.  Load parameters
    print("################################")
    print('Step 1.  loading parameters')
    print("################################")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)
    

    # loading input data 
    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    original_vertices = np.asarray(original_mesh.vertices)
    original_faces = np.asarray(original_mesh.triangles)

    aligned_input_vertices = original_vertices
    transformed_mesh = original_mesh
    smpl_vertices = smpl_vertices0
    transformation = None
 


    
    ### 6. Optimize the full body parameters to align the input mesh to the template mesh
    print("################################")
    print('Step  6.  Optimize the full body parameters to align the input mesh to the template mesh')
    print("################################") 
    optimized_params = optimize_body_parameters(aligned_input_vertices,  
         body_params, 
         bm, 
         config.to_optimize['first_stage'], 
         num_iterations= num_iterations,
         learning_rate=0.005
     )
#     optimized_params = optimize_body_parameters_decaying(
#     aligned_input_vertices,
#     body_params,
#     bm,
#     config.to_optimize['first_stage'],
#     num_iterations=num_iterations,
#     learning_rate=0.02,
#     num_stages=5,
#     param_weight_bases={
#         'betas':     10.0,
#         'pose_body': 1.0e-5,
#         'pose_hand': 1.0e-5,
#     },
#     data_weight_base=800.0,
# )
    
    
    # # Generate mesh with optimized parameters
    body_output = bm(**optimized_params)
    optimized_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['red'], (6890, 1))
    )
  
    smpl_vertices = optimized_mesh.vertices
  
 
     
    # save the optimized parameters 
    
    print('path of the parameter file', config.parameter_file)

    torch.save(optimized_params, config.parameter_file)

    
 
    ### 9. Evaluate the quality of the correspondence
    print("################################")
    print('Step  9.  Evaluate the quality of the correspondence')
    print("################################") 
     # Find correspondence
    correspondence = spatial_filter_correspondence(
        smpl_vertices, 
        aligned_input_vertices,
        scale_factor=50.0
    )
    print("################################")
    print('Step  10.  Saving resigetered mesh and joints')
    print("################################") 
     # Find correspondence


    ## new target vertices
    original_target_vertices = original_vertices[correspondence]
    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=False)
    
    visualize_correspondence_quality(
        smpl_vertices, 
         aligned_input_vertices, 
        correspondence,
        output_path=config.error_file, verbose = verbose
    )
 

   
# main() is called per-file by the batch loop below – do not call it directly here.
# if __name__ == "__main__":
#     main()




import os
import glob
import time
import torch
import ctypes

# ── Batch runner paths (inherited from top-level constants) ───────────────────
input_dir  = INPUT_DIR
output_dir = OUTPUT_DIR
gender     = GENDER

# Aggressive GPU cleanup function
def aggressive_gpu_cleanup():
    try:
        torch.cuda.empty_cache()
        import gc
        gc.collect()
    except:
        pass

# ── Build the list of files that still need processing ───────────────────────
# Load the full file list
try:
    with open(OBJ_FILE_LIST, 'r') as f:
        # Ensure every entry has the .obj extension
        all_files = [
            (line.strip() if line.strip().endswith('.obj') else line.strip() + '.obj')
            for line in f if line.strip()
        ]
    print(f"Total files in master list : {len(all_files)}")
except FileNotFoundError:
    print(f"Error: {OBJ_FILE_LIST} not found")
    exit(1)

# Load already-processed files (if log exists)
os.makedirs(output_dir, exist_ok=True)
if os.path.exists(PROCESSED_FILES_LOG):
    with open(PROCESSED_FILES_LOG, 'r') as f:
        processed_files = set(line.strip() for line in f if line.strip())
else:
    processed_files = set()

# Files still to process (preserve original order)
unused_files = [f for f in all_files if f not in processed_files]
total_files  = len(all_files)
remaining    = len(unused_files)
print(f"Already processed : {len(processed_files)}/{total_files}")
print(f"Remaining         : {remaining}")

if remaining == 0:
    print("✅ All files have been processed. Nothing to do.")
    sys.exit(99)   # exit code 99 = sentinel "all done" for the shell runner

# Take the next BATCH_SIZE files
batch_files = unused_files[:BATCH_SIZE]
batch_size  = len(batch_files)
print(f"Processing next batch of {batch_size} file(s)")
print("="*60)

# Track processing statistics
start_time = time.time()
processed_count = 0
failed_count = 0
failed_files = []
successful_files = []  # files successfully processed in this batch

for i, obj_file_name in enumerate(batch_files, 1):
    global_idx = len(processed_files) + i   # position within the full list

    # Status header
    print(f"\n[{global_idx}/{total_files}] Processing: {obj_file_name}")
    print(f"Progress: {global_idx/total_files*100:.1f}% | Remaining: {total_files - global_idx} files")

    # Clean GPU memory BEFORE processing each file
    aggressive_gpu_cleanup()

    if torch.cuda.is_available():
        print(f"GPU memory before: {torch.cuda.memory_allocated() / 1e9:.3f} GB")

    try:
        config = Config(
            obj_file_name=obj_file_name,
            input_dir=input_dir,
            output_dir=output_dir,
            gender=gender,
            model_name=model_name
        )

        file_start_time = time.time()
        main()
        file_end_time = time.time()

        # Success tracking
        processed_count += 1
        processing_time = file_end_time - file_start_time
        successful_files.append(obj_file_name)

        # ── Write to log immediately so progress survives interruptions ──
        with open(PROCESSED_FILES_LOG, 'a') as _log:
            _log.write(obj_file_name + '\n')

        print(f"✓ SUCCESS: {obj_file_name} (took {processing_time:.1f}s)")

        # Time estimation
        elapsed_time = time.time() - start_time
        avg_time_per_file = elapsed_time / i
        estimated_remaining_time = avg_time_per_file * (batch_size - i)

        print(f"📊 Status: {processed_count} done, {failed_count} failed, {batch_size - i} remaining in batch")
        print(f"⏱️  ETA: {estimated_remaining_time/60:.1f} minutes remaining for batch")

    except Exception as e:
        failed_count += 1
        failed_files.append(obj_file_name)

        print(f"✗ FAILED: {obj_file_name}")
        print(f"   Error: {str(e)}")
        print(f"📊 Status: {processed_count} done, {failed_count} failed, {batch_size - i} remaining in batch")

    finally:
        # CRITICAL: Clean up after each file, whether success or failure
        try:
            del config
        except:
            pass

        aggressive_gpu_cleanup()

        # Force Python to release memory to OS (Linux only)
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except:
            pass

        if torch.cuda.is_available():
            print(f"GPU memory after cleanup: {torch.cuda.memory_allocated() / 1e9:.3f} GB")

        time.sleep(0.5)

# ── End of batch ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("🎉 BATCH PROCESSING COMPLETE!")
print("="*60)

# Final summary
total_time = time.time() - start_time
print(f"📈 Batch Statistics:")
print(f"   Files in this batch      : {batch_size}")
print(f"   Successfully processed   : {processed_count}")
print(f"   Failed                   : {failed_count}")
print(f"   Success rate             : {processed_count/batch_size*100:.1f}%")
print(f"   Total time               : {total_time/60:.1f} minutes")
print(f"   Average time per file    : {total_time/batch_size:.1f} seconds")
print(f"   Processed files log      : {PROCESSED_FILES_LOG}")
print(f"   Overall progress         : {len(processed_files)+processed_count}/{total_files} files done")

if failed_files:
    print(f"\n❌ Failed files in this batch:")
    for failed_file in failed_files:
        print(f"   - {failed_file}")
else:
    print(f"\n🎯 All files in batch processed successfully!")