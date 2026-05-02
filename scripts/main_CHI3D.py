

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
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
OBJ_FILE_LIST       = '/home/vikash/Documents/imar_project/obj_file_list.txt'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'   # change to 'male' / 'female' if needed
BATCH_SIZE          = 50          # number of files to process per run
num_iterations      = 4000        # optimisation iterations per file
# ─────────────────────────────────────────────────────────────────────────────

# Global config placeholder – will be set per file inside the batch loop
config = None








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
    
    #vertices = np.load(config.smpl_vertices)
    #visualize_point_cloud_plain(vertices) ## for presentation
    #save_vertices_numpy(smpl_vertices0 ,'template_male_smpl_vertices')

    print("template prepared")
    # ### downsampling the original mesh if requested 
    # if(downsampling is not None):
    #     downsample_mesh(config.obj_file,downsampling,config.downsampled_file)
    #     config.obj_file = config.downsampled_file


    ### 2. Align the input mesh to the template mesh  
    print("################################")
    print('Step 2.  Aligning the input mesh to the template mesh')
    print("################################") 
    aligned_input_vertices, original_vertices, _, transformed_mesh,original_faces, transformation = load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices0)

 
    

    ## correcting translation
    # body_params = optimize_body_parameters(aligned_input_vertices,
    #     body_params,
    #     bm,
    #     ['trans' ],
    #     num_iterations= 300  ,#config.iterations['first_stage'],
    #     learning_rate=0.1
    # )

    # ## establishing correspondence for rotation after pose estimation 
    # # # Generate mesh with optimized parameters
    # body_output = bm(**body_params)
    # optimized_mesh = trimesh.Trimesh(
    #     vertices=c2c(body_output.v[0]), 
    #     faces=faces, 
    #     vertex_colors=np.tile(colors['red'], (6890, 1))
    # )
    # smpl_vertices = optimized_mesh.vertices
   
    smpl_vertices = smpl_vertices0
     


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
    projection_info = create_mesh_projections(
        transformed_mesh, 
        original_faces,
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
    

    optimized_params = optimize_pose_to_landmarks(smpl_landmarks,  
       body_params, 
        bm, 
       [  'root_orient'],#
        num_iterations= 500,#config.iterations['first_stage'], 
        learning_rate=0.01
    )
 
 
    ### now using vposer for pose detection 
    optimized_params = run_with_memory_cleanup(
        estimate_pose_and_update_body_params_LBFGS,
        smpl_landmarks,
        optimized_params,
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
    smpl_to_original(bm,optimized_params,smpl_vertices, aligned_input_vertices, original_target_vertices, correspondence,transformation,config, transformation_UI = False, verbose=False)
                    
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