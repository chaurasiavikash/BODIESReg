import os
import sys 

from utils_python.utils_human3D import FastRegPipeline


import os
import glob
from pathlib import Path

# Comprehensive mesh file support
SUPPORTED_MESH_EXTENSIONS = ['.obj', '.ply', '.stl', '.off', '.gltf', '.glb']

def discover_mesh_files(input_dir, verbose=True):
    """
    Discover all supported mesh files in a directory.
    
    Args:
        input_dir: Directory to scan
        verbose: Print file discovery details
        
    Returns:
        dict: Dictionary with file types and their counts
    """
    mesh_files = []
    file_types = {}
    
    # Scan for all supported extensions (case-insensitive)
    for ext in SUPPORTED_MESH_EXTENSIONS:
        # Lowercase
        files_lower = glob.glob(os.path.join(input_dir, f"*{ext}"))
        # Uppercase  
        files_upper = glob.glob(os.path.join(input_dir, f"*{ext.upper()}"))
        
        all_files = files_lower + files_upper
        mesh_files.extend(all_files)
        
        if all_files:
            file_types[ext] = len(all_files)
    
    if verbose:
        print(f"📁 Scanning directory: {input_dir}")
        print(f"🔍 Found {len(mesh_files)} mesh files:")
        for ext, count in file_types.items():
            print(f"   {ext}: {count} files")
        
        # Show first few files as examples
        if mesh_files:
            print(f"\n📄 Example files:")
            for i, file_path in enumerate(mesh_files[:5]):
                print(f"   {i+1}. {os.path.basename(file_path)}")
            if len(mesh_files) > 5:
                print(f"   ... and {len(mesh_files) - 5} more files")
    
    return {
        'files': mesh_files,
        'types': file_types,
        'total_count': len(mesh_files)
    }

## codes for batch processing 

# Example usage (replace your current main execution)
if __name__ == "__main__":
    # Single file processing (your current use case)
    input_dir = "/home/vikash/Documents/FastReg/input/colored_meshes/"
    obj_file_name = 's02_Grab_7_person0_frame0.ply'
    
    # input_dir = '/home/vikash/Documents/FastReg/input/sit_pose/'  # Directory containing the input OBJ file
    # obj_file_name ="3DScan_010_03_mesh_open.obj"#'3DScan_118_03_mesh_open.obj'  # Example: '3DScan_009_03_mesh_open_high_clean'

    output_dir = "/home/vikash/Desktop/"
    gender = 'neutral'
    model_name = 'smplh'
    verbose = 1
    num_iterations = 1000
    downsampling = None
    
    
    # Method 1: Using the pipeline class directly (more control)
    pipeline = FastRegPipeline(verbose=verbose, num_iterations=num_iterations, downsampling=downsampling)
    #result = pipeline.process_single(obj_file_name, input_dir, output_dir, gender, model_name)

    # Method 1: Using the convenience function (most similar to your current code)
    
    # result = process_single_mesh(
    #     obj_file_name=obj_file_name,
    #     input_dir=input_dir,
    #     output_dir=output_dir,
    #     gender=gender,
    #     model_name=model_name,
    #     verbose=verbose,
    #     num_iterations=num_iterations,
    #     downsampling=downsampling
    # )
    
    ## batch processing 
    ## we need to provvide the obj_file_name and the input_dir and output_dir
    # then simply run the pipeline in a forloop or use slrum protocol for cluster processing
    # below is a demo
     
    # Discover all supported mesh files 

    discovery = discover_mesh_files(input_dir, verbose=True)  ## discover all the files in a given folder 
    input_dir = "/home/vikash/Documents/FastReg/input/colored_meshes/"
    # Output will show:
    # 📁 Scanning directory: /path/to/your/mesh/files/
    # 🔍 Found 25 mesh files:
    #    .obj: 10 files
    #    .ply: 8 files
    #    .stl: 3 files
    #    .gltf: 2 files
    #    .glb: 2 files

    # Process all discovered files
    pipeline = FastRegPipeline(verbose=1, num_iterations=1000)  ## initialize the Fastregpipeline instance
    
    ## use forloop or slurm protocol 
    count = 0
    for mesh_file in discovery['files']:

        count = count+1  

        if count>10:    ## stop the loop after 10 iterations
            print("loop stopped")
            break


        obj_file_name = os.path.basename(mesh_file)

        result = pipeline.process_single(
            obj_file_name=obj_file_name,
            input_dir=input_dir,
            output_dir=output_dir,
            gender='neutral',
            model_name='smplh'
        )

        print(f"✅ {obj_file_name}: {'Success' if result['success'] else 'Failed'}") 
