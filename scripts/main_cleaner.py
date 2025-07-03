from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_pose_editor import *
from utils_python.utils_vertex_selection import *
#from utils_python.utils_meshcleaner import *
from utils_python.utils_meshcleaner2 import *
from utils_python.utils_test2 import *

# ----------------------
# User Inputs
# ----------------------
# Define the lists at module level (outside functions)
obj_list = ['3DScan_118_03_mesh_open.obj', "3DScan_107_03_mesh_open.obj",
            "3DScan_010_03_mesh_open.obj", "3DScan_009_03_mesh_open.obj"]

gender_list = ["male", "male", "female", "female"]

# Global settings
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'
input_dir = 'input/sit_chair'  # Directory containing the input OBJ files
verbose = 1  # Set to True for verbose output, False for silent
num_iterations = 3000  # Number of registration iterations
downsampling = None  # Target number of points after downsampling (None for no downsampling)

def main(masks, current_config):
    
    vertices = load_object_for_cleaning(current_config)
    if vertices is None:
        print(f"Error: Could not load  object! Skipping...")
         
    
    print(f"Loaded {len(vertices):,} vertices")
    
    # Clean this mesh using the created masks
    print(f"Applying cleaning masks...")
    cleaned_vertices, keep_indices, stats = clean_vertices_with_masks(
        vertices, masks, verbose=True
    )
    # Visualize the results
    print(f"Visualizing results...")
    fig, stats = create_projection_views(
    original_vertices, cleaned_vertices,
    title1="Original Mesh",
    title2="Cleaned Mesh",
    target_points=50000,  # Downsample for performance
    colors=['blue', 'red'],
    save_path="comparison.png"
) 
    
    
    # Step 4: Print final summary
    print("\n" + "=" * 50)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 50)
    
   
    


## first creating masks then calling the main function with obj file names

print("Starting Mesh Cleaning Pipeline")
print("=" * 50)

# Step 1: Load REFERENCE object for creating masks (using index 3 as you specified)
reference_index = 0
obj_file_name = obj_list[reference_index]  # Select the reference object
gender = gender_list[reference_index]  # Select the corresponding gender

print(f"Step 1: Loading reference object '{obj_file_name}' for mask creation...")
print(f"Gender: {gender}")

# Create config for reference object
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, gender=gender, model_name=model_name)

# Load reference object
#original_vertices = load_object_for_cleaning(config)
 
#print(f"Loaded {len(original_vertices):,} vertices from reference object")

# Step 2: Create cleaning masks using GUI
print(f"\nStep 2: Creating cleaning masks using GUI...")
print("Use the GUI to select unwanted objects, then click 'Done'")


import open3d as o3d
mesh = o3d.io.read_triangle_mesh(config.obj_file)

cleaner = MeshCleaner(mesh)

masks = cleaner.run()


### mask created, now calling the main funciton in loop for all objects 
print(f"\nMasks created for {len(masks)} unwanted objects")

for i in range(len(obj_list)):
        print(f"\nProcessing mesh {i + 1} of {len(obj_list)}")
        print("-" * 30)
        
        # Get current object info
        current_obj_name = obj_list[i]  # Select the current object from the list
        current_gender = gender_list[i]  # Select the corresponding gender
        
        print(f"Object: {current_obj_name}")
        print(f"Gender: {current_gender}")
        
        # Create config for current object
        current_config = Config(
            obj_file_name=current_obj_name, 
            input_dir=input_dir, 
            gender=current_gender, 
            model_name=model_name
        )
         
        
        # Run main function with current object
        main(masks, current_config)