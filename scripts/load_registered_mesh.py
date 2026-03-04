
import os
import sys 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils_python')))


from utils_python.utils_main import *
from utils_python.utils_pose_correction import *

 

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'
 

 
input_dir = "/scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_01/"
output_dir = "/scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_01_registered/"
obj_file_name = "3DScan_002_01_mesh_open.obj"

gender = "female"
 


# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent
 
 
# ----------------------
# Initialize configuration with user inputs
config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir=output_dir, gender=gender, model_name=model_name)

# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    # There are two versions of the registered mesh, one is in the smpl coordinate system and other one is in the original coordinate system. 
    
    # we first load the quantities in the smpl coordinate system, and then we will transform them to the original coordinate system using the transformation obtained from the UI.
    
    smpl_parameters = torch.load(config.parameter_file)
    
    print("################################")
    print("smpl parameters loaded from ", config.parameter_file)
    print("################################")
    # now creating smpl mesh by feeding the registered smpl parameters to the smpl model.
     
    body_output = bm(**smpl_parameters)

    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    smpl_vertices = body_mesh.vertices
   
     
    ## now load the aligned input mesh in the smpl coordinate system and compare the registered smpl_version with the aligned input mesh in the smpl coordinate system. 
    aligned_input_vertices = np.load(config.aligned_vertices)

 
    print("################################")
    visualize_two_point_clouds_stable(aligned_input_vertices, smpl_vertices)


    # next we want to verify the entities in the original coordinate system. For that we do two comparisons
    #. 1. we compare the original mesh with the saved original registered vertices
    #. 2. We want to verify the transformation which maps the smpl to original frame. For that, we will load the transformation, then apply it to the smpl_vertices
    #  and compare that with the orignam registered vertices (saved in the original frame) 

    # 1. compare the orignal mesh with the saved original registered vertices. Sinc ethe orignal mesh is too dense, we will load it and then extract only the low resolution 
    # original mesh by using correspondence indices that are also saved. 


    ##-- loading the original mesh

    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    original_vertices = np.asarray(original_mesh.vertices)

    correspondence_indices = np.load(config.correspondence_original_smpl)
    original_registered_vertices = original_vertices[correspondence_indices]  # equivalent to np.load(config.registered_vertices) this is the original low resolution vertices

        
    ## checking the differnce between original and downsampled original vertices
    original_centroid = np.mean(original_vertices, axis=0)
    original_registered_centroid = np.mean(original_registered_vertices, axis=0)

    ## now downsampling original vertices like we did in the main file
    input_count = len(original_vertices)
    target_count = 10000  ## we register against downsampled version first for a faster optimization. So instead of working with the 1 million vertices, we will work with 10k vertices for the alignment and transformation calculation. After we get the transformation parameters, we will apply it to the original high resolution mesh and then downsample it to get the final aligned vertices.
    
    print(f"Loaded mesh with {input_count} vertices, target: {target_count}")
    
    # Step 2: Downsample ONCE for alignment calculation (if needed)
    if input_count > target_count:
        print("Downsampling for alignment calculation...")
        downsampled_for_alignment = downsample_original_vertices(
            original_vertices, config, input_count, target_count
        )
        downsampled_centroid = np.mean(downsampled_for_alignment, axis=0)


    print(f"original centroid: {original_centroid}")
    print(f"downsampled centroid: {downsampled_centroid}")
    print(f"original registered centroid: {original_registered_centroid}")

    print(f"difference between original centroid and downsampled centroid: {np.linalg.norm(original_centroid - downsampled_centroid)}")
    print(f"difference between original registered centroid and original centroid: {np.linalg.norm(original_registered_centroid -original_centroid)}")
    #visualize_two_point_clouds_plain(downsampled_for_alignment, original_vertices, verbose=verbose)
    # 2. We want to verify the transformation which maps the smpl to original frame. For that, we will load the transformation, then apply it to the smpl_vertices
      ## step 1. 
 
    import json 
    with open(config.transformation_path, 'r') as f:
        transformation = json.load(f)
    smpl_transformed_vertices= apply_inverse_transformation(aligned_input_vertices, transformation,transform_UI= False)

    ##     # Compare the transformed SMPL vertices with the original registered vertices
    #visualize_two_point_clouds_plain(smpl_vertices_transformed, original_vertices, verbose=verbose)
    
     
    original_registered_centroid = np.mean(original_registered_vertices, axis=0)
    smpl_transformed_centroid = np.mean(smpl_transformed_vertices, axis=0)

     
    print(f"original registered centroid: {original_registered_centroid}")
    print(f"smpl transformed centroid: {smpl_transformed_centroid}")

    smpl_transformed_vertices = smpl_transformed_vertices - smpl_transformed_vertices[0] + original_registered_vertices[0]  ## this is the original registered centroid which is the same as the original centroid. We want to align the centroids of the smpl transformed vertices and the original registered vertices, so we will shift the smpl transformed vertices by the difference between the two centroids.

    new_centroid = np.mean(smpl_transformed_vertices, axis=0)

    print(f"smpl transformed centroid after alignment: {new_centroid}")

    print(f"difference between original centroid and transformed centroid after alignment: {np.linalg.norm(original_registered_centroid - new_centroid)}") 
    #visualize_two_point_clouds_plain(original_registered_vertices, smpl_transformed_vertices, verbose=verbose)     
    #visualize_two_point_clouds_stable(original_registered_vertices, smpl_transformed_vertices)
    
    # now loading the directly saved transformed smpl vertices in the original space and comparing it with the original registered vertices in the original space to verify that they are aligned.
    
    smpl_transformed_vertices = np.load(config.transformed_smpl_vertices)  ## this is the transformed smpl vertices in the original space. We will compare this with the original registered vertices in the original space to verify that they are aligned.

    visualize_point_cloud_plain(original_registered_vertices,smpl_transformed_vertices)
    
    ## load joints as well

    ## visualize original registered vertices and original joints 


    ## first visualize the smpl vertrices and joints in the smpl coordiantes 
    with open(config.joints_smpl_path, 'r') as f:
        joints_smpl = json.load(f)

    visualize_3d_landmarks_and_pointcloud(smpl_vertices, joints_smpl, title="smpl transformed vertices and smpl joints")

    with open(config.joints_original_path, 'r') as f:
        joints_original = json.load(f)

    visualize_3d_landmarks_and_pointcloud(original_registered_vertices, joints_original, title="original registered vertices and original joints")

    # now visualize smpl_transformed vertices and original joints in the original space to verify that they are aligned.
    visualize_3d_landmarks_and_pointcloud(smpl_transformed_vertices, joints_original, title="smpl transformed vertices and original joints")

if __name__ == "__main__":
    main()