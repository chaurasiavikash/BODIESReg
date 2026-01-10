import os

def setup_paths(person_id, pose_id, root_folder="/scratch/vchaurasia/SkinMeshes/"):
    """
    Setup input and output paths for processing a single scan
    
    Args:
        person_id (str): Person ID like "002"
        pose_id (str): Pose ID like "03"
        root_folder (str): Root data directory
    
    Returns:
        dict: Dictionary containing all paths
    """
    
    # Construct input directory path: /scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_03/
    input_dir = os.path.join(root_folder, person_id, f"3DScan_{person_id}", f"3DScan_{person_id}_{pose_id}")
    
    # Create output directory path: /scratch/vchaurasia/SkinMeshes/002/3DScan_002/3DScan_002_03_registered/
    output_dir = input_dir + "_registered"
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    else:
        print(f"Output directory already exists: {output_dir}")
    
    # Construct obj file name
    obj_file_name = f"3DScan_{person_id}_{pose_id}_mesh_open_cleaned.obj"
    
    # Full path to the obj file
    obj_file_path = os.path.join(input_dir, obj_file_name)
    
    # Check if input file exists
    if os.path.exists(obj_file_path):
        print(f"✅ Input file found: {obj_file_path}")
    else:
        print(f"❌ Input file NOT found: {obj_file_path}")
    

    first_digit = person_id[0]
    if first_digit == '0':
        gender = "female"
    elif first_digit == '1':
        gender = "male"
    else:
        # Handle unexpected cases
        gender = "unknown"
        print(f"⚠️  Warning: Unexpected first digit '{first_digit}' in person_id '{person_id}'. Expected '0' or '1'.")
    
    # Return all paths
    paths = {
        'root_folder': root_folder,
        'person_id': person_id,
        'pose_id': pose_id,
        'input_dir': input_dir,
        'output_dir': output_dir,
        'obj_file_name': obj_file_name,
        'obj_file_path': obj_file_path,
        'gender': gender
    }
    
    return paths

# Example usage:
if __name__ == "__main__":
    # Test with your example
    person_id = "002"
    pose_id = "03"
    
    print("=== Path Setup ===")
    paths = setup_paths(person_id, pose_id)
    
    print("\n=== All Paths ===")
    for key, value in paths.items():
        print(f"{key:15}: {value}")
    
    print("\n=== Directory Structure ===")
    print(f"Input folder:  {paths['input_dir']}")
    print(f"Output folder: {paths['output_dir']}")
    print(f"OBJ file:      {paths['obj_file_path']}")
    
    # Test with different IDs
    print("\n" + "="*50)
    print("Testing with different IDs:")
    
    test_cases = [
        ("002", "03"),
        ("140", "03"),
        ("025", "02")
    ]
    
    for pid, pose in test_cases:
        print(f"\n--- Person {pid}, Pose {pose} ---")
        test_paths = setup_paths(pid, pose)
        print(f"Input:  {test_paths['input_dir']}")
        print(f"Output: {test_paths['output_dir']}")
        print(f"File:   {test_paths['obj_file_name']}")