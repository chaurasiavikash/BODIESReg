import glob
import os

def categorize_folders_and_save(base_folder):
    """
    Categorize folders based on naming convention and save to text files.
    
    Naming convention: 3DScan_xyz_ab_***
    - x: 0=female, 1=male
    - b: 1=A_pose, 3=sit_pose
    """
    
    # Initialize lists for each category
    male_sit = []      # x=1, b=3
    male_a_pose = []   # x=1, b=1
    female_sit = []    # x=0, b=3
    female_a_pose = [] # x=0, b=1
    
    # Get all folders matching the pattern
    pattern = os.path.join(base_folder, "3DScan_*")
    folders = glob.glob(pattern)
    
    print(f"Found {len(folders)} folders to process...")
    
    for folder_path in folders:
        # Get just the folder name
        folder_name = os.path.basename(folder_path)
        
        # Skip if it doesn't follow the expected pattern
        if not folder_name.startswith("3DScan_"):
            print(f"Skipping {folder_name} - doesn't match pattern")
            continue
        
        try:
            # Split the name: 3DScan_xyz_ab_***
            parts = folder_name.split('_')
            if len(parts) < 3:
                print(f"Skipping {folder_name} - not enough parts")
                continue
            
            xyz = parts[1]  # Second part after 3DScan_
            ab = parts[2]   # Third part
            
            # Extract x (first digit of xyz) and b (second digit of ab)
            x = xyz[0]  # First digit: 0=female, 1=male
            b = ab[1]   # Second digit: 1=A_pose, 3=sit_pose
            
            # Categorize based on x and b
            if x == '1' and b == '3':
                male_sit.append(folder_name)
            elif x == '1' and b == '1':
                male_a_pose.append(folder_name)
            elif x == '0' and b == '3':
                female_sit.append(folder_name)
            elif x == '0' and b == '1':
                female_a_pose.append(folder_name)
            else:
                print(f"Unknown category for {folder_name}: x={x}, b={b}")
                
        except (IndexError, ValueError) as e:
            print(f"Error parsing {folder_name}: {e}")
            continue
    
    # Sort all lists alphabetically
    male_sit.sort()
    male_a_pose.sort()
    female_sit.sort()
    female_a_pose.sort()
    
    # Save to text files
    categories = {
        'male_sit_pose.txt': male_sit,
        'male_a_pose.txt': male_a_pose,
        'female_sit_pose.txt': female_sit,
        'female_a_pose.txt': female_a_pose
    }
    
    for filename, folder_list in categories.items():
        with open(filename, 'w') as f:
            for folder_name in folder_list:
                f.write(folder_name + '\n')
        
        print(f"Saved {len(folder_list)} entries to {filename}")
    
    # Print summary
    print("\nSummary:")
    print(f"Male, Sit Pose: {len(male_sit)} folders")
    print(f"Male, A Pose: {len(male_a_pose)} folders")
    print(f"Female, Sit Pose: {len(female_sit)} folders")
    print(f"Female, A Pose: {len(female_a_pose)} folders")
    print(f"Total: {len(male_sit) + len(male_a_pose) + len(female_sit) + len(female_a_pose)} folders")
    
    return categories

# Usage
base_folder = "/home/vikash/Documents/FastReg/input/bodies_data_error/"
categories = categorize_folders_and_save(base_folder)