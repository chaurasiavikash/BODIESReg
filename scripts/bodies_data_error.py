import glob
import os
import numpy as np 
import matplotlib.pyplot as plt

def error_analysis(base_folder, filelist, noisy_indices):
    """
    Analyze error data from multiple folders.
    
    Args:
        base_folder: Base directory containing subfolders
        filelist: List of folder names (not file path!)
        noisy_indices: Indices to exclude from analysis
    """
    max_errors = []
    
    for filename in filelist:
        print("Processing folder: ", filename)
        
        # Create path to the error file
        error_file_path = os.path.join(base_folder, filename, 'v2v.txt')
        print("Error file path:", error_file_path)
        
        # Check if file exists
        if not os.path.exists(error_file_path):
            print(f"Warning: File not found - {error_file_path}")
            continue
        
        try:
            # Load error data
            error = np.loadtxt(error_file_path)
            
            # Remove noisy indices to get clean data
            clean_indices = np.setdiff1d(np.arange(0, len(error)), noisy_indices)
            clean_error = error[clean_indices]
            
            print(f"  Clean error shape: {clean_error.shape}")
             
             
            # Calculate max error for this file
            max_error = np.max(clean_error)
            max_errors.append(max_error)
            
            print(f"  Max clean error: {max_error:.4f}")
            
        except Exception as e:
            print(f"Error loading {error_file_path}: {e}")
            continue
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(max_errors)), max_errors, alpha=0.7)
    plt.xlabel('File Index')
    plt.ylabel('Max Clean Error')
    plt.title(f'Max Clean Errors ({len(max_errors)} files)')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return max_errors

def load_folder_list(txt_file_path):
    """Load list of folder names from text file."""
     
    with open(txt_file_path, 'r') as f:
        return f.read().splitlines()

# Load noisy indices
indices_path = '/home/vikash/Documents/FastReg/support_data/pretrained_models/noisy_indices_A_pose_female_smplh.npy'
noisy_A_pose_indices = np.load(indices_path) 

indices_path = '/home/vikash/Documents/FastReg/support_data/pretrained_models/noisy_indices_sit_pose_female_smplh.npy'
noisy_sit_pose_indices = np.load(indices_path) 

# Define base folder and text file paths
base_folder = "/home/vikash/Documents/FastReg/input/bodies_data_error/"

# Load the actual lists of folder names
male_a_pose_list = load_folder_list(os.path.join(base_folder, "male_a_pose.txt"))
male_sit_pose_list = load_folder_list(os.path.join(base_folder,"male_sit_pose.txt"))
female_a_pose_list = load_folder_list(os.path.join(base_folder,"female_a_pose.txt"))
female_sit_pose_list = load_folder_list(os.path.join(base_folder,"female_sit_pose.txt"))

# Run error analysis for each category
print("=== Male A-Pose Analysis ===")
male_a_errors = error_analysis(base_folder, male_a_pose_list, noisy_A_pose_indices)

print("\n=== Male Sit-Pose Analysis ===")
male_sit_errors = error_analysis(base_folder, male_sit_pose_list, noisy_sit_pose_indices)

print("\n=== Female A-Pose Analysis ===")
female_a_errors = error_analysis(base_folder, female_a_pose_list, noisy_A_pose_indices)

print("\n=== Female Sit-Pose Analysis ===")
female_sit_errors = error_analysis(base_folder, female_sit_pose_list, noisy_sit_pose_indices)