import glob
import os
import numpy as np 
import matplotlib.pyplot as plt

def error_analysis(base_folder, filelist, noisy_indices, class_name):
    """
    Analyze error data from multiple folders and save results.
    
    Args:
        base_folder: Base directory containing subfolders
        filelist: List of folder names (not file path!)
        noisy_indices: Indices to exclude from analysis
        class_name: Name of the class for saving files (e.g., 'male_a_pose')
    """
    max_errors = []
    mean_errors = []
    std_errors = []
    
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
            
            # Calculate mean and std of clean_error for this file
            mean_error = np.mean(clean_error)
            std_error = np.std(clean_error)
            mean_errors.append(mean_error)
            std_errors.append(std_error)
            
            print(f"  Max clean error: {max_error:.4f}")
            print(f"  Mean clean error: {mean_error:.4f}")
            print(f"  Std clean error: {std_error:.4f}")
            
        except Exception as e:
            print(f"Error loading {error_file_path}: {e}")
            continue
    
    # Save max errors data
    save_max_errors(max_errors, class_name)
    
    # Save mean and std errors data  
    save_mean_std_errors(mean_errors, std_errors, class_name)
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(max_errors)), max_errors, alpha=0.7)
    plt.xlabel('File Index')
    plt.ylabel('Max Clean Error')
    plt.title(f'Max Clean Errors - {class_name} ({len(max_errors)} files)')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return max_errors

def save_max_errors(max_errors, class_name):
    """Save max errors to txt file."""
    output_file = f"{class_name}_max_errors.txt"
    full_path = os.path.abspath(output_file)
    
    with open(output_file, 'w') as f:
        # Write header
        f.write(f"# Max errors for {class_name}\n")
        f.write(f"# Total samples: {len(max_errors)}\n")
        f.write("# Index MaxError\n")
        
        # Write data
        for i, error in enumerate(max_errors):
            f.write(f"{i} {error:.6f}\n")
    
    print(f"Max errors saved to: {full_path}")

def save_mean_std_errors(mean_errors, std_errors, class_name):
    """Save mean and std errors to txt files."""
    
    # Save mean errors
    mean_file = f"{class_name}_mean_errors.txt"
    mean_full_path = os.path.abspath(mean_file)
    with open(mean_file, 'w') as f:
        f.write(f"# Mean errors for {class_name}\n")
        f.write(f"# Total samples: {len(mean_errors)}\n")
        f.write("# Index MeanError\n")
        for i, error in enumerate(mean_errors):
            f.write(f"{i} {error:.6f}\n")
    
    # Save std errors
    std_file = f"{class_name}_std_errors.txt"
    std_full_path = os.path.abspath(std_file)
    with open(std_file, 'w') as f:
        f.write(f"# Std errors for {class_name}\n")
        f.write(f"# Total samples: {len(std_errors)}\n")
        f.write("# Index StdError\n")
        for i, error in enumerate(std_errors):
            f.write(f"{i} {error:.6f}\n")
    
    print(f"Mean errors saved to: {mean_full_path}")
    print(f"Std errors saved to: {std_full_path}")
    
    # Print summary statistics
    if mean_errors and std_errors:
        print(f"  Overall mean of means: {np.mean(mean_errors):.6f}")
        print(f"  Overall mean of stds:  {np.mean(std_errors):.6f}")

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
male_a_errors = error_analysis(base_folder, male_a_pose_list, noisy_A_pose_indices, "male_a_pose")

print("\n=== Male Sit-Pose Analysis ===")
male_sit_errors = error_analysis(base_folder, male_sit_pose_list, noisy_sit_pose_indices, "male_sit_pose")

print("\n=== Female A-Pose Analysis ===")
female_a_errors = error_analysis(base_folder, female_a_pose_list, noisy_A_pose_indices, "female_a_pose")

print("\n=== Female Sit-Pose Analysis ===")
female_sit_errors = error_analysis(base_folder, female_sit_pose_list, noisy_sit_pose_indices, "female_sit_pose")