import numpy as np
import os
import glob

def calculate_pooled_statistics(base_folder, filelist, noisy_indices, class_name):
    """
    Calculate pooled statistics by combining all vertex errors from all samples in a class.
    
    Args:
        base_folder: Base directory containing subfolders
        filelist: List of folder names for this class
        noisy_indices: Indices to exclude from analysis
        class_name: Name of the class (e.g., 'male_a_pose')
    
    Returns:
        dict: Dictionary with pooled statistics
    """
    all_clean_errors = []  # Will store ALL vertex errors from ALL samples
    
    print(f"\nProcessing {class_name}...")
    
    for filename in filelist:
        # Create path to the error file
        error_file_path = os.path.join(base_folder, filename, 'v2v.txt')
        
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
            
            # Add all clean errors from this sample to the pool
            all_clean_errors.extend(clean_error)
            
        except Exception as e:
            print(f"Error loading {error_file_path}: {e}")
            continue
    
    # Convert to numpy array for statistics
    all_clean_errors = np.array(all_clean_errors)
    
    if len(all_clean_errors) == 0:
        print(f"No data found for {class_name}")
        return None
    
    # Calculate pooled statistics
    stats = {
        'class_name': class_name,
        'total_vertices': len(all_clean_errors),
        'num_samples': len(filelist),
        'mean': np.mean(all_clean_errors),
        'std': np.std(all_clean_errors),
        'median': np.median(all_clean_errors),
        'min': np.min(all_clean_errors),
        'max': np.max(all_clean_errors),
        'percentile_95': np.percentile(all_clean_errors, 95),
        'percentile_99': np.percentile(all_clean_errors, 99),
        'cv': (np.std(all_clean_errors) / np.mean(all_clean_errors)) * 100
    }
    
    return stats

def print_pooled_statistics(stats):
    """Print pooled statistics in a nice format."""
    if stats is None:
        return
    
    print(f"\n{'='*50}")
    print(f"{stats['class_name'].upper()} - POOLED STATISTICS")
    print(f"{'='*50}")
    print(f"Samples processed: {stats['num_samples']}")
    print(f"Total vertices: {stats['total_vertices']:,}")
    print(f"Mean error: {stats['mean']:.2f} mm")
    print(f"Std deviation: {stats['std']:.2f} mm")
    print(f"Median error: {stats['median']:.2f} mm")
    print(f"Min error: {stats['min']:.2f} mm")
    print(f"Max error: {stats['max']:.2f} mm")
    print(f"95th percentile: {stats['percentile_95']:.2f} mm")
    print(f"99th percentile: {stats['percentile_99']:.2f} mm")
    print(f"Coefficient of variation: {stats['cv']:.1f}%")

def save_pooled_statistics_table(all_stats, output_file="pooled_statistics_table.txt"):
    """Save pooled statistics in LaTeX table format."""
    
    with open(output_file, 'w') as f:
        f.write("% Pooled Statistics Table for LaTeX\n")
        f.write("\\begin{table*}\n")
        f.write("\\centering\n")
        f.write("\\caption{Registration Accuracy: Pooled Statistics Across All Vertices}\n")
        f.write("\\label{tab:pooled_registration_accuracy}\n")
        f.write("\\begin{tabular}{@{}lccccccc@{}}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Class} & \\textbf{Samples} & \\textbf{Mean (mm)} & \\textbf{Std (mm)} & \\textbf{Median (mm)} & \\textbf{Max (mm)} & \\textbf{95\\% (mm)} & \\textbf{CV (\\%)} \\\\\n")
        f.write("\\midrule\n")
        
        for stats in all_stats:
            if stats is not None:
                f.write(f"{stats['class_name'].replace('_', ' ').title()} & "
                       f"{stats['num_samples']} & "
                       f"{stats['mean']:.2f} & "
                       f"{stats['std']:.2f} & "
                       f"{stats['median']:.2f} & "
                       f"{stats['max']:.2f} & "
                       f"{stats['percentile_95']:.2f} & "
                       f"{stats['cv']:.1f} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table*}\n")
    
    print(f"\nLaTeX table saved to: {output_file}")

def load_folder_list(txt_file_path):
    """Load list of folder names from text file."""
    with open(txt_file_path, 'r') as f:
        return f.read().splitlines()

if __name__ == "__main__":
    # Load noisy indices
    indices_path_a = '/home/vikash/Documents/FastReg/support_data/pretrained_models/noisy_indices_A_pose_female_smplh.npy'
    indices_path_sit = '/home/vikash/Documents/FastReg/support_data/pretrained_models/noisy_indices_sit_pose_female_smplh.npy'
    noisy_A_pose_indices = np.load(indices_path_a) 
    noisy_sit_pose_indices = np.load(indices_path_sit) 
    
    # Define base folder
    base_folder = "/home/vikash/Documents/FastReg/input/bodies_data_error/"
    
    # Load folder lists
    male_a_pose_list = load_folder_list(os.path.join(base_folder, "male_a_pose.txt"))
    male_sit_pose_list = load_folder_list(os.path.join(base_folder,"male_sit_pose.txt"))
    female_a_pose_list = load_folder_list(os.path.join(base_folder,"female_a_pose.txt"))
    female_sit_pose_list = load_folder_list(os.path.join(base_folder,"female_sit_pose.txt"))
    
    # Calculate pooled statistics for all classes
    all_stats = []
    
    # Male A-pose
    stats = calculate_pooled_statistics(base_folder, male_a_pose_list, noisy_A_pose_indices, "male_a_pose")
    print_pooled_statistics(stats)
    all_stats.append(stats)
    
    # Male Sit-pose  
    stats = calculate_pooled_statistics(base_folder, male_sit_pose_list, noisy_sit_pose_indices, "male_sit_pose")
    print_pooled_statistics(stats)
    all_stats.append(stats)
    
    # Female A-pose
    stats = calculate_pooled_statistics(base_folder, female_a_pose_list, noisy_A_pose_indices, "female_a_pose")
    print_pooled_statistics(stats)
    all_stats.append(stats)
    
    # Female Sit-pose
    stats = calculate_pooled_statistics(base_folder, female_sit_pose_list, noisy_sit_pose_indices, "female_sit_pose")
    print_pooled_statistics(stats)
    all_stats.append(stats)
    
    # Save LaTeX table
    save_pooled_statistics_table(all_stats)
    
    print(f"\n{'='*60}")
    print("SUMMARY: All classes processed successfully!")
    print(f"{'='*60}")