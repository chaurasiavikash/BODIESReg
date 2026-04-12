import os
import sys
import numpy as np

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_slrum import *

# Store results with job key and error statistics
results = []

# Process all jobs in the list
with open("./scripts/job_list.txt", "r") as file:
    for line in file:
        person_id, pose_id = line.strip().split(",")
        job_key = f"{person_id},{pose_id}"

        print(f"Processing job: person_id = {person_id}, pose_id = {pose_id}")

        try:
            paths = setup_paths(person_id, pose_id)
            obj_file_name = paths['obj_file_name']
            config = Config(
                obj_file_name=obj_file_name,
                input_dir=paths['input_dir'],
                output_dir=paths['output_dir'],
                gender=paths['gender'],
                model_name='smplh'
            )

            # Load error data
            v2v_error = np.loadtxt(config.v2v_error_path_original)    # error in the original frame
            
            # Compute statistics
            mean_error = np.mean(v2v_error)
            std_error = np.std(v2v_error)
            max_error = np.max(v2v_error)
            min_error = np.min(v2v_error)
            
            results.append({
                'job_key': job_key,
                'mean_error': mean_error,
                'std_error': std_error,
                'max_error': max_error,
                'min_error': min_error
            })
            
            print(f"  Mean error: {mean_error:.6f}, Std: {std_error:.6f}, Max: {max_error:.6f}")

        except Exception as e:
            print(f"Error processing {job_key}: {e}")

# Sort results by max error (descending order)
results_sorted = sorted(results, key=lambda x: x['max_error'], reverse=True)

# Save sorted job list
with open("./scripts/job_list_sorted_by_error.txt", "w") as f:
    for result in results_sorted:
        f.write(f"{result['job_key']}\n")

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

all_mean_errors = [r['mean_error'] for r in results_sorted]
all_std_errors = [r['std_error'] for r in results_sorted]
all_max_errors = [r['max_error'] for r in results_sorted]

print(f"Overall mean error (across all jobs): {np.mean(all_mean_errors):.6f}")
print(f"Overall std of mean errors: {np.std(all_mean_errors):.6f}")
print(f"Min mean error: {np.min(all_mean_errors):.6f}")
print(f"Max mean error: {np.max(all_mean_errors):.6f}")

print(f"\nTop 10 jobs with highest mean errors:")
print("-" * 80)
for i, result in enumerate(results_sorted[:10]):
    print(f"{i+1}. {result['job_key']}: mean={result['mean_error']:.6f}, std={result['std_error']:.6f}, max={result['max_error']:.6f}")

print(f"\nTop 10 jobs with lowest mean errors:")
print("-" * 80)
for i, result in enumerate(results_sorted[-10:]):
    print(f"{i+1}. {result['job_key']}: mean={result['mean_error']:.6f}, std={result['std_error']:.6f}, max={result['max_error']:.6f}")

# Save detailed report to CSV
import csv
with open("./scripts/error_analysis_report.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=['job_key', 'mean_error', 'std_error', 'max_error', 'min_error'])
    writer.writeheader()
    for result in results_sorted:
        writer.writerow(result)

print(f"\nDetailed report saved to ./scripts/error_analysis_report.csv")
print(f"Sorted job list saved to ./scripts/job_list_sorted_by_error.txt")