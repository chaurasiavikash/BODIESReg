import os
import sys
import numpy as np
import csv
from collections import defaultdict

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_slrum import *


def get_pose_type(pose_id):
    """
    Determine pose type from pose_id.
    Pose 03 = sit-pose, all others = A-pose
    Ignores _x2 suffix.
    
    Args:
        pose_id: Pose ID string (e.g., "03", "01_x2", "02_x2")
    
    Returns:
        "sit-pose" or "A-pose"
    """
    # Extract first two characters (ignore _x2 suffix)
    pose_code = pose_id[:2]
    return "sit-pose" if pose_code == "03" else "A-pose"


def get_gender(person_id):
    """
    Determine gender from person_id.
    First digit 0 = female, first digit 1 = male
    
    Args:
        person_id: Person ID string
    
    Returns:
        "male" or "female"
    """
    first_digit = person_id[0]
    if first_digit == '0':
        return "female"
    elif first_digit == '1':
        return "male"
    else:
        return "unknown"


def get_category(person_id, pose_id):
    """
    Get category string: "{gender}, {pose}"
    
    Args:
        person_id: Person ID
        pose_id: Pose ID
    
    Returns:
        Category string (e.g., "male, A-pose")
    """
    gender = get_gender(person_id)
    pose = get_pose_type(pose_id)
    return f"{gender}, {pose}"


# Define output folder structure
results_base = "./results/categorized_error_analysis"
if not os.path.exists(results_base):
    os.makedirs(results_base)
    print(f"Created output directory: {results_base}")

# Define categories
categories = [
    "male, A-pose",
    "male, sit-pose",
    "female, A-pose",
    "female, sit-pose"
]

# Initialize data structures
category_results = {cat: [] for cat in categories}
category_folders = {}

# Create folders for each category
for category in categories:
    category_folder = os.path.join(results_base, category.replace(", ", "_"))
    if not os.path.exists(category_folder):
        os.makedirs(category_folder)
    category_folders[category] = category_folder
    print(f"Created category folder: {category_folder}")

# Read job list and process each job
print("\n" + "="*80)
print("PROCESSING ALL JOBS")
print("="*80)

with open("./scripts/job_list.txt", "r") as file:
    for line in file:
        person_id, pose_id = line.strip().split(",")
        job_key = f"{person_id},{pose_id}"
        category = get_category(person_id, pose_id)

        print(f"Processing {job_key} -> {category}")

        try:
            paths = setup_paths(person_id, pose_id)
            config = Config(
                obj_file_name=paths['obj_file_name'],
                input_dir=paths['input_dir'],
                output_dir=paths['output_dir'],
                gender=paths['gender'],
                model_name='smplh'
            )

            # Load error data (from original frame)
            v2v_error = np.loadtxt(config.v2v_error_path_original)
            
            # Compute statistics
            mean_error = np.mean(v2v_error)
            std_error = np.std(v2v_error)
            median_error = np.median(v2v_error)
            max_error = np.max(v2v_error)
            min_error = np.min(v2v_error)
            p95_error = np.percentile(v2v_error, 95)
            
            result = {
                'job_key': job_key,
                'person_id': person_id,
                'pose_id': pose_id,
                'category': category,
                'mean_error': mean_error,
                'std_error': std_error,
                'median_error': median_error,
                'max_error': max_error,
                'min_error': min_error,
                'p95_error': p95_error,
                'errors': v2v_error  # Keep raw errors for overall statistics
            }
            
            category_results[category].append(result)
            print(f"  ✓ Mean: {mean_error:.4f}, Std: {std_error:.4f}, Max: {max_error:.4f}")

        except Exception as e:
            print(f"  ✗ Error processing {job_key}: {e}")

print("\n" + "="*80)
print("GENERATING REPORTS FOR EACH CATEGORY")
print("="*80)

# Dictionary to store per-category summary statistics
category_summaries = {}

for category in categories:
    print(f"\n{'='*80}")
    print(f"CATEGORY: {category}")
    print(f"{'='*80}")
    
    results = category_results[category]
    
    if not results:
        print(f"⚠️  No jobs found for category: {category}")
        continue
    
    # Sort by max error (descending)
    results_sorted = sorted(results, key=lambda x: x['max_error'], reverse=True)
    
    # Save sorted job list
    category_folder = category_folders[category]
    job_list_path = os.path.join(category_folder, "job_list_sorted_by_error.txt")
    with open(job_list_path, "w") as f:
        for result in results_sorted:
            f.write(f"{result['job_key']}\n")
    print(f"✓ Saved job list: {job_list_path}")
    
    # Compute category-level statistics
    all_mean_errors = [r['mean_error'] for r in results_sorted]
    all_std_errors = [r['std_error'] for r in results_sorted]
    all_median_errors = [r['median_error'] for r in results_sorted]
    all_max_errors = [r['max_error'] for r in results_sorted]
    all_p95_errors = [r['p95_error'] for r in results_sorted]
    
    # Compute overall statistics from all errors in the category
    all_category_errors = np.concatenate([r['errors'] for r in results_sorted])
    overall_mean = np.mean(all_category_errors)
    overall_std = np.std(all_category_errors)
    overall_median = np.median(all_category_errors)
    overall_max = np.max(all_category_errors)
    overall_p95 = np.percentile(all_category_errors, 95)
    overall_min = np.min(all_category_errors)
    
    # Store summary for manuscript table
    category_summaries[category] = {
        'samples': len(results_sorted),
        'mean': overall_mean,
        'std': overall_std,
        'median': overall_median,
        'max': overall_max,
        'p95': overall_p95,
        'min': overall_min
    }
    
    # Save detailed error analysis report
    report_path = os.path.join(category_folder, "error_analysis_report.csv")
    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=['job_key', 'mean_error', 'std_error', 'median_error', 
                                               'max_error', 'min_error', 'p95_error'])
        writer.writeheader()
        for result in results_sorted:
            writer.writerow({
                'job_key': result['job_key'],
                'mean_error': result['mean_error'],
                'std_error': result['std_error'],
                'median_error': result['median_error'],
                'max_error': result['max_error'],
                'min_error': result['min_error'],
                'p95_error': result['p95_error']
            })
    print(f"✓ Saved error report: {report_path}")
    
    # Print category summary
    print(f"\nCategory Summary Statistics ({len(results_sorted)} samples):")
    print(f"  Overall Mean Error:   {overall_mean:.4f} mm")
    print(f"  Overall Std Error:    {overall_std:.4f} mm")
    print(f"  Overall Median Error: {overall_median:.4f} mm")
    print(f"  Overall Max Error:    {overall_max:.4f} mm")
    print(f"  Overall 95%ile Error: {overall_p95:.4f} mm")
    print(f"  Overall Min Error:    {overall_min:.4f} mm")
    
    print(f"\nTop 5 jobs with highest mean errors:")
    print("-" * 80)
    for i, result in enumerate(results_sorted[:5]):
        print(f"{i+1}. {result['job_key']}: mean={result['mean_error']:.4f}, max={result['max_error']:.4f}")
    
    print(f"\nTop 5 jobs with lowest mean errors:")
    print("-" * 80)
    for i, result in enumerate(results_sorted[-5:]):
        print(f"{i+1}. {result['job_key']}: mean={result['mean_error']:.4f}, max={result['max_error']:.4f}")

# Generate manuscript table
print("\n" + "="*80)
print("MANUSCRIPT TABLE")
print("="*80)
print("\nCopy this table into your manuscript:\n")

table_header = f"{'Class':<20} {'Samples':<10} {'Mean':<10} {'Std':<10} {'Median':<10} {'Max':<10} {'95%ile':<10}"
print(table_header)
print("-" * 90)

# Compute overall statistics from all categories
overall_samples = 0
overall_all_errors = []

for category in categories:
    if category in category_summaries:
        stats = category_summaries[category]
        print(f"{category:<20} {stats['samples']:<10} {stats['mean']:<10.2f} {stats['std']:<10.2f} "
              f"{stats['median']:<10.2f} {stats['max']:<10.2f} {stats['p95']:<10.2f}")
        overall_samples += stats['samples']
        # Collect errors for overall computation
        for result in category_results[category]:
            overall_all_errors.extend(result['errors'])

# Compute overall statistics
if overall_all_errors:
    overall_all_errors = np.concatenate([np.asarray(err) if isinstance(err, list) else err for err in overall_all_errors if len(err) > 0])
    overall_mean = np.mean(overall_all_errors)
    overall_std = np.std(overall_all_errors)
    overall_median = np.median(overall_all_errors)
    overall_max = np.max(overall_all_errors)
    overall_p95 = np.percentile(overall_all_errors, 95)
    
    print("-" * 90)
    print(f"{'overall':<20} {overall_samples:<10} {overall_mean:<10.2f} {overall_std:<10.2f} "
          f"{overall_median:<10.2f} {overall_max:<10.2f} {overall_p95:<10.2f}")

# Save manuscript table to file
manuscript_table_path = os.path.join(results_base, "manuscript_table.txt")
with open(manuscript_table_path, "w") as f:
    f.write(table_header + "\n")
    f.write("-" * 90 + "\n")
    for category in categories:
        if category in category_summaries:
            stats = category_summaries[category]
            f.write(f"{category:<20} {stats['samples']:<10} {stats['mean']:<10.2f} {stats['std']:<10.2f} "
                   f"{stats['median']:<10.2f} {stats['max']:<10.2f} {stats['p95']:<10.2f}\n")
    
    # Add overall row
    if overall_all_errors:
        f.write("-" * 90 + "\n")
        f.write(f"{'overall':<20} {overall_samples:<10} {overall_mean:<10.2f} {overall_std:<10.2f} "
               f"{overall_median:<10.2f} {overall_max:<10.2f} {overall_p95:<10.2f}\n")

print(f"\n✓ Manuscript table saved to: {manuscript_table_path}")

# Save summary statistics CSV for easy import
summary_csv_path = os.path.join(results_base, "category_summary_statistics.csv")
with open(summary_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=['category', 'samples', 'mean', 'std', 'median', 'max', 'p95', 'min'])
    writer.writeheader()
    for category in categories:
        if category in category_summaries:
            stats = category_summaries[category]
            writer.writerow({
                'category': category,
                'samples': stats['samples'],
                'mean': f"{stats['mean']:.4f}",
                'std': f"{stats['std']:.4f}",
                'median': f"{stats['median']:.4f}",
                'max': f"{stats['max']:.4f}",
                'p95': f"{stats['p95']:.4f}",
                'min': f"{stats['min']:.4f}"
            })

print(f"✓ Summary statistics saved to: {summary_csv_path}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOutput structure:")
for category in categories:
    if category in category_summaries:
        category_folder = category_folders[category]
        print(f"  ✓ {category}/")
        print(f"      - job_list_sorted_by_error.txt")
        print(f"      - error_analysis_report.csv")
print(f"  ✓ manuscript_table.txt")
print(f"  ✓ category_summary_statistics.csv")
