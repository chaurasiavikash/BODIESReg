import os
import sys
import json
import numpy as np
import csv
from collections import defaultdict

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_slrum import *

# Segment name mapping from JSON keys to display names
SEGMENT_NAMES = {
    "head": "Head",
    "neck": "Neck",
    "leftShoulder": "Left Shoulder",
    "rightShoulder": "Right Shoulder",
    "leftArm": "Left Arm",
    "rightArm": "Right Arm",
    "leftForeArm": "Left Forearm",
    "rightForeArm": "Right Forearm",
    "leftHand": "Left Hand",
    "rightHand": "Right Hand",
    "leftHandIndex1": "Left Hand Index",
    "rightHandIndex1": "Right Hand Index",
    "spine": "Spine",
    "spine1": "Spine 1",
    "spine2": "Spine 2",
    "hips": "Hips",
    "leftUpLeg": "Left Upper Leg",
    "rightUpLeg": "Right Upper Leg",
    "leftLeg": "Left Leg",
    "rightLeg": "Right Leg",
    "leftFoot": "Left Foot",
    "rightFoot": "Right Foot",
    "leftToeBase": "Left Toe Base",
    "rightToeBase": "Right Toe Base",
}

def get_pose_type(pose_id):
    """Determine if pose is A-pose (01,02) or sit-pose (03)"""
    pose_prefix = pose_id.split('_')[0][:2]
    return 'sit-pose' if pose_prefix == '03' else 'A-pose'

def get_gender(person_id):
    """Determine gender from person_id"""
    first_digit = person_id[0]
    return "male" if first_digit == '1' else "female"

def get_category(person_id, pose_id):
    """Get category: male/female + A-pose/sit-pose"""
    gender = get_gender(person_id)
    pose = get_pose_type(pose_id)
    return f"{gender}, {pose}"

# Create results directory
results_dir = "./results/categorized_segment_analysis"
os.makedirs(results_dir, exist_ok=True)

# Initialize data structure for categories
categories_data = defaultdict(lambda: defaultdict(list))
job_counts = defaultdict(int)

print("\n" + "="*80)
print("PROCESSING JOBS BY CATEGORY")
print("="*80)

# Load job list and process each job
with open("./scripts/job_list.txt", "r") as f:
    for line in f:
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
            
            # Load error data
            error_array = np.loadtxt(config.v2v_error_path_original)
            
            # Load segmentation
            with open(config.template_segmentation, 'r') as seg_file:
                segmentation = json.load(seg_file)
            
            # Extract per-segment errors
            for segment_key, vertex_indices in segmentation.items():
                if segment_key in SEGMENT_NAMES:
                    segment_errors = error_array[vertex_indices]
                    categories_data[category][segment_key].extend(segment_errors.tolist())
            
            job_counts[category] += 1
            print(f"  ✓ Success - {len(error_array)} vertices processed")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")

print("\n" + "="*80)
print("GENERATING CATEGORY TABLES")
print("="*80)

# Define categories in order
categories = ["male, A-pose", "female, A-pose", "male, sit-pose", "female, sit-pose"]

# Store all markdown content
all_tables_md = "# Per-Segment Error Analysis by Category\n\n"
all_tables_md += "This document contains detailed per-segment registration error statistics for each of the four categories.\n\n"
all_tables_md += "---\n\n"

# Generate tables for each category
category_csvs = {}

for category in categories:
    print(f"\n{'='*80}")
    print(f"CATEGORY: {category.upper()}")
    print(f"{'='*80}")
    
    segment_stats = {}
    
    # Compute statistics for each segment in this category
    for segment_key in sorted(SEGMENT_NAMES.keys()):
        if segment_key in categories_data[category] and len(categories_data[category][segment_key]) > 0:
            errors = np.array(categories_data[category][segment_key])
            
            segment_stats[segment_key] = {
                'name': SEGMENT_NAMES[segment_key],
                'count': len(errors),
                'mean': np.mean(errors),
                'std': np.std(errors),
                'median': np.median(errors),
                'max': np.max(errors),
                'min': np.min(errors),
                'p95': np.percentile(errors, 95)
            }
    
    # Print console output
    job_count = job_counts.get(category, 0)
    total_vertices = sum(s['count'] for s in segment_stats.values())
    print(f"\nJobs: {job_count} | Total Vertices: {total_vertices}")
    print(f"\n{'Segment':<25} {'Mean':<10} {'Std':<10} {'Median':<10} {'Max':<10} {'95%ile':<10}")
    print("-" * 75)
    
    for segment_key, stats in sorted(segment_stats.items(), key=lambda x: x[1]['mean']):
        print(f"{stats['name']:<25} {stats['mean']:<10.2f} {stats['std']:<10.2f} {stats['median']:<10.2f} {stats['max']:<10.2f} {stats['p95']:<10.2f}")
    
    # Create markdown table
    table_md = f"## {category.upper()}\n\n"
    table_md += f"**Number of jobs:** {job_count}\n"
    table_md += f"**Total vertices analyzed:** {total_vertices}\n\n"
    table_md += "| Segment | Mean (mm) | Std (mm) | Median (mm) | Max (mm) | 95%ile (mm) |\n"
    table_md += "|---------|-----------|----------|-------------|----------|-------------|\n"
    
    for segment_key, stats in sorted(segment_stats.items(), key=lambda x: x[1]['mean']):
        table_md += f"| {stats['name']:<25} | {stats['mean']:>7.2f} | {stats['std']:>7.2f} | {stats['median']:>10.2f} | {stats['max']:>8.2f} | {stats['p95']:>10.2f} |\n"
    
    table_md += "\n"
    all_tables_md += table_md + "---\n\n"
    
    # Save as CSV
    category_safe = category.replace(', ', '_')
    csv_path = os.path.join(results_dir, f"{category_safe}_segment_errors.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Segment', 'Count', 'Mean', 'Std', 'Median', 'Min', 'Max', 'P95'])
        writer.writeheader()
        for segment_key, stats in sorted(segment_stats.items(), key=lambda x: x[1]['mean']):
            writer.writerow({
                'Segment': stats['name'],
                'Count': stats['count'],
                'Mean': f"{stats['mean']:.2f}",
                'Std': f"{stats['std']:.2f}",
                'Median': f"{stats['median']:.2f}",
                'Min': f"{stats['min']:.2f}",
                'Max': f"{stats['max']:.2f}",
                'P95': f"{stats['p95']:.2f}"
            })
    
    print(f"\n✓ CSV saved: {csv_path}")
    category_csvs[category] = csv_path

# Add summary section to markdown
all_tables_md += "## Summary Statistics by Category\n\n"
all_tables_md += "| Category | Jobs | Mean Error | Std | Median | Max |\n"
all_tables_md += "|----------|------|-----------|-----|--------|-----|\n"

for category in categories:
    all_errors = []
    for segment_key in categories_data[category]:
        all_errors.extend(categories_data[category][segment_key])
    
    if all_errors:
        all_errors = np.array(all_errors)
        all_tables_md += f"| {category} | {job_counts.get(category, 0)} | {np.mean(all_errors):.2f} | {np.std(all_errors):.2f} | {np.median(all_errors):.2f} | {np.max(all_errors):.2f} |\n"

# Save combined markdown file
combined_md_path = os.path.join(results_dir, "SEGMENT_ANALYSIS_BY_CATEGORY.md")
with open(combined_md_path, 'w') as f:
    f.write(all_tables_md)

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOutput files created:")
print(f"  ✓ {combined_md_path}")
for category, csv_path in category_csvs.items():
    print(f"  ✓ {csv_path}")

print(f"\nResults directory: {results_dir}")
