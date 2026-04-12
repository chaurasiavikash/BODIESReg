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

# Define segment names and their descriptions
# Map from segment names in JSON file to numeric IDs
SEGMENT_NAME_MAP = {
    "head": 1,
    "neck": 2,
    "leftShoulder": 3,
    "rightShoulder": 4,
    "leftArm": 5,
    "rightArm": 6,
    "leftForeArm": 7,
    "rightForeArm": 8,
    "leftHand": 9,
    "rightHand": 10,
    "leftHandIndex1": 11,
    "rightHandIndex1": 12,
    "spine": 13,
    "spine1": 14,
    "spine2": 15,
    "hips": 16,
    "leftUpLeg": 17,
    "rightUpLeg": 18,
    "leftLeg": 19,
    "rightLeg": 20,
    "leftFoot": 21,
    "rightFoot": 22,
    "leftToeBase": 23,
    "rightToeBase": 24,
}

SEGMENT_NAMES = {
    1: "Head",
    2: "Neck",
    3: "Left Shoulder",
    4: "Right Shoulder",
    5: "Left Arm",
    6: "Right Arm",
    7: "Left Forearm",
    8: "Right Forearm",
    9: "Left Hand",
    10: "Right Hand",
    11: "Left Hand Index",
    12: "Right Hand Index",
    13: "Spine",
    14: "Spine 1",
    15: "Spine 2",
    16: "Hips",
    17: "Left Upper Leg",
    18: "Right Upper Leg",
    19: "Left Leg",
    20: "Right Leg",
    21: "Left Foot",
    22: "Right Foot",
    23: "Left Toe Base",
    24: "Right Toe Base",
}

# Clinical and apparel tolerances (in mm)
TOLERANCES = {
    1: {"clinical": 2, "apparel": 4, "applications": "Craniofacial surgery, orthodontics"},
    2: {"clinical": 2, "apparel": 4, "applications": "Postural analysis, ergonomics"},
    3: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    4: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    5: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    6: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    7: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    8: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    9: {"clinical": 3, "apparel": 5, "applications": "Prosthetics, orthotics"},
    10: {"clinical": 3, "apparel": 5, "applications": "Prosthetics, orthotics"},
    11: {"clinical": 3, "apparel": 5, "applications": "Prosthetics, orthotics"},
    12: {"clinical": 3, "apparel": 5, "applications": "Prosthetics, orthotics"},
    13: {"clinical": 5, "apparel": 10, "applications": "Postural analysis, orthopedics"},
    14: {"clinical": 5, "apparel": 10, "applications": "Postural analysis, orthopedics"},
    15: {"clinical": 5, "apparel": 10, "applications": "Postural analysis, orthopedics"},
    16: {"clinical": 5, "apparel": 10, "applications": "Body composition, orthopedics"},
    17: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    18: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    19: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    20: {"clinical": 5, "apparel": 10, "applications": "Gait analysis, biomechanics"},
    21: {"clinical": 3, "apparel": 5, "applications": "Footwear design, orthotics"},
    22: {"clinical": 3, "apparel": 5, "applications": "Footwear design, orthotics"},
    23: {"clinical": 3, "apparel": 5, "applications": "Footwear design, orthotics"},
    24: {"clinical": 3, "apparel": 5, "applications": "Footwear design, orthotics"},
}


def get_color_code(mean_error, clinical_tolerance):
    """Determine LaTeX color code based on error vs tolerance."""
    ratio = mean_error / clinical_tolerance
    if ratio <= 2.0:
        return "green!20"
    elif ratio <= 2.5:
        return "green!25"
    elif ratio <= 3.0:
        return "green!30"
    elif ratio <= 3.5:
        return "green!35"
    elif ratio <= 4.0:
        return "green!40"
    elif ratio <= 4.5:
        return "green!45"
    elif ratio <= 5.0:
        return "green!50"
    elif ratio <= 5.5:
        return "yellow!20"
    elif ratio <= 6.0:
        return "yellow!25"
    elif ratio <= 6.5:
        return "yellow!30"
    elif ratio <= 7.0:
        return "orange!20"
    elif ratio <= 7.5:
        return "orange!25"
    elif ratio <= 8.0:
        return "orange!30"
    else:
        return "red!20"


# Define output folder structure
results_base = "./results/segment_error_analysis"
if not os.path.exists(results_base):
    os.makedirs(results_base)
    print(f"Created output directory: {results_base}")

# Initialize data structures for segment analysis
segment_errors = defaultdict(list)  # segment_id -> list of all errors for that segment
segment_job_data = defaultdict(lambda: defaultdict(list))  # segment_id -> job_key -> list of errors

# Read job list and process each job
print("\n" + "="*80)
print("PROCESSING ALL JOBS FOR SEGMENT ERROR ANALYSIS")
print("="*80)

with open("./scripts/job_list.txt", "r") as file:
    for line in file:
        person_id, pose_id = line.strip().split(",")
        job_key = f"{person_id},{pose_id}"

        print(f"Processing {job_key}")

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
            
            # Load segmentation data from JSON file
            with open(config.template_segmentation, 'r') as f:
                seg_dict = json.load(f)
            
            # Extract errors per segment using the segmentation dictionary
            # seg_dict maps segment_name (string like "head", "leftArm", etc.) -> list of vertex indices
            for segment_name_json, vertex_indices_list in seg_dict.items():
                # Map JSON segment name to numeric ID
                if segment_name_json not in SEGMENT_NAME_MAP:
                    print(f"    Warning: Unknown segment name in JSON: {segment_name_json}")
                    continue
                    
                segment_id = SEGMENT_NAME_MAP[segment_name_json]
                
                # Filter valid indices and get corresponding errors
                vertex_indices_array = np.array(vertex_indices_list, dtype=int)
                valid_indices = vertex_indices_array[vertex_indices_array < len(v2v_error)]
                
                if len(valid_indices) > 0:
                    segment_vertex_errors = v2v_error[valid_indices]
                    segment_errors[segment_id].extend(segment_vertex_errors)
                    segment_job_data[segment_id][job_key].extend(segment_vertex_errors)
            
            print(f"  ✓ Processed {len(v2v_error)} vertices")

        except Exception as e:
            print(f"  ✗ Error processing {job_key}: {e}")
            import traceback
            traceback.print_exc()

print("\n" + "="*80)
print("COMPUTING SEGMENT STATISTICS")
print("="*80)

# Dictionary to store per-segment summary statistics
segment_summaries = {}

for segment_id in sorted(SEGMENT_NAMES.keys()):
    segment_name = SEGMENT_NAMES[segment_id]
    
    if segment_id not in segment_errors or len(segment_errors[segment_id]) == 0:
        print(f"⚠️  No data found for segment {segment_id}: {segment_name}")
        continue
    
    all_errors = np.array(segment_errors[segment_id])
    
    # Compute statistics
    mean_error = np.mean(all_errors)
    std_error = np.std(all_errors)
    median_error = np.median(all_errors)
    max_error = np.max(all_errors)
    min_error = np.min(all_errors)
    p95_error = np.percentile(all_errors, 95)
    
    segment_summaries[segment_id] = {
        'name': segment_name,
        'samples': len(all_errors),
        'mean': mean_error,
        'std': std_error,
        'median': median_error,
        'max': max_error,
        'min': min_error,
        'p95': p95_error,
    }
    
    print(f"\nSegment {segment_id:2d}: {segment_name:<20} - {len(all_errors):6d} vertices")
    print(f"  Mean ± Std: {mean_error:.2f} ± {std_error:.2f} mm")
    print(f"  Median: {median_error:.2f} mm | Max: {max_error:.2f} mm | 95%ile: {p95_error:.2f} mm")

# Generate manuscript table (LaTeX format)
print("\n" + "="*80)
print("GENERATING MANUSCRIPT TABLE")
print("="*80)

manuscript_latex_path = os.path.join(results_base, "segment_accuracy_table.tex")
with open(manuscript_latex_path, "w") as f:
    f.write(r"\begin{table*}[!ht]" + "\n")
    f.write(r"  \centering" + "\n")
    f.write(r"  \caption{Registration accuracy vs. application-specific tolerances by anatomical" + "\n")
    f.write(r"  region. Tolerances derived from clinical and industrial standards literature. Status" + "\n")
    f.write(r"  indicates whether the method meets the most stringent requirement for each region.}" + "\n")
    f.write(r"  \label{tab:segment_accuracy_comparison}" + "\n")
    f.write(r"  \begin{tabular}{@{}lccccc@{}}" + "\n")
    f.write(r"  \toprule" + "\n")
    f.write(r"  \textbf{Anatomical Region} & \textbf{BodiesReg Error} & \textbf{Clinical Tolerance} &" + "\n")
    f.write(r"  \textbf{Apparel Tolerance} & \textbf{Primary Applications} & \textbf{Clinical Status}" + "\n")
    f.write(r"  \\" + "\n")
    f.write(r"   & \textbf{Mean $\pm$ SD (mm)} & \textbf{(mm)} & \textbf{(mm)} & & \\" + "\n")
    f.write(r"  \midrule" + "\n")
    
    # Sort by mean error for better visual presentation
    sorted_segments = sorted(
        segment_summaries.items(),
        key=lambda x: x[1]['mean'],
        reverse=False
    )
    
    for segment_id, stats in sorted_segments:
        name = stats['name']
        mean = stats['mean']
        std = stats['std']
        tol_data = TOLERANCES[segment_id]
        clinical_tol = tol_data['clinical']
        apparel_tol = tol_data['apparel']
        applications = tol_data['applications']
        
        # Check if meets clinical tolerance
        status = "✓" if mean <= clinical_tol else "✗"
        
        # Determine color
        color = get_color_code(mean, clinical_tol)
        
        f.write(f"  \\rowcolor{{{color}}} {name} & {mean:.1f} $\\pm$ {std:.1f} & <{clinical_tol} & <{apparel_tol} & {applications} &\n")
        f.write(f"  {status} \\\\\n")
    
    f.write(r"  \bottomrule" + "\n")
    f.write(r"  \end{tabular}" + "\n")
    f.write(r"\end{table*}" + "\n")

print(f"✓ LaTeX table saved to: {manuscript_latex_path}")

# Generate plain text table
manuscript_txt_path = os.path.join(results_base, "segment_accuracy_table.txt")
with open(manuscript_txt_path, "w") as f:
    f.write("REGISTRATION ACCURACY BY ANATOMICAL REGION\n")
    f.write("=" * 120 + "\n\n")
    
    header = f"{'Region':<25} {'Mean ± SD (mm)':<20} {'Clinical Tol':<15} {'Apparel Tol':<15} {'Primary Applications':<35} {'Status':<8}"
    f.write(header + "\n")
    f.write("-" * 120 + "\n")
    
    for segment_id, stats in sorted_segments:
        name = stats['name']
        mean = stats['mean']
        std = stats['std']
        tol_data = TOLERANCES[segment_id]
        clinical_tol = tol_data['clinical']
        apparel_tol = tol_data['apparel']
        applications = tol_data['applications']
        
        status = "✓" if mean <= clinical_tol else "✗"
        
        f.write(f"{name:<25} {mean:.1f} ± {std:.1f}          <{clinical_tol:<13} <{apparel_tol:<14} {applications:<35} {status:<8}\n")

print(f"✓ Text table saved to: {manuscript_txt_path}")

# Generate CSV with detailed statistics
segment_csv_path = os.path.join(results_base, "segment_statistics.csv")
with open(segment_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=['segment_id', 'region_name', 'samples', 'mean', 'std', 'median', 
                                           'min', 'max', 'p95', 'clinical_tolerance', 'apparel_tolerance', 
                                           'applications', 'meets_clinical'])
    writer.writeheader()
    
    for segment_id, stats in sorted_segments:
        tol_data = TOLERANCES[segment_id]
        meets_clinical = "Yes" if stats['mean'] <= tol_data['clinical'] else "No"
        
        writer.writerow({
            'segment_id': segment_id,
            'region_name': stats['name'],
            'samples': stats['samples'],
            'mean': f"{stats['mean']:.4f}",
            'std': f"{stats['std']:.4f}",
            'median': f"{stats['median']:.4f}",
            'min': f"{stats['min']:.4f}",
            'max': f"{stats['max']:.4f}",
            'p95': f"{stats['p95']:.4f}",
            'clinical_tolerance': tol_data['clinical'],
            'apparel_tolerance': tol_data['apparel'],
            'applications': tol_data['applications'],
            'meets_clinical': meets_clinical
        })

print(f"✓ CSV statistics saved to: {segment_csv_path}")

# Generate per-job segment analysis
print("\n" + "="*80)
print("GENERATING PER-JOB SEGMENT ANALYSIS")
print("="*80)

jobs_segment_csv_path = os.path.join(results_base, "per_job_segment_statistics.csv")
with open(jobs_segment_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=['job_key', 'segment_id', 'region_name', 'mean_error', 
                                           'std_error', 'median_error', 'max_error', 'min_error'])
    writer.writeheader()
    
    for segment_id in sorted(segment_job_data.keys()):
        for job_key in sorted(segment_job_data[segment_id].keys()):
            errors = np.array(segment_job_data[segment_id][job_key])
            if len(errors) > 0:
                writer.writerow({
                    'job_key': job_key,
                    'segment_id': segment_id,
                    'region_name': SEGMENT_NAMES[segment_id],
                    'mean_error': f"{np.mean(errors):.4f}",
                    'std_error': f"{np.std(errors):.4f}",
                    'median_error': f"{np.median(errors):.4f}",
                    'max_error': f"{np.max(errors):.4f}",
                    'min_error': f"{np.min(errors):.4f}",
                })

print(f"✓ Per-job segment CSV saved to: {jobs_segment_csv_path}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOutput files:")
print(f"  ✓ {manuscript_latex_path}")
print(f"  ✓ {manuscript_txt_path}")
print(f"  ✓ {segment_csv_path}")
print(f"  ✓ {jobs_segment_csv_path}")
