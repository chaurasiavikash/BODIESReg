import os
import sys
import json
import numpy as np
import csv
from collections import defaultdict

from utils_python.utils_main_backup import *

# ── Paths ─────────────────────────────────────────────────────────────────────

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/FastReg/input/MRI_data'
OUTPUT_DIR          = '/home/vikash/Documents/FastReg/results/MRI_data'
PROCESSED_FILES_LOG  = '/home/vikash/Documents/FastReg/input/MRI_data/processed_files_sorted_by_error.txt'
GENDER              = 'male'
MODEL_NAME          = 'smplh' 
SEGMENTATION_JSON   = '/home/vikash/Documents/FastReg/support_data/json_files/smpl_vert_segmentation.json'
# Specify the input OBJ file (without extension) located in the support_data directory
 
# Configuration Setup
# ----------------------
# Initialize configuration with user inputs

 
 
# specifiy the path of the input mesh 

# Specify the body model to use
model_name = MODEL_NAME  # Options: 'smpl', 'smplx', 'smplh'

# ── Segment selection ─────────────────────────────────────────────────────────
# Set USE_ALL_SEGMENTS = True  → analyse every segment present in the JSON
#                      = False → only analyse the curated anatomical list below
USE_ALL_SEGMENTS = False
# ─────────────────────────────────────────────────────────────────────────────

# Output filenames differ so the two modes don't overwrite each other
_suffix           = 'all_segments' if USE_ALL_SEGMENTS else 'selected_segments'
SEGMENT_CSV_PATH  = os.path.join(OUTPUT_DIR, f'segment_error_analysis_{_suffix}.csv')
LATEX_TABLE_PATH  = os.path.join(OUTPUT_DIR, f'segment_error_table_{_suffix}.tex')

# Curated segment display names used when USE_ALL_SEGMENTS = False
# (skip eye/eyeball-only segments that are not meaningful for pose evaluation)
SEGMENT_NAMES_SELECTED = {
    "head":             "Head",
    "neck":             "Neck",
    "leftShoulder":     "Left Shoulder",
    "rightShoulder":    "Right Shoulder",
    "leftArm":          "Left Arm",
    "rightArm":         "Right Arm",
    "leftForeArm":      "Left Forearm",
    "rightForeArm":     "Right Forearm",
    "leftHand":         "Left Hand",
    "rightHand":        "Right Hand",
    "leftHandIndex1":   "Left Hand Index",
    "rightHandIndex1":  "Right Hand Index",
    "spine":            "Spine",
    "spine1":           "Spine 1",
    "spine2":           "Spine 2",
    "hips":             "Hips",
    "leftUpLeg":        "Left Upper Leg",
    "rightUpLeg":       "Right Upper Leg",
    "leftLeg":          "Left Leg",
    "rightLeg":         "Right Leg",
    "leftFoot":         "Left Foot",
    "rightFoot":        "Right Foot",
    "leftToeBase":      "Left Toe Base",
    "rightToeBase":     "Right Toe Base",
}

# ── Load segmentation ─────────────────────────────────────────────────────────
with open(SEGMENTATION_JSON, 'r') as f:
    segmentation = json.load(f)
print(f"Segmentation loaded: {len(segmentation)} segments")

# Build the active segment map based on the mode flag
if USE_ALL_SEGMENTS:
    # Auto-generate display names from every key in the JSON by inserting
    # spaces before capital letters  (e.g. "leftForeArm" → "Left Fore Arm")
    import re
    def _prettify(key):
        spaced = re.sub(r'([A-Z])', r' \1', key).strip()
        return spaced.capitalize() if len(spaced) > 1 else spaced
    SEGMENT_NAMES = {k: _prettify(k) for k in sorted(segmentation.keys())}
    print(f"Mode: ALL segments  ({len(SEGMENT_NAMES)} segments)")
else:
    SEGMENT_NAMES = SEGMENT_NAMES_SELECTED
    print(f"Mode: SELECTED segments  ({len(SEGMENT_NAMES)} segments)")

# ── Load processed file list ──────────────────────────────────────────────────
if not os.path.exists(PROCESSED_FILES_LOG):
    print(f"ERROR: {PROCESSED_FILES_LOG} not found"); sys.exit(1)

with open(PROCESSED_FILES_LOG, 'r') as f:
    processed_files = [line.strip() for line in f if line.strip()]
print(f"Files to analyse: {len(processed_files)}")

# ── Accumulate per-segment errors across all files ────────────────────────────
# segment_errors[segment_key] = list of per-vertex errors (pooled across all files)
segment_errors = defaultdict(list)
success_count = 0

for obj_file_name in processed_files:
    print(f"  {obj_file_name}", end=' ... ')
    try:
        config = Config(
            obj_file_name=obj_file_name,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME
        )

        # Load pre-computed per-vertex v2v error and convert to mm.
        # The SMPL template model has a canonical height of ~2.0456 m, but the
        # average real human height is ~1.70 m.  All CHI3D meshes are generated
        # from this fixed-scale template, so every distance is proportionally
        # over-estimated by the factor (2.0456 / 1.70).  We correct for this by
        # scaling the errors down to what they would be for a 1.70 m person,
        # then convert metres → mm  (×1000).
        SMPL_TEMPLATE_HEIGHT = 2.0456   # metres  (measured from smpl_vertices.npy)
        AVERAGE_HUMAN_HEIGHT = 1.70     # metres  (average adult human)
        HEIGHT_CORRECTION    = AVERAGE_HUMAN_HEIGHT / SMPL_TEMPLATE_HEIGHT  # ≈ 0.831

        #error_array = 1000.0 * HEIGHT_CORRECTION * np.loadtxt(config.v2v_error_path_original)  # [N], mm

        ## error in smpl frame
        error_array = HEIGHT_CORRECTION * np.loadtxt(config.v2v_error_path)

        for seg_key, vertex_indices in segmentation.items():
            if seg_key in SEGMENT_NAMES:
                seg_errors = error_array[vertex_indices]
                segment_errors[seg_key].extend(seg_errors.tolist())

        success_count += 1
        print(f"ok  ({len(error_array)} verts)")

    except Exception as e:
        print(f"SKIPPED ({e})")

print(f"\nSuccessfully processed: {success_count}/{len(processed_files)} files")

# ── Compute statistics per segment ───────────────────────────────────────────
stats = {}
for seg_key, display_name in SEGMENT_NAMES.items():
    if seg_key in segment_errors and len(segment_errors[seg_key]) > 0:
        errs = np.array(segment_errors[seg_key])
        stats[seg_key] = {
            'name':   display_name,
            'count':  len(errs),
            'mean':   float(np.mean(errs)),
            'std':    float(np.std(errs)),
            'median': float(np.median(errs)),
            'max':    float(np.max(errs)),
            'p95':    float(np.percentile(errs, 95)),
        }

# Sort by mean error ascending (best → worst)
stats_sorted = sorted(stats.values(), key=lambda x: x['mean'])

# ── Print console table ───────────────────────────────────────────────────────
print("\n" + "="*70)
print("PER-SEGMENT ERROR STATISTICS  (mm)")
print("="*70)
print(f"{'Segment':<25} {'Mean':>8} {'Std':>8} {'Median':>8} {'Max':>8} {'P95':>8}")
print("-"*70)
for s in stats_sorted:
    print(f"{s['name']:<25} {s['mean']:>8.2f} {s['std']:>8.2f} {s['median']:>8.2f} {s['max']:>8.2f} {s['p95']:>8.2f}")

# ── Save CSV ──────────────────────────────────────────────────────────────────
with open(SEGMENT_CSV_PATH, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['name', 'count', 'mean', 'std', 'median', 'max', 'p95'])
    writer.writeheader()
    writer.writerows(stats_sorted)
print(f"\nCSV saved → {SEGMENT_CSV_PATH}")

# ── Generate LaTeX table ──────────────────────────────────────────────────────
def latex_table(stats_sorted, files_used):
    lines = []
    lines.append(r'\begin{table}[!ht]')
    lines.append(r'\centering')
    lines.append(
        r'\caption{CHI3D Registration performance by anatomical segment: '
        rf'Mean errors (mm) with standard deviations ({files_used} registrations).}}'
    )
    lines.append(r'\label{tab:chi3d_segment_errors}')
    lines.append(r'\begin{tabular}{@{}lcc@{}}')
    lines.append(r'\toprule')
    lines.append(r'\textbf{Body Part} & \textbf{Mean (mm)} & \textbf{Std (mm)} \\')
    lines.append(r'\midrule')
    for s in stats_sorted:
        lines.append(rf"{s['name']} & {s['mean']:.1f} & {s['std']:.1f} \\")
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')
    return '\n'.join(lines)

latex = latex_table(stats_sorted, success_count)
with open(LATEX_TABLE_PATH, 'w') as f:
    f.write(latex)
print(f"LaTeX table saved → {LATEX_TABLE_PATH}")

print("\n" + latex)

