import os
import sys
import numpy as np
import csv

from utils_python.utils_main_backup import *

# ── Paths (mirror main_CHI3D.py) ─────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'

# Output files saved alongside the processed log
IMAR_DIR                  = os.path.dirname(PROCESSED_FILES_LOG)
SORTED_LIST_PATH          = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error.txt')
ERROR_REPORT_PATH         = os.path.join(IMAR_DIR, 'error_analysis_report.csv')
# ─────────────────────────────────────────────────────────────────────────────

# ── Load the processed file list ─────────────────────────────────────────────
if not os.path.exists(PROCESSED_FILES_LOG):
    print(f"ERROR: Processed files log not found: {PROCESSED_FILES_LOG}")
    sys.exit(1)

with open(PROCESSED_FILES_LOG, 'r') as f:
    processed_files = [line.strip() for line in f if line.strip()]

print(f"Files to analyse: {len(processed_files)}")

# ── Compute per-file errors ───────────────────────────────────────────────────
results = []

for obj_file_name in processed_files:
    print(f"  Processing: {obj_file_name}", end=' ... ')

    try:
        config = Config(
            obj_file_name=obj_file_name,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME
        )

        # Load pre-computed v2v error (saved by the pipeline)
        per_vertex_error = 1000*np.loadtxt(config.v2v_error_path_original)  # [N] per-vertex errors

        mean_error = float(np.mean(per_vertex_error))
        std_error  = float(np.std(per_vertex_error))
        max_error  = float(np.max(per_vertex_error))
        min_error  = float(np.min(per_vertex_error))

        results.append({
            'file':       obj_file_name,
            'mean_error': mean_error,
            'std_error':  std_error,
            'max_error':  max_error,
            'min_error':  min_error,
        })
        print(f"mean={mean_error:.5f}  std={std_error:.5f}  max={max_error:.5f}")

    except Exception as e:
        print(f"SKIPPED ({e})")

print(f"\nSuccessfully analysed: {len(results)}/{len(processed_files)} files")

# ── Sort by mean error (descending – worst first) ────────────────────────────
results_sorted = sorted(results, key=lambda x: x['mean_error'], reverse=True)

# ── Save sorted file list ────────────────────────────────────────────────────
with open(SORTED_LIST_PATH, 'w') as f:
    for r in results_sorted:
        f.write(r['file'] + '\n')
print(f"Sorted file list  → {SORTED_LIST_PATH}")

# ── Save CSV report ──────────────────────────────────────────────────────────
with open(ERROR_REPORT_PATH, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['file', 'mean_error', 'std_error', 'max_error', 'min_error'])
    writer.writeheader()
    writer.writerows(results_sorted)
print(f"CSV error report  → {ERROR_REPORT_PATH}")

# ── Summary statistics ───────────────────────────────────────────────────────
all_mean = [r['mean_error'] for r in results_sorted]
all_max  = [r['max_error']  for r in results_sorted]

print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)
print(f"Files analysed           : {len(results)}")
print(f"Overall mean error       : {np.mean(all_mean):.6f}")
print(f"Std of mean errors       : {np.std(all_mean):.6f}")
print(f"Best  (lowest mean)      : {np.min(all_mean):.6f}")
print(f"Worst (highest mean)     : {np.max(all_mean):.6f}")

print(f"\nTop 10 worst registrations (highest mean error):")
print("-" * 70)
for i, r in enumerate(results_sorted[:10], 1):
    print(f"  {i:2d}. {r['file']:50s}  mean={r['mean_error']:.5f}  max={r['max_error']:.5f}")

print(f"\nTop 10 best registrations (lowest mean error):")
print("-" * 70)
for i, r in enumerate(results_sorted[-10:][::-1], 1):
    print(f"  {i:2d}. {r['file']:50s}  mean={r['mean_error']:.5f}  max={r['max_error']:.5f}")
