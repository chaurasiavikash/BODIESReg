import os
import sys
import shutil
import pandas as pd

from utils_python.utils_main_backup import *

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'

IMAR_DIR            = os.path.dirname(PROCESSED_FILES_LOG)
CSV_PATH            = os.path.join(IMAR_DIR, 'joint_error_analysis_report.csv')
IMAGES_OUT_DIR      = os.path.join(IMAR_DIR, 'images_sorted_by_joint_error')
FAILED_DIR          = os.path.join(IMAGES_OUT_DIR, 'failed')    # worst → best
PASSED_DIR          = os.path.join(IMAGES_OUT_DIR, 'passed')    # worst → best
# ─────────────────────────────────────────────────────────────────────────────

if not os.path.exists(CSV_PATH):
    print(f"ERROR: CSV not found: {CSV_PATH}")
    print("Run joint_error_analysis_CHI3D.py first.")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
# Sort each group worst → best so rank=1 is always the worst
failed = df[df['failed'] == 1].sort_values('max_error', ascending=False).reset_index(drop=True)
passed = df[df['failed'] == 0].sort_values('max_error', ascending=False).reset_index(drop=True)

print(f"Failed : {len(failed)}")
print(f"Passed : {len(passed)}")

os.makedirs(FAILED_DIR, exist_ok=True)
os.makedirs(PASSED_DIR, exist_ok=True)


def copy_group(group_df, out_dir, label):
    copied, missing = 0, 0
    index_lines = ['rank\tmax_error_mm\tn_bad_joints\timage_file\toriginal_obj\n']

    for rank, row in group_df.iterrows():
        rank_1 = rank + 1          # 1-based
        obj_file_name = row['file']
        max_mm  = row['max_error'] * 1000
        n_bad   = int(row['n_bad_joints'])

        try:
            config = Config(
                obj_file_name=obj_file_name,
                input_dir=INPUT_DIR,
                output_dir=OUTPUT_DIR,
                gender=GENDER,
                model_name=MODEL_NAME
            )
            src = config.error_file    # …/<object_dir>/error.png
            dst = os.path.join(out_dir, f"{rank_1:04d}_max{max_mm:.0f}mm_bad{n_bad}.png")

            if os.path.exists(src):
                shutil.copy2(src, dst)
                copied += 1
                print(f"  [{label}] {rank_1:4d}  max={max_mm:6.0f}mm  bad={n_bad:2d}  ← {obj_file_name}")
            else:
                missing += 1
                print(f"  [{label}] {rank_1:4d}  MISSING  ({src})")

            index_lines.append(
                f"{rank_1}\t{max_mm:.1f}\t{n_bad}\t{os.path.basename(dst)}\t{obj_file_name}\n"
            )

        except Exception as e:
            missing += 1
            print(f"  [{label}] {rank_1:4d}  SKIPPED ({e})")
            index_lines.append(f"{rank_1}\t-\t-\t-\t{obj_file_name}  [error: {e}]\n")

    with open(os.path.join(out_dir, 'index.txt'), 'w') as f:
        f.writelines(index_lines)

    return copied, missing


print(f"\n── Copying FAILED cases (worst → best) ──────────────────────────────")
fc, fm = copy_group(failed, FAILED_DIR, 'FAIL')

print(f"\n── Copying PASSED cases (worst → best) ──────────────────────────────")
pc, pm = copy_group(passed, PASSED_DIR, 'PASS')

print(f"\n{'='*60}")
print(f"Done.")
print(f"  Failed  : {fc} copied, {fm} missing  →  {FAILED_DIR}")
print(f"  Passed  : {pc} copied, {pm} missing  →  {PASSED_DIR}")
print(f"  Each folder has an index.txt with rank/error/filename mapping.")

