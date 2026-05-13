import os
import sys
import shutil

from utils_python.utils_main_backup import *

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'

IMAR_DIR            = os.path.dirname(PROCESSED_FILES_LOG)
SORTED_LIST_PATH    = os.path.join(IMAR_DIR, 'processed_files_sorted_by_joint_error.txt')
IMAGES_OUT_DIR      = os.path.join(IMAR_DIR, 'images_sorted_by_joint_error')
INDEX_FILE_PATH     = os.path.join(IMAGES_OUT_DIR, 'index.txt')   # maps rank → filename
# ─────────────────────────────────────────────────────────────────────────────

if not os.path.exists(SORTED_LIST_PATH):
    print(f"ERROR: Sorted list not found: {SORTED_LIST_PATH}")
    print("Run joint_error_analysis_CHI3D.py first to generate it.")
    sys.exit(1)

with open(SORTED_LIST_PATH, 'r') as f:
    sorted_files = [line.strip() for line in f if line.strip()]

print(f"Files in sorted list: {len(sorted_files)}")

os.makedirs(IMAGES_OUT_DIR, exist_ok=True)

copied = 0
missing = 0
index_lines = ["rank\timage_file\toriginal_obj\n"]

for rank, obj_file_name in enumerate(sorted_files, start=1):
    try:
        config = Config(
            obj_file_name=obj_file_name,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME
        )

        src = config.error_file          # …/<object_dir>/error.png
        dst = os.path.join(IMAGES_OUT_DIR, f"{rank}.png")

        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
            print(f"  {rank:4d}.png  ←  {obj_file_name}")
        else:
            missing += 1
            print(f"  {rank:4d}.png  MISSING  ({src})")

        index_lines.append(f"{rank}\t{rank}.png\t{obj_file_name}\n")

    except Exception as e:
        missing += 1
        print(f"  {rank:4d}  SKIPPED ({e})")
        index_lines.append(f"{rank}\t-\t{obj_file_name}  [error: {e}]\n")

# Save index file so the rank↔filename mapping is always available
with open(INDEX_FILE_PATH, 'w') as f:
    f.writelines(index_lines)

print(f"\nDone.")
print(f"  Copied  : {copied}")
print(f"  Missing : {missing}")
print(f"  Images  → {IMAGES_OUT_DIR}")
print(f"  Index   → {INDEX_FILE_PATH}")

