"""
split_file_list.py
──────────────────
Splits the master OBJ file list into two non-overlapping halves for dual-GPU
processing.  Already-processed files are excluded from BOTH halves so they
are never re-processed.

Run once before launching run_dual_gpu.sh:
    python -m scripts.split_file_list

Outputs (in the same directory as OBJ_FILE_LIST):
    obj_file_list_gpu0.txt   – first  half of remaining files
    obj_file_list_gpu1.txt   – second half of remaining files
"""

import os
import sys

# ── Must match the paths in main_CHI3D.py ─────────────────────────────────────
OBJ_FILE_LIST       = '/home/vikash/Documents/imar_project/obj_file_list.txt'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files_no_pose.txt'
# ─────────────────────────────────────────────────────────────────────────────

base_dir = os.path.dirname(OBJ_FILE_LIST)
gpu0_list = os.path.join(base_dir, 'obj_file_list_gpu0.txt')
gpu1_list = os.path.join(base_dir, 'obj_file_list_gpu1.txt')

# ── Load master list ──────────────────────────────────────────────────────────
if not os.path.exists(OBJ_FILE_LIST):
    print(f"ERROR: master file list not found: {OBJ_FILE_LIST}")
    sys.exit(1)

with open(OBJ_FILE_LIST, 'r') as f:
    all_files = [
        (line.strip() if line.strip().endswith('.obj') else line.strip() + '.obj')
        for line in f if line.strip()
    ]
print(f"Master list        : {len(all_files)} files")

# ── Load already-processed files ──────────────────────────────────────────────
processed = set()
if os.path.exists(PROCESSED_FILES_LOG):
    with open(PROCESSED_FILES_LOG, 'r') as f:
        processed = set(line.strip() for line in f if line.strip())
print(f"Already processed  : {len(processed)} files")

# ── Also respect any existing per-GPU processed logs (safe to re-run) ─────────
gpu0_processed_log = os.path.join(base_dir, 'processed_files_no_pose_gpu0.txt')
gpu1_processed_log = os.path.join(base_dir, 'processed_files_no_pose_gpu1.txt')

gpu0_done = set()
gpu1_done = set()
if os.path.exists(gpu0_processed_log):
    with open(gpu0_processed_log, 'r') as f:
        gpu0_done = set(line.strip() for line in f if line.strip())
if os.path.exists(gpu1_processed_log):
    with open(gpu1_processed_log, 'r') as f:
        gpu1_done = set(line.strip() for line in f if line.strip())

already_done = processed | gpu0_done | gpu1_done
print(f"Already done (all) : {len(already_done)} files")

# ── Remaining files (preserve original order) ─────────────────────────────────
remaining = [f for f in all_files if f not in already_done]
print(f"Remaining          : {len(remaining)} files")

if len(remaining) == 0:
    print("✅ Nothing left to split — all files already processed.")
    sys.exit(0)

# ── If per-GPU lists already exist, do NOT re-split (would lose progress) ─────
if os.path.exists(gpu0_list) and os.path.exists(gpu1_list):
    with open(gpu0_list) as f:
        existing_gpu0 = [l.strip() for l in f if l.strip()]
    with open(gpu1_list) as f:
        existing_gpu1 = [l.strip() for l in f if l.strip()]
    print(f"\nPer-GPU lists already exist:")
    print(f"  GPU 0 list : {len(existing_gpu0)} files  →  {gpu0_list}")
    print(f"  GPU 1 list : {len(existing_gpu1)} files  →  {gpu1_list}")
    print(f"  GPU 0 done : {len(gpu0_done)}")
    print(f"  GPU 1 done : {len(gpu1_done)}")
    print("\nSkipping re-split to preserve progress.")
    print("Delete the per-GPU list files to force a fresh split.")
    sys.exit(0)

# ── Split 50 / 50 ─────────────────────────────────────────────────────────────
mid = len(remaining) // 2
gpu0_files = remaining[:mid]
gpu1_files = remaining[mid:]

# Safety check: no overlap
overlap = set(gpu0_files) & set(gpu1_files)
if overlap:
    print(f"ERROR: {len(overlap)} files appear in both halves — aborting.")
    sys.exit(1)

# ── Write per-GPU lists ───────────────────────────────────────────────────────
with open(gpu0_list, 'w') as f:
    for name in gpu0_files:
        f.write(name + '\n')

with open(gpu1_list, 'w') as f:
    for name in gpu1_files:
        f.write(name + '\n')

print(f"\n✅ Split complete:")
print(f"  GPU 0 : {len(gpu0_files)} files  →  {gpu0_list}")
print(f"  GPU 1 : {len(gpu1_files)} files  →  {gpu1_list}")
print(f"\nNo file appears in both halves. Safe to launch run_dual_gpu.sh.")
