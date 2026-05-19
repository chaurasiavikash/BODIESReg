import os
import sys
import re
import numpy as np
import csv
import torch
import smplx
from scipy.spatial.transform import Rotation

from utils_python.utils_main import *

# ── Paths (mirror main_CHI3D.py) ─────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
PROCESSED_FILES_LOG = '/home/vikash/Documents/imar_project/processed_files.txt'
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'

# CHI3D ground-truth dataset root (same layout as chi3d_smplx_extractor_updated.py)
CHI3D_DIR = '/home/vikash/Documents/imar_project/datasets/chi3d/train'

# SMPLX model path (same as extractor)
SMPLX_MODEL_PATH = '/home/vikash/Documents/imar_project/smplx_body_models/smplx'

# Number of SMPL body joints to compare (matches joints_original_path)
NUM_JOINTS = 22

# Output files saved alongside the processed log
IMAR_DIR                  = os.path.dirname(PROCESSED_FILES_LOG)
SORTED_LIST_PATH          = os.path.join(IMAR_DIR, 'processed_files_sorted_by_joint_error.txt')
ERROR_REPORT_PATH         = os.path.join(IMAR_DIR, 'joint_error_analysis_report.csv')
# ─────────────────────────────────────────────────────────────────────────────

def load_gt_smplx_model():
    """Load the SMPLX model once for GT joint computation (mirrors extractor)."""
    return smplx.SMPLX(
        model_path=SMPLX_MODEL_PATH,
        gender=GENDER,
        use_pca=False,
        create_global_orient=True,
        create_body_pose=True,
        create_betas=True,
        create_left_hand_pose=True,
        create_right_hand_pose=True,
        create_expression=True,
        create_jaw_pose=True,
        create_leye_pose=True,
        create_reye_pose=True,
        create_transl=True,
    )


def rotmat_to_axis_angle(rotmat):
    """Convert rotation matrix / array of rotation matrices to axis-angle (mirrors extractor)."""
    if rotmat.shape[-2:] == (3, 3):
        original_shape = rotmat.shape[:-2]
        rotmat_flat = rotmat.reshape(-1, 3, 3)
        axis_angles = [Rotation.from_matrix(rotmat_flat[i]).as_rotvec()
                       for i in range(rotmat_flat.shape[0])]
        return np.array(axis_angles).reshape(*original_shape, 3)
    return rotmat


def parse_obj_filename(obj_file_name):
    """
    Parse e.g. 's02_Grab_10_person0_frame0.obj'
    → subject='s02', action='Grab_10', person_idx=0, frame_idx=0
    """
    stem = os.path.splitext(obj_file_name)[0]          # strip .obj
    m = re.match(r'^(s\d+)_(.+)_person(\d+)_frame(\d+)$', stem)
    if not m:
        raise ValueError(f"Cannot parse filename: {obj_file_name}")
    subject   = m.group(1)
    action    = m.group(2)
    person_idx = int(m.group(3))
    frame_idx  = int(m.group(4))
    return subject, action, person_idx, frame_idx


def load_gt_joints(obj_file_name, gt_smplx_model):
    """
    Load CHI3D ground-truth SMPLX joints for the given obj filename.
    Mirrors chi3d_smplx_extractor_updated.py exactly.

    Returns
    -------
    joints : np.ndarray, shape (NUM_JOINTS, 3)
    """
    subject, action, person_idx, frame_idx = parse_obj_filename(obj_file_name)

    # The extractor replaced spaces with underscores in the filename;
    # reverse that to recover the original JSON filename (e.g. 'Grab 10.json')
    action_with_spaces = action.replace('_', ' ')
    json_path = os.path.join(CHI3D_DIR, subject, 'smplx', f'{action_with_spaces}.json')
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Extract per-person/per-frame parameters (same indexing as extractor)
    params = {key: np.array(data[key][person_idx][frame_idx]) for key in data}

    tensor_params = {
        'transl':           torch.tensor(params['transl'],                                    dtype=torch.float32).unsqueeze(0),
        'betas':            torch.tensor(params['betas'],                                     dtype=torch.float32).unsqueeze(0),
        'expression':       torch.tensor(params['expression'],                                dtype=torch.float32).unsqueeze(0),
        'global_orient':    torch.tensor(rotmat_to_axis_angle(params['global_orient']),       dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        'body_pose':        torch.tensor(rotmat_to_axis_angle(params['body_pose']),           dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        'left_hand_pose':   torch.tensor(rotmat_to_axis_angle(params['left_hand_pose']),      dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        'right_hand_pose':  torch.tensor(rotmat_to_axis_angle(params['right_hand_pose']),     dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        'jaw_pose':         torch.tensor(rotmat_to_axis_angle(params['jaw_pose']),            dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        'leye_pose':        torch.tensor(rotmat_to_axis_angle(params['leye_pose']),           dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        'reye_pose':        torch.tensor(rotmat_to_axis_angle(params['reye_pose']),           dtype=torch.float32).unsqueeze(0).reshape(1, -1),
    }

    with torch.no_grad():
        output = gt_smplx_model(**tensor_params, return_verts=False)

    # output.joints contains all SMPLX joints; first NUM_JOINTS match SMPL body joints
    joints = output.joints[0, :NUM_JOINTS].cpu().numpy()
    return joints


def joint_json_to_coords(json_path):
    """
    Load named joint positions from a JSON file.

    Returns
    -------
    joint_names : list[str]   – ordered list of joint names (from JSON keys)
    coords      : np.ndarray  – shape (N, 3)
    """
    with open(json_path, 'r') as f:
        joints_data = json.load(f)

    joint_names = list(joints_data.keys())
    coords = np.array([joints_data[name] for name in joint_names], dtype=np.float32)
    return joint_names, coords


def compute_joint_error(obj_file_name, config, gt_smplx_model, verbose=False):
    """
    Compute per-joint Euclidean error between:
      - GT SMPLX joints       : loaded from CHI3D dataset JSON (ground truth)
      - Registered mesh joints: loaded from config.joints_original_path

    Returns
    -------
    joint_errors : np.ndarray, shape (N,)  – per-joint error in metres
    joint_names  : list[str]               – corresponding joint names
    """
    # ── Ground-truth joints from CHI3D dataset ────────────────────────────────
    joint_positions_gt = load_gt_joints(obj_file_name, gt_smplx_model)
    if verbose:
        print(f"    [gt joints        ] subject/action parsed from : {obj_file_name}")
        print(f"    [gt joints        ] shape={joint_positions_gt.shape}, "
              f"pelvis = {joint_positions_gt[0]}")

    # ── Registered mesh joints (from joints_original_path JSON) ──────────────
    joint_names, joint_positions_registered = joint_json_to_coords(config.joints_original_path)
    if verbose:
        print(f"    [registered joints] loaded from : {config.joints_original_path}")
        print(f"    [registered joints] n_joints={len(joint_names)}, "
              f"first joint '{joint_names[0]}' = {joint_positions_registered[0]}")

    # ── Per-joint Euclidean error ─────────────────────────────────────────────
    joint_errors = np.linalg.norm(joint_positions_gt - joint_positions_registered, axis=1)
    if verbose:
        print(f"    [joint errors     ] mean={np.mean(joint_errors):.5f}  "
              f"std={np.std(joint_errors):.5f}  max={np.max(joint_errors):.5f}")
        for name, err in zip(joint_names, joint_errors):
            print(f"      {name:20s}: {err:.5f}")

    return joint_errors, joint_names
 


# ── Load the processed file list ─────────────────────────────────────────────
if not os.path.exists(PROCESSED_FILES_LOG):
    print(f"ERROR: Processed files log not found: {PROCESSED_FILES_LOG}")
    sys.exit(1)

with open(PROCESSED_FILES_LOG, 'r') as f:
    processed_files = [line.strip() for line in f if line.strip()]

print(f"Files to analyse: {len(processed_files)}")

# ── Load GT SMPLX model once (shared across all files) ───────────────────────
print("Loading GT SMPLX model ...")
gt_smplx_model = load_gt_smplx_model()
print("GT SMPLX model ready.\n")

# ── Compute per-file errors ───────────────────────────────────────────────────
results = []

for obj_file_name in processed_files:
    print(f"  Processing: {obj_file_name}", end=' ... ')

    # Print full debug info for the first file only
    verbose = (len(results) == 0)

    try:
        config = Config(
            obj_file_name=obj_file_name,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            gender=GENDER,
            model_name=MODEL_NAME
        )

        # Compute per-joint errors
        joint_errors, _ = compute_joint_error(obj_file_name, config, gt_smplx_model, verbose=verbose)
        mean_error = float(np.mean(joint_errors))
        std_error  = float(np.std(joint_errors))
        max_error  = float(np.max(joint_errors))
        min_error  = float(np.min(joint_errors))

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
