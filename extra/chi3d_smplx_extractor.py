# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Create colored SMPL-X point clouds from CHI3D train JSON parameter files.

Edit USER CONFIGURATION, then run:
    python extra/chi3d_smplx_extractor.py

Point `TRAIN_JSON_ROOT` to the CHI3D train folder. The script searches for
SMPL-X JSON files, generates vertices with the SMPL-X model, and saves colored
PLY/OBJ point clouds that can be used as registration inputs.
"""

from pathlib import Path
import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------

# CHI3D train folder. Expected common layout:
# datasets/chi3d/train/s03/smplx/*.json
TRAIN_JSON_ROOT = "./datasets/chi3d/train"

# SMPL-X model folder used by the external `smplx` package.
# Keep this path pointing to the folder that already works on your machine.
SMPLX_MODEL_DIR = "./smplx_body_models/smplx"
GENDER = "neutral"

# BODIESReg segmentation/color files.
SEGMENTATION_JSON = "./support_data/json_files/smplx_vert_segmentation.json"
PART_COLORS_JSON = "./support_data/json_files/smplx_part_colors.json"

# Outputs.
OUTPUT_DIR = "./data/chi3d_smplx_point_clouds"
WRITE_PLY = True
WRITE_OBJ = True

# Point cloud output is safest for BODIESReg inputs. Set True only when mesh
# faces are needed for another viewer.
WRITE_FACES = False

# Default matches the previous script: first frame only.
# Set to None to process every frame stored in each JSON file.
FRAME_INDICES = [0]


# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------

def project_root():
    """Return repository root from this file location."""
    return Path(__file__).resolve().parents[1]


def resolve_path(path_like):
    """Resolve path relative to repository root unless already absolute."""
    path = Path(path_like)
    return path if path.is_absolute() else (project_root() / path).resolve()


def output_paths(output_name):
    """Return PLY and OBJ output paths for one generated point cloud."""
    output_dir = resolve_path(OUTPUT_DIR)
    ply_dir = output_dir / "ply"
    obj_dir = output_dir / "obj"
    ply_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)
    return ply_dir / f"{output_name}.ply", obj_dir / f"{output_name}.obj"


# ---------------------------------------------------------------------------
# LOADING
# ---------------------------------------------------------------------------

def load_json(path):
    """Load JSON file with a clear file name on failure."""
    with open(path, "r") as f:
        return json.load(f)


def load_segmentation_and_colors():
    """Load SMPL-X vertex segmentation and RGB colors."""
    segmentation_path = resolve_path(SEGMENTATION_JSON)
    colors_path = resolve_path(PART_COLORS_JSON)

    if not segmentation_path.exists():
        raise FileNotFoundError(f"Missing segmentation JSON: {segmentation_path}")
    if not colors_path.exists():
        raise FileNotFoundError(f"Missing part color JSON: {colors_path}")

    vertex_segmentation = load_json(segmentation_path)
    part_colors = load_json(colors_path)
    print(f"Loaded segmentation: {len(vertex_segmentation)} parts")
    print(f"Loaded colors: {len(part_colors)} parts")
    return vertex_segmentation, part_colors


def load_smplx_model():
    """Load external SMPL-X model once."""
    try:
        import smplx
    except ImportError as exc:
        raise ImportError("Missing package `smplx`. Install it in the active environment.") from exc

    model_dir = resolve_path(SMPLX_MODEL_DIR)
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing SMPL-X model folder: {model_dir}")

    model = smplx.SMPLX(
        model_path=str(model_dir),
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
    model.eval()
    print(f"Loaded SMPL-X model: {model_dir}")
    return model


def find_smplx_json_files(train_json_root):
    """Find SMPL-X JSON files under a CHI3D train folder."""
    root = resolve_path(train_json_root)
    if not root.exists():
        raise FileNotFoundError(f"TRAIN_JSON_ROOT not found: {root}")

    if root.name == "smplx":
        json_files = sorted(root.glob("*.json"))
    else:
        json_files = sorted(root.glob("*/smplx/*.json"))
        if not json_files:
            json_files = sorted(root.rglob("*.json"))

    if not json_files:
        raise FileNotFoundError(f"No JSON files found under: {root}")

    return json_files


# ---------------------------------------------------------------------------
# PARAMETER CONVERSION
# ---------------------------------------------------------------------------

def rotmat_to_axis_angle(rotmat):
    """Convert rotation matrices to axis-angle vectors."""
    rotmat = np.asarray(rotmat)
    if rotmat.shape[-2:] != (3, 3):
        return rotmat

    original_shape = rotmat.shape[:-2]
    rotmat_flat = rotmat.reshape(-1, 3, 3)
    axis_angles = [Rotation.from_matrix(rot).as_rotvec() for rot in rotmat_flat]
    return np.asarray(axis_angles).reshape(*original_shape, 3)


def get_available_frame_count(data):
    """Return minimum frame count across parameter keys and people."""
    frame_counts = []
    for value in data.values():
        if not isinstance(value, list):
            continue
        for person_value in value:
            if isinstance(person_value, list):
                frame_counts.append(len(person_value))
    return min(frame_counts) if frame_counts else 0


def get_num_people(data):
    """Return number of people stored in one CHI3D parameter JSON."""
    for value in data.values():
        if isinstance(value, list):
            return len(value)
    return 0


def select_frame_indices(data):
    """Return frame indices requested by user configuration."""
    frame_count = get_available_frame_count(data)
    if frame_count == 0:
        return []
    if FRAME_INDICES is None:
        return list(range(frame_count))
    return [idx for idx in FRAME_INDICES if 0 <= idx < frame_count]


def extract_params(data, person_idx, frame_idx):
    """Extract one person's SMPL-X parameters for one frame."""
    params = {}
    for key, value in data.items():
        if len(value) <= person_idx or len(value[person_idx]) <= frame_idx:
            raise IndexError(f"Missing {key} for person {person_idx}, frame {frame_idx}")
        params[key] = np.asarray(value[person_idx][frame_idx])
    return params


def make_tensor_params(params):
    """Convert CHI3D SMPL-X parameters to tensors accepted by smplx.SMPLX."""
    required = [
        "transl",
        "betas",
        "expression",
        "global_orient",
        "body_pose",
        "left_hand_pose",
        "right_hand_pose",
        "jaw_pose",
        "leye_pose",
        "reye_pose",
    ]
    missing = [key for key in required if key not in params]
    if missing:
        raise KeyError(f"Missing SMPL-X keys: {missing}")

    return {
        "transl": torch.tensor(params["transl"], dtype=torch.float32).unsqueeze(0),
        "betas": torch.tensor(params["betas"], dtype=torch.float32).unsqueeze(0),
        "expression": torch.tensor(params["expression"], dtype=torch.float32).unsqueeze(0),
        "global_orient": torch.tensor(rotmat_to_axis_angle(params["global_orient"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        "body_pose": torch.tensor(rotmat_to_axis_angle(params["body_pose"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        "left_hand_pose": torch.tensor(rotmat_to_axis_angle(params["left_hand_pose"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        "right_hand_pose": torch.tensor(rotmat_to_axis_angle(params["right_hand_pose"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        "jaw_pose": torch.tensor(rotmat_to_axis_angle(params["jaw_pose"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        "leye_pose": torch.tensor(rotmat_to_axis_angle(params["leye_pose"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
        "reye_pose": torch.tensor(rotmat_to_axis_angle(params["reye_pose"]), dtype=torch.float32).unsqueeze(0).reshape(1, -1),
    }


# ---------------------------------------------------------------------------
# OUTPUT WRITERS
# ---------------------------------------------------------------------------

def color_to_uint8(color):
    """Convert RGB color from 0-1 or 0-255 range to uint8 list."""
    if not isinstance(color, list) or len(color) != 3:
        return [180, 180, 180]
    if all(c <= 1.0 for c in color):
        color = [int(c * 255) for c in color]
    else:
        color = [int(c) for c in color]
    return [max(0, min(255, c)) for c in color]


def assign_vertex_colors(num_vertices, vertex_segmentation, part_colors):
    """Assign per-vertex colors from segmentation labels."""
    vertex_colors = np.full((num_vertices, 3), [180, 180, 180], dtype=np.uint8)

    for part_name, vertex_indices in vertex_segmentation.items():
        if part_name not in part_colors:
            continue
        color = color_to_uint8(part_colors[part_name])
        valid_indices = [idx for idx in vertex_indices if 0 <= idx < num_vertices]
        if valid_indices:
            vertex_colors[valid_indices] = color

    return vertex_colors


def write_ply(path, vertices, colors, faces=None):
    """Write colored PLY point cloud or mesh."""
    faces = np.asarray(faces, dtype=np.int32) if faces is not None and WRITE_FACES else None

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        if faces is not None:
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")

        for vertex, color in zip(vertices, colors):
            f.write(
                f"{vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} "
                f"{color[0]} {color[1]} {color[2]}\n"
            )

        if faces is not None:
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def write_obj(path, vertices, colors, faces=None):
    """Write colored OBJ point cloud or mesh."""
    faces = np.asarray(faces, dtype=np.int32) if faces is not None and WRITE_FACES else None

    with open(path, "w") as f:
        f.write(f"# CHI3D SMPL-X output: {path.stem}\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        for vertex, color in zip(vertices, colors):
            r, g, b = color[0] / 255.0, color[1] / 255.0, color[2] / 255.0
            f.write(
                f"v {vertex[0]:.6f} {vertex[1]:.6f} {vertex[2]:.6f} "
                f"{r:.6f} {g:.6f} {b:.6f}\n"
            )

        if faces is not None:
            f.write("\n")
            for face in faces:
                f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")


def make_output_name(json_file, person_idx, frame_idx):
    """Create stable output name from subject, action, person, and frame."""
    if json_file.parent.name == "smplx":
        subject_name = json_file.parent.parent.name
    else:
        subject_name = json_file.parent.name
    action_name = json_file.stem.replace(" ", "_").replace("-", "_")
    return f"{subject_name}_{action_name}_person{person_idx}_frame{frame_idx}"


def generate_one_output(json_file, person_idx, frame_idx, smplx_model, vertex_segmentation, part_colors):
    """Generate one colored point cloud from one JSON/person/frame."""
    output_name = make_output_name(json_file, person_idx, frame_idx)
    ply_path, obj_path = output_paths(output_name)

    if (not WRITE_PLY or ply_path.exists()) and (not WRITE_OBJ or obj_path.exists()):
        return "skipped"

    data = load_json(json_file)
    params = extract_params(data, person_idx, frame_idx)
    tensor_params = make_tensor_params(params)

    with torch.no_grad():
        smplx_output = smplx_model(**tensor_params, return_verts=True)

    vertices = smplx_output.vertices[0].cpu().numpy()
    faces = smplx_model.faces.astype(np.int32)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"Face index out of range for {output_name}")

    colors = assign_vertex_colors(len(vertices), vertex_segmentation, part_colors)

    if WRITE_PLY and not ply_path.exists():
        write_ply(ply_path, vertices, colors, faces)
    if WRITE_OBJ and not obj_path.exists():
        write_obj(obj_path, vertices, colors, faces)

    return "written"


# ---------------------------------------------------------------------------
# BATCH DRIVER
# ---------------------------------------------------------------------------

def process_all_json_files():
    """Process CHI3D SMPL-X JSON files into colored point clouds."""
    print("CHI3D SMPL-X point cloud extractor")
    print(f"Train JSON root: {resolve_path(TRAIN_JSON_ROOT)}")
    print(f"Output folder: {resolve_path(OUTPUT_DIR)}")
    print(f"Write faces: {WRITE_FACES}")

    vertex_segmentation, part_colors = load_segmentation_and_colors()
    smplx_model = load_smplx_model()
    json_files = find_smplx_json_files(TRAIN_JSON_ROOT)
    print(f"Found JSON files: {len(json_files)}")

    written = 0
    skipped = 0
    failed = 0

    for json_file in json_files:
        try:
            data = load_json(json_file)
            num_people = get_num_people(data)
            frame_indices = select_frame_indices(data)

            if num_people == 0 or not frame_indices:
                print(f"[skip] {json_file.name}: no valid people/frames")
                skipped += 1
                continue

            for person_idx in range(num_people):
                for frame_idx in frame_indices:
                    status = generate_one_output(
                        json_file,
                        person_idx,
                        frame_idx,
                        smplx_model,
                        vertex_segmentation,
                        part_colors,
                    )
                    if status == "written":
                        written += 1
                    else:
                        skipped += 1

            print(f"[done] {json_file.relative_to(resolve_path(TRAIN_JSON_ROOT))}")

        except Exception as exc:
            failed += 1
            print(f"[failed] {json_file}: {exc}")

    print("Completed")
    print(f"Written: {written}")
    print(f"Skipped existing/empty: {skipped}")
    print(f"Failed: {failed}")


def main():
    """Run CHI3D SMPL-X extraction."""
    process_all_json_files()


if __name__ == "__main__":
    main()
