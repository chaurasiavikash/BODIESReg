# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Repose one registered subject using pose parameters from another registration.

Edit USER CONFIGURATION, then run:
    python extra/repose.py

The source subject keeps its shape parameters. Pose parameters are copied from
the pose donor. Outputs are saved in both SMPL frame and source original frame.
"""

from pathlib import Path
import copy
import sys

import numpy as np
import open3d as o3d
import torch


project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils_python.utils_config import Config
from utils_python.utils_io import save_vertices_numpy
from utils_python.utils_mesh import c2c, make_o3d_triangle_mesh
from utils_python.utils_model import load_body_model, load_body_parameters_pt
from utils_python.utils_runtime import comp_device
from utils_python.utils_transform import apply_inverse_transformation, load_transformation_json
from utils_python.utils_visualization import visualize_point_cloud


# ---------------------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------------------

MODEL_NAME = "smplh"          # "smpl", "smplh", or "smplx"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
GENDER = "neutral"
VERBOSE = True
# Source keeps shape. Pose donor provides pose.
SOURCE_OBJ_FILE_NAME = "colored_data.obj"
POSE_DONOR_OBJ_FILE_NAME = "colorless_data.obj"

# Leave None to infer result folder from file name without extension.
SOURCE_RESULT_NAME = None
POSE_DONOR_RESULT_NAME = None

# Pose keys copied from pose donor to source.
# Remove "trans" if only joint rotations should be copied.
POSE_KEYS_TO_COPY = ["root_orient", "pose_body", "pose_hand", "trans"]

# Output names inside source result folder.
OUTPUT_PREFIX = "reposed"


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def result_name(obj_file_name, override=None):
    """Return result folder name."""
    return override or Path(obj_file_name).stem


def result_dir(output_dir, obj_file_name, override=None):
    """Return result directory for one registration."""
    return Path(output_dir) / result_name(obj_file_name, override)


def make_config(obj_file_name):
    """Create normal BODIESReg Config for a registered scan."""
    return Config(
        obj_file_name=obj_file_name,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME,
    )


def load_optional_transformation(path):
    """Load transformation JSON when present, otherwise return False."""
    if path.exists():
        return load_transformation_json(path)
    return False


def copy_pose_parameters(source_params, donor_params, keys_to_copy):
    """
    Copy pose parameters from donor into source parameter dictionary.
    """
    reposed_params = copy.deepcopy(source_params)
    copied = []
    skipped = []

    for key in keys_to_copy:
        if key in source_params and key in donor_params:
            reposed_params[key] = donor_params[key].detach().clone()
            copied.append(key)
        else:
            skipped.append(key)

    print(f"Copied pose keys: {copied}")
    if skipped:
        print(f"Skipped missing keys: {skipped}")

    return reposed_params


def save_mesh_obj(vertices, faces, output_path):
    """Save vertices and faces as OBJ with Open3D."""
    mesh = make_o3d_triangle_mesh(vertices, faces)
    o3d.io.write_triangle_mesh(str(output_path), mesh)
    print(f"Mesh saved to {output_path}")


def print_required_paths(paths):
    """Print input paths for quick user inspection."""
    print("Required files:")
    for label, path in paths.items():
        print(f"  {label}: {path}")


def require_file(path, label):
    """Fail early with clear missing-file message."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    """Create reposed source subject."""
    source_config = make_config(SOURCE_OBJ_FILE_NAME)

    source_dir = result_dir(OUTPUT_DIR, SOURCE_OBJ_FILE_NAME, SOURCE_RESULT_NAME)
    donor_dir = result_dir(OUTPUT_DIR, POSE_DONOR_OBJ_FILE_NAME, POSE_DONOR_RESULT_NAME)

    paths = {
        "source parameters": source_dir / "parameters.pt",
        "donor parameters": donor_dir / "parameters.pt",
        "source transformation": source_dir / "transformation.json",
    }
    print_required_paths(paths)
    for label, path in paths.items():
        require_file(path, label)

    source_transform_ui_path = source_dir / "transformation_UI.json"
    source_original_vertices_path = source_dir / "transformed_smpl_vertices.npy"

    print("################################")
    print("Loading body model and parameters")
    print("################################")
    bm, faces = load_body_model(source_config)
    source_params = load_body_parameters_pt(paths["source parameters"], comp_device)
    donor_params = load_body_parameters_pt(paths["donor parameters"], comp_device)

    print("################################")
    print("Copying pose from donor to source")
    print("################################")
    reposed_params = copy_pose_parameters(
        source_params,
        donor_params,
        POSE_KEYS_TO_COPY,
    )

    print("################################")
    print("Generating reposed SMPL vertices")
    print("################################")
    body_output = bm(**reposed_params)
    reposed_smpl_vertices = c2c(body_output.v[0])

    source_transform = load_transformation_json(paths["source transformation"])
    source_transform_ui = load_optional_transformation(source_transform_ui_path)

    print("################################")
    print("Mapping reposed source back to source original frame")
    print("################################")
    reposed_original_vertices = apply_inverse_transformation(
        reposed_smpl_vertices,
        source_transform,
        source_transform_ui,
    )

  


    output_dir = source_dir / f"{OUTPUT_PREFIX}_to_{result_name(POSE_DONOR_OBJ_FILE_NAME, POSE_DONOR_RESULT_NAME)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    params_path = output_dir / "parameters.pt"
    smpl_vertices_path = output_dir / "smpl_vertices.npy"
    original_vertices_path = output_dir / "transformed_smpl_vertices.npy"
    smpl_obj_path = output_dir / "smpl_vertices.obj"
    original_obj_path = output_dir / "transformed_smpl_vertices.obj"
    comparison_path = output_dir / "before_after_repose_original_frame.png"


     

    if source_original_vertices_path.exists():
        source_original_vertices = np.load(source_original_vertices_path)
        # Optional translation adjustment after repose.
        # Reposing can move the body in the original frame, so choose the anchor
        # that should stay fixed for the specific use case. For example, align
        # min z when feet/ground contact should match, max z when head height
        # should match, or centroid when overall body position should match.
        # The vertex-0 anchor below is only a template. Replace it with the
        # anchor rule that makes sense for the subject and pose.
        # adjusted_centroid = source_original_vertices[0] - reposed_original_vertices[0]
        # reposed_original_vertices = reposed_original_vertices + adjusted_centroid
        
        print("################################")
        print("Saving reposed outputs")
        print("################################")
        torch.save(reposed_params, params_path)
        print(f"Parameters saved to {params_path}")
        save_vertices_numpy(reposed_smpl_vertices, str(smpl_vertices_path))
        save_vertices_numpy(reposed_original_vertices, str(original_vertices_path))
        save_mesh_obj(reposed_smpl_vertices, faces, smpl_obj_path)
        save_mesh_obj(reposed_original_vertices, faces, original_obj_path)

        visualize_point_cloud(
            source_original_vertices,
            reposed_original_vertices,
            verbose=VERBOSE,
            output_path=str(comparison_path),
        )
        print(f"Before/after visualization saved to {comparison_path}")
    else:
        print(f"Source original-frame vertices not found, skipping visualization: {source_original_vertices_path}")

    print("Repose completed successfully")


if __name__ == "__main__":
    main()
