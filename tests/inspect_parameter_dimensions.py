"""Inspect saved body-parameter and model-space dimensions.

Run from the repository root:

    python tests/inspect_parameter_dimensions.py

This is a diagnostic script, not a pytest test. It prints the dimensions stored
in a saved ``parameters.pt`` file and, when local model files are available, the
available shape, pose, hand, and DMPL dimensions for each SMPL-family model.
"""

from pathlib import Path
import sys

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_python.body_model import BodyModel, resolve_body_model_file


DEFAULT_PARAMETERS = PROJECT_ROOT / "results" / "colored_data" / "parameters.pt"
SUPPORT_DIR = PROJECT_ROOT / "support_data"
MODEL_FAMILIES = ("smpl", "smplh", "smplx")
GENDERS = ("neutral", "female", "male")


def _shape_text(value):
    if torch.is_tensor(value):
        shape = tuple(value.shape)
        count = int(value.numel())
        return shape, count
    if isinstance(value, np.ndarray):
        shape = value.shape
        count = int(value.size)
        return shape, count
    return type(value).__name__, None


def print_saved_parameter_dimensions(parameter_path=DEFAULT_PARAMETERS):
    """Print dimensions actually saved by one registration result."""
    print("Saved parameter file")
    print(f"  path: {parameter_path}")
    if not parameter_path.exists():
        print("  missing")
        return

    try:
        parameters = torch.load(parameter_path, map_location="cpu", weights_only=True)
    except TypeError:
        parameters = torch.load(parameter_path, map_location="cpu")
    for key in sorted(parameters):
        shape, count = _shape_text(parameters[key])
        print(f"  {key:12s} shape={shape} values={count}")


def _first_existing_model(model_name):
    for gender in GENDERS:
        try:
            return gender, resolve_body_model_file(SUPPORT_DIR, model_name, gender)
        except (FileNotFoundError, ValueError):
            continue
    return None, None


def _dmpl_file_for_gender(gender):
    if gender is None:
        return None
    path = SUPPORT_DIR / "body_models" / "dmpls" / gender / "model.npz"
    return path if path.exists() else None


def _dmpl_direction_count(dmpl_path):
    with np.load(dmpl_path, allow_pickle=True) as archive:
        if "eigvec" not in archive:
            return None
        return int(archive["eigvec"].shape[-1])


def print_model_dimensions():
    """Print dimensions supported by local SMPL-family model files."""
    print("\nLocal model files")
    for model_name in MODEL_FAMILIES:
        gender, model_path = _first_existing_model(model_name)
        if model_path is None:
            print(f"  {model_name}: missing model file")
            continue

        print(f"  {model_name} ({gender})")
        print(f"    model file: {model_path}")
        try:
            full_shape_model = BodyModel(model_path, num_betas=0)
            pipeline_model = BodyModel(model_path, num_betas=16)
        except Exception as exc:
            print(f"    could not load model: {exc}")
            continue

        print(f"    available betas: {full_shape_model.num_betas}")
        print(f"    pipeline betas: {pipeline_model.num_betas}")
        print(f"    root_orient: {tuple(pipeline_model.init_root_orient.shape)}")
        print(f"    pose_body:   {tuple(pipeline_model.init_pose_body.shape)}")
        print(f"    pose_hand:   {tuple(pipeline_model.init_pose_hand.shape)}")
        print(f"    full_pose:   {tuple(pipeline_model().full_pose.shape)}")

        dmpl_path = _dmpl_file_for_gender(gender)
        if pipeline_model.model_type not in {"smpl", "smplh"}:
            print("    dmpls:       not supported for this model family")
            continue
        if dmpl_path is None:
            print("    dmpls:       missing")
            continue

        available_dmpls = _dmpl_direction_count(dmpl_path)
        dmpl_count = min(8, available_dmpls) if available_dmpls is not None else 8
        dmpl_model = BodyModel(model_path, num_betas=16, num_dmpls=dmpl_count, dmpl_fname=dmpl_path)
        print(f"    available dmpls: {available_dmpls}")
        print(f"    example dmpls:   {tuple(dmpl_model.init_dmpls.shape)}")


def main():
    print_saved_parameter_dimensions()
    print_model_dimensions()


if __name__ == "__main__":
    main()
