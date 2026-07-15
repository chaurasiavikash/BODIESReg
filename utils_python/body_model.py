# BODIESReg: 3D human scan registration using SMPL-family body models.
# Author: Vikash Chaurasia
# See LICENSE for distribution terms.

"""SMPL-family model loading and differentiable mesh generation."""

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn

from utils_python.lbs import linear_blend_skinning


_MODEL_FROM_POSE_FEATURES = {
    69: "smpl",
    153: "smplh",
    162: "smplx",
}


@dataclass(frozen=True)
class BodyOutput:
    """BodyModel result used by registration and output pipelines."""

    v: torch.Tensor
    f: torch.Tensor
    Jtr: torch.Tensor
    full_pose: torch.Tensor


def resolve_body_model_file(support_dir, model_name, subject_gender):
    """Return unique body-model file for requested family and gender."""
    model_name = model_name.lower()
    subject_gender = subject_gender.lower()
    model_root = Path(support_dir) / "body_models" / model_name

    def model_files(directory):
        if not directory.is_dir():
            return []
        return [
            path
            for path in directory.iterdir()
            if not path.name.startswith(".") and path.suffix.lower() in {".npz", ".pkl"}
        ]

    def matches_gender(path):
        name = path.name.lower()
        if subject_gender == "female":
            return "female" in name or "_f_" in name or name.startswith("basicmodel_f_")
        if subject_gender == "male":
            return (
                ("male" in name and "female" not in name)
                or "_m_" in name
                or name.startswith("basicmodel_m_")
            )
        if subject_gender == "neutral":
            return "neutral" in name
        return subject_gender in name

    matches = []
    searched = [
        model_root / subject_gender,
        model_root / "models" / subject_gender,
        model_root,
    ]

    for directory in searched[:2]:
        matches.extend(model_files(directory))

    flat_matches = [path for path in model_files(model_root) if matches_gender(path)]
    if model_name == "smplx":
        flat_matches = [path for path in flat_matches if path.suffix.lower() == ".npz"]
    matches.extend(flat_matches)
    matches = sorted(set(matches))

    if not matches:
        searched_paths = "\n  ".join(path.as_posix() for path in searched)
        raise FileNotFoundError(
            f"No .npz/.pkl body model found for {model_name}/{subject_gender}. "
            f"Searched:\n  {searched_paths}"
        )
    if len(matches) != 1:
        found = "\n  ".join(path.as_posix() for path in matches)
        raise ValueError(
            f"Expected exactly one body model file for {model_name}/{subject_gender}, "
            f"found {len(matches)}:\n  {found}"
        )
    return matches[0].as_posix()


def _restore_legacy_numpy_names():
    """Provide aliases required while unpickling older SMPL releases."""
    legacy_names = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in legacy_names.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def _array(value):
    """Convert dense, sparse, or Chumpy-backed model values to NumPy."""
    if hasattr(value, "r"):
        value = value.r
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.array(value, copy=True)


def _load_model_data(model_path):
    path = Path(model_path)
    if path.suffix.lower() == ".npz":
        with np.load(path, encoding="latin1", allow_pickle=True) as archive:
            return {name: archive[name] for name in archive.files}
    if path.suffix.lower() == ".pkl":
        _restore_legacy_numpy_names()
        with path.open("rb") as handle:
            try:
                return pickle.load(handle, encoding="latin1")
            except ModuleNotFoundError as error:
                if error.name == "chumpy":
                    raise ModuleNotFoundError(
                        "Loading this SMPL .pkl model requires chumpy. Install it with: "
                        "python -m pip install --no-build-isolation chumpy==0.70"
                    ) from error
                raise
    raise ValueError(f"Body model must use .npz or .pkl format: {path}")


class BodyModel(nn.Module):
    """Generate SMPL, SMPL-H, or SMPL-X vertices and joints."""

    def __init__(
        self,
        bm_fname,
        num_betas=10,
        num_dmpls=None,
        dmpl_fname=None,
        dtype=torch.float32,
    ):
        super().__init__()
        self.dtype = dtype
        model_data = _load_model_data(bm_fname)

        pose_directions = _array(model_data["posedirs"])
        pose_feature_count = pose_directions.shape[-1] // 3
        try:
            self.model_type = _MODEL_FROM_POSE_FEATURES[pose_feature_count]
        except KeyError as error:
            raise ValueError(
                "Unsupported body model. Expected SMPL, SMPL-H, or SMPL-X "
                f"pose directions, got {pose_directions.shape}."
            ) from error

        template = _array(model_data["v_template"])
        faces = _array(model_data["f"]).astype(np.int32)
        all_shape_directions = _array(model_data["shapedirs"])
        available_betas = all_shape_directions.shape[-1]
        requested_betas = available_betas if num_betas < 1 else num_betas
        self.num_betas = min(requested_betas, available_betas)

        self.register_buffer(
            "init_v_template",
            torch.as_tensor(template[None], dtype=dtype),
            persistent=False,
        )
        self.register_buffer(
            "f", torch.as_tensor(faces, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "shapedirs",
            torch.as_tensor(
                all_shape_directions[..., :self.num_betas], dtype=dtype
            ),
            persistent=False,
        )
        self.register_buffer(
            "posedirs",
            torch.as_tensor(
                pose_directions.reshape(template.shape[0] * 3, -1).T,
                dtype=dtype,
            ),
            persistent=False,
        )
        self.register_buffer(
            "J_regressor",
            torch.as_tensor(_array(model_data["J_regressor"]), dtype=dtype),
            persistent=False,
        )
        self.register_buffer(
            "kintree_table",
            torch.as_tensor(
                _array(model_data["kintree_table"]).astype(np.int32),
                dtype=torch.int32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "weights",
            torch.as_tensor(_array(model_data["weights"]), dtype=dtype),
            persistent=False,
        )

        self.num_dmpls = None
        self.use_dmpl = num_dmpls is not None
        if self.use_dmpl:
            if self.model_type == "smplx":
                raise NotImplementedError("DMPLs are supported only for SMPL and SMPL-H.")
            if dmpl_fname is None:
                raise ValueError("dmpl_fname is required when num_dmpls is provided.")
            with np.load(dmpl_fname, allow_pickle=True) as dmpl_data:
                all_dmpl_directions = _array(dmpl_data["eigvec"])
            self.num_dmpls = min(num_dmpls, all_dmpl_directions.shape[-1])
            self.register_buffer(
                "dmpldirs",
                torch.as_tensor(
                    all_dmpl_directions[..., :self.num_dmpls], dtype=dtype
                ),
                persistent=False,
            )

        self.register_buffer(
            "init_trans", torch.zeros(1, 3, dtype=dtype), persistent=False
        )
        self.register_buffer(
            "init_root_orient", torch.zeros(1, 3, dtype=dtype), persistent=False
        )
        self.register_buffer(
            "init_pose_body", torch.zeros(1, 63, dtype=dtype), persistent=False
        )
        hand_size = 6 if self.model_type == "smpl" else 90
        self.register_buffer(
            "init_pose_hand", torch.zeros(1, hand_size, dtype=dtype), persistent=False
        )
        if self.model_type == "smplx":
            self.register_buffer(
                "init_pose_jaw", torch.zeros(1, 3, dtype=dtype), persistent=False
            )
            self.register_buffer(
                "init_pose_eye", torch.zeros(1, 6, dtype=dtype), persistent=False
            )
        self.register_buffer(
            "init_betas",
            torch.zeros(1, self.num_betas, dtype=dtype),
            persistent=False,
        )
        if self.use_dmpl:
            self.register_buffer(
                "init_dmpls",
                torch.zeros(1, self.num_dmpls, dtype=dtype),
                persistent=False,
            )

    @staticmethod
    def _batch_size(*values):
        for value in values:
            if value is not None:
                return value.shape[0]
        return 1

    def forward(
        self,
        root_orient=None,
        pose_body=None,
        pose_hand=None,
        pose_jaw=None,
        pose_eye=None,
        betas=None,
        trans=None,
        dmpls=None,
    ):
        batch_size = self._batch_size(
            root_orient,
            pose_body,
            pose_hand,
            pose_jaw,
            pose_eye,
            betas,
            trans,
            dmpls,
        )
        root_orient = (
            self.init_root_orient.expand(batch_size, -1)
            if root_orient is None
            else root_orient
        )
        pose_body = (
            self.init_pose_body.expand(batch_size, -1)
            if pose_body is None
            else pose_body
        )
        pose_hand = (
            self.init_pose_hand.expand(batch_size, -1)
            if pose_hand is None
            else pose_hand
        )
        betas = self.init_betas.expand(batch_size, -1) if betas is None else betas
        trans = self.init_trans.expand(batch_size, -1) if trans is None else trans

        if self.model_type == "smplx":
            pose_jaw = (
                self.init_pose_jaw.expand(batch_size, -1)
                if pose_jaw is None
                else pose_jaw
            )
            pose_eye = (
                self.init_pose_eye.expand(batch_size, -1)
                if pose_eye is None
                else pose_eye
            )
            full_pose = torch.cat(
                (root_orient, pose_body, pose_jaw, pose_eye, pose_hand), dim=-1
            )
        else:
            full_pose = torch.cat((root_orient, pose_body, pose_hand), dim=-1)

        shape_coefficients = betas
        shape_directions = self.shapedirs
        if self.use_dmpl:
            dmpls = self.init_dmpls.expand(batch_size, -1) if dmpls is None else dmpls
            shape_coefficients = torch.cat((betas, dmpls), dim=-1)
            shape_directions = torch.cat((self.shapedirs, self.dmpldirs), dim=-1)

        vertices, joints = linear_blend_skinning(
            shape_coefficients,
            full_pose,
            self.init_v_template.expand(batch_size, -1, -1),
            shape_directions,
            self.posedirs,
            self.J_regressor,
            self.kintree_table[0].long(),
            self.weights,
        )
        translated_vertices = vertices + trans.unsqueeze(1)
        translated_joints = joints + trans.unsqueeze(1)
        return BodyOutput(
            v=translated_vertices,
            f=self.f,
            Jtr=translated_joints,
            full_pose=full_pose,
        )
