# BODIESReg: 3D human scan registration using SMPL-family body models.
# Author: Vikash Chaurasia
# See LICENSE for distribution terms.

"""VPoser-guided body-pose fitting for detected or edited landmarks."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_ADAM_STEPS = 20
_ADAM_LEARNING_RATE = 0.01
_LBFGS_STEPS = 300
_LBFGS_LEARNING_RATE = 1.0
_LBFGS_HISTORY_SIZE = 100
_DATA_WEIGHT = 20.0
_LATENT_WEIGHT = 0.001


def _rotation_6d_to_matrix(values):
    """Convert two predicted basis vectors into proper rotation matrices."""
    two_columns = values.reshape(-1, 3, 2)
    first = F.normalize(two_columns[..., 0], dim=1)
    second_raw = two_columns[..., 1]
    projection = torch.sum(first * second_raw, dim=1, keepdim=True)
    second = F.normalize(second_raw - projection * first, dim=1)
    third = torch.cross(first, second, dim=1)
    return torch.stack((first, second, third), dim=-1)


def _near_pi_axis(rotation):
    """Recover stable rotation axis when skew terms vanish near pi."""
    diagonal = torch.diagonal(rotation)
    axis_magnitudes = torch.sqrt(torch.clamp((diagonal + 1.0) * 0.5, min=0.0))
    largest = int(torch.argmax(axis_magnitudes.detach()).item())
    epsilon = torch.finfo(rotation.dtype).eps

    if largest == 0:
        x_axis = axis_magnitudes[0]
        denominator = torch.clamp(4.0 * x_axis, min=epsilon)
        y_axis = (rotation[0, 1] + rotation[1, 0]) / denominator
        z_axis = (rotation[0, 2] + rotation[2, 0]) / denominator
    elif largest == 1:
        y_axis = axis_magnitudes[1]
        denominator = torch.clamp(4.0 * y_axis, min=epsilon)
        x_axis = (rotation[0, 1] + rotation[1, 0]) / denominator
        z_axis = (rotation[1, 2] + rotation[2, 1]) / denominator
    else:
        z_axis = axis_magnitudes[2]
        denominator = torch.clamp(4.0 * z_axis, min=epsilon)
        x_axis = (rotation[0, 2] + rotation[2, 0]) / denominator
        y_axis = (rotation[1, 2] + rotation[2, 1]) / denominator

    return F.normalize(torch.stack((x_axis, y_axis, z_axis)), dim=0)


def _rotation_matrix_to_axis_angle(matrices):
    """Convert batched 3 by 3 rotation matrices to axis-angle vectors."""
    original_shape = matrices.shape[:-2]
    rotations = matrices.reshape(-1, 3, 3)
    skew_vectors = torch.stack(
        (
            rotations[:, 2, 1] - rotations[:, 1, 2],
            rotations[:, 0, 2] - rotations[:, 2, 0],
            rotations[:, 1, 0] - rotations[:, 0, 1],
        ),
        dim=-1,
    )
    sine = 0.5 * torch.linalg.vector_norm(skew_vectors, dim=-1)
    cosine = 0.5 * (
        torch.diagonal(rotations, dim1=-2, dim2=-1).sum(dim=-1) - 1.0
    )
    cosine = torch.clamp(cosine, min=-1.0, max=1.0)
    angles = torch.atan2(sine, cosine)

    epsilon = torch.finfo(rotations.dtype).eps
    regular_scale = angles / torch.clamp(2.0 * sine, min=epsilon)
    regular_result = skew_vectors * regular_scale.unsqueeze(-1)
    small_result = 0.5 * skew_vectors
    result = torch.where(
        (angles < 1e-7).unsqueeze(-1), small_result, regular_result
    )

    near_pi_results = torch.stack(
        [
            _near_pi_axis(rotation) * angle
            for rotation, angle in zip(rotations, angles)
        ],
        dim=0,
    )
    result = torch.where(
        (angles > math.pi - 1e-4).unsqueeze(-1), near_pi_results, result
    )
    return result.reshape(*original_shape, 3)


class _VPoserPrior(nn.Module):
    """Inference-only network matching official VPoser checkpoint tensors."""

    def __init__(self, hidden_size, latent_size):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(63)
        self.encoder_input = nn.Linear(63, hidden_size)
        self.hidden_norm = nn.BatchNorm1d(hidden_size)
        self.encoder_hidden = nn.Linear(hidden_size, hidden_size)
        self.encoder_output = nn.Linear(hidden_size, hidden_size)
        self.latent_mean = nn.Linear(hidden_size, latent_size)
        self.latent_log_variance = nn.Linear(hidden_size, latent_size)

        self.decoder_input = nn.Linear(latent_size, hidden_size)
        self.decoder_hidden = nn.Linear(hidden_size, hidden_size)
        self.decoder_output = nn.Linear(hidden_size, 21 * 6)
        self.dropout = nn.Dropout(0.1)

    def encode_mean(self, pose_body):
        encoded = pose_body.reshape(pose_body.shape[0], 63)
        encoded = self.input_norm(encoded)
        encoded = F.leaky_relu(self.encoder_input(encoded))
        encoded = self.hidden_norm(encoded)
        encoded = self.dropout(encoded)
        encoded = self.encoder_hidden(encoded)
        encoded = self.encoder_output(encoded)
        return self.latent_mean(encoded)

    def decode(self, latent_pose):
        decoded = F.leaky_relu(self.decoder_input(latent_pose))
        decoded = self.dropout(decoded)
        decoded = F.leaky_relu(self.decoder_hidden(decoded))
        rotation_values = self.decoder_output(decoded)
        rotation_matrices = _rotation_6d_to_matrix(rotation_values)
        return _rotation_matrix_to_axis_angle(rotation_matrices).reshape(
            latent_pose.shape[0], 63
        )


_CHECKPOINT_LAYER_MAP = {
    "encoder_net.1": "input_norm",
    "encoder_net.2": "encoder_input",
    "encoder_net.4": "hidden_norm",
    "encoder_net.6": "encoder_hidden",
    "encoder_net.7": "encoder_output",
    "encoder_net.8.mu": "latent_mean",
    "encoder_net.8.logvar": "latent_log_variance",
    "decoder_net.0": "decoder_input",
    "decoder_net.3": "decoder_hidden",
    "decoder_net.5": "decoder_output",
}

VPOSER_CHECKPOINT_FILENAME = "V02_05_epoch=08_val_loss=0.03.ckpt"


def _read_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_vposer_checkpoint(vposer_directory, device):
    """Load the recommended VPoser checkpoint for inference."""
    checkpoint_path = (
        Path(vposer_directory) / "snapshots" / VPOSER_CHECKPOINT_FILENAME
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing recommended VPoser checkpoint: {checkpoint_path}. "
            "Place the downloaded checkpoint at this exact path."
        )

    payload = _read_checkpoint(checkpoint_path)
    source_state = payload.get("state_dict", payload)
    vposer_state = {
        key.removeprefix("vp_model."): value
        for key, value in source_state.items()
        if key.startswith("vp_model.")
    }
    if not vposer_state:
        raise ValueError(f"Checkpoint contains no vp_model weights: {checkpoint_path}")

    try:
        hidden_size = vposer_state["encoder_net.2.weight"].shape[0]
        latent_size = vposer_state["encoder_net.8.mu.weight"].shape[0]
    except KeyError as error:
        raise ValueError(f"Checkpoint is missing required VPoser tensor: {error}") from error

    model = _VPoserPrior(hidden_size=hidden_size, latent_size=latent_size)
    mapped_state = {}
    unmapped_keys = []
    for source_key, value in vposer_state.items():
        matched = False
        for source_prefix, target_prefix in _CHECKPOINT_LAYER_MAP.items():
            if source_key == source_prefix or source_key.startswith(source_prefix + "."):
                suffix = source_key[len(source_prefix):]
                mapped_state[target_prefix + suffix] = value
                matched = True
                break
        if not matched:
            unmapped_keys.append(source_key)
    if unmapped_keys:
        raise ValueError(
            "Unsupported VPoser checkpoint tensors: " + ", ".join(unmapped_keys)
        )

    model.load_state_dict(mapped_state, strict=True)
    model.requires_grad_(False)
    return model.eval().to(device)


def _finite_or_raise(name, tensor):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"Non-finite values detected in {name}.")


def estimate_pose_and_update_body_params(
    landmarks,
    body_params,
    body_model,
    vposer_directory,
    device,
):
    """Fit body pose, root orientation, and translation to target landmarks."""
    device = torch.device(device)
    landmark_indices = list(landmarks["indices"])
    if not landmark_indices:
        raise ValueError("At least one landmark index is required for pose fitting.")
    missing = [index for index in landmark_indices if index not in landmarks["points"]]
    if missing:
        raise ValueError(f"Missing target points for landmark indices: {missing}")

    reference = body_params["pose_body"]
    dtype = reference.dtype
    target_points_array = np.asarray(
        [landmarks["points"][index] for index in landmark_indices],
        dtype=np.float32,
    )
    target_points = torch.as_tensor(target_points_array, dtype=dtype, device=device).unsqueeze(0)
    joint_indices = torch.as_tensor(landmark_indices, dtype=torch.long, device=device)

    prior = _load_vposer_checkpoint(vposer_directory, device)
    initial_pose = body_params["pose_body"].detach().to(device=device, dtype=dtype)
    with torch.no_grad():
        initial_latent = prior.encode_mean(initial_pose)

    latent_pose = nn.Parameter(initial_latent.clone())
    root_orient = nn.Parameter(body_params["root_orient"].detach().clone().to(device))
    translation = nn.Parameter(body_params["trans"].detach().clone().to(device))
    optimized_values = (latent_pose, root_orient, translation)

    fixed_params = {
        key: value.detach().clone().to(device) if torch.is_tensor(value) else value
        for key, value in body_params.items()
    }

    def objective(backward):
        decoded_pose = prior.decode(latent_pose)
        candidate_params = dict(fixed_params)
        candidate_params["pose_body"] = decoded_pose
        candidate_params["root_orient"] = root_orient
        candidate_params["trans"] = translation
        source_joints = body_model(**candidate_params).Jtr.index_select(1, joint_indices)
        data_loss = torch.sum((source_joints - target_points) ** 2)
        latent_loss = torch.sum(latent_pose ** 2)
        total_loss = _DATA_WEIGHT * data_loss + _LATENT_WEIGHT * latent_loss
        _finite_or_raise("pose-fitting loss", total_loss)
        if backward:
            total_loss.backward()
        return total_loss, data_loss, latent_loss

    adam = torch.optim.Adam(optimized_values, lr=_ADAM_LEARNING_RATE)
    for step in range(1, _ADAM_STEPS + 1):
        adam.zero_grad(set_to_none=True)
        total_loss, data_loss, latent_loss = objective(backward=True)
        adam.step()
        for name, value in zip(("latent pose", "root orientation", "translation"), optimized_values):
            _finite_or_raise(name, value)
        if step in (1, _ADAM_STEPS):
            print(
                f"Adam {step}/{_ADAM_STEPS}: total={total_loss.item():.6f}, "
                f"data={data_loss.item():.6f}, latent={latent_loss.item():.6f}"
            )

    lbfgs = torch.optim.LBFGS(
        optimized_values,
        lr=_LBFGS_LEARNING_RATE,
        max_iter=1,
        history_size=_LBFGS_HISTORY_SIZE,
        line_search_fn="strong_wolfe",
    )

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        total_loss, _, _ = objective(backward=True)
        return total_loss

    for step in range(1, _LBFGS_STEPS + 1):
        lbfgs.step(closure)
        for name, value in zip(("latent pose", "root orientation", "translation"), optimized_values):
            _finite_or_raise(name, value)
        if step in (1, 50, 100, 150, _LBFGS_STEPS):
            with torch.no_grad():
                total_loss, data_loss, latent_loss = objective(backward=False)
            print(
                f"LBFGS {step}/{_LBFGS_STEPS}: total={total_loss.item():.6f}, "
                f"data={data_loss.item():.6f}, latent={latent_loss.item():.6f}"
            )

    with torch.no_grad():
        final_pose = prior.decode(latent_pose).detach()
    result = {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in body_params.items()
    }
    result["pose_body"] = final_pose
    result["root_orient"] = root_orient.detach().clone()
    result["trans"] = translation.detach().clone()
    return result
