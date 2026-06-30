# BODIESReg: 3D human scan registration using SMPL-family body models.
# Author: Vikash Chaurasia
# See LICENSE for distribution terms.

"""Differentiable linear blend skinning for SMPL-family models."""

import torch


def _shape_vertices(coefficients, directions):
    """Combine model shape directions using one coefficient vector per batch."""
    return torch.einsum("bi,vci->bvc", coefficients, directions)


def _regress_joints(vertices, regressor):
    """Regress joint centers from shaped mesh vertices."""
    return torch.einsum("jv,bvc->bjc", regressor, vertices)


def _axis_angle_to_matrix(axis_angles):
    """Convert flattened axis-angle vectors to rotation matrices."""
    count = axis_angles.shape[0]
    device = axis_angles.device
    dtype = axis_angles.dtype

    stabilized = axis_angles + torch.full_like(axis_angles, 1e-8)
    angles = torch.linalg.vector_norm(stabilized, dim=1, keepdim=True)
    axes = axis_angles / angles
    x_axis, y_axis, z_axis = axes.unbind(dim=1)
    zeros = torch.zeros(count, dtype=dtype, device=device)

    skew = torch.stack(
        (
            zeros, -z_axis, y_axis,
            z_axis, zeros, -x_axis,
            -y_axis, x_axis, zeros,
        ),
        dim=1,
    ).reshape(count, 3, 3)

    identity = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
    sine = torch.sin(angles).unsqueeze(-1)
    cosine = torch.cos(angles).unsqueeze(-1)
    return identity + sine * skew + (1.0 - cosine) * torch.bmm(skew, skew)


def _homogeneous_transform(rotations, translations):
    """Join batched rotations and translations into 4 by 4 transforms."""
    upper = torch.cat((rotations, translations), dim=-1)
    bottom = torch.zeros(
        rotations.shape[0], 1, 4,
        dtype=rotations.dtype,
        device=rotations.device,
    )
    bottom[..., 0, 3] = 1.0
    return torch.cat((upper, bottom), dim=-2)


def _pose_skeleton(rotation_matrices, rest_joints, parents):
    """Propagate local joint transforms through model kinematic tree."""
    batch_size, joint_count = rest_joints.shape[:2]
    joint_columns = rest_joints.unsqueeze(-1)
    local_offsets = joint_columns.clone()
    local_offsets[:, 1:] -= joint_columns[:, parents[1:]]

    local_transforms = _homogeneous_transform(
        rotation_matrices.reshape(-1, 3, 3),
        local_offsets.reshape(-1, 3, 1),
    ).reshape(batch_size, joint_count, 4, 4)

    global_transforms = [local_transforms[:, 0]]
    for joint_index, parent_index in enumerate(parents[1:].tolist(), start=1):
        global_transforms.append(
            global_transforms[parent_index] @ local_transforms[:, joint_index]
        )
    global_transforms = torch.stack(global_transforms, dim=1)
    posed_joints = global_transforms[..., :3, 3]

    rest_homogeneous = torch.cat(
        (
            joint_columns,
            torch.zeros(
                batch_size,
                joint_count,
                1,
                1,
                dtype=rest_joints.dtype,
                device=rest_joints.device,
            ),
        ),
        dim=2,
    )
    transformed_rest = global_transforms @ rest_homogeneous
    zero_columns = torch.zeros(
        batch_size,
        joint_count,
        4,
        3,
        dtype=rest_joints.dtype,
        device=rest_joints.device,
    )
    joint_centered = global_transforms - torch.cat(
        (zero_columns, transformed_rest), dim=-1
    )
    return posed_joints, joint_centered


def linear_blend_skinning(
    shape_coefficients,
    pose_axis_angles,
    template_vertices,
    shape_directions,
    pose_directions,
    joint_regressor,
    parents,
    skinning_weights,
):
    """Generate posed vertices and joints from SMPL-family model tensors."""
    batch_size = pose_axis_angles.shape[0]
    shaped_vertices = template_vertices + _shape_vertices(
        shape_coefficients, shape_directions
    )
    rest_joints = _regress_joints(shaped_vertices, joint_regressor)

    rotation_matrices = _axis_angle_to_matrix(
        pose_axis_angles.reshape(-1, 3)
    ).reshape(batch_size, -1, 3, 3)
    identity = torch.eye(
        3,
        dtype=pose_axis_angles.dtype,
        device=pose_axis_angles.device,
    )
    pose_features = (rotation_matrices[:, 1:] - identity).reshape(batch_size, -1)
    pose_offsets = (pose_features @ pose_directions).reshape(batch_size, -1, 3)
    posed_vertices = shaped_vertices + pose_offsets

    posed_joints, joint_transforms = _pose_skeleton(
        rotation_matrices, rest_joints, parents
    )
    vertex_transforms = torch.einsum(
        "vj,bjkl->bvkl", skinning_weights, joint_transforms
    )
    homogeneous_vertices = torch.cat(
        (
            posed_vertices,
            torch.ones(
                batch_size,
                posed_vertices.shape[1],
                1,
                dtype=posed_vertices.dtype,
                device=posed_vertices.device,
            ),
        ),
        dim=-1,
    )
    skinned_vertices = torch.einsum(
        "bvij,bvj->bvi", vertex_transforms, homogeneous_vertices
    )[..., :3]
    return skinned_vertices, posed_joints
