# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Input/output helpers for vertices, joints, transformations, and results.
"""

import json

import numpy as np
import torch


def save_vertices_numpy(vertices, filename):
    """
    Save vertices as a NumPy file (.npy)

    Parameters:
    vertices: numpy array of shape (N, 3)
    filename: output filename (will add .npy if not present)
    """
    if not filename.endswith('.npy'):
        filename += '.npy'
    np.save(filename, vertices)
    print(f"Vertices saved to {filename}")



def save_joints_to_json(joints, output_path):
    """
    Save joint coordinates from a PyTorch tensor to a JSON file.

    Args:
        joints: PyTorch tensor of shape [22, 3] containing joint coordinates
        output_path: Path to save the JSON file

    Returns:
        None
    """

    # Joint names mapping
    joint_names = {
        0: 'pelvis',
        1: 'left_hip',
        2: 'right_hip',
        3: 'spine1',
        4: 'left_knee',
        5: 'right_knee',
        6: 'spine2',
        7: 'left_ankle',
        8: 'right_ankle',
        9: 'spine3',
        10: 'left_foot',
        11: 'right_foot',
        12: 'neck',
        13: 'left_collar',
        14: 'right_collar',
        15: 'head',
        16: 'left_shoulder',
        17: 'right_shoulder',
        18: 'left_elbow',
        19: 'right_elbow',
        20: 'left_wrist',
        21: 'right_wrist',
    }

    # Make sure joints is detached from computational graph and on CPU
    if isinstance(joints, torch.Tensor):
        if joints.requires_grad:
            joints = joints.detach()
        if joints.is_cuda:
            joints = joints.cpu()
        joints = joints.numpy()

    # Create dictionary to store joints
    joints_dict = {}

    # Add each joint with its coordinates
    for idx, name in joint_names.items():
        if idx < len(joints):
            # Convert coordinates to list for JSON serialization
            coords = joints[idx].tolist()
            joints_dict[name] = coords

    # Write to JSON file
    with open(output_path, 'w') as f:
        json.dump(joints_dict, f, indent=2)

    print(f"Saved joint coordinates to {output_path}")

# saving transformation parameters as JSON (with numpy array handling)
def save_transformation_json(transformation, path):
    """Save transformation dict as JSON (numpy arrays converted to lists)."""
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    with open(path, 'w') as f:
        json.dump(transformation, f, indent=2, default=convert)
    print(f"Transformation saved to {path} (JSON)")
