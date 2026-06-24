# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Body model and parameter loading helpers.
"""

import os.path as osp

import numpy as np
import torch

from utils_python.body_model import BodyModel, resolve_body_model_file
from utils_python.utils_mesh import c2c, colors, make_o3d_triangle_mesh, open3d_mesh_vertices
from utils_python.utils_runtime import comp_device


def load_body_model(config):
    """
    Load the SMPL+H body model with DMPL parameters.

    Args:
        config: Configuration object with paths and parameters

    Returns:
        body_model: The loaded body model
        faces: Face indices for the model mesh
    """
    bm_fname = resolve_body_model_file(config.support_dir, config.model_name, config.subject_gender)

    # DMPLs are only supported by SMPL/SMPLH – skip entirely for smplx
    if config.model_name == 'smplx':
        body_model = BodyModel(
            bm_fname=bm_fname,
            num_betas=config.num_betas,
            num_dmpls=None,
            dmpl_fname=None
        ).to(comp_device)
    else:
        dmpl_fname = osp.join(config.support_dir, f'body_models/dmpls/{config.subject_gender}/model.npz')
        body_model = BodyModel(
            bm_fname=bm_fname,
            num_betas=config.num_betas,
            num_dmpls=config.num_dmpls,
            dmpl_fname=dmpl_fname
        ).to(comp_device)

    # Extract face indices for mesh creation
    faces = c2c(body_model.f)

    return body_model, faces


def load_body_parameters_pt(parameter_path, device=None):
    """
    Load saved SMPL body parameters safely across CPU, CUDA, and MPS.
    """
    device = device or comp_device
    body_params = torch.load(parameter_path, map_location='cpu')
    return {
        key: value.detach().clone().to(device) if torch.is_tensor(value) else value
        for key, value in body_params.items()
    }


def _load_betas(amass_betas, num_betas, device):
    """
    Load betas from AMASS data, zero-padding or truncating to match num_betas.
    AMASS typically stores 16 betas; SMPLX models may expect up to 300.
    """
    amass_betas = np.array(amass_betas)
    n_avail = len(amass_betas)
    padded = np.zeros(num_betas, dtype=np.float32)
    padded[:min(n_avail, num_betas)] = amass_betas[:min(n_avail, num_betas)]
    return torch.Tensor(padded).unsqueeze(0).to(device)


def load_amass_parameters(config, bm):
    """
    Load motion parameters from AMASS dataset for a single frame (index 0).

    Args:
        config: Configuration object
        bm: Body model

    Returns:
        body_params: Dictionary of body parameters for frame 0
        body_mesh: Mesh for frame 0
        vertices: Vertices of frame 0
    """
    # Load AMASS motion data
    bdata = np.load(config.amass_npz_fname)
    print(f"AMASS data keys: {list(bdata.keys())}")

    pose_hand_dim = int(getattr(bm, 'init_pose_hand', torch.zeros(1, 0)).shape[1])
    pose_hand_values = np.zeros((1, pose_hand_dim), dtype=np.float32)
    if pose_hand_dim > 0 and bdata['poses'].shape[1] > 66:
        available_pose_hand = bdata['poses'][0:1, 66:66 + pose_hand_dim]
        pose_hand_values[:, :available_pose_hand.shape[1]] = available_pose_hand

    betas = _load_betas(bdata['betas'], bm.num_betas, comp_device)

    # Extract parameters for frame 0 only
    body_params = {
        'root_orient': torch.Tensor(bdata['poses'][0:1, :3]).to(comp_device),          # Global root orientation
        'pose_body': torch.Tensor(bdata['poses'][0:1, 3:66]).to(comp_device),          # Body joint rotations
        'pose_hand': torch.Tensor(pose_hand_values).to(comp_device),                   # Hand joint rotations
        'trans': torch.Tensor(bdata['trans'][0:1]).to(comp_device),                    # Global body translation
        'betas': betas,                                                                # Body shape parameters
    }
    # DMPLs only for SMPL/SMPLH – smplx doesn't support them
    if config.model_name != 'smplx' and 'dmpls' in bdata and bm.num_dmpls is not None:
        dmpls = np.zeros((1, bm.num_dmpls), dtype=np.float32)
        available_dmpls = bdata['dmpls'][0:1, :bm.num_dmpls]
        dmpls[:, :available_dmpls.shape[1]] = available_dmpls
        body_params['dmpls'] = torch.Tensor(dmpls).to(comp_device)

    # Generate the body model output
    body_output = bm(**body_params)

    # Extract faces
    faces = c2c(bm.f)

    # Create the mesh with Open3D to avoid mixing native mesh backends.
    body_mesh = make_o3d_triangle_mesh(body_output.v[0], faces, colors['grey'])

    # Extract vertices
    vertices = open3d_mesh_vertices(body_mesh)

    return body_params,  vertices










# Get rest pose joints from SMPL model
