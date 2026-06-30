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

import math

import torch

from utils_python.body_model import BodyModel, resolve_body_model_file
from utils_python.utils_mesh import c2c
from utils_python.utils_runtime import comp_device


CANONICAL_ROOT_ORIENT = (math.pi / 2.0, 0.0, 0.0)


def load_body_model(config):
    """
    Load a static SMPL-family body model.

    Args:
        config: Configuration object with paths and parameters

    Returns:
        body_model: The loaded body model
        faces: Face indices for the model mesh
    """
    bm_fname = resolve_body_model_file(config.support_dir, config.model_name, config.subject_gender)

    body_model = BodyModel(
        bm_fname=bm_fname,
        num_betas=config.num_betas,
        num_dmpls=None,
        dmpl_fname=None,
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


def load_default_body_parameters(bm):
    """Return one static, Z-up rest-pose parameter set and its vertices."""
    root_orient = bm.init_root_orient.detach().clone()
    root_orient.copy_(root_orient.new_tensor([CANONICAL_ROOT_ORIENT]))
    body_params = {
        "root_orient": root_orient,
        "pose_body": bm.init_pose_body.detach().clone(),
        "pose_hand": bm.init_pose_hand.detach().clone(),
        "trans": bm.init_trans.detach().clone(),
        "betas": bm.init_betas.detach().clone(),
    }
    if bm.num_dmpls is not None:
        body_params["dmpls"] = bm.init_dmpls.detach().clone()

    body_output = bm(**body_params)
    vertices = body_output.v[0].detach().cpu().numpy()
    return body_params, vertices










# Get rest pose joints from SMPL model
