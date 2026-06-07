#!/usr/bin/env python
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import numpy as np

device = torch.device('mps')

from utils_python.body_model import BodyModel

bm_fname = "support_data/body_models/smplh/female/model.npz"
dmpl_fname = "support_data/body_models/dmpls/female/model.npz"

print("Loading BodyModel on MPS...")
bm = BodyModel(
    bm_fname=bm_fname,
    num_betas=16,
    num_dmpls=16,
    dmpl_fname=dmpl_fname
).to(device)
print("✓ BodyModel loaded")

# Test forward pass with dummy parameters
print("\nTesting forward pass...")
try:
    body_params = {
        'root_orient': torch.zeros(1, 3, device=device),
        'pose_body': torch.zeros(1, 63, device=device),
        'pose_hand': torch.zeros(1, 12, device=device),
        'betas': torch.zeros(1, 16, device=device),
        'trans': torch.zeros(1, 3, device=device),
    }

    print("Running forward pass...")
    verts, joints = bm(**body_params)
    print(f"✓ Forward pass succeeded")
    print(f"  Vertices shape: {verts.shape}")
    print(f"  Joints shape: {joints.shape}")

except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()

print("\nDone")
