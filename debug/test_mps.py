#!/usr/bin/env python
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch

# Test MPS
device_mps = torch.device('mps')
print(f"Testing MPS: {device_mps}")

from utils_python.body_model import BodyModel

bm_fname = "support_data/body_models/smplh/female/model.npz"
dmpl_fname = "support_data/body_models/dmpls/female/model.npz"

print("Loading BodyModel on MPS...")
try:
    bm_mps = BodyModel(
        bm_fname=bm_fname,
        num_betas=16,
        num_dmpls=16,
        dmpl_fname=dmpl_fname
    ).to(device_mps)
    print("✓ BodyModel loaded on MPS")
except Exception as e:
    print(f"✗ Failed to load on MPS: {e}")
    import traceback
    traceback.print_exc()

print("Done")
