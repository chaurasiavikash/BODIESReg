#!/usr/bin/env python
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
print(f"Device: {torch.device('mps')}")

print("Importing BodyModel...")
from utils_python.body_model import BodyModel
print("✓ BodyModel imported")

# Try CPU first
print("Loading on CPU...")
bm_fname = "support_data/body_models/smplh/female/model.npz"
dmpl_fname = "support_data/body_models/dmpls/female/model.npz"

bm_cpu = BodyModel(
    bm_fname=bm_fname,
    num_betas=16,
    num_dmpls=16,
    dmpl_fname=dmpl_fname
).to(torch.device('cpu'))
print("✓ BodyModel loaded on CPU")

print("Done")
