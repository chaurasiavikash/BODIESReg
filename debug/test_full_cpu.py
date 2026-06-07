#!/usr/bin/env python
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch

# Force CPU
comp_device_override = torch.device('cpu')

from utils_python.utils_main import Config, load_body_model, load_amass_parameters

config = Config(
    obj_file_name='s03_Kick_17_person0_frame0.obj',
    input_dir='./data',
    output_dir=None,
    gender='female',
    model_name='smplh'
)
print("✓ Config created")

print("Loading body model...")
# Temporarily override comp_device
import utils_python.utils_main as um
um.comp_device = comp_device_override
bm, faces = load_body_model(config)
print("✓ Body model loaded")

print("Loading AMASS parameters...")
body_params, _, smpl_vertices = load_amass_parameters(config, bm)
print("✓ AMASS parameters loaded")

print("Done")
