#!/usr/bin/env python
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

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
bm, faces = load_body_model(config)
print("✓ Body model loaded")

print("Loading AMASS parameters...")
body_params, _, smpl_vertices = load_amass_parameters(config, bm)
print("✓ AMASS parameters loaded")

print("Done")
