import os
import sys
import numpy as np
import torch
import trimesh

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from utils_python.utils_main import (
    Config,
    load_body_model,
    load_amass_parameters,
    optimize_body_parameters,
    spatial_filter_correspondence,
    smpl_to_original,
    visualize_correspondence_quality,
    c2c,
    colors,
)

MODEL_NAME = "smplh"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "s03_Kick_17_person0_frame0.obj"
GENDER = "neutral"
NUM_ITERATIONS = 10  # start tiny on Mac

config = Config(
    obj_file_name=OBJ_FILE_NAME,
    input_dir=INPUT_DIR,
    output_dir=OUTPUT_DIR,
    gender=GENDER,
    model_name=MODEL_NAME,
)

def load_mesh_trimesh(path):
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    return mesh, vertices, faces

def main():
    print("loading body model")
    bm, faces = load_body_model(config)

    print("loading AMASS params")
    body_params, _, smpl_vertices0 = load_amass_parameters(config, bm)

    print("loading scan using trimesh")
    original_mesh, original_vertices, original_faces = load_mesh_trimesh(config.obj_file)

    print("scan vertices:", original_vertices.shape)
    print("scan faces:", original_faces.shape)

    # Debug downsample
    if original_vertices.shape[0] > 10000:
        idx = np.linspace(0, original_vertices.shape[0] - 1, 10000).astype(np.int64)
        aligned_input_vertices = original_vertices[idx].copy()
    else:
        aligned_input_vertices = original_vertices.copy()

    print("optimization start")
    optimized_params = optimize_body_parameters(
        aligned_input_vertices,
        body_params,
        bm,
        config.to_optimize["first_stage"],
        num_iterations=NUM_ITERATIONS,
        learning_rate=0.005,
    )

    print("optimization done")

if __name__ == "__main__":
    main()