# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Per-segment registration error analysis.

Edit USER CONFIGURATION, then run:
    python error_analysis/categorized_segment_analysis.py

Use OBJ_FILE_NAME for one scan, or leave empty to aggregate all mesh files in INPUT_DIR.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# USER CONFIGURATION
# -----------------------------------------------------------------------------

MODEL_NAME = "smplh"          # "smpl", "smplh", or "smplx"
INPUT_DIR = "./data/chi3d"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = ""            # Empty string analyzes all non-hidden mesh files in INPUT_DIR.

# Error source inside each result folder.
# v2v_error.txt is saved in mm in SMPL order. This matches template segmentation.
# v2v_error_original.txt is usually in original-frame units. Use ERROR_SCALE_TO_MM if needed.
ERROR_FILE_NAME = "v2v_error.txt"
ERROR_SCALE_TO_MM = 1.0

ANALYSIS_OUTPUT_DIR = "./error_analysis/segment_error_results"

SUPPORTED_MESH_EXTENSIONS = {".obj", ".ply", ".stl", ".off", ".gltf", ".glb"}

SEGMENT_ORDER = [
    "head", "neck",
    "spine1", "spine2",
    "spine", "hips",
    "rightShoulder", "leftShoulder",
    "rightArm", "leftArm",
    "rightForeArm", "leftForeArm",
    "rightHand", "leftHand",
    "rightHandIndex1", "leftHandIndex1",
    "rightUpLeg", "leftUpLeg",
    "rightLeg", "leftLeg",
    "rightFoot", "leftFoot",
    "rightToeBase", "leftToeBase",
]

SEGMENT_NAMES = {
    "head": "Head",
    "neck": "Neck",
    "spine1": "Spine 1",
    "spine2": "Spine 2",
    "spine": "Spine",
    "hips": "Hips",
    "rightShoulder": "Right Shoulder",
    "leftShoulder": "Left Shoulder",
    "rightArm": "Right Arm",
    "leftArm": "Left Arm",
    "rightForeArm": "Right Forearm",
    "leftForeArm": "Left Forearm",
    "rightHand": "Right Hand",
    "leftHand": "Left Hand",
    "rightHandIndex1": "Right Hand Index",
    "leftHandIndex1": "Left Hand Index",
    "rightUpLeg": "Right Upper Leg",
    "leftUpLeg": "Left Upper Leg",
    "rightLeg": "Right Leg",
    "leftLeg": "Left Leg",
    "rightFoot": "Right Foot",
    "leftFoot": "Left Foot",
    "rightToeBase": "Right Toe Base",
    "leftToeBase": "Left Toe Base",
}


# -----------------------------------------------------------------------------
# ANALYSIS HELPERS
# -----------------------------------------------------------------------------

def segmentation_path(model_name):
    file_name = "smplx_vert_segmentation.json" if model_name == "smplx" else "smpl_vert_segmentation.json"
    return PROJECT_ROOT / "support_data" / "json_files" / file_name


def collect_input_files(input_dir, obj_file_name):
    input_path = Path(input_dir)
    if obj_file_name:
        return [obj_file_name]

    files = []
    for path in sorted(input_path.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_MESH_EXTENSIONS:
            continue
        files.append(path.name)
    return files


def result_dir_for_file(file_name):
    return Path(OUTPUT_DIR) / Path(file_name).stem


def load_errors_for_file(file_name):
    result_dir = result_dir_for_file(file_name)
    error_path = result_dir / ERROR_FILE_NAME
    if not error_path.exists():
        raise FileNotFoundError(f"missing error file: {error_path}")

    errors = np.loadtxt(error_path, dtype=float)
    errors = np.atleast_1d(errors) * ERROR_SCALE_TO_MM
    return errors, result_dir


def load_segmentation():
    path = segmentation_path(MODEL_NAME)
    if not path.exists():
        raise FileNotFoundError(f"missing segmentation file: {path}")
    with open(path, "r") as f:
        return json.load(f)


def valid_segment_errors(errors, vertex_indices, segment_key, file_name):
    indices = np.asarray(vertex_indices, dtype=int)
    valid = indices[(indices >= 0) & (indices < len(errors))]
    if len(valid) == 0:
        raise ValueError(f"segment {segment_key} has no valid indices for {file_name}")
    if len(valid) != len(indices):
        print(
            f"Warning: {file_name}: segment {segment_key} has "
            f"{len(indices) - len(valid)} out-of-range indices"
        )
    return errors[valid]


def compute_stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
    }


def analyze_files(file_names, segmentation):
    segment_values = defaultdict(list)
    processed = []
    failed = []

    for file_name in file_names:
        try:
            errors, result_dir = load_errors_for_file(file_name)
            for segment_key in SEGMENT_ORDER:
                if segment_key not in segmentation:
                    continue
                segment_errors = valid_segment_errors(
                    errors, segmentation[segment_key], segment_key, file_name
                )
                segment_values[segment_key].extend(segment_errors.tolist())
            processed.append(file_name)
            print(f"Processed: {file_name}")
        except Exception as exc:
            failed.append((file_name, str(exc)))
            print(f"Failed: {file_name}: {exc}")

    return segment_values, processed, failed


def build_segment_stats(segment_values):
    stats = {}
    for segment_key in SEGMENT_ORDER:
        if segment_key in segment_values and len(segment_values[segment_key]) > 0:
            stats[segment_key] = compute_stats(segment_values[segment_key])
    return stats


# -----------------------------------------------------------------------------
# OUTPUT HELPERS
# -----------------------------------------------------------------------------

def write_csv(stats, output_path):
    fieldnames = ["Segment", "Vertices", "Mean", "Std", "Median", "P95", "Max", "Min"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for segment_key in SEGMENT_ORDER:
            if segment_key not in stats:
                continue
            s = stats[segment_key]
            writer.writerow({
                "Segment": SEGMENT_NAMES.get(segment_key, segment_key),
                "Vertices": s["count"],
                "Mean": f"{s['mean']:.4f}",
                "Std": f"{s['std']:.4f}",
                "Median": f"{s['median']:.4f}",
                "P95": f"{s['p95']:.4f}",
                "Max": f"{s['max']:.4f}",
                "Min": f"{s['min']:.4f}",
            })


def markdown_table(stats, processed_count):
    lines = []
    lines.append("# Per-Segment Registration Error")
    lines.append("")
    lines.append(f"Processed files: {processed_count}")
    lines.append(f"Error source: `{ERROR_FILE_NAME}`")
    lines.append("")
    lines.append("| Segment | Mean +- Std (mm) | Median (mm) | P95 (mm) | Max (mm) | Vertices |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for segment_key in SEGMENT_ORDER:
        if segment_key not in stats:
            continue
        s = stats[segment_key]
        lines.append(
            f"| {SEGMENT_NAMES.get(segment_key, segment_key)} | "
            f"{s['mean']:.2f} +- {s['std']:.2f} | "
            f"{s['median']:.2f} | {s['p95']:.2f} | {s['max']:.2f} | {s['count']} |"
        )
    return "\n".join(lines) + "\n"


def latex_table(stats, processed_count):
    lines = []
    lines.append(r"\begin{table}[!ht]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Registration accuracy by anatomical segment: mean~$\pm$~standard deviation, "
        rf"median, 95th percentile, and maximum of vertex-to-vertex distance (mm) across {processed_count} registered samples.}}"
    )
    lines.append(r"\label{tab:segment_errors}")
    lines.append(r"\renewcommand{\arraystretch}{1.1}")
    lines.append(r"\footnotesize")
    lines.append(r"\begin{tabular*}{\columnwidth}{@{}l@{\extracolsep{\fill}}cccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Segment} & \textbf{Mean$\pm$Std} & \textbf{Med} & \textbf{P95} & \textbf{Max} \\")
    lines.append(r"\midrule")

    midrule_after = {"neck", "spine2", "hips", "leftShoulder", "leftArm", "leftForeArm", "leftHand", "leftHandIndex1", "leftUpLeg", "leftLeg", "leftFoot"}
    for segment_key in SEGMENT_ORDER:
        if segment_key not in stats:
            continue
        s = stats[segment_key]
        name = SEGMENT_NAMES.get(segment_key, segment_key)
        lines.append(
            f"{name:<18} & ${s['mean']:.2f}\\pm{s['std']:.2f}$ & "
            f"{s['median']:.2f} & {s['p95']:.2f} & {s['max']:.2f} \\\\"
        )
        if segment_key in midrule_after:
            lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular*}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_failed(failed, output_path):
    with open(output_path, "w") as f:
        for file_name, message in failed:
            f.write(f"{file_name}\t{message}\n")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    print("Per-segment registration error analysis")
    file_names = collect_input_files(INPUT_DIR, OBJ_FILE_NAME)
    if not file_names:
        raise RuntimeError(f"No mesh files found in {INPUT_DIR}")

    segmentation = load_segmentation()
    output_dir = Path(ANALYSIS_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    segment_values, processed, failed = analyze_files(file_names, segmentation)
    stats = build_segment_stats(segment_values)

    if not processed:
        raise RuntimeError("No files processed successfully")

    write_csv(stats, output_dir / "segment_error_summary.csv")
    (output_dir / "segment_error_summary.md").write_text(markdown_table(stats, len(processed)))
    (output_dir / "segment_error_table.tex").write_text(latex_table(stats, len(processed)))
    write_failed(failed, output_dir / "failed_files.txt")

    print("\nAnalysis complete")
    print(f"Processed files: {len(processed)}")
    print(f"Failed files: {len(failed)}")
    print(f"Output directory: {output_dir}")
    print("Generated:")
    print("  segment_error_summary.csv")
    print("  segment_error_summary.md")
    print("  segment_error_table.tex")
    print("  failed_files.txt")


if __name__ == "__main__":
    main()
