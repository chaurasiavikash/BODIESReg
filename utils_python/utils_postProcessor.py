# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
utils_postProcessor.py
======================
All post-processing calculations:
  - segment lengths   (cm)
  - segment volumes   (cm^3)
  - cross-section areas (cm^2)

Unit auto-detection: raw joint coordinates are inspected and the
input unit (mm / cm / m) is detected automatically; all outputs are
standardized to cm / cm^2 / cm^3.
"""

import numpy as np
from scipy.spatial import Delaunay, ConvexHull
from scipy.spatial.distance import euclidean
import matplotlib.pyplot as plt
from matplotlib.path import Path
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 (needed for 3-D projection)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import json
import os
import time

from utils_python.utils_window_sizing import get_adaptive_figure_size


# ─────────────────────────────────────────────────
# Kinematic skeleton definition  (SMPL-H / SMPL-X compatible)
# ───────

JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1",
    "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3",
    "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist",
]

KINEMATIC_TREE = [
    -1,   # 0  pelvis  (root)
     0,   # 1  left_hip
     0,   # 2  right_hip
     0,   # 3  spine1
     1,   # 4  left_knee
     2,   # 5  right_knee
     3,   # 6  spine2
     4,   # 7  left_ankle
     5,   # 8  right_ankle
     6,   # 9  spine3
     7,   # 10 left_foot
     8,   # 11 right_foot
     9,   # 12 neck
    12,   # 13 left_collar
    12,   # 14 right_collar
    12,   # 15 head
    13,   # 16 left_shoulder
    14,   # 17 right_shoulder
    16,   # 18 left_elbow
    17,   # 19 right_elbow
    18,   # 20 left_wrist
    19,   # 21 right_wrist
]

BODY_PART_TO_JOINTS = {
    "rightUpLeg": {"joint1": "right_knee", "joint2": "right_hip"},
    "rightLeg": {"joint1": "right_ankle", "joint2": "right_knee"},
    "leftUpLeg": {"joint1": "left_knee", "joint2": "left_hip"},
    "leftLeg": {"joint1": "left_ankle", "joint2": "left_knee"},
    "rightFoot": {"joint1": "right_foot", "joint2": "right_ankle"},
    "leftFoot": {"joint1": "left_foot", "joint2": "left_ankle"},
    "rightToeBase": {"joint1": "right_foot", "joint2": None},
    "leftToeBase": {"joint1": "left_foot", "joint2": None},
    "rightArm": {"joint1": "right_shoulder", "joint2": "right_elbow"},
    "leftArm": {"joint1": "left_shoulder", "joint2": "left_elbow"},
    "rightForeArm": {"joint1": "right_elbow", "joint2": "right_wrist"},
    "leftForeArm": {"joint1": "left_elbow", "joint2": "left_wrist"},
    "rightHand": {"joint1": "right_wrist", "joint2": None},
    "leftHand": {"joint1": "left_wrist", "joint2": None},
    "rightHandIndex1": {"joint1": "right_wrist", "joint2": None},
    "leftHandIndex1": {"joint1": "left_wrist", "joint2": None},
    "spine": {"joint1": "pelvis", "joint2": "spine1"},
    "spine1": {"joint1": "spine1", "joint2": "spine2"},
    "spine2": {"joint1": "spine2", "joint2": "spine3"},
    "hips": {"joint1": "pelvis", "joint2": None},
    "rightShoulder": {"joint1": "right_collar", "joint2": "right_shoulder"},
    "leftShoulder": {"joint1": "left_collar", "joint2": "left_shoulder"},
    "neck": {"joint1": "spine3", "joint2": "neck"},
    "head": {"joint1": "neck", "joint2": "head"},
}

# No default CROSS_SECTION_SPECS. Requests are always passed in explicitly
# from post_processor.py so the user has full control.


# ────────────────────────────
# Helpers
# ──────────────────────────────────────

def _load_joints_array(joints_json_path):
    """Load joints JSON as (np.ndarray shape (N, 3), raw dict)."""
    with open(joints_json_path, "r") as f:
        joints_data = json.load(f)
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    joints = np.zeros((len(JOINT_NAMES), 3))
    for name, coords in joints_data.items():
        if name in name_to_idx:
            joints[name_to_idx[name]] = coords
    return joints, joints_data


def detect_unit_and_conversion(joints):
    """
    Auto-detect the unit of the raw joint positions and return the factor
    needed to convert to centimetres.

    Heuristic: average thigh + shank length of a typical adult is about 44 cm.
      raw average > 100  ->  mm  ->  factor = 0.1
      raw average > 10   ->  cm  ->  factor = 1.0
      raw average <= 10  ->  m   ->  factor = 100.0

    Parameters
    ----------
    joints : np.ndarray  (N, 3)  raw joint positions

    Returns
    -------
    unit  : str    "mm" | "cm" | "m"
    to_cm : float
    """
    idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    key_pairs = [
        ("left_hip",   "left_knee"),
        ("left_knee",  "left_ankle"),
        ("right_hip",  "right_knee"),
        ("right_knee", "right_ankle"),
    ]
    lengths = [euclidean(joints[idx[a]], joints[idx[b]])
               for a, b in key_pairs
               if idx.get(a) is not None and idx.get(b) is not None]

    avg = np.mean(lengths) if lengths else 0.0
    if avg > 100:
        return "mm", 0.1
    elif avg > 10:
        return "cm", 1.0
    else:
        return "m", 100.0


# ─────────────────────────────────────────────
# High-resolution vertex mapping  (coarse → original scan)
# ──────

def map_to_high_resolution(coarse_vertices, high_res_vertices, coarse_indices,
                            padding=0.05, debug=False):
    """
    Map registered (coarse) segment vertices to the original high-res scan
    using a padded axis-aligned bounding box.

    Parameters
    ----------
    coarse_vertices   : (N, 3) registered mesh vertices
    high_res_vertices : (M, 3) original scan vertices
    coarse_indices    : indices into coarse_vertices for this body part
    padding           : fraction by which to expand the bounding box
    debug             : print timing / shape info

    Returns
    -------
    high_res_indices          : 1-D array of indices into high_res_vertices
    high_res_segment_vertices : (K, 3) matched high-res vertices
    """
    t0 = time.time()
    seg = coarse_vertices[coarse_indices]

    mins = seg.min(axis=0)
    maxs = seg.max(axis=0)
    pad  = (maxs - mins) * padding
    lo, hi = mins - pad, maxs + pad

    mask = np.all((high_res_vertices >= lo) & (high_res_vertices <= hi), axis=1)
    hi_idx  = np.where(mask)[0]
    hi_verts = high_res_vertices[hi_idx]

    if debug:
        print(f"  map_to_high_resolution: {len(coarse_indices)} coarse → "
              f"{len(hi_idx)} high-res  ({time.time()-t0:.2f}s)")
    return hi_idx, hi_verts


# ─────────────────────────
# Segment lengths  →  cm
# ────────────────────

def calculate_segment_lengths(joints_json_path, output_json_path):
    """
    Calculate all kinematic segment lengths, auto-detect the input unit,
    and save results in **cm** to *output_json_path*.

    Parameters
    ----------
    joints_json_path : str   path to joints_original.json
    output_json_path : str   path to processed_data.json  (will be created / overwritten)
    head_tip         : array-like  (3,)  position used as the top-of-head proxy

    Returns
    -------
    segment_lengths_cm : dict
    unit               : str  ("mm" | "cm" | "m")
    """
    joints, _ = _load_joints_array(joints_json_path)
    unit, to_cm = detect_unit_and_conversion(joints)

    segment_lengths_cm = {}
    for child_idx in range(1, len(KINEMATIC_TREE)):
        parent_idx = KINEMATIC_TREE[child_idx]
        if parent_idx == -1:
            continue
        raw = euclidean(joints[parent_idx], joints[child_idx])
        key = f"{JOINT_NAMES[parent_idx]}_to_{JOINT_NAMES[child_idx]}"
        segment_lengths_cm[key] = round(raw * to_cm, 4)

    #height_info = _calculate_height_estimate(joints, to_cm, head_tip)

    output = {
        "detected_input_unit": unit,
        "output_unit_length":  "cm",
        "segment_lengths_cm":  segment_lengths_cm  
       # "height_estimate":     height_info,
    }

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w") as f:
        json.dump(output, f, indent=4)

    return segment_lengths_cm, unit


def _calculate_height_estimate(joints, to_cm, head_tip):
    """Estimate standing height (cm) from joint positions + head-tip vertex."""
    idx = {n: i for i, n in enumerate(JOINT_NAMES)}

    def chain(*names):
        return sum(euclidean(joints[idx[a]], joints[idx[b]])
                   for a, b in zip(names, names[1:]))

    lower_cm = ((chain("left_hip",  "left_knee",  "left_ankle") +
                 chain("right_hip", "right_knee", "right_ankle")) / 2) * to_cm

    mid_hips  = (joints[idx["left_hip"]] + joints[idx["right_hip"]]) / 2
    tip        = np.asarray(head_tip)
    upper_raw  = (
        euclidean(mid_hips,              joints[idx["pelvis"]]) +
        euclidean(joints[idx["pelvis"]], joints[idx["spine1"]]) +
        euclidean(joints[idx["spine1"]], joints[idx["spine2"]]) +
        euclidean(joints[idx["spine2"]], joints[idx["spine3"]]) +
        euclidean(joints[idx["spine3"]], joints[idx["neck"]])   +
        euclidean(joints[idx["neck"]],   joints[idx["head"]])   +
        euclidean(joints[idx["head"]],   tip)
    )
    upper_cm = upper_raw * to_cm

    return {
        "total_height_cm": round(lower_cm + upper_cm, 2),
        "lower_body_cm":   round(lower_cm, 2),
        "upper_body_cm":   round(upper_cm, 2),
    }


# ─────────────────────
# Segment volumes  →  cm³
# ───────────────

def calculate_segment_volumes(vertices, segments_json_path, output_json_path):
    """
    Calculate volume (cm³) of each body segment via Delaunay tetrahedralization
    and append results to *output_json_path*.

    Reads ``detected_input_unit`` already written by
    :func:`calculate_segment_lengths` to apply the correct conversion.

    Returns
    -------
    segment_volumes_cm3 : dict
    """
    with open(output_json_path, "r") as f:
        data = json.load(f)

    unit   = data.get("detected_input_unit", "mm")
    to_cm  = {"mm": 0.1, "cm": 1.0, "m": 100.0}.get(unit, 0.1)
    to_cm3 = to_cm ** 3

    with open(segments_json_path, "r") as f:
        segments = json.load(f)

    segment_volumes_cm3 = {}
    for seg_name, indices in segments.items():
        raw_vol = _tetrahedralise_volume(vertices[np.asarray(indices)])
        segment_volumes_cm3[seg_name] = round(raw_vol * to_cm3, 4)

    data["output_unit_volume"]  = "cm^3"
    data["segment_volumes_cm3"] = segment_volumes_cm3

    with open(output_json_path, "w") as f:
        json.dump(data, f, indent=4)

    return segment_volumes_cm3


def _tetrahedralise_volume(points):
    """Volume of a point cloud in raw units (Delaunay; falls back to ConvexHull)."""
    if len(points) < 4:
        return 0.0
    try:
        tetra = Delaunay(points)
        total = 0.0
        for s in tetra.simplices:
            v1 = points[s[1]] - points[s[0]]
            v2 = points[s[2]] - points[s[0]]
            v3 = points[s[3]] - points[s[0]]
            total += abs(np.dot(v1, np.cross(v2, v3))) / 6.0
        return total
    except Exception:
        return ConvexHull(points).volume


# ─────────────────────────
# Cross-section area  →  cm²
# ────────────────

_LIMB_PARTS = {
    "leftUpLeg", "rightUpLeg", "leftLeg", "rightLeg",
    "leftFoot", "rightFoot",
    "leftArm", "rightArm", "leftForeArm", "rightForeArm",
    "leftHand", "rightHand",
}


def _segment_radius_multiplier(body_part):
    """Use tighter tube filtering for limbs than torso-like segments."""
    return 1.3 if body_part in _LIMB_PARTS else 2.0


def _axis_distance_and_axial(points, joint1, unit_vec):
    """Return radial distance from segment axis and axial coordinate."""
    axial = np.dot(points - joint1, unit_vec)
    perp = points - joint1 - np.outer(axial, unit_vec)
    return np.linalg.norm(perp, axis=1), axial


def _filter_competing_segments(candidate_indices, original_vertices, target_distances,
                               body_part, segmentation, bp_to_joints,
                               joints_data, registered_vertices):
    """
    Remove scan vertices that are spatially more consistent with a different
    segmented body-part axis than with the requested body part.
    """
    if len(candidate_indices) == 0:
        return candidate_indices, 0

    candidate_vertices = original_vertices[candidate_indices]
    keep = np.ones(len(candidate_indices), dtype=bool)
    competitor_margin = 0.90

    for other_part, other_indices in segmentation.items():
        if other_part == body_part or other_part not in bp_to_joints:
            continue

        joint1_name = bp_to_joints[other_part].get("joint1")
        joint2_name = bp_to_joints[other_part].get("joint2")
        if joint1_name is None or joint2_name is None:
            continue
        if joint1_name not in joints_data or joint2_name not in joints_data:
            continue

        other_joint1 = np.asarray(joints_data[joint1_name])
        other_joint2 = np.asarray(joints_data[joint2_name])
        other_direction = other_joint2 - other_joint1
        other_len = np.linalg.norm(other_direction)
        if other_len <= 1e-12:
            continue

        other_unit = other_direction / other_len
        other_seg = registered_vertices[np.asarray(other_indices)]
        if len(other_seg) < 3:
            continue

        other_seg_dist, other_seg_axial = _axis_distance_and_axial(
            other_seg, other_joint1, other_unit
        )
        axial_pad = np.ptp(other_seg_axial) * 0.05
        axial_lo = other_seg_axial.min() - axial_pad
        axial_hi = other_seg_axial.max() + axial_pad
        other_radius = other_seg_dist.max() * _segment_radius_multiplier(other_part)

        candidate_dist, candidate_axial = _axis_distance_and_axial(
            candidate_vertices, other_joint1, other_unit
        )
        in_other_axial_range = (candidate_axial >= axial_lo) & (candidate_axial <= axial_hi)
        in_other_tube = candidate_dist <= other_radius
        closer_to_other = candidate_dist < (target_distances * competitor_margin)

        keep &= ~(in_other_axial_range & in_other_tube & closer_to_other)

    filtered_indices = candidate_indices[keep]
    return filtered_indices, int(len(candidate_indices) - len(filtered_indices))


def _filter_by_registered_slice_prior(cs_verts, proj_2d, seg_coarse, position,
                                      unit_vec, tangent1, tangent2, epsilon,
                                      body_part, expansion=None):
    """
    Keep scan cross-section points near the same 2-D slice of the requested
    registered segment. This removes spatial spillover from nearby body parts.
    """
    if len(cs_verts) < 3 or len(seg_coarse) < 3:
        return cs_verts, proj_2d, 0

    coarse_proj_len = np.dot(seg_coarse - position, unit_vec)
    coarse_mask = np.abs(coarse_proj_len) < max(epsilon * 1.5, 1e-8)
    coarse_slice = seg_coarse[coarse_mask]

    if len(coarse_slice) < 3:
        coarse_mask = np.abs(coarse_proj_len) < max(epsilon * 3.0, 1e-8)
        coarse_slice = seg_coarse[coarse_mask]

    if len(coarse_slice) < 3:
        return cs_verts, proj_2d, 0

    coarse_vecs = coarse_slice - position
    coarse_proj_2d = np.column_stack([coarse_vecs @ tangent1, coarse_vecs @ tangent2])

    try:
        coarse_hull = ConvexHull(coarse_proj_2d)
    except Exception:
        return cs_verts, proj_2d, 0

    center = coarse_proj_2d.mean(axis=0)
    hull_pts = coarse_proj_2d[coarse_hull.vertices]
    if expansion is None:
        expansion = 1.80 if body_part in _LIMB_PARTS else 2.50
    expanded_hull = center + (hull_pts - center) * expansion
    inside = Path(expanded_hull).contains_points(proj_2d)

    if inside.sum() < 3:
        return cs_verts, proj_2d, 0

    return cs_verts[inside], proj_2d[inside], int(len(cs_verts) - inside.sum())


def _convex_hull_area(points_2d):
    """Return 2-D convex hull and area, with bounding-box fallback."""
    try:
        hull = ConvexHull(points_2d)
        return hull, hull.volume
    except Exception:
        lo, hi = points_2d.min(axis=0), points_2d.max(axis=0)
        return None, float(np.prod(hi - lo))


def _make_cross_section_candidate(vertices, joint1, unit_vec, position,
                                  t1, t2, seg_coarse, body_part,
                                  axial_extent, seg_len,
                                  axial_scale, length_scale,
                                  prior_expansion):
    """Build one filtered cross-section candidate for adaptive limb slicing."""
    epsilon = max(axial_extent * axial_scale, seg_len * length_scale)
    target = np.dot(position - joint1, unit_vec)
    proj_len = np.dot(vertices - joint1, unit_vec)
    mask = np.abs(proj_len - target) < epsilon
    cs_verts = vertices[mask]

    if len(cs_verts) < 3:
        return None

    vecs_2d = cs_verts - position
    proj_2d = np.column_stack([vecs_2d @ t1, vecs_2d @ t2])
    cs_verts, proj_2d, slice_reject_count = _filter_by_registered_slice_prior(
        cs_verts,
        proj_2d,
        seg_coarse,
        position,
        unit_vec,
        t1,
        t2,
        epsilon,
        body_part,
        expansion=prior_expansion,
    )

    if len(cs_verts) < 3:
        return None

    hull, area = _convex_hull_area(proj_2d)
    return {
        "epsilon": epsilon,
        "cs_verts": cs_verts,
        "proj_2d": proj_2d,
        "slice_reject_count": slice_reject_count,
        "hull": hull,
        "area": area,
        "settings": (axial_scale, length_scale, prior_expansion),
    }


def _choose_cross_section_candidate(vertices, joint1, unit_vec, position,
                                    t1, t2, seg_coarse, body_part,
                                    axial_extent, seg_len):
    """Pick stable cross-section candidate without allowing large spillover jumps."""
    if body_part in _LIMB_PARTS:
        settings = [
            (0.05, 0.035, 1.80),
            (0.06, 0.045, 2.20),
            (0.08, 0.055, 2.60),
        ]
        area_jump_limit = 1.8
    else:
        settings = [
            (0.03, 0.02, 2.50),
            (0.06, 0.05, 2.50),
        ]
        area_jump_limit = 2.5

    best_candidate = None
    previous_area = None
    for setting in settings:
        candidate = _make_cross_section_candidate(
            vertices, joint1, unit_vec, position,
            t1, t2, seg_coarse, body_part,
            axial_extent, seg_len,
            axial_scale=setting[0],
            length_scale=setting[1],
            prior_expansion=setting[2],
        )
        if candidate is None:
            continue

        if previous_area is not None and candidate["area"] > previous_area * area_jump_limit:
            break

        best_candidate = candidate
        previous_area = candidate["area"]

    if best_candidate is None:
        raise ValueError("Not enough cross-section vertices even with adaptive filtering.")

    return best_candidate


def calculate_cross_section(body_part, joints_json_path, segmentation_json_path,
                             original_vertices, registered_vertices, distance,
                             key_measure="relative", debug=False):
    """
    Calculate the cross-section area of *body_part* at *distance* along its
    principal axis.

    Parameters
    ----------
    body_part                    : str  e.g. "leftUpLeg"
    joints_json_path             : str  joints_original.json
    segmentation_json_path        : str  vertex segmentation JSON
    original_vertices             : (M,3)  original scan vertices
    registered_vertices           : (N,3)  registered SMPL vertices
    distance   : float  position along segment
    key_measure: "relative" (0-1 fraction) | "absolute" (raw-unit distance)
    debug      : bool  show 3-D + 2-D visualisation

    Returns
    -------
    dict with keys: body_part, joint1, joint2, segment_length,
                    measurement_position, distance, key_measure,
                    cross_section_area, num_vertices_used
    """
    # ── segmentation load ──────────────────────────────────────
    with open(segmentation_json_path, "r") as f:
        segmentation = json.load(f)
    if body_part not in segmentation:
        raise ValueError(f"Body part '{body_part}' not in segmentation. "
                         f"Available: {list(segmentation.keys())}")

    indices = segmentation[body_part]

    # ── axis-aware vertex selection for cross-section ───────────────────────
    # We need this AFTER loading joints so we can decompose into axial and
    # perpendicular components. Load joints first, then select vertices.
    if body_part not in BODY_PART_TO_JOINTS:
        raise ValueError(f"Body part '{body_part}' not in built-in joint mapping.")

    bp_to_joints = BODY_PART_TO_JOINTS
    joint1_name = bp_to_joints[body_part]["joint1"]
    joint2_name = bp_to_joints[body_part]["joint2"]

    if joint1_name is None:
        raise ValueError(f"joint1 is None for '{body_part}'.")

    with open(joints_json_path, "r") as f:
        joints_data = json.load(f)

    if joint1_name not in joints_data:
        raise ValueError(f"Joint '{joint1_name}' not in joints file.")
    joint1 = np.array(joints_data[joint1_name])

    if joint2_name is None:
        # fallback: use registered SMPL segment vertices to estimate joint2
        seg_coarse_tmp = registered_vertices[np.asarray(indices)]
        dists_tmp = np.linalg.norm(seg_coarse_tmp - joint1, axis=1)
        joint2 = seg_coarse_tmp[np.argmax(dists_tmp)]
        print(f"  Note: joint2 is None for '{body_part}'; using furthest vertex.")
    else:
        if joint2_name not in joints_data:
            raise ValueError(f"Joint '{joint2_name}' not in joints file.")
        joint2 = np.array(joints_data[joint2_name])

    direction = joint2 - joint1
    seg_len   = np.linalg.norm(direction)
    unit_vec  = direction / seg_len

    # Axis-aware selection:
    #   • Axial (along unit_vec): tight bounds matching SMPL segment extent + 5 %
    #     → keeps adjacent segments separate (e.g. spine1 vs spine2)
    #   • Perpendicular: generous bounds based on the SMPL segment's own
    #     perpendicular bounding-box diagonal × 2.5
    #     → captures the FULL circumference even when SMPL segment vertices
    #       only cover one side (posterior spine, hips, etc.)
    seg_coarse    = registered_vertices[np.asarray(indices)]
    seg_axial     = np.dot(seg_coarse - joint1, unit_vec)          # (K,)
    all_orig_axial = np.dot(original_vertices - joint1, unit_vec)  # (M,)

    seg_axial_extent = np.ptp(seg_axial)
    axial_lo    = seg_axial.min() - seg_axial_extent * 0.05
    axial_hi    = seg_axial.max() + seg_axial_extent * 0.05
    axial_mask  = (all_orig_axial >= axial_lo) & (all_orig_axial <= axial_hi)

    # Perpendicular components (vectors in the plane ⊥ to unit_vec)
    # Measure from the SEGMENT AXIS (not the vertex centroid).
    # This is the correct center for both cases:
    #   • Limbs: SMPL vertices ring around the axis at ~limb-radius.
    #     2× this radius stays well inside the contralateral limb territory.
    #   • Spine/hips: SMPL vertices only on the posterior surface, so they
    #     sit ~8–12 cm from the spine axis.  2× reaches the anterior surface.
    seg_perp  = seg_coarse        - joint1 - np.outer(seg_axial,      unit_vec)
    orig_perp = original_vertices - joint1 - np.outer(all_orig_axial, unit_vec)

    max_perp_from_axis  = np.linalg.norm(seg_perp,  axis=1).max()
    orig_perp_from_axis = np.linalg.norm(orig_perp, axis=1)

    # Limbs (arms/legs) sit entirely around the axis, so the SMPL radius
    # already covers the full circumference -> a tight multiplier prevents
    # bleeding into adjacent limbs. Torso/spine/hips need a wider multiplier
    # because SMPL vertices can sit mostly on one side of the segment axis.
    perp_multiplier = _segment_radius_multiplier(body_part)
    perp_mask       = orig_perp_from_axis <= max_perp_from_axis * perp_multiplier

    segment_tube_mask = axial_mask & perp_mask
    segment_tube_indices = np.where(segment_tube_mask)[0]
    filtered_indices, competitor_reject_count = _filter_competing_segments(
        segment_tube_indices,
        original_vertices,
        orig_perp_from_axis[segment_tube_indices],
        body_part,
        segmentation,
        bp_to_joints,
        joints_data,
        registered_vertices,
    )

    vertices = original_vertices[filtered_indices]
    if len(vertices) < 3:
        segment_tube_vertices = original_vertices[segment_tube_indices]
        if len(segment_tube_vertices) >= 3:
            print(f"  Note: competitor filtering left too few vertices for '{body_part}'; using segment tube only.")
            vertices = segment_tube_vertices
            competitor_reject_count = 0
        else:
            # Last-resort fallback
            _, vertices = map_to_high_resolution(registered_vertices, original_vertices,
                                                  indices, padding=0.30, debug=debug)

    if key_measure == "relative":
        if not (0.0 <= distance <= 1.0):
            raise ValueError("Relative distance must be in [0, 1].")
        position = joint1 + distance * direction
    elif key_measure == "absolute":
        position = joint1 + distance * unit_vec
    else:
        raise ValueError("key_measure must be 'relative' or 'absolute'.")

    # ── 2-D projection ──────────────────────────
    if   np.abs(unit_vec[0]) < np.abs(unit_vec[1]) and np.abs(unit_vec[0]) < np.abs(unit_vec[2]):
        t1 = np.array([0, -unit_vec[2],  unit_vec[1]])
    elif np.abs(unit_vec[1]) < np.abs(unit_vec[0]) and np.abs(unit_vec[1]) < np.abs(unit_vec[2]):
        t1 = np.array([-unit_vec[2], 0,  unit_vec[0]])
    else:
        t1 = np.array([-unit_vec[1],  unit_vec[0], 0])
    t1 /= np.linalg.norm(t1)
    t2  = np.cross(unit_vec, t1)

    # ── adaptive slab thickness and slice-prior filtering ───────────────────
    proj_len = np.dot(vertices - joint1, unit_vec)
    axial_extent = float(np.ptp(proj_len))
    candidate = _choose_cross_section_candidate(
        vertices,
        joint1,
        unit_vec,
        position,
        t1,
        t2,
        seg_coarse,
        body_part,
        axial_extent,
        seg_len,
    )
    cs_verts = candidate["cs_verts"]
    proj_2d = candidate["proj_2d"]
    slice_prior_reject_count = candidate["slice_reject_count"]
    hull = candidate["hull"]
    area = candidate["area"]
    epsilon = candidate["epsilon"]

    result = {
        "body_part":            body_part,
        "joint1":               joint1_name,
        "joint2":               joint2_name,
        "segment_length":       seg_len,
        "measurement_position": position.tolist(),
        "distance":             distance,
        "key_measure":          key_measure,
        "cross_section_area":   area,
        "num_vertices_used":    int(len(cs_verts)),
        "num_segment_tube_vertices": int(len(segment_tube_indices)),
        "num_vertices_rejected_by_competitors": int(competitor_reject_count),
        "num_vertices_rejected_by_slice_prior": int(slice_prior_reject_count),
        "adaptive_slab_epsilon": float(epsilon),
    }

    if debug:
        try:
            joints_arr = np.array([joints_data.get(n, [0, 0, 0]) for n in JOINT_NAMES])
            _, to_cm   = detect_unit_and_conversion(joints_arr)
            area_cm2   = round(area * (to_cm ** 2), 4)
        except Exception:
            area_cm2 = None
        visualize_cross_section(vertices, cs_verts, joint1, joint2, position,
                                 unit_vec, t1, t2, proj_2d, hull, body_part,
                                 joints_data=joints_data,
                                 full_body_vertices=registered_vertices,
                                 area_cm2=area_cm2)
    return result


def calculate_cross_sections(original_vertices, registered_vertices, joints_json_path,
                               segmentation_json_path, output_json_path,
                               cross_section_requests, visualize=False):
    """
    Compute cross-section areas (cm²) for the segments and positions
    specified in *cross_section_requests*, and append results to
    *output_json_path*.

    Parameters
    ----------
    cross_section_requests : dict
        ``{ body_part: {"distances": [d1, d2, ...], "key_measure": "relative"|"absolute"} }``
        Each *body_part* may list multiple distances; one result is produced
        per (body_part, distance) pair.
    visualize : bool
        If True, show a 3-D + 2-D plot for every measurement.

    Returns
    -------
    cross_sections_cm2 : dict   "<part>@<label>" → cm²  (None on failure)
    """
    with open(output_json_path, "r") as f:
        data = json.load(f)

    unit   = data.get("detected_input_unit", "mm")
    to_cm2 = {"mm": 0.1, "cm": 1.0, "m": 100.0}.get(unit, 0.1) ** 2

    cross_sections_cm2 = {}

    for body_part, spec in cross_section_requests.items():
        distances   = spec.get("distances", [0.50])
        key_measure = spec.get("key_measure", "relative")

        for dist in distances:
            if key_measure == "relative":
                label = f"{int(dist * 100)}pct"
            else:
                label = f"{dist:.3g}abs"
            key = f"{body_part}@{label}"

            try:
                res = calculate_cross_section(
                    body_part=body_part,
                    joints_json_path=joints_json_path,
                    segmentation_json_path=segmentation_json_path,
                    original_vertices=original_vertices,
                    registered_vertices=registered_vertices,
                    distance=dist,
                    key_measure=key_measure,
                    debug=visualize,
                )
                cross_sections_cm2[key] = round(res["cross_section_area"] * to_cm2, 4)
                print(f"  {key}: {cross_sections_cm2[key]:.4f} cm² (used {res['num_vertices_used']} vertices)")
            except Exception as e:
                print(f"  WARNING – skipping {key}: {e}")
                cross_sections_cm2[key] = None

    data["output_unit_area"]   = "cm^2"
    data["cross_sections_cm2"] = cross_sections_cm2

    with open(output_json_path, "w") as f:
        json.dump(data, f, indent=4)

    return cross_sections_cm2


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation  (dark-theme, pose-editor style)
# ─────────────────────────────────────────────────────────────────────────────

# Light-theme palette
_VIZ = {
    "bg_primary":   "#F5F5F5",   # figure background
    "bg_secondary": "#FFFFFF",   # axes background
    "text":         "#212121",   # primary text
    "text_dim":     "#616161",   # secondary labels
    "grid":         "#BDBDBD",   # grid / spine colour
    "segment":      "#1565C0",   # deep blue  – segment cloud
    "cs_glow":      "#E53935",   # red glow   – cross-section slab
    "cs_fill":      "#EF5350",   # light red  – cross-section fill
    "joint1":       "#2E7D32",   # dark green – proximal joint
    "joint2":       "#00838F",   # dark cyan  – distal joint
    "plane":        "#E65100",   # deep orange – cutting plane
    "hull_line":    "#212121",   # hull outline
    "hull_fill":    "#E53935",   # hull fill
    "pc_neg":       "#0277BD",   # blue  – body left side
    "pc_pos":       "#6D4C41",   # brown – body right side
}

# Base font sizes (labels at 2× → 18 pt, ticks at 2× → 16 pt, etc.)
_FS = {"title": 20, "label": 18, "tick": 16, "legend": 14, "annot": 18}


def visualize_cross_section(vertices, cross_section_vertices,
                             joint1, joint2, position, unit_vector,
                             tangent1, tangent2, projected_2d,
                             hull, body_part,
                             joints_data=None,
                             full_body_vertices=None,
                             area_cm2=None):
    """
    Light-themed 3-D + 2-D cross-section visualisation with SMPL skeleton.

    Parameters
    ----------
    vertices              : (K, 3)  body-part segment vertices
    cross_section_vertices: (M, 3)  slab vertices used for the measurement
    joint1 / joint2       : (3,)    proximal / distal joint positions
    position              : (3,)    cutting-plane centre
    unit_vector           : (3,)    segment axis direction
    tangent1 / tangent2   : (3,)    orthonormal in-plane basis vectors
    projected_2d          : (M, 2)  slab vertices projected onto the plane
    hull                  : scipy ConvexHull or None
    body_part             : str     segment name (for title)
    joints_data           : dict    raw joints dict {name: [x,y,z]} for skeleton
    area_cm2              : float or None – shown in the 2-D panel
    """
    # ── SMPL kinematic tree (22 joints, index = child, value = parent) ────────
    _KT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 12, 12, 13, 14, 16, 17, 18, 19]
    _BONE_COLORS = {
        "torso":     "#1565C0",   # deep blue
        "left_leg":  "#2E7D32",   # dark green
        "right_leg": "#00838F",   # dark cyan
        "left_arm":  "#C62828",   # dark red
        "right_arm": "#6A1B9A",   # dark purple
        "head":      "#E65100",   # deep orange
    }
    _PART_MAP = {
        0: "torso",     1: "left_leg",  2: "right_leg", 3: "torso",
        4: "left_leg",  5: "right_leg", 6: "torso",     7: "left_leg",
        8: "right_leg", 9: "torso",    10: "left_leg", 11: "right_leg",
       12: "torso",    13: "left_arm", 14: "right_arm", 15: "head",
       16: "left_arm", 17: "right_arm",18: "left_arm", 19: "right_arm",
       20: "left_arm", 21: "right_arm",
    }

    figure_dpi = float(plt.rcParams.get("figure.dpi", 100.0))
    fig = plt.figure(figsize=get_adaptive_figure_size(dpi=figure_dpi), facecolor=_VIZ["bg_primary"])
    fig.suptitle(f"Cross-section  ·  {body_part}", fontsize=_FS["title"] + 2,
                 fontweight="500", color=_VIZ["text"], y=0.97)

    # ── 3-D panel ────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(121, projection="3d")
    ax3.set_facecolor(_VIZ["bg_secondary"])
    ax3.xaxis.pane.fill = ax3.yaxis.pane.fill = ax3.zaxis.pane.fill = False
    for pane in (ax3.xaxis.pane, ax3.yaxis.pane, ax3.zaxis.pane):
        pane.set_edgecolor("none")
    ax3.grid(False)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
    ax3.set_xlabel(""); ax3.set_ylabel(""); ax3.set_zlabel("")
    ax3.xaxis.line.set_color("none")
    ax3.yaxis.line.set_color("none")
    ax3.zaxis.line.set_color("none")
    ax3.set_title("3-D View", fontsize=_FS["title"], fontweight="500",
                  color=_VIZ["text"], pad=8)

    # full registered body cloud (downsampled for speed)
    if full_body_vertices is not None and len(full_body_vertices) > 0:
        step = max(1, len(full_body_vertices) // 8000)
        fv   = full_body_vertices[::step]
        ax3.scatter(*fv.T, c=_VIZ["segment"], s=4, alpha=0.30,
                    edgecolors="none", label="Body cloud")

    # cross-section slab
    ax3.scatter(*cross_section_vertices.T, c=_VIZ["cs_glow"], s=80, alpha=0.25,
                edgecolors="none")
    ax3.scatter(*cross_section_vertices.T, c=_VIZ["cs_fill"],  s=28, alpha=0.95,
                edgecolors=_VIZ["text"], linewidths=0.5, label="Cross-section slab")

    # joints
    ax3.scatter(*joint1, c=_VIZ["joint1"], s=200, zorder=5, label="Proximal joint")
    ax3.scatter(*joint2, c=_VIZ["joint2"], s=200, zorder=5, label="Distal joint")
    ax3.scatter(*position, c=_VIZ["plane"], s=160, marker="D", zorder=6,
                label="Cutting plane")

    # segment axis arrow
    seg_len = np.linalg.norm(joint2 - joint1)
    ax3.quiver(*position, *(unit_vector * seg_len * 0.12),
               color=_VIZ["plane"], linewidth=2.0, arrow_length_ratio=0.3)

    # cutting-plane quad
    scale   = np.array([np.ptp(vertices[:, d]) for d in range(3)]).max() * 0.38
    corners = np.array([
        position + tangent1 * scale + tangent2 * scale,
        position + tangent1 * scale - tangent2 * scale,
        position - tangent1 * scale - tangent2 * scale,
        position - tangent1 * scale + tangent2 * scale,
    ])
    ax3.add_collection3d(Poly3DCollection([corners], alpha=0.18,
                                           color=_VIZ["plane"],
                                           edgecolor=_VIZ["plane"],
                                           linewidth=1.5))

    # ── skeleton overlay ──────────────────────────────────────────────────────
    if joints_data is not None:
        jpts = {}   # index → np.array([x,y,z])
        for i, name in enumerate(JOINT_NAMES):
            if name in joints_data:
                jpts[i] = np.array(joints_data[name])

        # bones
        for child_i, parent_i in enumerate(_KT):
            if parent_i == -1:
                continue
            if child_i in jpts and parent_i in jpts:
                p, c = jpts[parent_i], jpts[child_i]
                col  = _BONE_COLORS.get(_PART_MAP.get(child_i, "torso"), "#888888")
                ax3.plot([p[0], c[0]], [p[1], c[1]], [p[2], c[2]],
                         c=col, linewidth=2.5, alpha=0.85, zorder=4)

        # joint dots
        for i, pt in jpts.items():
            col = _BONE_COLORS.get(_PART_MAP.get(i, "torso"), "#888888")
            ax3.scatter(*pt, c=col, s=120, zorder=5, edgecolors="white", linewidths=0.8)

    # equal-aspect bounding box – frame around full body if available
    ref = full_body_vertices if (full_body_vertices is not None
                                  and len(full_body_vertices) > 0) else vertices
    spans = [np.ptp(ref[:, d]) for d in range(3)]
    mids  = [(ref[:, d].max() + ref[:, d].min()) / 2 for d in range(3)]
    # expand to also cover skeleton joints
    if joints_data is not None and jpts:
        all_jpts = np.array(list(jpts.values()))
        for d in range(3):
            lo = min(vertices[:, d].min(), all_jpts[:, d].min())
            hi = max(vertices[:, d].max(), all_jpts[:, d].max())
            spans[d] = hi - lo
            mids[d]  = (lo + hi) / 2
    r = max(spans) / 2 * 1.05
    ax3.set_xlim(mids[0] - r, mids[0] + r)
    ax3.set_ylim(mids[1] - r, mids[1] + r)
    ax3.set_zlim(mids[2] - r, mids[2] + r)
    ax3.set_box_aspect([1, 1, 1])
    ax3.view_init(elev=20, azim=30)

    ax3.legend(fontsize=_FS["legend"], loc="upper left",
               facecolor=_VIZ["bg_secondary"],
               edgecolor=_VIZ["grid"], labelcolor=_VIZ["text"])

    # ── 2-D panel ─────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(122)
    ax2.set_facecolor("white")
    ax2.set_title("2-D Cross-section", fontsize=_FS["title"], fontweight="500",
                  color=_VIZ["text"], pad=8)
    ax2.set_xlabel("")
    ax2.set_ylabel("")
    ax2.tick_params(colors=_VIZ["text_dim"], labelsize=_FS["tick"])
    for spine in ax2.spines.values():
        spine.set_edgecolor(_VIZ["grid"])
    ax2.grid(True, color=_VIZ["grid"], linewidth=0.5, linestyle="--")
    ax2.set_axisbelow(True)

    # projected slab points
    ax2.scatter(*projected_2d.T, c=_VIZ["cs_glow"], s=70,  alpha=0.25,
                edgecolors="none")
    ax2.scatter(*projected_2d.T, c=_VIZ["cs_fill"],  s=24, alpha=0.90,
                edgecolors=_VIZ["text"], linewidths=0.4, label="Projected vertices")

    if hull is not None:
        hull_pts = np.vstack([projected_2d[hull.vertices],
                               projected_2d[hull.vertices[0]]])
        ax2.plot(hull_pts[:, 0], hull_pts[:, 1],
                 color=_VIZ["hull_line"], linewidth=2.5, label="Convex hull")

        from matplotlib.patches import Polygon as MplPolygon
        poly = MplPolygon(projected_2d[hull.vertices],
                          closed=True, facecolor=_VIZ["hull_fill"],
                          edgecolor="none", alpha=0.20)
        ax2.add_patch(poly)

        # area – always in cm²
        if area_cm2 is not None:
            area_str = f"Area = {area_cm2:.2f} cm²"
        else:
            area_str = f"Area ≈ {hull.volume:.4f} (raw units²)"
        ax2.text(0.04, 0.96, area_str,
                 transform=ax2.transAxes, fontsize=_FS["annot"], fontweight="bold",
                 color=_VIZ["text"], verticalalignment="top",
                 bbox=dict(facecolor="white", edgecolor=_VIZ["grid"],
                           alpha=0.92, boxstyle="round,pad=0.4"))

    ax2.set_aspect("equal", adjustable="box")
    ax2.legend(fontsize=_FS["legend"], facecolor="white",
               edgecolor=_VIZ["grid"], labelcolor=_VIZ["text"])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()
