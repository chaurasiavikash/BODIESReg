# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Spatial correspondence utilities for registered scan and SMPL vertices.
"""

import json
import os
import time

import numpy as np


def spatial_filter_correspondence(smpl_vertices, input_vertices, scale_factor=50.0, density_threshold=30000 ):
    """Choose sparse or dense spatial correspondence search based on scan size."""
    num_vertices = len(input_vertices)

    # Dense scans need one-to-one assignment. Smaller scans use faster local search.
    if num_vertices > density_threshold:
        correspondence = spatial_filter_correspondence_dense(smpl_vertices, input_vertices, scale_factor)
    else:
        correspondence = spatial_filter_correspondence_sparse(smpl_vertices, input_vertices, scale_factor)

    return correspondence



def spatial_filter_correspondence_dense(smpl_vertices, aligned_input_vertices, scale_factor=50.0):
    """
    Establish correspondence between SMPL vertices and a much larger aligned input mesh
    using spatial filtering to reduce computational cost.

    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices (M >> N)
        scale_factor: Factor to divide the model height by to determine search radius

    Returns:
        correspondence: numpy array of shape (N,) where correspondence[i] gives the index in
                       aligned_input_vertices that corresponds to smpl_vertices[i]
    """
    n_smpl_vertices = smpl_vertices.shape[0]
    n_input_vertices = aligned_input_vertices.shape[0]

    print(f"Finding correspondence between {n_smpl_vertices} SMPL vertices and {n_input_vertices} input vertices")
    start_time = time.time()

    # Calculate model height and search scale
    min_z = np.min(smpl_vertices[:, 2])
    max_z = np.max(smpl_vertices[:, 2])
    model_height = max_z - min_z
    search_scale = model_height / scale_factor

    print(f"Model height: {model_height:.4f}")
    print(f"Search scale: {search_scale:.4f}")

    # Initialize correspondence array
    correspondence = np.full(n_smpl_vertices, -1, dtype=np.int32)

    # Keep track of which input vertices have been assigned
    assigned_input_vertices = np.zeros(n_input_vertices, dtype=bool)

    # Count of SMPL vertices that had to expand their search radius
    expanded_search_count = 0

    # Process each SMPL vertex
    for i in range(n_smpl_vertices):
        if i % 100 == 0:  # Progress reporting
            elapsed = time.time() - start_time
            print(f"Processing vertex {i}/{n_smpl_vertices} ({i/n_smpl_vertices*100:.1f}%) - Elapsed time: {elapsed:.2f}s")

        # Get current SMPL vertex coordinates
        x, y, z = smpl_vertices[i]

        # Initial search scale
        current_scale = search_scale
        max_attempts = 5  # Maximum number of times to expand search radius
        attempts = 0
        found_match = False

        while not found_match and attempts < max_attempts:
            # Create bounding box for spatial filtering
            x_min, x_max = x - current_scale, x + current_scale
            y_min, y_max = y - current_scale, y + current_scale
            z_min, z_max = z - current_scale, z + current_scale

            # Find vertices within the bounding box that haven't been assigned yet
            within_box = (
                (aligned_input_vertices[:, 0] >= x_min) &
                (aligned_input_vertices[:, 0] <= x_max) &
                (aligned_input_vertices[:, 1] >= y_min) &
                (aligned_input_vertices[:, 1] <= y_max) &
                (aligned_input_vertices[:, 2] >= z_min) &
                (aligned_input_vertices[:, 2] <= z_max) &
                ~assigned_input_vertices
            )

            # Get indices of vertices within the box
            candidate_indices = np.where(within_box)[0]

            if len(candidate_indices) > 0:
                # Calculate distances to all candidates
                candidate_vertices = aligned_input_vertices[candidate_indices]
                distances = np.linalg.norm(candidate_vertices - smpl_vertices[i], axis=1)

                # Find the closest
                min_idx = np.argmin(distances)
                closest_idx = candidate_indices[min_idx]

                # Assign correspondence and mark as used
                correspondence[i] = closest_idx
                assigned_input_vertices[closest_idx] = True
                found_match = True
            else:
                # No unassigned vertices in the box, increase search radius
                current_scale *= 1.5
                attempts += 1

                if attempts > 1:  # Only count as expanded if had to expand more than once
                    expanded_search_count += 1

        # If still no match found after max attempts, find the closest unassigned vertex globally
        if not found_match:
            print(f"Warning: No match found within expanded box for SMPL vertex {i}. Performing global search.")

            # Get all unassigned vertices
            unassigned_indices = np.where(~assigned_input_vertices)[0]

            if len(unassigned_indices) == 0:
                raise ValueError("No unassigned input vertices left!")

            # Calculate distances to all unassigned vertices
            unassigned_vertices = aligned_input_vertices[unassigned_indices]
            distances = np.linalg.norm(unassigned_vertices - smpl_vertices[i], axis=1)

            # Find the closest
            min_idx = np.argmin(distances)
            closest_idx = unassigned_indices[min_idx]

            # Assign correspondence and mark as used
            correspondence[i] = closest_idx
            assigned_input_vertices[closest_idx] = True

    # Report results
    elapsed_time = time.time() - start_time
    print(f"Correspondence completed in {elapsed_time:.2f} seconds")
    print(f"Vertices that required expanded search: {expanded_search_count}/{n_smpl_vertices} ({expanded_search_count/n_smpl_vertices*100:.1f}%)")

    # Verify the correspondence
    if np.any(correspondence == -1):
        print(f"WARNING: {np.sum(correspondence == -1)}/{n_smpl_vertices} SMPL vertices were not assigned!")

    if len(np.unique(correspondence)) != n_smpl_vertices:
        print(f"WARNING: Only {len(np.unique(correspondence))}/{n_smpl_vertices} unique input vertices were assigned!")

    return correspondence

def spatial_filter_correspondence_sparse(smpl_vertices, aligned_input_vertices, scale_factor=10.0):
    """
    Establish correspondence between SMPL vertices and a much larger aligned input mesh
    using spatial filtering. Assumes meshes are well-aligned.

    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices (M >> N)
        scale_factor: Factor to divide the model height by to determine search radius

    Returns:
        correspondence: numpy array of shape (N,) where correspondence[i] gives the index in
                       aligned_input_vertices that corresponds to smpl_vertices[i]
    """
    n_smpl_vertices = smpl_vertices.shape[0]
    n_input_vertices = aligned_input_vertices.shape[0]

    print(f"Finding correspondence between {n_smpl_vertices} SMPL vertices and {n_input_vertices} input vertices")
    start_time = time.time()

    # Calculate model height and search scale
    model_height = np.max(smpl_vertices, axis=0) - np.min(smpl_vertices, axis=0)
    search_radius = np.max(model_height) / scale_factor

    print(f"Model dimensions: {model_height}")
    print(f"Search radius: {search_radius:.4f}")

    # Initialize correspondence array
    correspondence = np.full(n_smpl_vertices, -1, dtype=np.int32)

    # Process each SMPL vertex - simple local search
    for i in range(n_smpl_vertices):
        if i % 500 == 0:  # Progress reporting
            elapsed = time.time() - start_time
            print(f"Processing vertex {i}/{n_smpl_vertices} ({i/n_smpl_vertices*100:.1f}%) - Elapsed: {elapsed:.2f}s")

        # Current SMPL vertex
        smpl_vertex = smpl_vertices[i]

        # Find vertices within search radius
        distances = np.linalg.norm(aligned_input_vertices - smpl_vertex, axis=1)
        within_radius = distances <= search_radius

        if np.any(within_radius):
            # Find closest vertex within radius
            candidate_indices = np.where(within_radius)[0]
            candidate_distances = distances[candidate_indices]
            closest_idx = candidate_indices[np.argmin(candidate_distances)]
            correspondence[i] = closest_idx
        else:
            # If nothing within radius, just take the globally closest
            # This should rarely happen if meshes are well-aligned
            correspondence[i] = np.argmin(distances)

    # Report results
    elapsed_time = time.time() - start_time
    print(f"Correspondence completed in {elapsed_time:.2f} seconds")

    # Verify the correspondence
    unassigned_count = np.sum(correspondence == -1)
    if unassigned_count > 0:
        print(f"WARNING: {unassigned_count}/{n_smpl_vertices} SMPL vertices were not assigned!")
    else:
        print(f"All {n_smpl_vertices} SMPL vertices successfully assigned")

    # Check for duplicate assignments (expected since M >> N)
    unique_assignments = len(np.unique(correspondence))
    print(f"Unique input vertices used: {unique_assignments}/{n_smpl_vertices} (duplicates are normal)")

    return correspondence


def map_smpl_indices_with_correspondence(smpl_json_path, output_json_path, correspondence_array):
    """
    Map SMPL indices to new indices using a correspondence array and save to a new JSON file.

    Args:
        smpl_json_path (str): Path to the original SMPL JSON file containing indices
        output_json_path (str): Path where the new JSON file will be saved
        correspondence_array (np.ndarray or list): Array containing the mapping from SMPL indices
                                                  to new indices

    Returns:
        dict: The mapped JSON data
    """

    # Load the SMPL JSON file
    try:
        with open(smpl_json_path, 'r') as f:
            smpl_data = json.load(f)
    except Exception as e:
        print(f"Error loading SMPL JSON file: {e}")
        return None

    # Convert correspondence_array to numpy array if it's not already
    if not isinstance(correspondence_array, np.ndarray):
        correspondence_array = np.array(correspondence_array)

    # Create a new dictionary to store the mapped data
    mapped_data = {}

    # Iterate through the SMPL data and replace indices
    for key, value in smpl_data.items():
        if isinstance(value, list):
            # If the value is a list of indices
            mapped_indices = []
            for idx in value:
                if isinstance(idx, int) and 0 <= idx < len(correspondence_array):
                    mapped_indices.append(int(correspondence_array[idx]))
                else:
                    # If it's not an index or out of bounds, keep it as is
                    mapped_indices.append(idx)
            mapped_data[key] = mapped_indices
        elif isinstance(value, int) and 0 <= value < len(correspondence_array):
            # If the value is a single index
            mapped_data[key] = int(correspondence_array[value])
        else:
            # For non-index values (strings, nested objects, etc.), keep them as is
            mapped_data[key] = value

    # Save the mapped data to the output JSON file
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)

        with open(output_json_path, 'w') as f:
            json.dump(mapped_data, f, indent=2)
        print(f"Successfully saved mapped data to {output_json_path}")
    except Exception as e:
        print(f"Error saving mapped JSON file: {e}")

    return mapped_data
