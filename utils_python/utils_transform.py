# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Mesh loading, unit normalization, alignment, and transform utilities.
"""

import copy
import json
import os

import numpy as np
import open3d as o3d
import pymeshlab
import torch

from utils_python.utils_mesh import load_o3d_mesh_vertices_safe


def apply_inverse_transformation(vertices, transform_params, transform_UI = False):
    """
    Apply the inverse of all transformations to get back to the original vertices.

    Args:
        vertices: Numpy array of vertices to inverse transform
        transform_params: Transformation parameters dictionary from load_align_and_transform_mesh_with_mass_preservation

    Returns:
        inverse_transformed_vertices: Vertices after applying inverse transformations
    """



    if isinstance(vertices, torch.Tensor):
        is_tensor = True
        device = vertices.device
        transformed_vertices = vertices.clone()
    else:
        is_tensor = False
        transformed_vertices = vertices.copy()



    print("Applying inverse transformations...")
    transformed_vertices = vertices.copy()


    # Forward manual order is base transform first, then UI transform.
    # Inverse order must therefore be UI inverse first, then base inverse.
    # Forward UI order is scale -> rotation -> translation.
    if transform_UI not in (False, None):
        # Extract transformation parameters
        ui_params = transform_UI

        # 1. Inverse of translation (subtract instead of add)
        if 'translation' in ui_params and any(t != 0 for t in ui_params['translation']):
            transformed_vertices -= np.array(ui_params['translation'])

        # Forward UI rotation/scaling are centered on the mesh centroid used
        # when applying transformation_UI. Reuse that same centroid for joints.
        if 'centroid' in ui_params:
            centroid = np.asarray(ui_params['centroid'], dtype=transformed_vertices.dtype)
        else:
            centroid = np.mean(transformed_vertices, axis=0)

        # 2. Inverse of rotation
        if 'rotation' in ui_params and any(r != 0 for r in ui_params['rotation']):
            rotation = ui_params['rotation']

            # Create rotation matrices for X, Y, and Z axes (same as forward transformation)
            rx = np.array([
                [1, 0, 0],
                [0, np.cos(rotation[0]), -np.sin(rotation[0])],
                [0, np.sin(rotation[0]), np.cos(rotation[0])]
            ])

            ry = np.array([
                [np.cos(rotation[1]), 0, np.sin(rotation[1])],
                [0, 1, 0],
                [-np.sin(rotation[1]), 0, np.cos(rotation[1])]
            ])

            rz = np.array([
                [np.cos(rotation[2]), -np.sin(rotation[2]), 0],
                [np.sin(rotation[2]), np.cos(rotation[2]), 0],
                [0, 0, 1]
            ])

            # Combine the rotations in REVERSE order (rz @ ry @ rx becomes rx.T @ ry.T @ rz.T)
            # Note: The inverse of a rotation matrix is its transpose
            R_inverse = rx.T @ ry.T @ rz.T

            # Apply inverse rotation around centroid
            transformed_vertices = (transformed_vertices - centroid) @ R_inverse.T + centroid

        # 3. Inverse of scale (divide instead of multiply)
        if 'scale' in ui_params and ui_params['scale'] != 1.0:
            scale_factor = ui_params['scale']
            transformed_vertices = (transformed_vertices - centroid) / scale_factor + centroid

        print("UI transformation inversions applied.")


    if transform_params is None:
        if is_tensor:
            return torch.tensor(transformed_vertices, device=device)
        return transformed_vertices

    ### Step 2: Inverse of transformation due to automatic alignment
    # Extract transformation parameters
    target_centroid  = np.asarray(transform_params['target_centroid'])
    source_centroid  = np.asarray(transform_params['source_centroid'])
    rotation_matrix1 = np.asarray(transform_params['rotation_matrix1'])
    rotation_matrix2 = np.asarray(transform_params['rotation_matrix2'])
    rotation_matrix3 = np.asarray(transform_params['rotation_matrix3'])
    scale_factor     = transform_params['scale_factor']
    mass_scale_factor = transform_params.get('mass_scale_factor', 1.0)

    # Calculate current centroid
    current_centroid = np.mean(transformed_vertices, axis=0)

    # 1. First, undo the mass-preserving scale which is centered on target_centroid
    if 'mass_scale_factor' in transform_params:
        # Center vertices on target centroid
        centered = transformed_vertices - target_centroid
        # Apply inverse scaling
        inverse_mass_scaled = centered / mass_scale_factor
        # Move back to target centroid
        transformed_vertices = inverse_mass_scaled + target_centroid

    # 2. Undo additional translations (in reverse order)
    if 'translations' in transform_params and transform_params['translations']:
        for translation in reversed(transform_params['translations']):
            translation_vector = translation['vector']
            transformed_vertices = transformed_vertices - translation_vector

    # 3. Determine and undo final alignment translation
    if 'minmax_translation' in transform_params:
        # Remove min-max translation
        minmax_translation = transform_params['minmax_translation']
        transformed_vertices = transformed_vertices - minmax_translation
    elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
        # Remove min values offset
        min_values_offset = transform_params['min_values_offset']
        transformed_vertices = transformed_vertices - min_values_offset
    else:
        # For centroid-based alignment:

        # First remove the target_centroid translation
        intermediate_vertices = transformed_vertices - target_centroid

        # Remove central axis alignment if present
        if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
            central_axis = transform_params['central_axis']
            alignment_offset = transform_params['alignment_offset']
            offset_vector = alignment_offset * central_axis
            transformed_vertices = intermediate_vertices - offset_vector
        else:
            transformed_vertices = intermediate_vertices

    # 4. Inverse of original scaling
    transformed_vertices = transformed_vertices / scale_factor

    # 5. Inverse of three rotations (in reverse order)
    transformed_vertices = transformed_vertices @ rotation_matrix3
    transformed_vertices = transformed_vertices @ rotation_matrix2
    transformed_vertices = transformed_vertices @ rotation_matrix1

    # 6. Add back the source centroid
    inverse_transformed_vertices = transformed_vertices + source_centroid

    # Step 2 converts raw scan coordinates to meters before alignment.
    # Undo that unit conversion here so saved original-frame outputs match
    # the input scan coordinate system and units.
    unit_scale_to_meters = transform_params.get('unit_scale_to_meters', 1.0)
    if unit_scale_to_meters not in (0, 1.0):
        inverse_transformed_vertices = inverse_transformed_vertices / unit_scale_to_meters

    # Calculate and print centroid error for verification
    reconstructed_centroid = np.mean(inverse_transformed_vertices, axis=0)
    original_centroid = source_centroid / unit_scale_to_meters if unit_scale_to_meters not in (0, 1.0) else source_centroid
    centroid_error = np.linalg.norm(reconstructed_centroid - original_centroid)
    print(f"Centroid error after inverse transformation: {centroid_error:.9f}")
    0
    # At the end of the function
    if is_tensor:
        return torch.tensor(inverse_transformed_vertices, device=device)
    else:
        return inverse_transformed_vertices



def apply_transformation_to_mesh_UI(config,mesh, transformation,target_count=10000):
    """
    Apply a transformation to a mesh using parameters from VertexAlignerGUI.

    Args:
        mesh: Open3D mesh object to transform
        transformation: Dictionary containing transformation parameters
            'translation': [tx, ty, tz] - optional
            'rotation': [rx, ry, rz] in radians - optional
            'scale': scale factor - optional

    Returns:
        transformed_mesh: Transformed Open3D mesh
    """

    # Create a deep copy of the mesh to avoid modifying the original
    transformed_mesh = copy.deepcopy(mesh)

    # Get mesh vertices as numpy array
    vertices = np.asarray(transformed_mesh.vertices)

    # Calculate centroid once for use in rotation and scaling
    centroid = np.mean(vertices, axis=0)
    transformation['centroid'] = centroid

    # Initialize transformed vertices with original
    transformed_vertices = vertices.copy()

    # Apply scale if present
    if 'scale' in transformation and transformation['scale'] != 1.0:
        scale_factor = transformation['scale']
        transformed_vertices = (transformed_vertices - centroid) * scale_factor + centroid

    # Apply rotation if present
    if 'rotation' in transformation and any(r != 0 for r in transformation['rotation']):
        rotation = transformation['rotation']

        # Create rotation matrices for X, Y, and Z axes
        rx = np.array([
            [1, 0, 0],
            [0, np.cos(rotation[0]), -np.sin(rotation[0])],
            [0, np.sin(rotation[0]), np.cos(rotation[0])]
        ])

        ry = np.array([
            [np.cos(rotation[1]), 0, np.sin(rotation[1])],
            [0, 1, 0],
            [-np.sin(rotation[1]), 0, np.cos(rotation[1])]
        ])

        rz = np.array([
            [np.cos(rotation[2]), -np.sin(rotation[2]), 0],
            [np.sin(rotation[2]), np.cos(rotation[2]), 0],
            [0, 0, 1]
        ])

        # Combine the rotations (order: XYZ)
        R = rz @ ry @ rx

        # Apply rotation around centroid
        transformed_vertices = (transformed_vertices - centroid) @ R.T + centroid

    # Apply translation if present
    if 'translation' in transformation and any(t != 0 for t in transformation['translation']):
        transformed_vertices += np.array(transformation['translation'])

    # Update the mesh with transformed vertices
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)

    # Recalculate normals
    transformed_mesh.compute_vertex_normals()

    num_original_vertices = len(transformed_vertices)   ## number of vertices in the original mesh

    aligned_vertices = downsample_original_vertices(
        transformed_mesh, config, num_original_vertices, target_count
    )
    ## derive aligned vertices from transformed_mesh


    return transformed_mesh, aligned_vertices


def _load_mass_preservation_input_mesh(config):
    """Load source mesh with Open3D and keep faces/colors for later export."""

    print(f"Loading mesh file: {config.obj_file}")
    extension = config.obj_file.split('.')[-1].lower()
    original_mesh, original_vertices, original_faces, original_colors = load_o3d_mesh_vertices_safe(config.obj_file)

    if original_colors is not None:
        print(f"Original {extension} mesh has vertex colors - these will be preserved")
    else:
        print(f"Original {extension} mesh does not have vertex colors; using gray default")

    return original_mesh, original_vertices, original_faces, original_colors


def detect_mesh_unit_and_scale_to_meters(vertices, input_unit="auto"):
    """
    Resolve scan unit and return its conversion factor to meters.

    Automatic detection uses robust full-body extent. Explicit units bypass
    detection but still report implausible converted extents.
    """

    input_unit = str(input_unit).lower()
    unit_scales = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    if input_unit not in ("auto", *unit_scales):
        raise ValueError(
            f"Unsupported input unit '{input_unit}'. Use 'auto', 'm', 'cm', or 'mm'."
        )

    robust_min = np.percentile(vertices, 1, axis=0)
    robust_max = np.percentile(vertices, 99, axis=0)
    robust_extent = robust_max - robust_min
    max_extent = float(np.max(robust_extent))

    if input_unit != "auto":
        detected_unit = input_unit
    elif max_extent >= 500:
        detected_unit = "mm"
    elif max_extent >= 10:
        detected_unit = "cm"
    else:
        detected_unit = "m"

    unit_scale_to_meters = unit_scales[detected_unit]
    converted_extent = robust_extent * unit_scale_to_meters
    converted_max_extent = max_extent * unit_scale_to_meters

    if not 0.5 <= converted_max_extent <= 3.0:
        message = (
            f"Scan extent becomes {converted_max_extent:.3f} m when interpreted as "
            f"'{detected_unit}', outside expected full-body range 0.5-3.0 m."
        )
        if input_unit == "auto":
            raise ValueError(
                f"{message} Set INPUT_UNIT explicitly to 'm', 'cm', or 'mm'."
            )
        print(f"WARNING: {message}")

    print(f"Detected scan unit: {detected_unit} (scale to meters: {unit_scale_to_meters})")
    print(f"Robust scan extent before unit conversion: {robust_extent}")
    print(f"Robust scan extent after unit conversion: {converted_extent} m")
    return detected_unit, unit_scale_to_meters


def _convert_mass_preservation_mesh_to_meters(original_mesh, original_vertices, input_unit="auto"):
    """Convert raw scan coordinates to meters before any alignment math."""

    detected_unit, unit_scale_to_meters = detect_mesh_unit_and_scale_to_meters(
        original_vertices, input_unit=input_unit
    )
    if unit_scale_to_meters != 1.0:
        original_vertices = original_vertices * unit_scale_to_meters
        original_mesh.vertices = o3d.utility.Vector3dVector(original_vertices)

    return original_mesh, original_vertices, detected_unit, unit_scale_to_meters


def _downsample_mass_preservation_alignment_vertices(original_vertices, config, target_count):
    """Choose lightweight vertex set for estimating alignment parameters."""
    input_count = len(original_vertices)
    print(f"Loaded mesh with {input_count} vertices, target: {target_count}")

    if input_count > target_count and input_count > 15000:
        print("Downsampling for alignment calculation...")
        return downsample_original_vertices(
            original_vertices, config, input_count, target_count
        )

    print(f"Skipping downsampling (input_count={input_count} not significantly above target={target_count})")
    return original_vertices.copy()


def _calculate_mass_preservation_transform_params(downsampled_for_alignment, smpl_vertices):
    """Estimate base original-to-SMPL transform after unit normalization."""
    print("Calculating alignment parameters...")
    aligned_vertices_temp, transform_params = align_and_get_transform(
        downsampled_for_alignment, smpl_vertices
    )

    print("Skipping mass-preserving scaling after unit normalization.")
    transform_params['mass_scale_factor'] = 1.0
    transform_params['mass_volume_ratio'] = 1.0
    transform_params['mass_method'] = 'unit_normalized_identity'

    return transform_params


def _build_mass_preserved_transformed_mesh(original_mesh, original_vertices, original_colors,
                                           transform_params, smpl_vertices):
    """Apply base transform to high-resolution mesh and preserve mesh properties."""

    print("Applying complete transformation to high-resolution mesh...")
    transformed_vertices = apply_full_transformation(original_vertices, transform_params, smpl_vertices)

    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    copy_mesh_properties(original_mesh, transformed_mesh, original_colors)

    return transformed_mesh, transformed_vertices


def _downsample_mass_preserved_transformed_mesh(transformed_mesh, transformed_vertices,
                                                config, target_count):
    """Return registration vertices after high-resolution transform is applied."""

    print("Final downsampling of transformed mesh...")
    num_original_vertices = len(transformed_vertices)   ## number of vertices in the original mesh

    if num_original_vertices > target_count and num_original_vertices > 15000:
        return downsample_original_vertices(
            transformed_mesh, config, num_original_vertices, target_count
        ), num_original_vertices

    print(f"Skipping final downsampling (input_count={num_original_vertices} not significantly above target={target_count})")
    return np.asarray(transformed_mesh.vertices), num_original_vertices


def load_align_and_transform_mesh_with_mass_preservation(config, smpl_vertices, target_count=10000):
    """
    Load scan, normalize units, estimate base transform, and return SMPL-frame vertices.

    Downsampling is used only for speed. The estimated transform is applied to the
    high-resolution mesh before final registration vertices are selected.
    """

    target_count = target_count or 10000

    original_mesh, original_vertices, original_faces, original_colors = _load_mass_preservation_input_mesh(config)
    raw_original_vertices = original_vertices.copy()
    original_mesh, original_vertices, detected_unit, unit_scale_to_meters = _convert_mass_preservation_mesh_to_meters(
        original_mesh, original_vertices, input_unit=config.input_unit
    )

    downsampled_for_alignment = _downsample_mass_preservation_alignment_vertices(
        original_vertices, config, target_count
    )

    transform_params = _calculate_mass_preservation_transform_params(
        downsampled_for_alignment, smpl_vertices
    )
    transform_params['detected_unit'] = detected_unit
    transform_params['unit_scale_to_meters'] = unit_scale_to_meters

    transformed_mesh, transformed_vertices = _build_mass_preserved_transformed_mesh(
        original_mesh, original_vertices, original_colors, transform_params, smpl_vertices
    )

    aligned_vertices, num_original_vertices = _downsample_mass_preserved_transformed_mesh(
        transformed_mesh, transformed_vertices, config, target_count
    )

    # Dense meshes are saved as point clouds for downstream images to keep memory low.
    if  num_original_vertices > 30000:
        original_faces = None

    # Source centroid must match meter-space vertices used for inverse transforms.
    transform_params ['source_centroid']=  np.mean(original_vertices,axis=0)

    print("transformation of input to smpl complete. returning results.")
    return aligned_vertices, raw_original_vertices, original_colors, transformed_mesh, original_faces, transform_params


def load_transformation_json(transformation):
    """Load a saved transformation JSON path, or pass through an existing dict."""

    if transformation in (False, None):
        return False
    if isinstance(transformation, dict):
        return dict(transformation)
    if isinstance(transformation, (str, os.PathLike)):
        with open(transformation, 'r') as f:
            return json.load(f)
    raise TypeError(f"Unsupported transformation type: {type(transformation)}")


def load_and_apply_transformation(config, smpl_vertices, custom_transformation, custom_transformation_UI, target_count=10000):
    """
    Load scan and apply saved base/UI transforms instead of estimating Step 2 again.

    Used for batch scans acquired in the same coordinate system. Forward order is
    base transformation first, then optional UI transformation.
    """

    target_count = target_count or 10000

    original_mesh, original_vertices, original_faces, original_colors = _load_mass_preservation_input_mesh(config)
    raw_original_vertices = original_vertices.copy()
    original_mesh, original_vertices, detected_unit, unit_scale_to_meters = _convert_mass_preservation_mesh_to_meters(
        original_mesh, original_vertices, input_unit=config.input_unit
    )

    transform_params = load_transformation_json(custom_transformation)
    transform_UI = load_transformation_json(custom_transformation_UI)

    if transform_params is False:
        raise ValueError("custom_transformation must be provided for load_and_apply_transformation")

    transform_params['detected_unit'] = detected_unit
    transform_params['unit_scale_to_meters'] = unit_scale_to_meters

    transformed_vertices = apply_transformation_to_vertices(
        original_vertices, transform_params, transform_UI
    )

    transformed_mesh = o3d.geometry.TriangleMesh()
    transformed_mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
    transformed_mesh.triangles = original_mesh.triangles
    copy_mesh_properties(original_mesh, transformed_mesh, original_colors)

    aligned_vertices, num_original_vertices = _downsample_mass_preserved_transformed_mesh(
        transformed_mesh, transformed_vertices, config, target_count
    )

    if num_original_vertices > 30000:
        original_faces = None

    return aligned_vertices, raw_original_vertices, original_colors, transformed_mesh, original_faces, transform_params


def apply_transformation_to_vertices(vertices, transform_params=None, transform_UI=False):
    """
    Apply saved base transformation first, then optional UI transformation.
    """

    transformed_vertices = np.asarray(vertices).copy()

    if transform_params is not None:
        source_centroid = np.asarray(transform_params['source_centroid'])
        rotation_matrix1 = np.asarray(transform_params['rotation_matrix1'])
        rotation_matrix2 = np.asarray(transform_params['rotation_matrix2'])
        rotation_matrix3 = np.asarray(transform_params['rotation_matrix3'])
        scale_factor = transform_params.get('scale_factor', 1.0)
        mass_scale_factor = transform_params.get('mass_scale_factor', 1.0)
        target_centroid = np.asarray(transform_params.get('target_centroid', np.mean(transformed_vertices, axis=0)))

        transformed_vertices = transformed_vertices - source_centroid
        transformed_vertices = transformed_vertices @ rotation_matrix1.T @ rotation_matrix2.T @ rotation_matrix3.T
        transformed_vertices = transformed_vertices * scale_factor

        if 'minmax_translation' in transform_params:
            transformed_vertices = transformed_vertices + np.asarray(transform_params['minmax_translation'])
        elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
            transformed_vertices = transformed_vertices + np.asarray(transform_params['min_values_offset'])
        else:
            if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
                offset_vector = transform_params['alignment_offset'] * np.asarray(transform_params['central_axis'])
                transformed_vertices = transformed_vertices + offset_vector + target_centroid
            else:
                transformed_vertices = transformed_vertices + target_centroid

        if 'translations' in transform_params and transform_params['translations']:
            for translation in transform_params['translations']:
                transformed_vertices = transformed_vertices + np.asarray(translation['vector'])

        intermediate_centroid = np.mean(transformed_vertices, axis=0)
        transformed_vertices = (
            (transformed_vertices - intermediate_centroid) * mass_scale_factor
            + target_centroid
        )

    if transform_UI not in (False, None):
        ui_params = transform_UI
        centroid = np.asarray(
            ui_params.get('centroid', np.mean(transformed_vertices, axis=0)),
            dtype=transformed_vertices.dtype,
        )

        if 'scale' in ui_params and ui_params['scale'] != 1.0:
            transformed_vertices = (
                (transformed_vertices - centroid) * ui_params['scale'] + centroid
            )

        if 'rotation' in ui_params and any(r != 0 for r in ui_params['rotation']):
            rotation = ui_params['rotation']
            rx = np.array([
                [1, 0, 0],
                [0, np.cos(rotation[0]), -np.sin(rotation[0])],
                [0, np.sin(rotation[0]), np.cos(rotation[0])]
            ])
            ry = np.array([
                [np.cos(rotation[1]), 0, np.sin(rotation[1])],
                [0, 1, 0],
                [-np.sin(rotation[1]), 0, np.cos(rotation[1])]
            ])
            rz = np.array([
                [np.cos(rotation[2]), -np.sin(rotation[2]), 0],
                [np.sin(rotation[2]), np.cos(rotation[2]), 0],
                [0, 0, 1]
            ])
            rotation_matrix = rz @ ry @ rx
            transformed_vertices = (
                (transformed_vertices - centroid) @ rotation_matrix.T + centroid
            )

        if 'translation' in ui_params and any(t != 0 for t in ui_params['translation']):
            transformed_vertices = transformed_vertices + np.asarray(ui_params['translation'])

    return transformed_vertices


def apply_full_transformation(vertices, transform_params, smpl_vertices):
    """
    Apply base original-to-SMPL transform estimated during Step 2.
    """
    # Extract parameters
    source_centroid = transform_params['source_centroid']
    rotation_matrix1 = transform_params['rotation_matrix1']
    rotation_matrix2 = transform_params['rotation_matrix2']
    rotation_matrix3 = transform_params['rotation_matrix3']
    scale_factor = transform_params['scale_factor']
    mass_scale_factor = transform_params['mass_scale_factor']
    target_centroid = np.mean(smpl_vertices, axis=0)

    # Sequential transformations
    # 1. Center
    centered = vertices - source_centroid

    # 2. Apply rotations
    rotated = centered @ rotation_matrix1.T @ rotation_matrix2.T @ rotation_matrix3.T

    # 3. Apply original scaling
    scaled = rotated * scale_factor

    # 4. Apply translation based on alignment method
    if 'minmax_translation' in transform_params:
        intermediate = scaled + transform_params['minmax_translation']
    elif 'min_values_offset' in transform_params and transform_params['min_values_offset'] is not None:
        intermediate = scaled + transform_params['min_values_offset']
    else:
        if 'central_axis' in transform_params and 'alignment_offset' in transform_params:
            offset_vector = transform_params['alignment_offset'] * transform_params['central_axis']
            intermediate = scaled + offset_vector + transform_params['target_centroid']
        else:
            intermediate = scaled + transform_params['target_centroid']

    # 5. Apply additional translations if any
    if 'translations' in transform_params and transform_params['translations']:
        for translation in transform_params['translations']:
            intermediate += translation['vector']

    # 6. Apply mass-preserving scaling
    intermediate_centroid = np.mean(intermediate, axis=0)
    mass_centered = intermediate - intermediate_centroid
    final_vertices = mass_centered * mass_scale_factor + target_centroid

    return final_vertices


def copy_mesh_properties(source_mesh, target_mesh, original_colors):
    """
    Copy texture and color information from source to target mesh.
    """
    # Copy texture information if available
    if hasattr(source_mesh, 'triangle_uvs') and len(source_mesh.triangle_uvs) > 0:
        target_mesh.triangle_uvs = source_mesh.triangle_uvs
    if hasattr(source_mesh, 'triangle_material_ids') and len(source_mesh.triangle_material_ids) > 0:
        target_mesh.triangle_material_ids = source_mesh.triangle_material_ids
    if hasattr(source_mesh, 'textures') and len(source_mesh.textures) > 0:
        target_mesh.textures = source_mesh.textures

    # Handle colors
    if original_colors is not None:
        target_mesh.vertex_colors = o3d.utility.Vector3dVector(original_colors)
    else:
        target_mesh.paint_uniform_color([0.5, 0.5, 0.5])

    # Compute normals
    target_mesh.compute_vertex_normals()


def downsample_original_vertices(input_data, config, input_count, target_count):
    """
    Updated downsample function that handles both vertices and meshes efficiently.
    """
    if input_count <= target_count:
        if hasattr(input_data, 'vertices'):
            return np.asarray(input_data.vertices)
        else:
            return input_data.copy()

    try:
        # Use PyMeshLab for quality decimation.
        ms = pymeshlab.MeshSet()

        if hasattr(input_data, 'vertices'):  # Open3D mesh
            vertices = np.asarray(input_data.vertices)
            faces = np.asarray(input_data.triangles)
        else:  # numpy array of vertices
            vertices = input_data
            original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
            faces = np.asarray(original_mesh.triangles)

        # Create PyMeshLab mesh.
        mesh = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces)
        ms.add_mesh(mesh)

        # Apply decimation.
        ms.apply_filter(
            'meshing_decimation_quadric_edge_collapse',
            targetfacenum=target_count,
            qualitythr=0.2,
            preserveboundary=False,
            preservetopology=False,
            optimalplacement=True,
        )

        # Extract vertices.
        mesh = ms.current_mesh()
        decimated_vertices = mesh.vertex_matrix()
        print(f"PyMeshLab decimation: {len(decimated_vertices)} vertices")

        # Exact count matching if needed.
        if len(decimated_vertices) != target_count:
            current_count = len(decimated_vertices)
            if current_count > target_count:
                indices = np.linspace(0, current_count - 1, target_count, dtype=int)
                decimated_vertices = decimated_vertices[indices]
            elif current_count < target_count:
                to_add = target_count - current_count
                indices = np.random.choice(current_count, to_add, replace=True)
                noise = np.random.normal(0, 0.001, (to_add, 3))
                extra_points = decimated_vertices[indices] + noise
                decimated_vertices = np.vstack([decimated_vertices, extra_points])

        return decimated_vertices

    except Exception as e:
        print(f"PyMeshLab failed: {e}, using fallback method")
        if hasattr(input_data, 'vertices'):
            vertices = np.asarray(input_data.vertices)
        else:
            vertices = input_data

        indices = np.linspace(0, len(vertices) - 1, target_count, dtype=int)
        return vertices[indices]






def align_and_get_transform(source_points, target_points):
    """
    Align point clouds and return transformation parameters.
    Uses min-max centroids for final alignment.

    Args:
        source_points: Source point cloud vertices to align
        target_points: Target mesh vertices (reference)

    Returns:
        aligned_points: Aligned source points
        transform_params: Dictionary with transformation parameters
    """
    # Convert inputs to numpy arrays if they aren't already
    source_points = np.asarray(source_points)
    target_points = np.asarray(target_points)

    # 1. Center both point clouds using mean centroids for initial alignment
    source_centroid = np.mean(source_points, axis=0)
    target_centroid = np.mean(target_points, axis=0)

    source_centered = source_points - source_centroid
    target_centered = target_points - target_centroid

    # 2. Compute principal axes using PCA
    source_cov = np.cov(source_centered, rowvar=False)
    target_cov = np.cov(target_centered, rowvar=False)

    source_eigenvalues, source_eigenvectors = np.linalg.eigh(source_cov)
    target_eigenvalues, target_eigenvectors = np.linalg.eigh(target_cov)

    # Sort eigenvectors by eigenvalues in descending order
    source_idx = np.argsort(source_eigenvalues)[::-1]
    source_eigenvectors = source_eigenvectors[:, source_idx]

    target_idx = np.argsort(target_eigenvalues)[::-1]
    target_eigenvectors = target_eigenvectors[:, target_idx]

    # Extract the three dominant axes for both point clouds
    source_axes = source_eigenvectors.T  # Each row is a principal axis
    target_axes = target_eigenvectors.T

    # 3. First alignment: align most dominant axes
    # Normalize axes to unit vectors
    source_axis1 = source_axes[0] / np.linalg.norm(source_axes[0])
    target_axis1 = target_axes[0] / np.linalg.norm(target_axes[0])

    # Compute rotation axis and angle
    rotation_axis1 = np.cross(source_axis1, target_axis1)
    if np.linalg.norm(rotation_axis1) < 1e-10:
        # Vectors are parallel or anti-parallel
        if np.dot(source_axis1, target_axis1) < 0:
            # Anti-parallel - rotate 180 degrees around an arbitrary perpendicular axis
            # Find a vector perpendicular to source_axis1
            if abs(source_axis1[0]) < abs(source_axis1[1]):
                perp = np.array([0, source_axis1[2], -source_axis1[1]])
            else:
                perp = np.array([source_axis1[2], 0, -source_axis1[0]])
            rotation_axis1 = perp / np.linalg.norm(perp)
            angle1 = np.pi  # 180 degrees
        else:
            # Parallel - no rotation needed
            rotation_axis1 = np.array([1, 0, 0])  # Dummy axis
            angle1 = 0
    else:
        # Normalize rotation axis
        rotation_axis1 = rotation_axis1 / np.linalg.norm(rotation_axis1)
        # Compute angle between vectors
        cos_angle = np.dot(source_axis1, target_axis1)
        angle1 = np.arccos(np.clip(cos_angle, -1.0, 1.0))

    # Apply Rodrigues' rotation formula to get rotation matrix 1
    K1 = np.array([
        [0, -rotation_axis1[2], rotation_axis1[1]],
        [rotation_axis1[2], 0, -rotation_axis1[0]],
        [-rotation_axis1[1], rotation_axis1[0], 0]
    ])
    rotation_matrix1 = np.eye(3) + np.sin(angle1) * K1 + (1 - np.cos(angle1)) * (K1 @ K1)

    # Rotate source points to align first dominant direction
    rotated_source = source_centered @ rotation_matrix1.T

    # 4. Second alignment: align second dominant axes while preserving first alignment
    # Recompute source axes after first rotation
    temp_cov = np.cov(rotated_source, rowvar=False)
    temp_eigenvalues, temp_eigenvectors = np.linalg.eigh(temp_cov)
    temp_idx = np.argsort(temp_eigenvalues)[::-1]
    temp_eigenvectors = temp_eigenvectors[:, temp_idx]
    rotated_source_axes = temp_eigenvectors.T

    # Extract second axes
    source_axis2 = rotated_source_axes[1] / np.linalg.norm(rotated_source_axes[1])
    target_axis2 = target_axes[1] / np.linalg.norm(target_axes[1])

    # Project source_axis2 to the plane perpendicular to target_axis1
    # to ensure we're only rotating around the first principal axis
    source_axis2 = source_axis2 - np.dot(source_axis2, target_axis1) * target_axis1
    source_axis2 = source_axis2 / np.linalg.norm(source_axis2)

    # Project target_axis2 similarly
    target_axis2 = target_axis2 - np.dot(target_axis2, target_axis1) * target_axis1
    target_axis2 = target_axis2 / np.linalg.norm(target_axis2)

    # Compute rotation around the first aligned axis
    cos_angle2 = np.dot(source_axis2, target_axis2)
    angle2 = np.arccos(np.clip(cos_angle2, -1.0, 1.0))

    # Determine direction of rotation
    cross_prod = np.cross(source_axis2, target_axis2)
    if np.dot(cross_prod, target_axis1) < 0:
        angle2 = -angle2

    # Apply second rotation around first principal axis
    # Create rotation matrix 2
    K2 = np.array([
        [0, -target_axis1[2], target_axis1[1]],
        [target_axis1[2], 0, -target_axis1[0]],
        [-target_axis1[1], target_axis1[0], 0]
    ])
    rotation_matrix2 = np.eye(3) + np.sin(angle2) * K2 + (1 - np.cos(angle2)) * (K2 @ K2)

    # Apply to rotated source
    twice_rotated_source = rotated_source @ rotation_matrix2.T

    # 5. Resolve third axis degeneracy
    third_axis = np.cross(target_axis1, target_axis2)
    third_axis = third_axis / np.linalg.norm(third_axis)

    # Check if we need to flip around third axis
    # Project points onto third axis
    proj_twice_rotated = np.dot(twice_rotated_source, third_axis)
    proj_target = np.dot(target_centered, third_axis)

    # Compare distributions
    sign_dist_target = np.sum(proj_target > 0) / len(proj_target)
    sign_dist_rotated = np.sum(proj_twice_rotated > 0) / len(proj_twice_rotated)

    # Decide if we need to flip
    flip_needed = abs(sign_dist_rotated - sign_dist_target) > 0.2
    angle3 = np.pi if flip_needed else 0

    # Create rotation matrix 3 (if needed)
    if flip_needed:
        K3 = np.array([
            [0, -third_axis[2], third_axis[1]],
            [third_axis[2], 0, -third_axis[0]],
            [-third_axis[1], third_axis[0], 0]
        ])
        rotation_matrix3 = np.eye(3) + np.sin(angle3) * K3 + (1 - np.cos(angle3)) * (K3 @ K3)
        thrice_rotated_source = twice_rotated_source @ rotation_matrix3.T
        print("Flipping around third axis (180° rotation)")
    else:
        rotation_matrix3 = np.eye(3)  # Identity - no rotation
        thrice_rotated_source = twice_rotated_source
        print("Using original orientation (no flip around third axis)")

    # 6. Unit-normalized path: do not scale scan to template body size.
    # Find the central axis of the body (primary axis)
    central_axis = target_eigenvectors[:, 0]

    # Project points onto the central axis
    target_proj = np.dot(target_centered, central_axis)
    source_proj = np.dot(thrice_rotated_source, central_axis)

    # Calculate heights
    target_min = np.min(target_proj)
    target_max = np.max(target_proj)
    source_min = np.min(source_proj)
    source_max = np.max(source_proj)

    target_height = target_max - target_min
    source_height = source_max - source_min

    # Keep scale as identity. Body-size differences are handled by SMPL optimization.
    scale_factor = 1.0
    print(f"Height scaling factor disabled after unit normalization: {scale_factor:.4f}")

    # Apply identity scaling
    scaled_source = thrice_rotated_source * scale_factor

    # 7. Calculate min-max centroids for final alignment
    # For target points in original space
    target_original = target_centered + target_centroid

    # Calculate min and max for each coordinate
    source_min = np.min(scaled_source, axis=0)
    source_max = np.max(scaled_source, axis=0)
    target_min = np.min(target_original, axis=0)
    target_max = np.max(target_original, axis=0)

    # Calculate min-max centroids
    source_minmax_centroid = (source_min + source_max) / 2
    target_minmax_centroid = (target_min + target_max) / 2

    print(f"Source min-max centroid: {source_minmax_centroid}")
    print(f"Target min-max centroid: {target_minmax_centroid}")

    # Calculate translation to align min-max centroids
    minmax_translation = target_minmax_centroid - source_minmax_centroid
    print(f"Min-max centroid translation: {minmax_translation}")

    # Apply min-max centroid translation
    final_aligned_points = scaled_source + minmax_translation

    # Store all transformation parameters
    transform_params = {
        'source_centroid': source_centroid,
        'target_centroid': target_centroid,
        'rotation_matrix1': rotation_matrix1,
        'rotation_matrix2': rotation_matrix2,
        'rotation_matrix3': rotation_matrix3,
        'scale_factor': scale_factor,
        'central_axis': central_axis,
        'source_minmax_centroid': source_minmax_centroid,
        'target_minmax_centroid': target_minmax_centroid,
        'minmax_translation': minmax_translation
    }

    return np.asarray(final_aligned_points), transform_params
