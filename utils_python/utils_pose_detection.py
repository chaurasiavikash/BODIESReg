# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Projection-based pose detection helpers for automatic initialization.
"""

import copy
import json
import os

import numpy as np

from utils_python.utils_visualization import (
    visualize_3d_landmarks_and_pointcloud,
    visualize_smpl_landmarks_and_pointcloud,
)


#### code for projections and keypoint detections
def _to_jsonable(value):
    """Convert numpy values to JSON-safe Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def export_pose_keypoints_json(output_dir, combined_landmarks, smpl_landmarks, landmark_report):
    """
    Save MediaPipe 3D detections and converted SMPL keypoints for figure scripts.

    This is intended as a one-time export helper. Comment out its call in
    estimate_pose_from_point_cloud after the JSON files are created.
    """
    export_dir = os.path.join(output_dir, "keypoint_exports")
    os.makedirs(export_dir, exist_ok=True)

    files = {
        "mediapipe_landmarks_3d.json": combined_landmarks,
        "smpl_keypoints_3d.json": smpl_landmarks,
        "mediapipe_landmark_report.json": landmark_report,
    }

    for filename, payload in files.items():
        path = os.path.join(export_dir, filename)
        with open(path, "w") as f:
            json.dump(_to_jsonable(payload), f, indent=2)
        print(f"Saved keypoint export: {path}")


def create_mesh_projections(mesh, faces, output_dir='.', resolution=800, add_calibration=True):
    """
    Create front and side view projections from a mesh and return coordinate mapping info.

    Args:
        mesh: Open3D mesh
        output_dir: Directory to save projection images
        resolution: Image resolution (width and height in pixels)
        add_calibration: Whether to add calibration markers

    Returns:
        projection_info: Dictionary containing image paths and coordinate mapping information
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors


    # Get mesh vertices
    vertices = np.asarray(mesh.vertices)

    # Get mesh colors if available, otherwise use default
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
        print("Using original mesh colors for projections")
    else:
        # Use a height-based gradient
        min_y = np.min(vertices[:, 1])
        max_y = np.max(vertices[:, 1])
        normalized_height = (vertices[:, 1] - min_y) / (max_y - min_y)

        colors = np.zeros((len(vertices), 3))
        colors[:, 0] = normalized_height  # Red increases with height
        colors[:, 2] = 1 - normalized_height  # Blue decreases with height
        print("Using height-based coloring for projections")

    # Get mesh bounds for each dimension
    x_min, x_max = np.min(vertices[:, 0]), np.max(vertices[:, 0])
    y_min, y_max = np.min(vertices[:, 1]), np.max(vertices[:, 1])
    z_min, z_max = np.min(vertices[:, 2]), np.max(vertices[:, 2])

    # Calculate center of mesh for consistent scaling
    center = np.array([
        (x_max + x_min) / 2,
        (y_max + y_min) / 2,
        (z_max + z_min) / 2
    ])

    # Calculate the largest dimension for consistent scaling across views
    max_dim = max(x_max - x_min, y_max - y_min, z_max - z_min)

    # Store mesh bounds and scaling information
    mesh_bounds = {
        'x_min': x_min, 'x_max': x_max,
        'y_min': y_min, 'y_max': y_max,
        'z_min': z_min, 'z_max': z_max,
        'center': center,
        'max_dim': max_dim
    }

    print(f"Mesh bounds: X [{x_min:.4f}, {x_max:.4f}], Y [{y_min:.4f}, {y_max:.4f}], Z [{z_min:.4f}, {z_max:.4f}]")
    print(f"Mesh center: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
    print(f"Max dimension: {max_dim:.4f}")

    # Create front view (XZ projection)
    front_image_path = os.path.join(output_dir,'front_view.png')

    print(f"front_image_path: {front_image_path}")
    print(f"Creating front view projection (XZ plane)...")
    front_info = create_projection_image(
        vertices,  colors, 'xz', front_image_path, resolution,
        mesh_bounds=mesh_bounds, add_calibration=add_calibration, faces = faces
    )

    # Create side view (YZ projection)
    side_image_path = os.path.join(output_dir,'side_view.png')
    print(f"Creating side view projection (YZ plane)...")
    side_info = create_projection_image(
        vertices,   colors, 'yz', side_image_path, resolution,
        mesh_bounds=mesh_bounds, add_calibration=add_calibration, faces = faces
    )

    # Define more accurate conversion functions using the direct mapping from normalized to world coordinates
    # For the front view (XZ projection)
    front_info['pixel_to_coord'] = lambda px, py: (
        front_info['x_min'] + (px / front_info['image_width_px']) * (front_info['x_max'] - front_info['x_min']),
        front_info['y_max'] - (py / front_info['image_height_px']) * (front_info['y_max'] - front_info['y_min'])
    )

    # For the side view (YZ projection)
    side_info['pixel_to_coord'] = lambda px, py: (
        side_info['x_min'] + (px / side_info['image_width_px']) * (side_info['x_max'] - side_info['x_min']),
        side_info['y_max'] - (py / side_info['image_height_px']) * (side_info['y_max'] - side_info['y_min'])
    )

    # Add norm-to-coord direct mapping for MediaPipe
    # For the front view (XZ projection)
    front_info['norm_to_coord'] = lambda norm_x, norm_y: (
        front_info['x_min'] + norm_x * (front_info['x_max'] - front_info['x_min']),
        front_info['y_max'] - norm_y * (front_info['y_max'] - front_info['y_min'])
    )

    # For the side view (YZ projection)
    side_info['norm_to_coord'] = lambda norm_x, norm_y: (
        side_info['x_min'] + norm_x * (side_info['x_max'] - side_info['x_min']),
        side_info['y_max'] - norm_y * (side_info['y_max'] - side_info['y_min'])
    )

    # Test conversion functions with key points
    test_points = [
        (0.0, 0.0),  # Top-left
        (0.5, 0.5),  # Center
        (1.0, 1.0)   # Bottom-right
    ]

    print("\nCoordinate conversion test for front view (XZ):")
    for norm_x, norm_y in test_points:
        world_x, world_z = front_info['norm_to_coord'](norm_x, norm_y)
        print(f"Normalized ({norm_x:.1f}, {norm_y:.1f}) -> World ({world_x:.4f}, {world_z:.4f})")

    print("\nCoordinate conversion test for side view (YZ):")
    for norm_x, norm_y in test_points:
        world_y, world_z = side_info['norm_to_coord'](norm_x, norm_y)
        print(f"Normalized ({norm_x:.1f}, {norm_y:.1f}) -> World ({world_y:.4f}, {world_z:.4f})")

    # Compile all projection information
    projection_info = {
        'front_image_path': front_image_path,
        'side_image_path': side_image_path,
        'front_info': front_info,
        'side_info': side_info,
        'mesh_bounds': mesh_bounds,
        'resolution': resolution
    }

    return projection_info
def create_projection_image(vertices, colors, plane, output_path, resolution=800,
                            dot_size=0.5, mesh_bounds=None, add_calibration=True, faces=None):
    """
    Create a 2D projection image of a mesh on a specified plane without any labels or axes.

    Args:
        vertices: Mesh vertices (Nx3 array)
        colors: Vertex colors (Nx3 array)
        plane: Projection plane ('xy', 'yz', 'xz')
        output_path: Path to save the image
        resolution: Image resolution in pixels
        dot_size: Size of points in the scatter plot (used when faces=None)
        mesh_bounds: Dictionary with mesh min/max values for each dimension
        add_calibration: Whether to add calibration markers
        faces: Mesh faces (Mx3 array) - indices into vertices. If None, uses scatter plot.

    Returns:
        info: Dictionary with projection information for coordinate mapping
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.collections import PolyCollection

    # Store current interactive mode and turn it off for this function
    was_interactive = plt.isinteractive()
    plt.ioff()  # Turn off interactive mode

    # Define axis indices based on plane
    if plane == 'xy':
        x_idx, y_idx = 0, 1
        axis_labels = ['X', 'Y']
        view_title = 'Top View'
    elif plane == 'yz':
        x_idx, y_idx = 1, 2
        axis_labels = ['Y', 'Z']
        view_title = 'Side View'
    elif plane == 'zy':
        x_idx, y_idx = 2, 1
        axis_labels = ['Z', 'Y']
        view_title = 'Side View'
    elif plane == 'xz':
        x_idx, y_idx = 0, 2
        axis_labels = ['X', 'Z']
        view_title = 'Front View'
    else:
        raise ValueError(f"Invalid plane: {plane}")

    # Extract coordinates for this projection
    x_coords = vertices[:, x_idx]
    y_coords = vertices[:, y_idx]

    # Create figure with specified resolution and no padding
    dpi = 100  # Standard dpi
    figsize = (resolution / dpi, resolution / dpi)

    # Create figure with zero padding
    fig = plt.figure(figsize=figsize, dpi=dpi, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])  # Set axes to fill the entire figure

    # Remove all axis elements
    ax.set_axis_off()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Project vertices to 2D for this view
    projected_vertices = np.column_stack([x_coords, y_coords])

    # Choose rendering method based on whether faces are provided
    if faces is not None:
        # ── Determine the depth axis (axis pointing toward the viewer) ──────
        # For each projection plane the "into screen" axis is the one not in the plane
        depth_axis_map = {'xy': 2, 'xz': 1, 'yz': 0, 'zy': 0}
        depth_idx = depth_axis_map.get(plane, 1)

        # ── Compute face normals for back-face culling ───────────────────────
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        edge1 = v1 - v0
        edge2 = v2 - v0
        normals = np.cross(edge1, edge2)            # unnormalised normals (Mx3)

        # The viewing direction is along the negative depth axis
        # (camera is at +inf looking toward -inf, so view dir = -depth_axis)
        # A face is front-facing when its normal component along the view dir > 0
        # i.e. normal[depth_idx] < 0  (normal points toward the camera)
        # We accept both signs to avoid discarding thin/flat meshes –
        # instead we just use depth sorting (painter's algorithm).
        # However we DO cull faces whose normal is exactly perpendicular
        # (degenerate / zero-area faces).
        normal_magnitudes = np.linalg.norm(normals, axis=1)
        valid_mask = normal_magnitudes > 1e-10        # discard degenerate faces
        valid_faces  = faces[valid_mask]
        valid_normals = normals[valid_mask]
        valid_normal_magnitudes = normal_magnitudes[valid_mask]

        # Back-face culling: keep only faces whose normal has a component
        # pointing toward the viewer along the depth axis.
        view_component = valid_normals[:, depth_idx]
        # For the XZ / XY planes the camera looks along -Y / -Z respectively.
        # The sign convention: normals pointing toward camera → discard the others.
        # We keep faces where |view_component| > 0 (i.e. not edge-on) and the
        # face is on the near side (view_component has the "toward viewer" sign).
        # To be robust, keep all faces but sort back→front so near ones win.
        front_mask = view_component != 0             # exclude exactly edge-on
        culled_faces = valid_faces[front_mask]
        culled_normals = valid_normals[front_mask]
        culled_view_component = view_component[front_mask]

        # Optional stricter culling: only faces whose normal points toward camera
        # Uncomment the following two lines if you want hard back-face culling:
        # facing_mask = culled_view_component < 0
        # culled_faces = culled_faces[facing_mask]

        # ── Painter's algorithm: sort faces back-to-front ────────────────────
        face_centroids_depth = np.mean(vertices[culled_faces][:, :, depth_idx], axis=1)
        # Camera is at +inf, so smaller depth values are farther away.
        sort_order = np.argsort(face_centroids_depth)   # ascending depth = back first
        sorted_faces = culled_faces[sort_order]

        # ── Build polygons and colours ────────────────────────────────────────
        polygons = []
        face_colors = []

        for face in sorted_faces:
            face_vertices = projected_vertices[face]
            face_color = np.mean(colors[face], axis=0)
            polygons.append(face_vertices)
            face_colors.append(face_color)

        # Create a PolyCollection for efficient rendering
        poly_collection = PolyCollection(polygons,
                                         facecolors=face_colors,
                                         edgecolors='none',
                                         alpha=1.0)
        ax.add_collection(poly_collection)
    else:
        # Use scatter plot for sparse meshes or when faces are not available
        scatter = ax.scatter(x_coords, y_coords, c=colors, s=dot_size)

    # Set aspect ratio to be equal
    ax.set_aspect('equal')

    # Use consistent scaling across all projections based on the largest dimension
    if mesh_bounds:
        center = mesh_bounds['center']
        max_dim = mesh_bounds['max_dim']
        padding = 0.05  # 5% padding (reduced from 10%)

        # Get center points for this projection
        center_x = center[x_idx]
        center_y = center[y_idx]

        # Set limits centered on the mesh center with consistent scale
        half_size = max_dim / 2 * (1 + padding)
        ax.set_xlim(center_x - half_size, center_x + half_size)
        ax.set_ylim(center_y - half_size, center_y + half_size)

        # Store the actual bounds used for the image
        x_min, x_max = center_x - half_size, center_x + half_size
        y_min, y_max = center_y - half_size, center_y + half_size
    else:
        # Fallback to using data limits
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)

        # Add minimal padding
        padding = 0.02  # 2% padding (reduced from 5%)
        x_range = x_max - x_min
        y_range = y_max - y_min

        ax.set_xlim(x_min - padding * x_range, x_max + padding * x_range)
        ax.set_ylim(y_min - padding * y_range, y_max + padding * y_range)

        # Update bounds with padding
        x_min = x_min - padding * x_range
        x_max = x_max + padding * x_range
        y_min = y_min - padding * y_range
        y_max = y_max + padding * y_range

    # Add calibration markers if requested, but make them less intrusive
    if add_calibration:
        # Get mesh bounds
        mb = mesh_bounds

        # Add a thin border to indicate the image bounds
        rect = patches.Rectangle((x_min, y_min), x_max-x_min, y_max-y_min,
                                linewidth=0.5, edgecolor='lightgray', facecolor='none', alpha=0.3)
        ax.add_patch(rect)

        # Add minimal reference grid lines
        if True:  # Set to False if you don't want grid lines
            # Add center lines
            ax.axhline(y=center[y_idx], color='lightgray', linestyle='--', alpha=0.2)
            ax.axvline(x=center[x_idx], color='lightgray', linestyle='--', alpha=0.2)

        # Skip the calibration points with labels to avoid clutter

    # Save high-resolution image without any borders
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)

    # Save the figure without showing it
    try:
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0)

        # Get the exact dimension of the saved image
        img = plt.imread(output_path)
        img_height, img_width = img.shape[:2]

    finally:
        # Clean up and restore interactive mode
        plt.close(fig)
        if was_interactive:
            plt.ion()  # Restore interactive mode if it was on

    # Store information about this projection for coordinate mapping
    projection_info = {
        'plane': plane,
        'x_axis': axis_labels[0],
        'y_axis': axis_labels[1],
        'x_idx': x_idx,
        'y_idx': y_idx,
        'x_min': x_min,
        'x_max': x_max,
        'y_min': y_min,
        'y_max': y_max,
        'image_width_px': img_width,
        'image_height_px': img_height,
        'scale_factor_x': (x_max - x_min) / img_width,  # Units per pixel in X direction
        'scale_factor_y': (y_max - y_min) / img_height,  # Units per pixel in Y direction
        'center_coord': [center[x_idx], center[y_idx]]
    }

    # Print key mapping information for debugging
    print(f"\nProjection info for {plane}:")
    print(f"Image dimensions: {img_width}px × {img_height}px")
    print(f"Coordinate range: X[{x_min:.4f}, {x_max:.4f}], Y[{y_min:.4f}, {y_max:.4f}]")
    print(f"Scale factor X: {projection_info['scale_factor_x']:.6f} units/pixel")
    print(f"Scale factor Y: {projection_info['scale_factor_y']:.6f} units/pixel")
    print(f"Rendering method: {'Face-based' if faces is not None else 'Scatter plot'}")

    print(f"Saved clean projection to {output_path}")
    return projection_info

def detect_pose_from_projection(config, image_path, projection_info=None, view_type=None,verbose=True):
    """
    Detect pose landmarks from a projection image and convert to actual 2D coordinates

    Args:
        image_path: Path to the input projection image
        projection_info: Complete projection information dictionary
        view_type: Either 'front' or 'side' to specify which view is being processed

    Returns:
        landmarks_2d: 2D landmarks with proper world coordinates
        detection_result: Original detection result
    """
    import cv2
    import matplotlib.pyplot as plt
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    # Validate inputs
    if view_type not in ['front', 'side']:
        print(f"ERROR: view_type must be 'front' or 'side', got {view_type}")
        return None, None

    if projection_info is None:
        print("ERROR: projection_info is required")
        return None, None

    # Get the specific projection info based on view type
    view_info = projection_info['front_info'] if view_type == 'front' else projection_info['side_info']

    # Detailed image diagnostics
    print(f"\nProcessing {view_type} projection image: {image_path}")

    # Read image and check details
    try:
        image_bgr = cv2.imread(image_path)

        if image_bgr is None:
            print(f"ERROR: Could not read image at {image_path}")
            return None, None

        print(f"Image shape: {image_bgr.shape}")

        # Check if image is blank or nearly blank
        if np.mean(image_bgr) < 10:  # Very low average pixel value
            print("WARNING: Image appears to be nearly blank")
            return None, None
    except Exception as e:
        print(f"Error reading image: {e}")
        return None, None

    # Convert to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_height, img_width = image_rgb.shape[:2]

    # Create MediaPipe image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    # Create PoseLandmarker object with more lenient settings
    base_options = python.BaseOptions(model_asset_path= config.pose_detection_model)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        num_poses=1,
        min_pose_detection_confidence=0.001,  # Lowered confidence threshold
        min_pose_presence_confidence=0.001,
        min_tracking_confidence=0.001
    )
    detector = vision.PoseLandmarker.create_from_options(options)

    # Detect pose landmarks
    detection_result = detector.detect(mp_image)

    # Get coordinate bounds from the projection
    x_min, x_max = view_info['x_min'], view_info['x_max']
    y_min, y_max = view_info['y_min'], view_info['y_max']

    print(f"Projection bounds: X[{x_min:.4f}, {x_max:.4f}], Y[{y_min:.4f}, {y_max:.4f}]")
    print(f"Image dimensions: {img_width}px × {img_height}px")

    # Process landmarks and convert to world coordinates
    landmarks_2d = []
    if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
        for i, landmark in enumerate(detection_result.pose_landmarks[0]):
            # Get normalized coordinates (0-1 range)
            norm_x = landmark.x
            norm_y = landmark.y

            # Convert normalized coordinates to pixel coordinates (for visualization)
            pixel_x = norm_x * img_width
            pixel_y = norm_y * img_height

            # Convert directly from normalized coordinates to world coordinates
            world_coords = view_info['norm_to_coord'](norm_x, norm_y)

            landmarks_2d.append({
                'landmark_index': i,
                'normalized': (norm_x, norm_y),
                'pixel': (pixel_x, pixel_y),
                'world': world_coords,
                'visibility': landmark.visibility
            })

            # Print details for key points
            if i in [23, 24, 25, 26, 27, 28]:  # Hips, knees, ankles
                print(f"Landmark {i}:")
                print(f"  Normalized: ({norm_x:.4f}, {norm_y:.4f})")
                print(f"  Pixel: ({pixel_x:.1f}, {pixel_y:.1f})")
                print(f"  World: ({world_coords[0]:.4f}, {world_coords[1]:.4f})")
                print(f"  Visibility: {landmark.visibility:.4f}")

    # Visualize landmarks
    if landmarks_2d:
        if verbose:
            # Create a figure with two subplots
            plt.figure(figsize=(15, 6))

            # Original Image with pose detection
            plt.subplot(1, 2, 1)
            annotated_image = draw_landmarks_on_image(image_rgb.copy(), detection_result)
            plt.imshow(annotated_image)
            plt.title(f'{view_type.title()} View Pose Detection')
            plt.axis('off')

            # Image with world coordinates
            plt.subplot(1, 2, 2)
            plt.imshow(image_rgb)

            for lm in landmarks_2d:
                if lm['visibility'] > 0.2:  # Only show reasonably visible landmarks
                    pixel_x, pixel_y = lm['pixel']
                    world_x, world_y = lm['world']
                    idx = lm['landmark_index']

                    # Plot the landmark
                    plt.scatter(pixel_x, pixel_y, c='red', s=30)

                    # Add the landmark index and world coordinates
                    plt.annotate(f"{idx}: ({world_x:.2f}, {world_y:.2f})",
                                 (pixel_x+5, pixel_y+5), fontsize=8)

            plt.title(f"{view_type.title()} View with World Coordinates")
            plt.tight_layout()
            plt.show()

            # Print overall landmark summary
            print(f"Total landmarks detected: {len(landmarks_2d)}")
    else:
        print("No pose landmarks detected in the image.")
        plt.figure(figsize=(10, 6))
        plt.imshow(image_rgb)
        plt.title(f'No Landmarks Detected - {view_type.title()} View')
        plt.axis('off')
        plt.show()

    return landmarks_2d, detection_result


# MediaPipe landmark names for better reporting
landmark_names = {
        0: "nose",
        1: "left_eye_inner",
        2: "left_eye",
        3: "left_eye_outer",
        4: "right_eye_inner",
        5: "right_eye",
        6: "right_eye_outer",
        7: "left_ear",
        8: "right_ear",
        9: "mouth_left",
        10: "mouth_right",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        17: "left_pinky",
        18: "right_pinky",
        19: "left_index",
        20: "right_index",
        21: "left_thumb",
        22: "right_thumb",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
        29: "left_heel",
        30: "right_heel",
        31: "left_foot_index",
        32: "right_foot_index",
        33: "forehead"  # Sometimes detected
    }
def combine_projections_to_3d_with_report(front_landmarks, side_landmarks, visibility_threshold=0.0):
    """
    Combine front (XZ) and side (YZ) view landmarks to create full 3D landmarks
    and provide a detailed report of detected and missing landmarks.

    Args:
        front_landmarks: List of landmarks from front view (XZ projection)
        side_landmarks: List of landmarks from side view (YZ projection)
        visibility_threshold: Minimum visibility score to consider a landmark

    Returns:
        combined_landmarks: List of full 3D landmarks
        landmark_report: Dictionary with information about detected and missing landmarks
    """

    # Dictionary mapping landmark indices to their names
    landmark_names = {
        0: "nose",
        1: "left_eye_inner",
        2: "left_eye",
        3: "left_eye_outer",
        4: "right_eye_inner",
        5: "right_eye",
        6: "right_eye_outer",
        7: "left_ear",
        8: "right_ear",
        9: "mouth_left",
        10: "mouth_right",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        17: "left_pinky",
        18: "right_pinky",
        19: "left_index",
        20: "right_index",
        21: "left_thumb",
        22: "right_thumb",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
        29: "left_heel",
        30: "right_heel",
        31: "left_foot_index",
        32: "right_foot_index"
    }

    # Initialize landmark report
    landmark_report = {
        "total_possible_landmarks": len(landmark_names),
        "detected_in_front": [],
        "detected_in_side": [],
        "detected_in_both": [],
        "missing_in_front": [],
        "missing_in_side": [],
        "missing_completely": [],
        "complete_3d_landmarks": [],
        "incomplete_landmarks": [],
        "visibility_stats": {}
    }

    if not front_landmarks or not side_landmarks:
        print("Error: Missing landmarks from one or both projections")
        landmark_report["error"] = "Missing landmarks from one or both projections"
        return None, landmark_report

    # Create dictionaries to store landmarks from each view
    front_dict = {}
    side_dict = {}

    # Process front view landmarks (XZ coordinates)
    print("Processing front view landmarks...")
    for landmark in front_landmarks:
        idx = landmark['landmark_index']
        world_coords = landmark['world']
        visibility = landmark['visibility']

        # Store in report
        landmark_report["detected_in_front"].append(idx)

        # Store X and Z coordinates - front view gives XZ
        if idx not in front_dict:
            front_dict[idx] = {
                'x': world_coords[0],  # X coordinate
                'z': world_coords[1],  # Z coordinate (Y in the image is actually Z in 3D)
                'visibility': visibility
            }

    # Process side view landmarks (YZ coordinates)
    print("Processing side view landmarks...")
    for landmark in side_landmarks:
        idx = landmark['landmark_index']
        world_coords = landmark['world']
        visibility = landmark['visibility']

        # Store in report
        landmark_report["detected_in_side"].append(idx)

        # Store Y and Z coordinates - side view gives YZ
        if idx not in side_dict:
            side_dict[idx] = {
                'y': world_coords[0],  # Y coordinate
                'z': world_coords[1],  # Z coordinate (Y in the image is actually Z in 3D)
                'visibility': visibility
            }

    # Compute intersections and differences for the report
    front_indices = set(front_dict.keys())
    side_indices = set(side_dict.keys())
    all_indices = front_indices.union(side_indices)

    landmark_report["detected_in_both"] = list(front_indices.intersection(side_indices))
    landmark_report["missing_in_front"] = list(side_indices - front_indices)
    landmark_report["missing_in_side"] = list(front_indices - side_indices)

    # Find landmarks missing from both views
    all_possible_indices = set(range(max(landmark_names.keys()) + 1))
    landmark_report["missing_completely"] = list(all_possible_indices - all_indices)

    # Combine landmarks
    combined_landmarks = []

    for idx in all_indices:
        x, y, z = None, None, None
        front_vis, side_vis = 0.0, 0.0

        # Get X from front view if available
        if idx in front_dict:
            x = front_dict[idx]['x']
            front_vis = front_dict[idx]['visibility']

        # Get Y from side view if available
        if idx in side_dict:
            y = side_dict[idx]['y']
            side_vis = side_dict[idx]['visibility']

        # Decide Z coordinate
        front_z = front_dict.get(idx, {}).get('z')
        side_z = side_dict.get(idx, {}).get('z')

        z_source = None
        if front_z is not None and side_z is not None:
            # Weight Z values by visibility
            front_weight = front_vis
            side_weight = side_vis
            total_weight = front_weight + side_weight

            if total_weight > 0:
                z = (front_z * front_weight + side_z * side_weight) / total_weight
                z_source = "weighted_average"
            else:
                # If both visibilities are zero, take simple average
                z = (front_z + side_z) / 2
                z_source = "simple_average"

            # Print Z comparison for verboseging
            if abs(front_z - side_z) > 0.1:  # Significant difference in Z values
                print(f"Z-coordinate difference for landmark {idx} ({landmark_names.get(idx, 'unknown')}): "
                      f"front_z={front_z:.4f}, side_z={side_z:.4f}, diff={abs(front_z-side_z):.4f}, "
                      f"using {z_source} z={z:.4f}")
        elif front_z is not None:
            z = front_z
            z_source = "front"
        elif side_z is not None:
            z = side_z
            z_source = "side"

        # Create combined 3D point
        point_3d = [x, y, z]

        point_3d = [front_dict.get(idx, {}).get('x'),
                    side_dict.get(idx, {}).get('y'),
                    front_dict.get(idx, {}).get('z')  ]
        combined_vis = (front_vis + side_vis) / 2 if (idx in front_dict and idx in side_dict) else (front_vis if idx in front_dict else side_vis)

        # Store visibility stats
        landmark_report["visibility_stats"][idx] = {
            "front": front_vis if idx in front_dict else 0.0,
            "side": side_vis if idx in side_dict else 0.0,
            "combined": combined_vis,
            "name": landmark_names.get(idx, f"unknown_{idx}")
        }

        # Check if point is complete
        if all(coord is not None for coord in point_3d):
            landmark_report["complete_3d_landmarks"].append(idx)

            if combined_vis >= visibility_threshold:
                combined_landmarks.append({
                    'landmark_index': idx,
                    'point_3d': point_3d,
                    'combined_visibility': combined_vis,
                    'front_visibility': front_vis,
                    'side_visibility': side_vis,
                    'z_source': z_source,
                    'name': landmark_names.get(idx, f"unknown_{idx}")
                })
        else:
            landmark_report["incomplete_landmarks"].append(idx)
            missing = []
            if x is None: missing.append('X')
            if y is None: missing.append('Y')
            if z is None: missing.append('Z')
            print(f"Incomplete landmark {idx} ({landmark_names.get(idx, 'unknown')}): Missing {', '.join(missing)}")

    # Sort landmarks by index
    combined_landmarks.sort(key=lambda x: x['landmark_index'])

    # Add summary statistics to report
    landmark_report["total_detected"] = len(all_indices)
    landmark_report["total_complete"] = len(landmark_report["complete_3d_landmarks"])
    landmark_report["total_incomplete"] = len(landmark_report["incomplete_landmarks"])
    landmark_report["detection_rate"] = landmark_report["total_detected"] / landmark_report["total_possible_landmarks"]
    landmark_report["completion_rate"] = landmark_report["total_complete"] / landmark_report["total_detected"] if landmark_report["total_detected"] > 0 else 0

    print(f"\nLandmark Detection Summary:")
    print(f"  Total possible landmarks: {landmark_report['total_possible_landmarks']}")
    print(f"  Detected in front view: {len(landmark_report['detected_in_front'])}")
    print(f"  Detected in side view: {len(landmark_report['detected_in_side'])}")
    print(f"  Detected in both views: {len(landmark_report['detected_in_both'])}")
    print(f"  Complete 3D landmarks: {landmark_report['total_complete']}")
    print(f"  Incomplete landmarks: {landmark_report['total_incomplete']}")
    print(f"  Detection rate: {landmark_report['detection_rate']*100:.1f}%")
    print(f"  Completion rate: {landmark_report['completion_rate']*100:.1f}%")



    return combined_landmarks, landmark_report



def draw_landmarks_on_image(image, detection_result):
    """
    Draw the landmarks on the image

    Args:
        image: The image to draw on
        detection_result: The detection result containing landmarks

    Returns:
        Annotated image
    """
    import cv2
    from mediapipe.framework.formats import landmark_pb2
    import mediapipe as mp

    annotated_image = image.copy()

    # Draw the pose landmarks.
    pose_landmarks_list = detection_result.pose_landmarks

    # Loop through the detected poses to draw the landmarks
    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]

        # Draw the connections if the pose was detected
        connections = mp.solutions.pose.POSE_CONNECTIONS
        landmark_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(
            color=(0, 255, 0), thickness=2, circle_radius=2)
        connection_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(
            color=(0, 0, 255), thickness=2)

        # Convert the landmarks to the proper format
        # Creates a proper landmark_pb2.NormalizedLandmarkList from the detection result
        landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        for landmark in pose_landmarks:
            landmarks_proto.landmark.add(
                x=landmark.x,
                y=landmark.y,
                z=0.0,  # Use zero for depth
                visibility=landmark.visibility
            )

        # Calculate image dimensions
        image_height, image_width, _ = annotated_image.shape

        # Draw the landmarks
        mp.solutions.drawing_utils.draw_landmarks(
            annotated_image,
            landmarks_proto,
            connections,
            landmark_drawing_spec,
            connection_drawing_spec)

        # Additionally, draw more visible numbered points at each landmark
        for i, landmark in enumerate(pose_landmarks):
            # Convert normalized coordinates to pixel coordinates
            x = int(landmark.x * image_width)
            y = int(landmark.y * image_height)

            # Draw a circle at each landmark
            cv2.circle(annotated_image, (x, y), 5, (255, 0, 0), -1)

            # Add landmark index text
            cv2.putText(annotated_image, str(i), (x+5, y+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated_image

def convert_mediapipe_to_smpl_landmarks(combined_landmarks, landmark_report):
    """
    Convert MediaPipe landmarks to SMPL keypoints, using the landmark_report to
    verify which keypoints were properly detected.

    Args:
        combined_landmarks: List of combined 3D landmarks from MediaPipe
        landmark_report: Dictionary with information about detected landmarks

    Returns:
        smpl_landmarks: Dictionary containing SMPL keypoints with their 3D coordinates
    """
    # Define the mapping between MediaPipe landmarks and SMPL keypoints
    # Format: {smpl_index: (mediapipe_index, description)}
    smpl_to_mediapipe_map = {
        0: (None, 'pelvis'),  # No direct MediaPipe equivalent, can be derived from hips
        1: (23, 'left_hip'),
        2: (24, 'right_hip'),
        3: (None, 'spine1'),  # No direct MediaPipe equivalent
        4: (25, 'left_knee'),
        5: (26, 'right_knee'),
        6: (None, 'spine2'),  # No direct MediaPipe equivalent
        7: (27, 'left_ankle'),
        8: (28, 'right_ankle'),
        9: (None, 'spine3'),  # No direct MediaPipe equivalent
        10: (31, 'left_foot'),  # MediaPipe left_foot_index
        11: (32, 'right_foot'),  # MediaPipe right_foot_index
        12: (None, 'neck'),  # Could be derived from shoulders
        13: (None, 'left_collar'),  # No direct MediaPipe equivalent
        14: (None, 'right_collar'),  # No direct MediaPipe equivalent
        15: (0, 'head'),  # MediaPipe nose, approximate for head
        16: (11, 'left_shoulder'),
        17: (12, 'right_shoulder'),
        18: (13, 'left_elbow'),
        19: (14, 'right_elbow'),
        20: (15, 'left_wrist'),
        21: (16, 'right_wrist')
    }

    # Create a dictionary to store SMPL landmarks
    smpl_landmarks = {
        'points': {},  # Will contain 3D coordinates for each detected SMPL keypoint
        'indices': [],  # Will contain the indices of detected SMPL keypoints
        'confidences': {},  # Will contain confidence values for each SMPL keypoint
        'detection_status': {}  # Will record which keypoints were detected/derived
    }

    # Create a lookup for the MediaPipe landmarks
    mediapipe_lookup = {landmark['landmark_index']: landmark for landmark in combined_landmarks}

    # Verify which MediaPipe keypoints were detected in both views
    detected_in_both = set(landmark_report['detected_in_both'])
    complete_3d_landmarks = set(landmark_report['complete_3d_landmarks'])

    # Process direct mappings first
    for smpl_idx, (mediapipe_idx, description) in smpl_to_mediapipe_map.items():
        if mediapipe_idx is not None:
            if mediapipe_idx in mediapipe_lookup:
                # Check if this landmark was detected in both views or has a complete 3D point
                quality = "high" if mediapipe_idx in detected_in_both else "partial"

                # We have a direct mapping to a detected MediaPipe landmark
                landmark = mediapipe_lookup[mediapipe_idx]
                smpl_landmarks['points'][smpl_idx] = landmark['point_3d']
                smpl_landmarks['indices'].append(smpl_idx)
                smpl_landmarks['confidences'][smpl_idx] = landmark['combined_visibility']
                smpl_landmarks['detection_status'][smpl_idx] = f'direct_{quality}'
            else:
                # This MediaPipe keypoint was not properly detected
                print(f"MediaPipe keypoint {mediapipe_idx} needed for SMPL '{description}' was not detected")

    # Handle special cases that require derived calculations

    # Pelvis (midpoint of left and right hip)
    if 1 in smpl_landmarks['points'] and 2 in smpl_landmarks['points']:
        hip_quality = smpl_landmarks['detection_status'][1].split('_')[1] + "_" + smpl_landmarks['detection_status'][2].split('_')[1]

        left_hip = smpl_landmarks['points'][1]
        right_hip = smpl_landmarks['points'][2]
        pelvis = [(left_hip[0] + right_hip[0])/2,
                 (left_hip[1] + right_hip[1])/2,
                 (left_hip[2] + right_hip[2])/2]
        smpl_landmarks['points'][0] = pelvis
        smpl_landmarks['indices'].append(0)
        smpl_landmarks['confidences'][0] = (smpl_landmarks['confidences'][1] +
                                           smpl_landmarks['confidences'][2]) / 2
        smpl_landmarks['detection_status'][0] = f'derived_from_hips_{hip_quality}'

    # *** IMPROVED HEAD CALCULATION ***
    # MediaPipe landmark indices for head-related points
    NOSE = 0
    LEFT_EYE = 2
    RIGHT_EYE = 5
    LEFT_EAR = 7
    RIGHT_EAR = 8

    # Calculate anatomically accurate head position
    head_calculated = False
    head_quality = "fallback"
    head_confidence = 0.0

    # Best case: both ears and eyes are detected
    if all(idx in mediapipe_lookup for idx in [LEFT_EAR, RIGHT_EAR, LEFT_EYE, RIGHT_EYE]):
        left_ear = mediapipe_lookup[LEFT_EAR]['point_3d']
        right_ear = mediapipe_lookup[RIGHT_EAR]['point_3d']
        left_eye = mediapipe_lookup[LEFT_EYE]['point_3d']
        right_eye = mediapipe_lookup[RIGHT_EYE]['point_3d']

        # Calculate midpoints
        mid_ears = [(left_ear[0] + right_ear[0])/2,
                    (left_ear[1] + right_ear[1])/2,
                    (left_ear[2] + right_ear[2])/2]

        mid_eyes = [(left_eye[0] + right_eye[0])/2,
                    (left_eye[1] + right_eye[1])/2,
                    (left_eye[2] + right_eye[2])/2]

        # Vector from mid eyes to mid ears represents direction toward back of head
        eye_to_ear_x = mid_ears[0] - mid_eyes[0]
        eye_to_ear_y = mid_ears[1] - mid_eyes[1]
        eye_to_ear_z = mid_ears[2] - mid_eyes[2]

        # Normalize the vector
        vec_length = (eye_to_ear_x**2 + eye_to_ear_y**2 + eye_to_ear_z**2)**0.5
        if vec_length > 0:
            eye_to_ear_x /= vec_length
            eye_to_ear_y /= vec_length
            eye_to_ear_z /= vec_length

        # Calculate head size (distance between ears)
        head_width = ((left_ear[0] - right_ear[0])**2 +
                      (left_ear[1] - right_ear[1])**2 +
                      (left_ear[2] - right_ear[2])**2)**0.5

        # Head joint: move slightly back from mid-ears
        backward_offset = 0.1 * head_width  # 10% of head width

        head = [
            mid_ears[0] + eye_to_ear_x * backward_offset,
            mid_ears[1] + eye_to_ear_y * backward_offset,
            mid_ears[2] + eye_to_ear_z * backward_offset
        ]

        head_calculated = True
        head_quality = "anatomical_ears_eyes"
        head_confidence = (mediapipe_lookup[LEFT_EAR]['combined_visibility'] +
                          mediapipe_lookup[RIGHT_EAR]['combined_visibility'] +
                          mediapipe_lookup[LEFT_EYE]['combined_visibility'] +
                          mediapipe_lookup[RIGHT_EYE]['combined_visibility']) / 4

    # Second option: both ears detected, no eyes
    elif all(idx in mediapipe_lookup for idx in [LEFT_EAR, RIGHT_EAR]):
        left_ear = mediapipe_lookup[LEFT_EAR]['point_3d']
        right_ear = mediapipe_lookup[RIGHT_EAR]['point_3d']

        # Calculate midpoint between ears
        mid_ears = [(left_ear[0] + right_ear[0])/2,
                    (left_ear[1] + right_ear[1])/2,
                    (left_ear[2] + right_ear[2])/2]

        # If nose is available, use it to determine backward direction
        if NOSE in mediapipe_lookup:
            nose = mediapipe_lookup[NOSE]['point_3d']

            # Vector from nose to mid-ears gives approximate forward-back direction
            nose_to_ear_x = mid_ears[0] - nose[0]
            nose_to_ear_y = mid_ears[1] - nose[1]
            nose_to_ear_z = mid_ears[2] - nose[2]

            # Normalize the vector
            vec_length = (nose_to_ear_x**2 + nose_to_ear_y**2 + nose_to_ear_z**2)**0.5
            if vec_length > 0:
                nose_to_ear_x /= vec_length
                nose_to_ear_y /= vec_length
                nose_to_ear_z /= vec_length

            # Calculate head size (distance between ears)
            head_width = ((left_ear[0] - right_ear[0])**2 +
                         (left_ear[1] - right_ear[1])**2 +
                         (left_ear[2] - right_ear[2])**2)**0.5

            # Head joint: move slightly back from mid-ears
            backward_offset = 0.2 * head_width  # 10% of head width

            head = [
                mid_ears[0] + nose_to_ear_x * backward_offset,
                mid_ears[1] + nose_to_ear_y * backward_offset,
                mid_ears[2] + nose_to_ear_z * backward_offset
            ]

            head_calculated = True
            head_quality = "anatomical_ears_nose"
            head_confidence = (mediapipe_lookup[LEFT_EAR]['combined_visibility'] +
                              mediapipe_lookup[RIGHT_EAR]['combined_visibility'] +
                              mediapipe_lookup[NOSE]['combined_visibility']) / 3
        else:
            # Just use mid-ears
            head = mid_ears
            head_calculated = True
            head_quality = "anatomical_ears_only"
            head_confidence = (mediapipe_lookup[LEFT_EAR]['combined_visibility'] +
                              mediapipe_lookup[RIGHT_EAR]['combined_visibility']) / 2

    # Last resort: just use nose if available
    elif NOSE in mediapipe_lookup:
        # Use nose as a fallback
        head = mediapipe_lookup[NOSE]['point_3d']
        head_calculated = True
        head_quality = "fallback_nose"
        head_confidence = mediapipe_lookup[NOSE]['combined_visibility']

    # Update SMPL head with our improved calculation
    if head_calculated:
        # Store head position
        smpl_landmarks['points'][15] = head

        # Ensure head is in indices if not already
        if 15 not in smpl_landmarks['indices']:
            smpl_landmarks['indices'].append(15)

        # Update confidence and status
        smpl_landmarks['confidences'][15] = head_confidence
        smpl_landmarks['detection_status'][15] = f'derived_{head_quality}'

    # Neck (midpoint between shoulders, slightly elevated)
    if 16 in smpl_landmarks['points'] and 17 in smpl_landmarks['points']:
        shoulder_quality = smpl_landmarks['detection_status'][16].split('_')[1] + "_" + smpl_landmarks['detection_status'][17].split('_')[1]

        left_shoulder = smpl_landmarks['points'][16]
        right_shoulder = smpl_landmarks['points'][17]
        # Calculate midpoint of shoulders
        mid_shoulders = [(left_shoulder[0] + right_shoulder[0])/2,
                        (left_shoulder[1] + right_shoulder[1])/2,
                        (left_shoulder[2] + right_shoulder[2])/2]
        # Elevate slightly for neck position
        if 15 in smpl_landmarks['points']:  # If head is present
            head = smpl_landmarks['points'][15]
            # Place neck 1/4 of the distance from mid_shoulders to head
            neck = [mid_shoulders[0] + (head[0] - mid_shoulders[0]) * 0.25,
                   mid_shoulders[1] + (head[1] - mid_shoulders[1]) * 0.25,
                   mid_shoulders[2] + (head[2] - mid_shoulders[2]) * 0.25]

            head_quality = smpl_landmarks['detection_status'][15].split('_')[1]
            neck_quality = f"shoulder_head_{shoulder_quality}_{head_quality}"
        else:
            # Simple elevation without head reference
            neck_elevation = 0.1  # Adjust based on your model scale
            neck = [mid_shoulders[0],
                    mid_shoulders[1] + neck_elevation,
                    mid_shoulders[2]]
            neck_quality = f"shoulders_only_{shoulder_quality}"

        smpl_landmarks['points'][12] = neck
        smpl_landmarks['indices'].append(12)
        smpl_landmarks['confidences'][12] = (smpl_landmarks['confidences'][16] +
                                            smpl_landmarks['confidences'][17]) / 2
        smpl_landmarks['detection_status'][12] = f'derived_{neck_quality}'

    # Left and right collar (derived from shoulder and neck)
    if 12 in smpl_landmarks['points']:
        if 16 in smpl_landmarks['points']:  # Left collar
            neck = smpl_landmarks['points'][12]
            left_shoulder = smpl_landmarks['points'][16]
            left_collar = [(neck[0] + left_shoulder[0])/2,
                          (neck[1] + left_shoulder[1])/2,
                          (neck[2] + left_shoulder[2])/2]

            smpl_landmarks['points'][13] = left_collar
            smpl_landmarks['indices'].append(13)
            smpl_landmarks['confidences'][13] = smpl_landmarks['confidences'][16] * 0.9  # Slightly lower confidence
            smpl_landmarks['detection_status'][13] = f'derived_from_neck_shoulder_{smpl_landmarks["detection_status"][16].split("_")[1]}'

        if 17 in smpl_landmarks['points']:  # Right collar
            neck = smpl_landmarks['points'][12]
            right_shoulder = smpl_landmarks['points'][17]
            right_collar = [(neck[0] + right_shoulder[0])/2,
                           (neck[1] + right_shoulder[1])/2,
                           (neck[2] + right_shoulder[2])/2]


            smpl_landmarks['points'][14] = right_collar
            smpl_landmarks['indices'].append(14)
            smpl_landmarks['confidences'][14] = smpl_landmarks['confidences'][17] * 0.9  # Slightly lower confidence
            smpl_landmarks['detection_status'][14] = f'derived_from_neck_shoulder_{smpl_landmarks["detection_status"][17].split("_")[1]}'

    # Spine points (derived from pelvis, mid-back, and neck)
    if 0 in smpl_landmarks['points'] and 12 in smpl_landmarks['points']:
        pelvis = smpl_landmarks['points'][0]
        neck = smpl_landmarks['points'][12]

        # Calculate spine points by dividing the space between pelvis and neck
        spine1 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.35,
                 pelvis[1] + (neck[1] - pelvis[1]) * 0.35,
                 pelvis[2] + (neck[2] - pelvis[2]) * 0.35]

        spine2 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.5,
                 pelvis[1] + (neck[1] - pelvis[1]) * 0.5,
                 pelvis[2] + (neck[2] - pelvis[2]) * 0.5]

        spine3 = [pelvis[0] + (neck[0] - pelvis[0]) * 0.75,
                 pelvis[1] + (neck[1] - pelvis[1]) * 0.75,
                 pelvis[2] + (neck[2] - pelvis[2]) * 0.75]

        new_pelvis = [(pelvis[0] + spine1[0])/2.0,
                      (pelvis[1] + spine1[1])/2.0,
                      (pelvis[2] + spine1[2])/2.0]
        # Store spine points
        smpl_landmarks['points'][3] = spine1
        smpl_landmarks['points'][6] = spine2
        smpl_landmarks['points'][9] = spine3

        # recalculating pelvis
        smpl_landmarks['points'][0] = new_pelvis


        ## recalculating collars
        # modified left_collar z coordinate
        left_collar[2] = (neck[2] +  spine3[2])/2.0
        right_collar[2] = (neck[2] +  spine3[2])/2.0
        smpl_landmarks['points'][13] = left_collar
        smpl_landmarks['points'][14] = right_collar



        smpl_landmarks['indices'].extend([3, 6, 9])

        # Decreasing confidence as we move up the spine
        spine_conf = (smpl_landmarks['confidences'][0] + smpl_landmarks['confidences'][12]) / 2
        smpl_landmarks['confidences'][3] = spine_conf * 0.9
        smpl_landmarks['confidences'][6] = spine_conf * 0.85
        smpl_landmarks['confidences'][9] = spine_conf * 0.8

        spine_quality = f"pelvis_neck_{smpl_landmarks['detection_status'][0].split('_')[1]}_{smpl_landmarks['detection_status'][12].split('_')[1]}"
        smpl_landmarks['detection_status'][3] = f'derived_spine1_{spine_quality}'
        smpl_landmarks['detection_status'][6] = f'derived_spine2_{spine_quality}'
        smpl_landmarks['detection_status'][9] = f'derived_spine3_{spine_quality}'

    # Sort the indices for consistent ordering
    smpl_landmarks['indices'] = sorted(smpl_landmarks['indices'])

    # Organize detection information by category
    detection_info = {
        'direct_from_both_views': [],
        'direct_from_partial_view': [],
        'derived_from_high_quality': [],
        'derived_from_partial': []
    }

    for idx, status in smpl_landmarks['detection_status'].items():
        if status.startswith('direct'):
            if 'high' in status:
                detection_info['direct_from_both_views'].append(idx)
            else:
                detection_info['direct_from_partial_view'].append(idx)
        elif status.startswith('derived'):
            if 'high' in status:
                detection_info['derived_from_high_quality'].append(idx)
            else:
                detection_info['derived_from_partial'].append(idx)

    # Create a summary of detected keypoints
    detection_summary = {
        'direct_detections': [idx for idx, status in smpl_landmarks['detection_status'].items()
                             if status.startswith('direct')],
        'derived_detections': [idx for idx, status in smpl_landmarks['detection_status'].items()
                              if status.startswith('derived')],
        'high_quality_detections': detection_info['direct_from_both_views'] + detection_info['derived_from_high_quality'],
        'partial_quality_detections': detection_info['direct_from_partial_view'] + detection_info['derived_from_partial'],
        'missing_keypoints': [idx for idx in range(22) if idx not in smpl_landmarks['indices']]
    }

    # Add summary statistics
    detection_summary['total_detected'] = len(smpl_landmarks['indices'])
    detection_summary['direct_detected'] = len(detection_summary['direct_detections'])
    detection_summary['derived_detected'] = len(detection_summary['derived_detections'])
    detection_summary['high_quality_count'] = len(detection_summary['high_quality_detections'])
    detection_summary['partial_quality_count'] = len(detection_summary['partial_quality_detections'])
    detection_summary['missing_count'] = len(detection_summary['missing_keypoints'])
    detection_summary['detection_rate'] = detection_summary['total_detected'] / 22  # 22 SMPL keypoints total

    smpl_landmarks['detection_info'] = detection_info
    smpl_landmarks['detection_summary'] = detection_summary

    # Print summary report
    print("\nSMPL Keypoint Detection Summary:")
    print(f"  Total keypoints detected: {detection_summary['total_detected']}/22 ({detection_summary['detection_rate']*100:.1f}%)")
    print(f"  Direct detections: {detection_summary['direct_detected']} ({len(detection_info['direct_from_both_views'])} high quality)")
    print(f"  Derived detections: {detection_summary['derived_detected']} ({len(detection_info['derived_from_high_quality'])} from high quality sources)")

    # Print high quality keypoints
    high_quality_names = [smpl_to_mediapipe_map[idx][1] for idx in detection_summary['high_quality_detections']]
    print(f"  High quality keypoints: {len(high_quality_names)}")
    print(f"    {high_quality_names}")

    # Print missing keypoints
    if detection_summary['missing_keypoints']:
        missing_names = [smpl_to_mediapipe_map[idx][1] for idx in detection_summary['missing_keypoints']]
        print(f"  Missing keypoints: {detection_summary['missing_count']}")
        print(f"    {missing_names}")

    return smpl_landmarks

# Format: {smpl_index: (mediapipe_index, description)}
smpl_to_mediapipe_map = {
        0: (None, 'pelvis'),  # No direct MediaPipe equivalent, can be derived from hips
        1: (23, 'left_hip'),
        2: (24, 'right_hip'),
        3: (None, 'spine1'),  # No direct MediaPipe equivalent
        4: (25, 'left_knee'),
        5: (26, 'right_knee'),
        6: (None, 'spine2'),  # No direct MediaPipe equivalent
        7: (27, 'left_ankle'),
        8: (28, 'right_ankle'),
        9: (None, 'spine3'),  # No direct MediaPipe equivalent
        10: (31, 'left_foot'),  # MediaPipe left_foot_index
        11: (32, 'right_foot'),  # MediaPipe right_foot_index
        12: (None, 'neck'),  # Could be derived from shoulders
        13: (None, 'left_collar'),  # No direct MediaPipe equivalent
        14: (None, 'right_collar'),  # No direct MediaPipe equivalent
        15: (0, 'head'),  # MediaPipe nose, approximate for head
        16: (11, 'left_shoulder'),
        17: (12, 'right_shoulder'),
        18: (13, 'left_elbow'),
        19: (14, 'right_elbow'),
        20: (15, 'left_wrist'),
        21: (16, 'right_wrist')
    }



def conditionally_swap_left_right_landmarks(combined_landmarks):
    """
    Conditionally swap left and right landmarks based on body structural analysis.
    Uses multiple reference points to determine body orientation and correct left/right assignments.

    Args:
        combined_landmarks: List of dictionaries containing landmark data

    Returns:
        corrected_landmarks: List of dictionaries with corrected landmarks
    """

    # Create a deep copy to avoid modifying the original
    corrected_landmarks = copy.deepcopy(combined_landmarks)

    # Create a dictionary for easy access to landmarks
    landmark_dict = {lm['name']: lm for lm in corrected_landmarks}

    # Check if we have all necessary landmarks for determining orientation
    required_landmarks = ['nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
    if not all(lm in landmark_dict for lm in required_landmarks):
        print("Warning: Missing key landmarks. Cannot determine orientation reliably.")
        return corrected_landmarks

    # Get coordinates for key body parts
    nose_coord = np.array(landmark_dict['nose']['point_3d'])
    left_shoulder_coord = np.array(landmark_dict['left_shoulder']['point_3d'])
    right_shoulder_coord = np.array(landmark_dict['right_shoulder']['point_3d'])
    left_hip_coord = np.array(landmark_dict['left_hip']['point_3d'])
    right_hip_coord = np.array(landmark_dict['right_hip']['point_3d'])

    # Calculate midpoints
    shoulder_midpoint = (left_shoulder_coord + right_shoulder_coord) / 2
    hip_midpoint = (left_hip_coord + right_hip_coord) / 2

    # Step 1: Determine if body is upright or upside down
    is_upright = shoulder_midpoint[2] > hip_midpoint[2]

    print(f"Body orientation: {'Upright' if is_upright else 'Upside down'}")

    # Step 2: Determine facing direction (±y)
    # For an upright body, check if the nose is in front of or behind the shoulder midpoint
    # For an upside-down body, the logic is reversed

    # Vector from hip midpoint to shoulder midpoint (defines the body's vertical axis)
    vertical_axis = shoulder_midpoint - hip_midpoint

    # Vector from shoulder midpoint to nose
    to_nose = nose_coord - shoulder_midpoint

    # Project the to_nose vector onto the y-axis to determine facing direction
    # We assume the coordinate system has y pointing forward/backward
    facing_positive_y = None

    if is_upright:
        # In upright pose, positive y direction is determined by nose position relative to shoulders
        facing_positive_y = to_nose[1] > 0
    else:
        # In upside-down pose, the logic is reversed
        facing_positive_y = to_nose[1] < 0

    print(f"Body is facing: {'+y' if facing_positive_y else '-y'} direction")

    # Step 3: Check if left/right assignment is correct
    # This depends on both the upright status and facing direction
    needs_swap = False

    # Calculate shoulder width vector (from right to left shoulder)
    shoulder_width_vector = left_shoulder_coord - right_shoulder_coord

    # Calculate hip width vector (from right to left hip)
    hip_width_vector = left_hip_coord - right_hip_coord

    # In standard anatomical position (upright, facing -y),
    # the x-component of these vectors should be positive
    # (left shoulder/hip has greater x value than right)

    # Analyze both shoulders and hips for a more robust determination
    shoulder_correct = shoulder_width_vector[0] > 0
    hip_correct = hip_width_vector[0] > 0

    # Adjust expected orientation based on body position
    if facing_positive_y:
        # If facing +y, we expect the opposite x-ordering
        shoulder_correct = not shoulder_correct
        hip_correct = not hip_correct

    # Take a "vote" from shoulders and hips
    # If both suggest incorrectness, we swap
    # If they disagree, we trust the shoulders more
    if not shoulder_correct:
        if not hip_correct:
            # Both suggest swap is needed
            needs_swap = True
            print("Both shoulders and hips suggest incorrect left/right assignment")
        else:
            # Shoulders suggest swap, hips don't
            # We trust shoulders more for upper body
            needs_swap = True
            print("Shoulders suggest incorrect left/right assignment (overriding hips)")
    elif not hip_correct:
        # Shoulders say no swap, hips say swap
        # If available, check additional evidence from knees or elbows
        if 'left_knee' in landmark_dict and 'right_knee' in landmark_dict:
            knee_vector = np.array(landmark_dict['left_knee']['point_3d']) - np.array(landmark_dict['right_knee']['point_3d'])
            knee_correct = knee_vector[0] > 0
            if facing_positive_y:
                knee_correct = not knee_correct

            if not knee_correct:
                # Knees agree with hips
                needs_swap = True
                print("Hips and knees suggest incorrect left/right assignment (overriding shoulders)")
        else:
            # No additional evidence, trust shoulders
            print("Shoulders and hips disagree, trusting shoulders (no swap)")

    # If no swap needed, return the original copy
    if not needs_swap:
        print("No swap needed - returning original landmarks")
        return corrected_landmarks

    print("Swapping left and right landmarks...")

    # Define pairs of left-right landmarks to swap
    swap_pairs = [
        ("left_eye_inner", "right_eye_inner"),
        ("left_eye", "right_eye"),
        ("left_eye_outer", "right_eye_outer"),
        ("left_ear", "right_ear"),
        ("mouth_left", "mouth_right"),
        ("left_shoulder", "right_shoulder"),
        ("left_elbow", "right_elbow"),
        ("left_wrist", "right_wrist"),
        ("left_pinky", "right_pinky"),
        ("left_index", "right_index"),
        ("left_thumb", "right_thumb"),
        ("left_hip", "right_hip"),
        ("left_knee", "right_knee"),
        ("left_ankle", "right_ankle"),
        ("left_heel", "right_heel"),
        ("left_foot_index", "right_foot_index")
    ]

    # Swap the coordinates for each pair
    swapped_count = 0
    for left_name, right_name in swap_pairs:
        # Ensure both landmarks exist
        if left_name in landmark_dict and right_name in landmark_dict:
            left_landmark = landmark_dict[left_name]
            right_landmark = landmark_dict[right_name]

            # Swap their coordinates
            left_landmark['point_3d'], right_landmark['point_3d'] = (
                right_landmark['point_3d'], left_landmark['point_3d']
            )

            # Swap confidences too
            left_landmark['combined_visibility'], right_landmark['combined_visibility'] = (
                right_landmark['combined_visibility'], left_landmark['combined_visibility']
            )

            swapped_count += 1

    print(f"Swapped coordinates for {swapped_count} pairs of left-right landmarks")
    return corrected_landmarks

def estimate_pose_from_point_cloud(config, aligned_points,  projection_info,verbose=True):
    """
    Main function to estimate SMPL pose parameters from aligned point cloud.

    Args:
        aligned_points: Aligned point cloud
        body_params_fID: Initial body parameters
        projection_info: Dictionary of projection information for coordinate mapping
        output_dir: Directory to save intermediate results

    Returns:
        pose_params: Dictionary with SMPL pose parameters
    """
    # Create output directory

    output_dir = config.object_dir
    os.makedirs(output_dir, exist_ok=True)

    # Get the front and side image paths from projection_info
    front_path = projection_info['front_image_path']
    side_path = projection_info['side_image_path']

    print(f"Processing front view from: {front_path}")
    print(f"Processing side view from: {side_path}")

    # Detect poses in both projections, specifying the view type
    front_landmarks, front_detection = detect_pose_from_projection(config,
        front_path,
        projection_info=projection_info,
        view_type='front',
        verbose=verbose
    )

    side_landmarks, side_detection = detect_pose_from_projection(config,
        side_path,
        projection_info=projection_info,
        view_type='side',
        verbose=verbose
    )


    ## front and side landmark reports


    # Combine the two projections to get complete 3D landmarks
    # Combine the two projections and get the report
    combined_landmarks, landmark_report = combine_projections_to_3d_with_report(
        front_landmarks,
        side_landmarks,
        visibility_threshold=0.1
    )


    combined_landmarks = conditionally_swap_left_right_landmarks(combined_landmarks)

    # Now you can use the SMPL keypoints
    # Printing method for when combined_landmarks is a list of dictionaries
    for landmark in combined_landmarks:
        idx = landmark['landmark_index']
        point_3d = landmark['point_3d']
        combined_vis = landmark['combined_visibility']
        keypoint_name = landmark['name']
        print(f"Mediapipe Keypoint {idx} ({keypoint_name}): {point_3d}, Confidence: {combined_vis:.2f}")
    ## translate to the point cloud


    ## saving mediapipe output


    # You can now access detailed information about which landmarks were detected
    print(f"Landmarks detected in both views: {[landmark_report['visibility_stats'][idx]['name'] for idx in landmark_report['detected_in_both']]}")



    # Then convert to SMPL landmarks
    smpl_landmarks = convert_mediapipe_to_smpl_landmarks(combined_landmarks, landmark_report)

    # One-time figure export. Comment this line after creating the skeleton figure inputs.
    #export_pose_keypoints_json(output_dir, combined_landmarks, smpl_landmarks, landmark_report)


    # Now you can use the SMPL keypoints
    for idx in smpl_landmarks['indices']:
        point = smpl_landmarks['points'][idx]
        confidence = smpl_landmarks['confidences'][idx]
        detection_type = smpl_landmarks['detection_status'][idx]
        keypoint_name = smpl_to_mediapipe_map[idx][1]

        print(f"SMPL Keypoint {idx} ({keypoint_name}): {point}, Confidence: {confidence:.2f}, Type: {detection_type}")




    ## visualizing mediapipe landmarks
    if verbose:
        # Visualize the 3D landmarks in mediapipe
        visualize_3d_landmarks_and_pointcloud(aligned_points, combined_landmarks, confidence_threshold=0.1)
        ## visualizing SMPL landmarks
        # Visualize the SMPL skeleton and point cloud
        visualize_smpl_landmarks_and_pointcloud(
            aligned_points,
            smpl_landmarks,
            confidence_threshold=0.1,
            save_path="smpl_skeleton.png"
        )


    return smpl_landmarks   # Return the combined landmarks for now
