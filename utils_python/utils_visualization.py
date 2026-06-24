# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Visualization helpers for point clouds, joints, skeletons, and registration checks.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

from utils_python.utils_window_sizing import get_adaptive_figure_size


SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1",
    "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3",
    "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist",
]

SMPL_KINEMATIC_TREE = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 12, 12, 12, 13, 14, 16, 17, 18, 19,
]

SMPL_BONE_COLORS = {
    "torso": "#1565C0",
    "left_leg": "#2E7D32",
    "right_leg": "#00838F",
    "left_arm": "#C62828",
    "right_arm": "#6A1B9A",
    "head": "#E65100",
}

SMPL_PART_MAP = {
    0: "torso", 1: "left_leg", 2: "right_leg", 3: "torso",
    4: "left_leg", 5: "right_leg", 6: "torso", 7: "left_leg",
    8: "right_leg", 9: "torso", 10: "left_leg", 11: "right_leg",
    12: "torso", 13: "left_arm", 14: "right_arm", 15: "head",
    16: "left_arm", 17: "right_arm", 18: "left_arm", 19: "right_arm",
    20: "left_arm", 21: "right_arm",
}


def visualize_joints_and_point_cloud(point_cloud_vertices, joints_data, title):
    """Show SMPL skeleton over point cloud using same view style as post-processor."""
    import matplotlib.pyplot as plt

    vertices = np.asarray(point_cloud_vertices)
    if vertices.size == 0:
        print(f"No point-cloud vertices to visualize for {title}")
        return

    figure_dpi = float(plt.rcParams.get("figure.dpi", 100.0))
    fig = plt.figure(figsize=get_adaptive_figure_size(dpi=figure_dpi), facecolor="#F5F5F5")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=20, fontweight="500", color="#212121", pad=8)

    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_edgecolor("none")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.xaxis.line.set_color("none")
    ax.yaxis.line.set_color("none")
    ax.zaxis.line.set_color("none")

    step = max(1, len(vertices) // 8000)
    shown_vertices = vertices[::step]
    ax.scatter(*shown_vertices.T, c="#1565C0", s=4, alpha=0.30,
               edgecolors="none", label="Point cloud")

    joint_points = {}
    for i, name in enumerate(SMPL_JOINT_NAMES):
        if name in joints_data:
            joint_points[i] = np.asarray(joints_data[name], dtype=float)

    for child_i, parent_i in enumerate(SMPL_KINEMATIC_TREE):
        if parent_i == -1:
            continue
        if child_i in joint_points and parent_i in joint_points:
            parent = joint_points[parent_i]
            child = joint_points[child_i]
            color = SMPL_BONE_COLORS.get(SMPL_PART_MAP.get(child_i, "torso"), "#888888")
            ax.plot([parent[0], child[0]], [parent[1], child[1]], [parent[2], child[2]],
                    c=color, linewidth=2.5, alpha=0.85, zorder=4)

    for i, point in joint_points.items():
        color = SMPL_BONE_COLORS.get(SMPL_PART_MAP.get(i, "torso"), "#888888")
        ax.scatter(*point, c=color, s=120, zorder=5, edgecolors="white", linewidths=0.8)

    ref_points = vertices
    if joint_points:
        ref_points = np.vstack([vertices, np.array(list(joint_points.values()))])
    spans = [np.ptp(ref_points[:, d]) for d in range(3)]
    mids = [(ref_points[:, d].max() + ref_points[:, d].min()) / 2 for d in range(3)]
    radius = max(spans) / 2 * 1.05
    ax.set_xlim(mids[0] - radius, mids[0] + radius)
    ax.set_ylim(mids[1] - radius, mids[1] + radius)
    ax.set_zlim(mids[2] - radius, mids[2] + radius)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=20, azim=30)
    ax.legend(fontsize=14, loc="upper left", facecolor="#FFFFFF", edgecolor="#BDBDBD")
    plt.tight_layout()
    plt.show()

# Point-cloud visualizers moved from utils_main.py
def visualize_two_point_clouds_stable(input_1, input_2, m=10, shift_distance = 0,output_path="point_clouds.png"):
    """
    Create a non-interactive visualization of two point clouds and save to file.

    Args:
        input_1: First point cloud as numpy array (N, 3)
        input_2: Second point cloud as numpy array (N, 3)
        m: Number of corresponding points to highlight
        output_path: Path to save the output image
    """
    # Ensure inputs are proper numpy arrays with correct shape
    input_1 = np.asarray(input_1)
    input_2 = np.asarray(input_2)

    # Check shapes and fix if needed
    if len(input_1.shape) != 2 or input_1.shape[1] != 3:
        print(f"Warning: Reshaping input_1 from {input_1.shape}")
        input_1 = np.reshape(input_1, (-1, 3))

    if len(input_2.shape) != 2 or input_2.shape[1] != 3:
        print(f"Warning: Reshaping input_2 from {input_2.shape}")
        input_2 = np.reshape(input_2, (-1, 3))

    print(f"Point cloud shapes: input_1 {input_1.shape}, input_2 {input_2.shape}")

    # Create figure with multiple 3D subplots for different angles
    fig = plt.figure(figsize=(15, 10))

    # Create different views
    views = [
        {"elevation": 30, "azimuth": 0, "title": "Front View"},
    ]

    # Shift distance for separation


    # Process each view
    for i, view in enumerate(views):
        ax = fig.add_subplot(1, 1, 1, projection="3d")

        # Plot first point cloud (blue)
        points1 = input_1.copy()
        points1[:, 0] = points1[:, 0] - shift_distance
        ax.scatter(points1[:, 0], points1[:, 1], points1[:, 2],
                   c='blue', s=1, alpha=0.5, label='Point Cloud 1')

        # Plot second point cloud (red)
        points2 = input_2.copy()
        points2[:, 0] = points2[:, 0] + shift_distance
        ax.scatter(points2[:, 0], points2[:, 1], points2[:, 2],
                   c='red', s=1, alpha=0.5, label='Point Cloud 2')

        # Highlight corresponding points
        m = min(m, len(input_1), len(input_2))
        indices = np.random.choice(min(len(input_1), len(input_2)), size=m, replace=False)

        for j, idx in enumerate(indices[:5]):  # Limit to 5 points for clarity
            p1 = points1[idx]
            p2 = points2[idx]

            # Highlight points
            ax.scatter(p1[0], p1[1], p1[2], c='yellow', s=30, label=f'Point {j}' if j==0 else "")
            ax.scatter(p2[0], p2[1], p2[2], c='green', s=30)

            # Draw connecting line
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'k--', alpha=0.3)


        ## plotting centroid of the two clouds
        centroid_1 = np.mean(input_1,axis=0)
        centroid_2 = np.mean(input_2,axis=0)

        # Highlight points
        ax.scatter(centroid_1[0], centroid_1[1], centroid_1[2], c='black', s=30, label= 'o1')
        ax.scatter(centroid_2[0], centroid_2[1], centroid_2[2], c='black', s=30, label= 'o2')



        # Set view angle
        ax.view_init(elev=view["elevation"], azim=view["azimuth"])

        # Set title and labels
        ax.set_title(view["title"])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        # Make axis limits the same for all views
        all_points = np.vstack([points1, points2])
        max_range = np.max(np.ptp(all_points, axis=0)) / 2
        mid = np.mean(all_points, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    # Add legend to the first subplot only
    handles, labels = fig.axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc='lower center', ncol=3)

    # Add overall title
    plt.suptitle("Point Cloud Comparison", fontsize=16)
    plt.tight_layout()

    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")

    # Try to display, but don't fail if it doesn't work
    try:
        plt.show()
    except Exception as e:
        print(f"Could not display interactive plot: {e}")

    return output_path

def visualize_point_cloud(input_1, input_2=None, shift_distance=0, verbose=True, output_path=None, special_indices=None):
    """
    Visualize one point cloud, or compare two point clouds in one 3D view.

    Args:
        input_1: First point cloud as numpy array (N, 3)
        input_2: Optional second point cloud as numpy array (N, 3)
        shift_distance: Distance to shift point clouds apart for visualization
        verbose: Whether to display the plot interactively
        output_path: Path to save the output image
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import gc

    # Ensure inputs are proper numpy arrays with correct shape
    input_1 = np.asarray(input_1)
    if input_2 is not None:
        input_2 = np.asarray(input_2)

    # Check shapes and fix if needed
    if len(input_1.shape) != 2 or input_1.shape[1] != 3:
        print(f"Warning: Reshaping input_1 from {input_1.shape}")
        input_1 = np.reshape(input_1, (-1, 3))

    if input_2 is not None:
        if len(input_2.shape) != 2 or input_2.shape[1] != 3:
            print(f"Warning: Reshaping input_2 from {input_2.shape}")
            input_2 = np.reshape(input_2, (-1, 3))

    if input_2 is None:
        print(f"Point cloud shape: input_1 {input_1.shape}")
    else:
        print(f"Point cloud shapes: input_1 {input_1.shape}, input_2 {input_2.shape}")

    # Create figure with 3D subplot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Plot first point cloud (blue)
    points1 = input_1.copy()
    points1[:, 0] = points1[:, 0] - shift_distance
    ax.scatter(points1[:, 0], points1[:, 1], points1[:, 2],
               c='blue', s=1, alpha=0.5, label='Point Cloud 1')

    points2 = None
    if input_2 is not None:
        # Plot second point cloud (red)
        points2 = input_2.copy()
        points2[:, 0] = points2[:, 0] + shift_distance
        ax.scatter(points2[:, 0], points2[:, 1], points2[:, 2],
                   c='red', s=1, alpha=0.5, label='Point Cloud 2')

    # Calculate centroids and plot them
    centroid_1 = np.mean(input_1, axis=0)
    centroid_2 = np.mean(input_2, axis=0) if input_2 is not None else None

    # Adjust centroid x-coordinates for shifted visualization
    centroid_1_shifted = centroid_1.copy()
    centroid_1_shifted[0] -= shift_distance
    if centroid_2 is not None:
        centroid_2_shifted = centroid_2.copy()
        centroid_2_shifted[0] += shift_distance

    # # Plot centroids
    # ax.scatter(centroid_1_shifted[0], centroid_1_shifted[1], centroid_1_shifted[2],
    #            c='black', s=30, label='Centroid 1')
    # ax.scatter(centroid_2_shifted[0], centroid_2_shifted[1], centroid_2_shifted[2],
    #            c='black', s=30, label='Centroid 2')

    if special_indices is not None:
        print("plotting special points", special_indices)
        i = special_indices
        ax.scatter(points1[i, 0], points1[i, 1], points1[i, 2],  c='black', s=30, label='special1')
        if points2 is not None:
            ax.scatter(points2[i, 0], points2[i, 1], points2[i, 2],  c='black', s=30, label='special2')


    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Point Cloud Comparison' if input_2 is not None else 'Point Cloud')

    # Make axis limits the same for all views
    all_points = np.vstack([points1, points2]) if points2 is not None else points1
    max_range = np.max(np.ptp(all_points, axis=0)) / 2
    mid = np.mean(all_points, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    # Add legend
    ax.legend()

    # Save figure
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")

    # After creating your plot and before plt.show()
    ax.set_facecolor('none')  # Transparent background
    ax.grid(False)  # Remove grid
    ax.set_xticks([])  # Remove x-axis ticks
    ax.set_yticks([])  # Remove y-axis ticks
    ax.set_zticks([])  # Remove z-axis ticks (for 3D plots)
    ax.set_xlabel('')  # Remove x-axis label
    ax.set_ylabel('')  # Remove y-axis label
    ax.set_zlabel('')  # Remove z-axis label (for 3D plots)
    ax.axis('off')  # Turn off axis lines and labels

    # For 3D plots, you may also want:
    ax.xaxis.pane.fill = False  # Remove x-pane fill
    ax.yaxis.pane.fill = False  # Remove y-pane fill
    ax.zaxis.pane.fill = False  # Remove z-pane fill
    ax.xaxis.pane.set_edgecolor('w')  # White edges for panes
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')
    # Try to display, but don't fail if it doesn't work
    if verbose:
        try:
            plt.show()
        except Exception as e:
            print(f"Could not display interactive plot: {e}")
        finally:
            try:
                plt.close(fig)
            except Exception:
                pass
            gc.collect()
    else:
        try:
            plt.close(fig)
        except Exception:
            pass
        gc.collect()

    return output_path

def visualize_point_cloud_plain(input_1, verbose=True, output_path=None):
    """
    Create a visualization of a point cloud and save to file.

    Args:
        input_1: Point cloud as numpy array (N, 3)
        verbose: Whether to display the plot interactively
        output_path: Path to save the output image
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # Ensure input is a proper numpy array with correct shape
    input_1 = np.asarray(input_1)

    # Check shape and fix if needed
    if len(input_1.shape) != 2 or input_1.shape[1] != 3:
        print(f"Warning: Reshaping input_1 from {input_1.shape}")
        input_1 = np.reshape(input_1, (-1, 3))

    print(f"Point cloud shape: {input_1.shape}")

    # Create figure with 3D subplot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Plot point cloud (gray)
    ax.scatter(input_1[:, 0], input_1[:, 1], input_1[:, 2],
               c='gray', s=1, alpha=0.5, label='Point Cloud')

    # Set labels and title
    ax.set_title('Point Cloud Visualization')

    # Make axis limits appropriate
    max_range = np.max(np.ptp(input_1, axis=0)) / 2
    mid = np.mean(input_1, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    # Add legend
    ax.legend()

    # Save figure
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")

    # After creating your plot and before plt.show()
    ax.set_facecolor('none')  # Transparent background
    ax.grid(False)  # Remove grid
    ax.set_xticks([])  # Remove x-axis ticks
    ax.set_yticks([])  # Remove y-axis ticks
    ax.set_zticks([])  # Remove z-axis ticks (for 3D plots)
    ax.set_xlabel('')  # Remove x-axis label
    ax.set_ylabel('')  # Remove y-axis label
    ax.set_zlabel('')  # Remove z-axis label (for 3D plots)
    ax.axis('off')  # Turn off axis lines and labels

    # For 3D plots, you may also want:
    ax.xaxis.pane.fill = False  # Remove x-pane fill
    ax.yaxis.pane.fill = False  # Remove y-pane fill
    ax.zaxis.pane.fill = False  # Remove z-pane fill
    ax.xaxis.pane.set_edgecolor('w')  # White edges for panes
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    # Try to display, but don't fail if it doesn't work
    if verbose:
        try:
            plt.show()
        except Exception as e:
            print(f"Could not display interactive plot: {e}")

    return output_path

def visualize_correspondence_quality(smpl_vertices, aligned_input_vertices, correspondence, output_path="correspondence_quality.png",verbose=False):
    """
    Visualize the quality of correspondence by coloring SMPL vertices based on distance to corresponding input vertices.

    Args:
        smpl_vertices: numpy array of shape (N, 3) for the SMPL vertices
        aligned_input_vertices: numpy array of shape (M, 3) for the aligned input vertices
        correspondence: numpy array of shape (N,) giving the correspondence mapping
        output_path: Path to save the visualization
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    # Calculate distances
    distances = np.linalg.norm(smpl_vertices - aligned_input_vertices[correspondence], axis=1)

    # Create figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Normalize distances for coloring (using percentile to handle outliers)
    max_dist = np.percentile(distances, 95)  # Use 95th percentile instead of max
    normalized_distances = np.clip(distances / max_dist, 0, 1)

    # Plot SMPL vertices colored by distance
    scatter = ax.scatter(
        smpl_vertices[:, 0],
        smpl_vertices[:, 1],
        smpl_vertices[:, 2],
        c=distances,
        cmap='coolwarm',
        s=10,
        alpha=0.7
    )

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Distance to corresponding input vertex')

    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Correspondence Quality Visualization')

    # Set equal aspect ratio for all axes
    # First get the limits of each axis
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    # Calculate the range of each axis
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    # Find the greatest range for normalization
    max_range = max(x_range, y_range, z_range)

    # Calculate the midpoints of each axis
    x_mid = (x_limits[1] + x_limits[0]) / 2
    y_mid = (y_limits[1] + y_limits[0]) / 2
    z_mid = (z_limits[1] + z_limits[0]) / 2

    # Set new limits with equal ranges centered on the original midpoints
    ax.set_xlim3d([x_mid - max_range / 2, x_mid + max_range / 2])
    ax.set_ylim3d([y_mid - max_range / 2, y_mid + max_range / 2])
    ax.set_zlim3d([z_mid - max_range / 2, z_mid + max_range / 2])

    # Set equal aspect ratio (alternative method, sometimes works better)
    ax.set_box_aspect([1.0, 1.0, 1.0])

    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")

    # # Create a histogram of distances
    # plt.figure(figsize=(10, 6))
    # plt.hist(distances, bins=50, alpha=0.7, color='skyblue')
    # plt.axvline(np.mean(distances), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {np.mean(distances):.4f}')
    # plt.axvline(np.median(distances), color='green', linestyle='dashed', linewidth=2, label=f'Median: {np.median(distances):.4f}')
    # plt.xlabel('Distance Between Corresponding Vertices')
    # plt.ylabel('Frequency')
    # plt.title('Distribution of Vertex Distances')
    # plt.legend()
    # plt.grid(alpha=0.3)

    # # Save histogram
    # histogram_path = output_path.replace('.png', '_histogram.png')
    # plt.savefig(histogram_path, dpi=300, bbox_inches='tight')
    # print(f"Histogram saved to {histogram_path}")

    if(verbose):
        plt.show()

def visualize_sparse_to_dense_correspondence(smpl_vertices, aligned_input_vertices, correspondence,
                                            m=10, shift_distance=1.5,
                                            output_path="sparse_to_dense_correspondence.png",verbose=False):
    """
    Create a visualization of correspondence between a sparse point cloud (SMPL) and
    a dense point cloud (aligned input), with color-coding for corresponding vertices.

    Args:
        smpl_vertices: Sparse point cloud as numpy array (N, 3) - SMPL vertices
        aligned_input_vertices: Dense point cloud as numpy array (M, 3) - aligned input vertices (M >> N)
        correspondence: numpy array of shape (N,) where correspondence[i] gives the index in
                       aligned_input_vertices that corresponds to smpl_vertices[i]
        m: Number of corresponding points to highlight with lines
        shift_distance: Distance to separate the two point clouds
        output_path: Path to save the output image
    """
    # Ensure inputs are proper numpy arrays with correct shape
    smpl_vertices = np.asarray(smpl_vertices)
    aligned_input_vertices = np.asarray(aligned_input_vertices)
    correspondence = np.asarray(correspondence)

    # Check shapes and fix if needed
    if len(smpl_vertices.shape) != 2 or smpl_vertices.shape[1] != 3:
        print(f"Warning: Reshaping smpl_vertices from {smpl_vertices.shape}")
        smpl_vertices = np.reshape(smpl_vertices, (-1, 3))

    if len(aligned_input_vertices.shape) != 2 or aligned_input_vertices.shape[1] != 3:
        print(f"Warning: Reshaping aligned_input_vertices from {aligned_input_vertices.shape}")
        aligned_input_vertices = np.reshape(aligned_input_vertices, (-1, 3))

    print(f"Point cloud shapes: SMPL {smpl_vertices.shape}, Aligned Input {aligned_input_vertices.shape}")
    print(f"Correspondence shape: {correspondence.shape}")

    # Create a colormap for correspondence visualization
    n_smpl_vertices = len(smpl_vertices)
    n_input_vertices = len(aligned_input_vertices)

    # Create a distinct colormap for SMPL vertices
    smpl_colors = cm.rainbow(np.linspace(0, 1, n_smpl_vertices))


    # Also create a focused view of just the correspondence (without the unmatched points)
    create_focused_correspondence_view(
        smpl_vertices,
        aligned_input_vertices,
        correspondence,
        smpl_colors,
        output_path=output_path.replace('.png', '_focused.png'),verbose=verbose
    )

    return output_path

def create_focused_correspondence_view(smpl_vertices, aligned_input_vertices, correspondence,
                                       smpl_colors, output_path="focused_correspondence.png",verbose=False):
    """
    Create a focused view showing only the matched vertices from both point clouds.
    Separates the point clouds with proper spacing and maintains equal aspect ratio.
    """
    # Create figure with a single 3D subplot
    fig = plt.figure(figsize=(15, 12))
    ax = fig.add_subplot(111, projection="3d")

    # Get only the matched input vertices
    matched_input_indices = correspondence
    matched_input_vertices = aligned_input_vertices[matched_input_indices]

    # Determine the separation distance based on the x-range of combined point clouds
    all_vertices = np.vstack([smpl_vertices, matched_input_vertices])
    x_min, x_max = np.min(all_vertices[:, 0]), np.max(all_vertices[:, 0])
    x_range = x_max - x_min
    separation = x_range * 0.6  # 60% of the range for clear separation

    # Create copies to modify without affecting originals
    smpl_vertices_shifted = smpl_vertices.copy()
    matched_input_vertices_shifted = matched_input_vertices.copy()

    # Shift the point clouds apart in X direction
    smpl_vertices_shifted[:, 0] -= separation / 1.3
    matched_input_vertices_shifted[:, 0] += separation / 1.3

    # Plot SMPL vertices
    ax.scatter(
        smpl_vertices_shifted[:, 0],
        smpl_vertices_shifted[:, 1],
        smpl_vertices_shifted[:, 2],
        c=smpl_colors,
        s=30,
        alpha=0.8,
        label='SMPL Vertices'
    )

    # Plot only the matched input vertices with corresponding colors
    ax.scatter(
        matched_input_vertices_shifted[:, 0],
        matched_input_vertices_shifted[:, 1],
        matched_input_vertices_shifted[:, 2],
        c=smpl_colors,
        s=30,
        alpha=0.8,
           label='Matched Input Vertices'
    )

    # Set title and labels
    ax.set_title("Focused View of Matched Vertices Only", fontsize=14)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)

    # Set equal aspect ratio for all axes
    all_points = np.vstack([smpl_vertices_shifted, matched_input_vertices_shifted])
    x_mid = np.mean(all_points[:, 0])
    y_mid = np.mean(all_points[:, 1])
    z_mid = np.mean(all_points[:, 2])

    # Find the max range across all dimensions
    max_range = max([
        np.max(all_points[:, 0]) - np.min(all_points[:, 0]),
        np.max(all_points[:, 1]) - np.min(all_points[:, 1]),
        np.max(all_points[:, 2]) - np.min(all_points[:, 2])
    ]) / 2.0

    # Set limits with equal aspect ratio
    ax.set_xlim(x_mid - max_range, x_mid + max_range)
    ax.set_ylim(y_mid - max_range, y_mid + max_range)
    ax.set_zlim(z_mid - max_range, z_mid + max_range)

    # Force equal aspect ratio
    ax.set_box_aspect([1, 1, 1])

    # Add legend
    ax.legend(loc='upper right')

    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Focused visualization saved to {output_path}")

    if(verbose):
        # Try to display
        try:
            plt.show()
        except Exception as e:
            print(f"Could not display interactive plot: {e}")

    return output_path

# Error visualizers moved from utils_main.py
def visualize_high_error_regions(smpl_vertices, scan_vertices, error_array, num_visual=10,
                                 figsize=(15, 12), output_path=None, verbose=True):
    """
    Visualize two point clouds with high-error regions highlighted.

    Args:
        smpl_vertices: SMPL mesh vertices (N, 3)
        scan_vertices: Scan vertices (N, 3)
        error_array: Per-vertex error values (N,)
        num_visual: Number of highest error points to highlight
        figsize: Figure size for visualization
        output_path: Path to save the figure
        verbose: Whether to display the plot

    Returns:
        fig, ax: matplotlib figure and axis objects
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np

    # Ensure inputs are proper numpy arrays
    smpl_vertices = np.asarray(smpl_vertices)
    scan_vertices = np.asarray(scan_vertices)
    error_array = np.asarray(error_array)

    # Validate shapes
    if smpl_vertices.shape[0] != error_array.shape[0]:
        raise ValueError(f"Error array length {error_array.shape[0]} doesn't match vertices {smpl_vertices.shape[0]}")

    # Find indices of highest errors
    num_visual = min(num_visual, len(error_array))
    highest_error_indices = np.argsort(error_array)[-num_visual:][::-1]

    print(f"Top {num_visual} highest error points:")
    for rank, idx in enumerate(highest_error_indices, 1):
        print(f"  {rank}. Point {idx}: error = {error_array[idx]:.4f} mm")

    # Create figure with two 3D subplots
    fig = plt.figure(figsize=figsize)

    # Subplot 1: SMPL vertices with errors highlighted
    ax1 = fig.add_subplot(121, projection='3d')

    # Plot all SMPL vertices with low alpha
    ax1.scatter(smpl_vertices[:, 0], smpl_vertices[:, 1], smpl_vertices[:, 2],
               c='lightblue', s=5, alpha=0.3, label='SMPL Vertices')

    # Highlight high-error points
    high_error_smpl = smpl_vertices[highest_error_indices]
    high_error_values = error_array[highest_error_indices]

    # Color by error magnitude
    scatter1 = ax1.scatter(high_error_smpl[:, 0], high_error_smpl[:, 1], high_error_smpl[:, 2],
                          c=high_error_values, cmap='hot', s=100, alpha=0.9,
                          edgecolors='red', linewidths=2, label='High Error Points')

    # Add text labels for top points
    for i, idx in enumerate(highest_error_indices[:5]):  # Label top 5
        point = smpl_vertices[idx]
        ax1.text(point[0], point[1], point[2], f'  {i+1}', fontsize=9, color='red')

    ax1.set_title('SMPL Vertices - High Error Regions', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    cbar1 = plt.colorbar(scatter1, ax=ax1, pad=0.1)
    cbar1.set_label('Error (mm)')

    # Subplot 2: Scan vertices with corresponding errors
    ax2 = fig.add_subplot(122, projection='3d')

    # Plot all scan vertices with low alpha
    ax2.scatter(scan_vertices[:, 0], scan_vertices[:, 1], scan_vertices[:, 2],
               c='lightgreen', s=5, alpha=0.3, label='Scan Vertices')

    # Highlight corresponding high-error points
    high_error_scan = scan_vertices[highest_error_indices]

    scatter2 = ax2.scatter(high_error_scan[:, 0], high_error_scan[:, 1], high_error_scan[:, 2],
                          c=high_error_values, cmap='hot', s=100, alpha=0.9,
                          edgecolors='red', linewidths=2, label='Corresponding High Error Points')

    # Add text labels
    for i, idx in enumerate(highest_error_indices[:5]):  # Label top 5
        point = scan_vertices[idx]
        ax2.text(point[0], point[1], point[2], f'  {i+1}', fontsize=9, color='red')

    ax2.set_title('Scan Vertices - Corresponding High Error Regions', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    cbar2 = plt.colorbar(scatter2, ax=ax2, pad=0.1)
    cbar2.set_label('Error (mm)')

    # Set equal aspect ratio and viewing angle for both subplots
    for ax in [ax1, ax2]:
        # Get limits
        all_points = np.vstack([smpl_vertices, scan_vertices])
        max_range = np.max(np.ptp(all_points, axis=0)) / 2
        mid = np.mean(all_points, axis=0)

        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        ax.view_init(elev=20, azim=45)

    plt.suptitle(f'High Error Regions Visualization (Top {num_visual} Points)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save if requested
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")

    if verbose:
        plt.show()

    return fig, ax1, ax2

def visualize_error_distribution_with_highlights(smpl_vertices, error_array, num_visual=10,
                                                 output_path=None, verbose=True):
    """
    Create a 2D visualization showing error distribution and highlighting problem areas.

    Args:
        smpl_vertices: SMPL mesh vertices (N, 3)
        error_array: Per-vertex error values (N,)
        num_visual: Number of highest error points to highlight
        output_path: Path to save the figure
        verbose: Whether to display the plot
    """
    import matplotlib.pyplot as plt
    import numpy as np

    smpl_vertices = np.asarray(smpl_vertices)
    error_array = np.asarray(error_array)

    num_visual = min(num_visual, len(error_array))
    highest_error_indices = np.argsort(error_array)[-num_visual:][::-1]

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Error histogram
    ax = axes[0, 0]
    ax.hist(error_array, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax.axvline(np.mean(error_array), color='green', linestyle='--', linewidth=2,
              label=f'Mean: {np.mean(error_array):.2f} mm')
    ax.axvline(np.median(error_array), color='orange', linestyle='--', linewidth=2,
              label=f'Median: {np.median(error_array):.2f} mm')
    ax.axvline(error_array[highest_error_indices[0]], color='red', linestyle='--', linewidth=2,
              label=f'Max: {error_array[highest_error_indices[0]]:.2f} mm')
    ax.set_xlabel('Error (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution')
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 2: Error along body height (Y-axis)
    ax = axes[0, 1]
    sorted_indices = np.argsort(smpl_vertices[:, 1])  # Sort by Y coordinate
    heights = smpl_vertices[sorted_indices, 1]
    errors_sorted = error_array[sorted_indices]

    ax.scatter(heights, errors_sorted, alpha=0.5, s=10, c='blue', label='All points')

    # Highlight high-error points
    high_error_heights = smpl_vertices[highest_error_indices, 1]
    high_error_values = error_array[highest_error_indices]
    ax.scatter(high_error_heights, high_error_values, c='red', s=100,
              edgecolors='darkred', linewidths=2, label=f'Top {num_visual} errors', zorder=5)

    ax.set_xlabel('Height (Y coordinate)')
    ax.set_ylabel('Error (mm)')
    ax.set_title('Error Distribution Along Body Height')
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 3: Top 10 error points ranking
    ax = axes[1, 0]
    top_errors = error_array[highest_error_indices]
    ranks = np.arange(1, len(top_errors) + 1)

    bars = ax.barh(ranks, top_errors, color='red', alpha=0.7, edgecolor='darkred', linewidth=2)

    # Add value labels on bars
    for i, (rank, error) in enumerate(zip(ranks, top_errors)):
        ax.text(error + 0.5, rank, f'{error:.2f}', va='center', fontsize=9)

    ax.set_ylabel('Rank')
    ax.set_xlabel('Error (mm)')
    ax.set_title(f'Top {num_visual} Highest Errors')
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis='x')

    # Plot 4: Body region heatmap (X-Z projection colored by error)
    ax = axes[1, 1]

    # Create scatter plot colored by error
    scatter = ax.scatter(smpl_vertices[:, 0], smpl_vertices[:, 2],
                        c=error_array, cmap='hot', s=20, alpha=0.6)

    # Highlight high-error points
    high_error_x = smpl_vertices[highest_error_indices, 0]
    high_error_z = smpl_vertices[highest_error_indices, 2]
    ax.scatter(high_error_x, high_error_z, c='red', s=100,
              edgecolors='darkred', linewidths=2, marker='*', zorder=5,
              label=f'Top {num_visual} errors')

    ax.set_xlabel('X coordinate')
    ax.set_ylabel('Z coordinate (front-back)')
    ax.set_title('Body Region Heatmap (Top View)')
    ax.legend()

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Error (mm)')
    ax.set_aspect('equal')

    plt.suptitle(f'Error Analysis - Highlighting {num_visual} Problematic Regions',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Error analysis saved to {output_path}")

    if verbose:
        plt.show()

    return fig, axes

def analyze_and_visualize_errors(smpl_vertices, scan_vertices, error_original_frame,
                                config, num_visual=10):
    """
    Complete error analysis workflow
    """
    # Visualization 1: High-error regions in 3D
    print("\n=== Visualizing High Error Regions ===")
    visualize_high_error_regions(
        smpl_vertices,
        scan_vertices,
        error_original_frame,
        num_visual=num_visual,
        output_path=os.path.join(config.object_dir, 'high_error_regions_3d.png'),
        verbose=True
    )

    # Visualization 2: Error distribution analysis
    print("\n=== Analyzing Error Distribution ===")
    visualize_error_distribution_with_highlights(
        smpl_vertices,
        error_original_frame,
        num_visual=num_visual,
        output_path=os.path.join(config.object_dir, 'error_analysis.png'),
        verbose=True
    )

    # Print statistics for problem areas
    print("\n=== Problem Area Statistics ===")
    highest_indices = np.argsort(error_original_frame)[-num_visual:][::-1]

    for rank, idx in enumerate(highest_indices, 1):
        vertex = smpl_vertices[idx]
        error = error_original_frame[idx]
        body_region = classify_body_region(vertex)
        print(f"Rank {rank}: {body_region} - Error: {error:.2f} mm at position ({vertex[0]:.2f}, {vertex[1]:.2f}, {vertex[2]:.2f})")

def classify_body_region(vertex):
    """Classify which body region a vertex belongs to based on coordinates."""
    y = vertex[1]
    x = vertex[0]
    z = vertex[2]

    # Simple region classification based on body proportions
    if y > 0.7:  # Top 30%
        return "Head/Neck"
    elif y > 0.5:  # Middle-upper 20%
        region = "Upper Torso"
        if abs(x) > 0.15:
            return region + " (Arms)"
        return region
    elif y > 0.3:  # Middle-lower 20%
        return "Lower Torso/Hips"
    elif y > 0.1:  # Lower 20%
        return "Thighs"
    else:  # Bottom 10%
        return "Legs/Feet"


# Landmark visualizers moved from utils_main.py


def visualize_3d_landmarks_and_pointcloud(point_cloud_vertices, combined_landmarks, confidence_threshold=0.1,
                                         figsize=(12, 10), point_alpha=0.9, save_path=None, title =None):
    """
    Visualize only the 3D view of the point cloud and combined landmarks with skeleton.

    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        combined_landmarks: List of combined 3D landmarks from combine_projections_to_3d function
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
        point_alpha: Alpha transparency for the point cloud (0-1)
        save_path: Optional path to save the figure
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np

    # MediaPipe pose connections (pairs of keypoint indices that should be connected)
    # Based on MediaPipe Pose topology: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
    connections = [
        # Torso
        (11, 12), (11, 23), (12, 24), (23, 24),  # Hips and shoulders
        (11, 13), (12, 14),  # Hip to knee
        (13, 15), (14, 16),  # Knee to ankle
        (24, 12), (23, 11),  # Shoulder to hip
        (23, 25), (24, 26),  # Shoulder to elbow
        (25, 27), (26, 28),  # Elbow to wrist

        # Face
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),  # Face outline
        (9, 10),  # Mouth

        # Eyes
        (0, 4), (0, 1),

        # Head with torso
        (0, 33), (33, 7),  # Top of head to nose to bottom of face
        (33, 23), (33, 24),  # Nose to shoulders
    ]

    # Convert combined_landmarks to a numpy array for easier processing
    landmarks_array = []
    landmark_indices = []

    for landmark in combined_landmarks:
        landmark_indices.append(landmark['landmark_index'])
        point = landmark['point_3d']
        confidence = landmark['combined_visibility']
        landmarks_array.append([point[0], point[1], point[2], confidence])

    keypoints_3d = np.array(landmarks_array)

    # Check if keypoints_3d is None or empty
    if keypoints_3d is None or len(keypoints_3d) == 0:
        print("No keypoints to visualize.")

        # Create figure with just point cloud
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Plot point cloud
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2],
                   c='blue', alpha=point_alpha, s=3)
        ax.set_title('Point Cloud (No Keypoints Detected)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return

    # Create figure with only 3D view
    fig = plt.figure(figsize=figsize)
    if title is not None:
        fig.suptitle(title, fontsize=16)
    ax = fig.add_subplot(111, projection='3d')

    # Set title and labels
    ax.set_title('3D Pose Estimation')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # Plot point cloud in background
    if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
        # Use all points for 3D view but with higher alpha
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2],
                  c='lightgray', alpha=point_alpha, s=1)

    # Plot keypoints
    keypoint_colors = plt.cm.rainbow(np.linspace(0, 1, keypoints_3d.shape[0]))

    # Plot keypoints
    for i, idx in enumerate(landmark_indices):
        if keypoints_3d[i, 3] > confidence_threshold:  # If confidence is high enough
            x, y, z, conf = keypoints_3d[i]

            # Plot point with size based on confidence
            point_size = 30 + 20 * conf  # Larger points for higher confidence
            ax.scatter(x, y, z, c=[keypoint_colors[i]], s=point_size)

            # Add label with index
            ax.text(x, y, z, f'{idx}', fontsize=8)

    # Create a map from landmark index to array index
    idx_to_array_idx = {landmark_indices[i]: i for i in range(len(landmark_indices))}

    # Draw connections between keypoints
    for connection in connections:
        idx1, idx2 = connection

        # Check if the landmark indices exist in our combined landmarks
        if idx1 in idx_to_array_idx and idx2 in idx_to_array_idx:
            array_idx1 = idx_to_array_idx[idx1]
            array_idx2 = idx_to_array_idx[idx2]

            # Only draw connections if both keypoints are valid
            if (array_idx1 < len(keypoints_3d) and array_idx2 < len(keypoints_3d) and
                keypoints_3d[array_idx1, 3] > confidence_threshold and keypoints_3d[array_idx2, 3] > confidence_threshold):

                x1, y1, z1, _ = keypoints_3d[array_idx1]
                x2, y2, z2, _ = keypoints_3d[array_idx2]

                # Draw 3D line with thicker lines for higher confidence
                conf_avg = (keypoints_3d[array_idx1, 3] + keypoints_3d[array_idx2, 3]) / 2
                line_width = 1.5 + conf_avg * 2  # Thicker lines for higher confidence
                ax.plot([x1, x2], [y1, y2], [z1, z2], 'r-', linewidth=line_width, alpha=0.8)

    # Set equal aspect ratio
    # Get the bounds
    x = keypoints_3d[:, 0]
    y = keypoints_3d[:, 1]
    z = keypoints_3d[:, 2]

    # Calculate the ranges
    x_range = np.max(x) - np.min(x)
    y_range = np.max(y) - np.min(y)
    z_range = np.max(z) - np.min(z)

    # Get the centers
    x_center = (np.max(x) + np.min(x)) / 2
    y_center = (np.max(y) + np.min(y)) / 2
    z_center = (np.max(z) + np.min(z)) / 2

    # Get the max range for equal aspect ratio
    max_range = max(x_range, y_range, z_range) / 2

    # Set the bounds with equal distances in each dimension
    ax.set_xlim(x_center - max_range, x_center + max_range)
    ax.set_ylim(y_center - max_range, y_center + max_range)
    ax.set_zlim(z_center - max_range, z_center + max_range)

    # Adjust the viewing angle for better visualization
    ax.view_init(elev=20, azim=30)

    # Tight layout
    plt.tight_layout()

    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    # Show plot
    # Show plot
    ax.set_facecolor('none')  # Transparent background
    ax.grid(False)  # Remove grid
    ax.set_xticks([])  # Remove x-axis ticks
    ax.set_yticks([])  # Remove y-axis ticks
    ax.set_zticks([])  # Remove z-axis ticks (for 3D plots)
    ax.set_xlabel('')  # Remove x-axis label
    ax.set_ylabel('')  # Remove y-axis label
    ax.set_zlabel('')  # Remove z-axis label (for 3D plots)
    ax.axis('off')  # Turn off axis lines and labels

    # For 3D plots, you may also want:
    ax.xaxis.pane.fill = False  # Remove x-pane fill
    ax.yaxis.pane.fill = False  # Remove y-pane fill
    ax.zaxis.pane.fill = False  # Remove z-pane fill
    ax.xaxis.pane.set_edgecolor('w')  # White edges for panes
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')
    plt.show()


def visualize_smpl_landmarks_and_pointcloud(point_cloud_vertices, smpl_landmarks, confidence_threshold=0.1,
                                           figsize=(12, 10), point_alpha=0.9, save_path=None):
    """
    Visualize the 3D view of the point cloud and SMPL landmarks with the proper kinematic structure.

    Args:
        point_cloud_vertices: Point cloud vertices as numpy array (N x 3)
        smpl_landmarks: Dictionary of SMPL landmarks from convert_mediapipe_to_smpl_landmarks function
        confidence_threshold: Minimum confidence to display a landmark
        figsize: Figure size as tuple (width, height)
        point_alpha: Alpha transparency for the point cloud (0-1)
        save_path: Optional path to save the figure
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np

    # Define SMPL-H kinematic tree (parent-child relationships)
    kinematic_tree = [
        -1,    # 0: pelvis (root, no parent)
        0,     # 1: left_hip
        0,     # 2: right_hip
        0,     # 3: spine1
        1,     # 4: left_knee
        2,     # 5: right_knee
        3,     # 6: spine2
        4,     # 7: left_ankle
        5,     # 8: right_ankle
        6,     # 9: spine3
        7,     # 10: left_foot
        8,     # 11: right_foot
        9,     # 12: neck
        12,    # 13: left_collar
        12,    # 14: right_collar
        12,    # 15: head
        13,    # 16: left_shoulder
        14,    # 17: right_shoulder
        16,    # 18: left_elbow
        17,    # 19: right_elbow
        18,    # 20: left_wrist
        19     # 21: right_wrist
    ]

    # SMPL keypoint names for labels
    smpl_keypoint_names = {
        0: 'pelvis',
        1: 'left_hip',
        2: 'right_hip',
        3: 'spine1',
        4: 'left_knee',
        5: 'right_knee',
        6: 'spine2',
        7: 'left_ankle',
        8: 'right_ankle',
        9: 'spine3',
        10: 'left_foot',
        11: 'right_foot',
        12: 'neck',
        13: 'left_collar',
        14: 'right_collar',
        15: 'head',
        16: 'left_shoulder',
        17: 'right_shoulder',
        18: 'left_elbow',
        19: 'right_elbow',
        20: 'left_wrist',
        21: 'right_wrist'
    }

    # Create figure with only 3D view
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Set title and labels
    ax.set_title('SMPL Skeleton and Point Cloud')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # Plot point cloud in background
    if point_cloud_vertices is not None and len(point_cloud_vertices) > 0:
        ax.scatter(point_cloud_vertices[:, 0], point_cloud_vertices[:, 1], point_cloud_vertices[:, 2],
                  c='lightgray', alpha=point_alpha, s=3, label='Point Cloud')

    # Check if we have landmarks to visualize
    if not smpl_landmarks or 'points' not in smpl_landmarks or not smpl_landmarks['points']:
        print("No SMPL landmarks to visualize.")

        # Just show the point cloud
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return

    # Extract all points and confidences
    all_points = []
    all_confidences = []
    detected_indices = []

    for idx in range(22):  # SMPL has 22 keypoints (0-21)
        if idx in smpl_landmarks['points']:
            point = smpl_landmarks['points'][idx]
            confidence = smpl_landmarks['confidences'].get(idx, 0.0)

            if confidence >= confidence_threshold:
                all_points.append(point)
                all_confidences.append(confidence)
                detected_indices.append(idx)

    # Convert to numpy arrays
    points_array = np.array(all_points)
    confidences_array = np.array(all_confidences)

    # Color for different parts
    body_colors = {
        'torso': 'blue',       # Pelvis, spine, neck
        'left_leg': 'green',   # Left hip, knee, ankle, foot
        'right_leg': 'cyan',   # Right hip, knee, ankle, foot
        'left_arm': 'red',     # Left shoulder, elbow, wrist
        'right_arm': 'magenta',# Right shoulder, elbow, wrist
        'head': 'yellow'       # Head
    }

    # Map keypoint indices to body parts
    body_part_map = {
        0: 'torso',    # pelvis
        1: 'left_leg', # left_hip
        2: 'right_leg',# right_hip
        3: 'torso',    # spine1
        4: 'left_leg', # left_knee
        5: 'right_leg',# right_knee
        6: 'torso',    # spine2
        7: 'left_leg', # left_ankle
        8: 'right_leg',# right_ankle
        9: 'torso',    # spine3
        10: 'left_leg',# left_foot
        11: 'right_leg',# right_foot
        12: 'torso',   # neck
        13: 'left_arm',# left_collar
        14: 'right_arm',# right_collar
        15: 'head',    # head
        16: 'left_arm',# left_shoulder
        17: 'right_arm',# right_shoulder
        18: 'left_arm',# left_elbow
        19: 'right_arm',# right_elbow
        20: 'left_arm',# left_wrist
        21: 'right_arm' # right_wrist
    }

    # Plot each keypoint
    for i, idx in enumerate(detected_indices):
        x, y, z = points_array[i]
        confidence = confidences_array[i]

        # Point color based on body part
        point_color = body_colors.get(body_part_map.get(idx, 'torso'))

        # Plot point with size based on confidence
        point_size = 30 + 20 * confidence  # Larger points for higher confidence
        ax.scatter(x, y, z, c=point_color, s=point_size, label=smpl_keypoint_names[idx] if i == 0 else "")

        # Add label with index and name
        label_text = f'{idx}:{smpl_keypoint_names[idx]}'
        ax.text(x, y, z, label_text, fontsize=7)

    # Draw connections based on the kinematic tree
    for child_idx in range(len(kinematic_tree)):
        parent_idx = kinematic_tree[child_idx]

        # Skip the root joint
        if parent_idx == -1:
            continue

        # Check if both parent and child joints are detected
        if parent_idx in smpl_landmarks['points'] and child_idx in smpl_landmarks['points']:
            parent_conf = smpl_landmarks['confidences'].get(parent_idx, 0.0)
            child_conf = smpl_landmarks['confidences'].get(child_idx, 0.0)

            # Only draw if both confidences are above threshold
            if parent_conf >= confidence_threshold and child_conf >= confidence_threshold:
                parent_point = smpl_landmarks['points'][parent_idx]
                child_point = smpl_landmarks['points'][child_idx]

                # Choose line color based on body part
                line_color = body_colors.get(body_part_map.get(child_idx, 'torso'))

                # Draw 3D line with thickness based on confidence
                conf_avg = (parent_conf + child_conf) / 2
                line_width = 1.5 + conf_avg * 2  # Thicker lines for higher confidence

                ax.plot([parent_point[0], child_point[0]],
                       [parent_point[1], child_point[1]],
                       [parent_point[2], child_point[2]],
                       c=line_color, linewidth=line_width, alpha=0.8)

    # Set equal aspect ratio if we have points
    if len(points_array) > 0:
        # Calculate the ranges
        x_range = np.max(points_array[:, 0]) - np.min(points_array[:, 0])
        y_range = np.max(points_array[:, 1]) - np.min(points_array[:, 1])
        z_range = np.max(points_array[:, 2]) - np.min(points_array[:, 2])

        # Get the centers
        x_center = (np.max(points_array[:, 0]) + np.min(points_array[:, 0])) / 2
        y_center = (np.max(points_array[:, 1]) + np.min(points_array[:, 1])) / 2
        z_center = (np.max(points_array[:, 2]) + np.min(points_array[:, 2])) / 2

        # Get the max range for equal aspect ratio
        max_range = max(x_range, y_range, z_range) / 2

        # Set the bounds with equal distances in each dimension
        ax.set_xlim(x_center - max_range, x_center + max_range)
        ax.set_ylim(y_center - max_range, y_center + max_range)
        ax.set_zlim(z_center - max_range, z_center + max_range)

    # Adjust the viewing angle for better visualization
    ax.view_init(elev=20, azim=30)

    # Add a quality indicator in the corner
    # high_quality_count = len(smpl_landmarks['detection_summary']['high_quality_detections'])
    # total_count = 22
    # quality_text = f"Detection: {len(detected_indices)}/{total_count} joints\n"
    # quality_text += f"High Quality: {high_quality_count}/{len(detected_indices)} joints"

    # ax.text2D(0.02, 0.98, quality_text, transform=ax.transAxes, fontsize=9,
    #          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))

    # Add simple legend for body parts
    legend_elements = []
    for part, color in body_colors.items():
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                         label=part.replace('_', ' ').capitalize(),
                                         markerfacecolor=color, markersize=8))

    # Add the legend in the upper right corner
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    # Tight layout
    plt.tight_layout()

    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    # Show plot
    ax.set_facecolor('none')  # Transparent background
    ax.grid(False)  # Remove grid
    ax.set_xticks([])  # Remove x-axis ticks
    ax.set_yticks([])  # Remove y-axis ticks
    ax.set_zticks([])  # Remove z-axis ticks (for 3D plots)
    ax.set_xlabel('')  # Remove x-axis label
    ax.set_ylabel('')  # Remove y-axis label
    ax.set_zlabel('')  # Remove z-axis label (for 3D plots)
    ax.axis('off')  # Turn off axis lines and labels

    # For 3D plots, you may also want:
    ax.xaxis.pane.fill = False  # Remove x-pane fill
    ax.yaxis.pane.fill = False  # Remove y-pane fill
    ax.zaxis.pane.fill = False  # Remove z-pane fill
    ax.xaxis.pane.set_edgecolor('w')  # White edges for panes
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    plt.show()
