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

def visualize_two_point_clouds_plain(input_1, input_2, shift_distance=0, verbose=True, output_path=None, special_indices=None):
    """
    Create a visualization of two point clouds and save to file.

    Args:
        input_1: First point cloud as numpy array (N, 3)
        input_2: Second point cloud as numpy array (N, 3)
        shift_distance: Distance to shift point clouds apart for visualization
        output_path: Path to save the output image
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import gc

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

    # Create figure with 3D subplot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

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

    # Calculate centroids and plot them
    centroid_1 = np.mean(input_1, axis=0)
    centroid_2 = np.mean(input_2, axis=0)

    # Adjust centroid x-coordinates for shifted visualization
    centroid_1_shifted = centroid_1.copy()
    centroid_2_shifted = centroid_2.copy()
    centroid_1_shifted[0] -= shift_distance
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
        ax.scatter(points2[i, 0], points2[i, 1], points2[i, 2],  c='black', s=30, label='special2')


    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Point Cloud Comparison')

    # Make axis limits the same for all views
    all_points = np.vstack([points1, points2])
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
