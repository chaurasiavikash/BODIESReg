import numpy as np
import matplotlib.pyplot as plt
import time

def downsample_vertices_for_projection(vertices, target_points=50000):
    """
    Downsample vertices for projection visualization.
    
    Args:
        vertices: numpy array of shape (N, 3)
        target_points: int - target number of points for visualization
        
    Returns:
        downsampled_vertices: numpy array
        downsample_info: dict with downsampling information
    """
    original_count = len(vertices)
    
    if original_count <= target_points:
        return vertices, {
            'original_count': original_count,
            'final_count': original_count,
            'downsample_factor': 1,
            'downsampled': False
        }
    
    # Calculate step size
    step = max(1, original_count // target_points)
    downsampled = vertices[::step]
    
    return downsampled, {
        'original_count': original_count,
        'final_count': len(downsampled),
        'downsample_factor': step,
        'downsampled': True
    }

def create_projection_views(vertices1, vertices2,
                           title1="Original Mesh", title2="Cleaned Mesh",
                           target_points=50000,
                           colors=['blue', 'red'],
                           point_size=[2, 2],
                           alpha=[0.7, 0.7],
                           figsize=(18, 12),
                           show_stats=True,
                           save_path=None,
                           projection_labels=True):
    """
    Create a 2x3 layout showing projection views of two meshes.
    Top row: XY, YZ, XZ projections of first mesh
    Bottom row: XY, YZ, XZ projections of second mesh
    
    Args:
        vertices1: numpy array of shape (N, 3) - first mesh vertices
        vertices2: numpy array of shape (M, 3) - second mesh vertices
        title1: str - title for first mesh
        title2: str - title for second mesh
        target_points: int - target number of points for downsampling
        colors: list - colors for [mesh1, mesh2]
        point_size: list - point sizes for [mesh1, mesh2]
        alpha: list - transparency for [mesh1, mesh2]
        figsize: tuple - figure size (width, height)
        show_stats: bool - whether to show statistics
        save_path: str - path to save figure (optional)
        projection_labels: bool - whether to show projection labels
        
    Returns:
        fig: matplotlib figure object
        projection_stats: dict - statistics about the projections
    """
    
    start_time = time.time()
    
    # Downsample both meshes if needed
    vertices1_vis, info1 = downsample_vertices_for_projection(vertices1, target_points)
    vertices2_vis, info2 = downsample_vertices_for_projection(vertices2, target_points)
    
    # Create 2x3 subplot layout
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # Define projection mappings and labels
    projections = [
        {'coords': [0, 1], 'name': 'XY', 'xlabel': 'X', 'ylabel': 'Y'},
        {'coords': [1, 2], 'name': 'YZ', 'xlabel': 'Y', 'ylabel': 'Z'},
        {'coords': [0, 2], 'name': 'XZ', 'xlabel': 'X', 'ylabel': 'Z'}
    ]
    
    # Calculate global bounds for consistent scaling
    all_vertices = np.vstack([vertices1_vis, vertices2_vis])
    global_bounds = {
        'x': [all_vertices[:, 0].min(), all_vertices[:, 0].max()],
        'y': [all_vertices[:, 1].min(), all_vertices[:, 1].max()],
        'z': [all_vertices[:, 2].min(), all_vertices[:, 2].max()]
    }
    
    # Add padding (5% of range)
    for coord in ['x', 'y', 'z']:
        coord_range = global_bounds[coord][1] - global_bounds[coord][0]
        padding = coord_range * 0.05
        global_bounds[coord][0] -= padding
        global_bounds[coord][1] += padding
    
    # Create projections for both meshes
    for col, proj in enumerate(projections):
        # Top row - First mesh
        ax_top = axes[0, col]
        coords = proj['coords']
        
        # Extract 2D coordinates for projection
        x_coords_1 = vertices1_vis[:, coords[0]]
        y_coords_1 = vertices1_vis[:, coords[1]]
        
        ax_top.scatter(x_coords_1, y_coords_1, 
                      c=colors[0], s=point_size[0], alpha=alpha[0])
        
        # Set title for top row
        if projection_labels:
            ax_top.set_title(f'{title1} - {proj["name"]} View\n({info1["final_count"]:,} points)', 
                            fontsize=12, fontweight='bold')
        else:
            ax_top.set_title(f'{title1}\n({info1["final_count"]:,} points)', 
                            fontsize=12, fontweight='bold')
        
        # Set labels
        ax_top.set_xlabel(proj['xlabel'], fontsize=10)
        ax_top.set_ylabel(proj['ylabel'], fontsize=10)
        
        # Set consistent bounds
        if coords == [0, 1]:  # XY
            ax_top.set_xlim(global_bounds['x'])
            ax_top.set_ylim(global_bounds['y'])
        elif coords == [1, 2]:  # YZ
            ax_top.set_xlim(global_bounds['y'])
            ax_top.set_ylim(global_bounds['z'])
        elif coords == [0, 2]:  # XZ
            ax_top.set_xlim(global_bounds['x'])
            ax_top.set_ylim(global_bounds['z'])
        
        ax_top.set_aspect('equal', adjustable='box')
        ax_top.grid(True, alpha=0.3)
        
        # Bottom row - Second mesh
        ax_bottom = axes[1, col]
        
        # Extract 2D coordinates for projection
        x_coords_2 = vertices2_vis[:, coords[0]]
        y_coords_2 = vertices2_vis[:, coords[1]]
        
        ax_bottom.scatter(x_coords_2, y_coords_2, 
                         c=colors[1], s=point_size[1], alpha=alpha[1])
        
        # Set title for bottom row
        if projection_labels:
            ax_bottom.set_title(f'{title2} - {proj["name"]} View\n({info2["final_count"]:,} points)', 
                               fontsize=12, fontweight='bold')
        else:
            ax_bottom.set_title(f'{title2}\n({info2["final_count"]:,} points)', 
                               fontsize=12, fontweight='bold')
        
        # Set labels
        ax_bottom.set_xlabel(proj['xlabel'], fontsize=10)
        ax_bottom.set_ylabel(proj['ylabel'], fontsize=10)
        
        # Set consistent bounds
        if coords == [0, 1]:  # XY
            ax_bottom.set_xlim(global_bounds['x'])
            ax_bottom.set_ylim(global_bounds['y'])
        elif coords == [1, 2]:  # YZ
            ax_bottom.set_xlim(global_bounds['y'])
            ax_bottom.set_ylim(global_bounds['z'])
        elif coords == [0, 2]:  # XZ
            ax_bottom.set_xlim(global_bounds['x'])
            ax_bottom.set_ylim(global_bounds['z'])
        
        ax_bottom.set_aspect('equal', adjustable='box')
        ax_bottom.grid(True, alpha=0.3)
    
    # Add overall title
    fig.suptitle(f'Projection Comparison: {title1} vs {title2}', 
                fontsize=16, fontweight='bold', y=0.95)
    
    # Add statistics if requested
    if show_stats:
        stats_text = (
            f"{title1}: {info1['original_count']:,} → {info1['final_count']:,} vertices "
            f"(downsample factor: {info1['downsample_factor']})\n"
            f"{title2}: {info2['original_count']:,} → {info2['final_count']:,} vertices "
            f"(downsample factor: {info2['downsample_factor']})"
        )
        
        fig.text(0.5, 0.02, stats_text, ha='center', va='bottom', 
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        
        # Adjust layout to make room for stats
        plt.subplots_adjust(top=0.90, bottom=0.12, left=0.05, right=0.95, 
                           hspace=0.35, wspace=0.25)
    else:
        plt.subplots_adjust(top=0.90, bottom=0.05, left=0.05, right=0.95, 
                           hspace=0.30, wspace=0.25)
    
    # Save if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Projection comparison saved to: {save_path}")
    
    # Show the plot
    plt.show()
    
    # Compile statistics
    processing_time = time.time() - start_time
    
    projection_stats = {
        'mesh1_info': info1,
        'mesh2_info': info2,
        'total_original_points': info1['original_count'] + info2['original_count'],
        'total_displayed_points': info1['final_count'] + info2['final_count'],
        'processing_time': processing_time,
        'figure_size': figsize,
        'projections_created': len(projections),
        'bounds_used': global_bounds
    }
    
    if show_stats:
        print(f"\nProjection Visualization Statistics:")
        print(f"Processing time: {processing_time:.3f} seconds")
        print(f"Total points displayed: {projection_stats['total_displayed_points']:,}")
        print(f"Original total points: {projection_stats['total_original_points']:,}")
    
    return fig, projection_stats

def create_overlay_projection_views(vertices1, vertices2,
                                   title="Mesh Comparison",
                                   labels=['Original', 'Cleaned'],
                                   target_points=50000,
                                   colors=['blue', 'red'],
                                   point_size=[2, 3],
                                   alpha=[0.5, 0.8],
                                   figsize=(18, 6),
                                   show_stats=True,
                                   save_path=None):
    """
    Create a 1x3 layout showing overlaid projection views of two meshes.
    Each subplot shows both meshes overlaid in XY, YZ, and XZ projections.
    
    Args:
        vertices1: numpy array of shape (N, 3) - first mesh vertices
        vertices2: numpy array of shape (M, 3) - second mesh vertices
        title: str - overall title
        labels: list - labels for [mesh1, mesh2]
        target_points: int - target number of points for downsampling
        colors: list - colors for [mesh1, mesh2]
        point_size: list - point sizes for [mesh1, mesh2]
        alpha: list - transparency for [mesh1, mesh2]
        figsize: tuple - figure size (width, height)
        show_stats: bool - whether to show statistics
        save_path: str - path to save figure (optional)
        
    Returns:
        fig: matplotlib figure object
        projection_stats: dict - statistics about the projections
    """
    
    start_time = time.time()
    
    # Downsample both meshes if needed
    vertices1_vis, info1 = downsample_vertices_for_projection(vertices1, target_points)
    vertices2_vis, info2 = downsample_vertices_for_projection(vertices2, target_points)
    
    # Create 1x3 subplot layout
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Define projection mappings and labels
    projections = [
        {'coords': [0, 1], 'name': 'XY', 'xlabel': 'X', 'ylabel': 'Y'},
        {'coords': [1, 2], 'name': 'YZ', 'xlabel': 'Y', 'ylabel': 'Z'},
        {'coords': [0, 2], 'name': 'XZ', 'xlabel': 'X', 'ylabel': 'Z'}
    ]
    
    # Calculate global bounds for consistent scaling
    all_vertices = np.vstack([vertices1_vis, vertices2_vis])
    global_bounds = {
        'x': [all_vertices[:, 0].min(), all_vertices[:, 0].max()],
        'y': [all_vertices[:, 1].min(), all_vertices[:, 1].max()],
        'z': [all_vertices[:, 2].min(), all_vertices[:, 2].max()]
    }
    
    # Add padding
    for coord in ['x', 'y', 'z']:
        coord_range = global_bounds[coord][1] - global_bounds[coord][0]
        padding = coord_range * 0.05
        global_bounds[coord][0] -= padding
        global_bounds[coord][1] += padding
    
    # Create overlaid projections
    for col, proj in enumerate(projections):
        ax = axes[col]
        coords = proj['coords']
        
        # Plot first mesh
        x_coords_1 = vertices1_vis[:, coords[0]]
        y_coords_1 = vertices1_vis[:, coords[1]]
        
        ax.scatter(x_coords_1, y_coords_1, 
                  c=colors[0], s=point_size[0], alpha=alpha[0], label=labels[0])
        
        # Plot second mesh
        x_coords_2 = vertices2_vis[:, coords[0]]
        y_coords_2 = vertices2_vis[:, coords[1]]
        
        ax.scatter(x_coords_2, y_coords_2, 
                  c=colors[1], s=point_size[1], alpha=alpha[1], label=labels[1])
        
        # Set title
        ax.set_title(f'{proj["name"]} Projection\n{labels[0]}: {info1["final_count"]:,} pts, {labels[1]}: {info2["final_count"]:,} pts', 
                    fontsize=12, fontweight='bold')
        
        # Set labels
        ax.set_xlabel(proj['xlabel'], fontsize=10)
        ax.set_ylabel(proj['ylabel'], fontsize=10)
        
        # Set consistent bounds
        if coords == [0, 1]:  # XY
            ax.set_xlim(global_bounds['x'])
            ax.set_ylim(global_bounds['y'])
        elif coords == [1, 2]:  # YZ
            ax.set_xlim(global_bounds['y'])
            ax.set_ylim(global_bounds['z'])
        elif coords == [0, 2]:  # XZ
            ax.set_xlim(global_bounds['x'])
            ax.set_ylim(global_bounds['z'])
        
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9)
    
    # Add overall title
    fig.suptitle(f'{title} - Projection Views', fontsize=16, fontweight='bold')
    
    # Add statistics if requested
    if show_stats:
        stats_text = (
            f"{labels[0]}: {info1['original_count']:,} → {info1['final_count']:,} vertices "
            f"(factor: {info1['downsample_factor']}), "
            f"{labels[1]}: {info2['original_count']:,} → {info2['final_count']:,} vertices "
            f"(factor: {info2['downsample_factor']})"
        )
        
        fig.text(0.5, 0.02, stats_text, ha='center', va='bottom', 
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        
        plt.subplots_adjust(top=0.85, bottom=0.15, left=0.05, right=0.95, wspace=0.25)
    else:
        plt.tight_layout()
    
    # Save if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Overlay projection comparison saved to: {save_path}")
    
    plt.show()
    
    # Compile statistics
    processing_time = time.time() - start_time
    
    projection_stats = {
        'mesh1_info': info1,
        'mesh2_info': info2,
        'total_original_points': info1['original_count'] + info2['original_count'],
        'total_displayed_points': info1['final_count'] + info2['final_count'],
        'processing_time': processing_time,
        'figure_size': figsize,
        'projections_created': len(projections),
        'bounds_used': global_bounds
    }
    
    return fig, projection_stats

# Example usage functions
def example_projection_comparison():
    """Example of 2x3 projection comparison."""
    print("Example: 2x3 Projection Comparison")
    print("-" * 40)
    
    # Create sample data
    np.random.seed(42)
    
    # Original mesh (larger, more complex)
    original_mesh = np.random.randn(100000, 3) * 0.5
    # Add some structure
    original_mesh[:20000, 0] += 1.0  # Extend in X direction
    original_mesh[20000:40000, 1] += 1.0  # Extend in Y direction
    
    # Cleaned mesh (remove some parts)
    cleaned_mesh = original_mesh[::2].copy()  # Remove half the points
    # Remove the extensions (simulate cleaning)
    mask = (cleaned_mesh[:, 0] < 0.8) & (cleaned_mesh[:, 1] < 0.8)
    cleaned_mesh = cleaned_mesh[mask]
    
    # Create projection comparison
    fig, stats = create_projection_views(
        original_mesh, cleaned_mesh,
        title1="Original Scan",
        title2="Cleaned Scan",
        target_points=25000,
        colors=['darkblue', 'darkred'],
        save_path="projection_comparison_example.png"
    )
    
    return fig, stats

def example_overlay_projections():
    """Example of overlaid projections."""
    print("\nExample: Overlay Projections")
    print("-" * 40)
    
    # Create sample data
    np.random.seed(42)
    
    # Base mesh
    base_mesh = np.random.randn(80000, 3) * 0.4
    
    # Processed mesh (subset with slight modification)
    processed_mesh = base_mesh[::3].copy()  # Take every 3rd point
    processed_mesh += np.random.randn(*processed_mesh.shape) * 0.02  # Add small noise
    
    # Create overlay projections
    fig, stats = create_overlay_projection_views(
        base_mesh, processed_mesh,
        title="Processing Results",
        labels=['Before', 'After'],
        colors=['lightblue', 'red'],
        alpha=[0.3, 0.9],
        save_path="overlay_projections_example.png"
    )
    
    return fig, stats

if __name__ == "__main__":
    print("PROJECTION VISUALIZATION EXAMPLES")
    print("=" * 50)
    
    # Run examples
    fig1, stats1 = example_projection_comparison()
    fig2, stats2 = example_overlay_projections()
    
    print("\n" + "=" * 50)
    print("Examples completed successfully!")
    print("Check the saved PNG files for results.")
    print(f"Projection comparison processing time: {stats1['processing_time']:.3f}s")
    print(f"Overlay projections processing time: {stats2['processing_time']:.3f}s")