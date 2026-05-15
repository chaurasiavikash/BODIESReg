

import os
import sys
import numpy as np

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_DIR           = '/home/vikash/Documents/imar_project/colored_meshes_obj'
OUTPUT_DIR          = '/home/vikash/Documents/imar_project/colored_meshes_obj_registered'
IMAR_DIR            = '/home/vikash/Documents/imar_project'
SORTED_LIST_PATH    = os.path.join(IMAR_DIR, 'processed_files_sorted_by_error.txt')
GENDER              = 'neutral'
MODEL_NAME          = 'smplx'
# ─────────────────────────────────────────────────────────────────────────────

# ── Change this to inspect a different case ───────────────────────────────────
LINE_NUMBER = 1   # 1 = worst error, last line = best error
# ─────────────────────────────────────────────────────────────────────────────

def load_config_from_line(line_number):
    """Load Config for the file at line_number in the error-sorted list."""
    if not os.path.exists(SORTED_LIST_PATH):
        print(f"ERROR: sorted list not found: {SORTED_LIST_PATH}")
        print("Run error_analysis.py first.")
        return None

    with open(SORTED_LIST_PATH, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]

    total = len(lines)
    if line_number < 1 or line_number > total:
        print(f"ERROR: line_number {line_number} out of range (1–{total})")
        return None

    obj_file_name = lines[line_number - 1]
    print(f"Loading line {line_number}/{total}: {obj_file_name}")

    config = Config(
        obj_file_name=obj_file_name,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        gender=GENDER,
        model_name=MODEL_NAME
    )
    return config



def compare_error_frames(error_original_frame, config=None, job_name=""):
    """
    Analyze error distribution in the original frame with segmentation analysis.
    
    Args:
        error_original_frame: Numpy array of errors in original frame
        config: Config object (optional, used for saving plot path)
        job_name: Name of the job for plot title (optional)
        
    Returns:
        stats: Dictionary containing statistics for the original frame
    """
    import matplotlib.pyplot as plt
    import json
    
    print("\n" + "="*80)
    print("ERROR ANALYSIS: ORIGINAL FRAME")
    print("="*80)
    
    # Compute statistics for error distribution
    stats = {
        'Original Frame': {
            'mean': np.mean(error_original_frame),
            'std': np.std(error_original_frame),
            'min': np.min(error_original_frame),
            'max': np.max(error_original_frame),
            'median': np.median(error_original_frame),
            'q25': np.percentile(error_original_frame, 25),
            'q75': np.percentile(error_original_frame, 75)
        }
    }
    
    # Print statistics
    print(f"\nOriginal Frame:")
    stats_dict = stats['Original Frame']
    print(f"  Mean:     {stats_dict['mean']:.6f}")
    print(f"  Std:      {stats_dict['std']:.6f}")
    print(f"  Min:      {stats_dict['min']:.6f}")
    print(f"  Max:      {stats_dict['max']:.6f}")
    print(f"  Median:   {stats_dict['median']:.6f}")
    print(f"  Q25-Q75:  {stats_dict['q25']:.6f} - {stats_dict['q75']:.6f}")
    
    # Load segmentation if available
    segmentation = None
    segment_stats = {}
    if config is not None and hasattr(config, 'template_segmentation'):
        try:
            with open(config.template_segmentation, 'r') as f:
                segmentation = json.load(f)
            print("\n" + "="*80)
            print("SEGMENTATION-BASED ERROR ANALYSIS")
            print("="*80)
            
            # Compute error statistics per segment
            for segment_name, vertex_indices in segmentation.items():
                vertex_indices = np.array(vertex_indices)
                # Filter valid indices
                valid_indices = vertex_indices[vertex_indices < len(error_original_frame)]
                
                if len(valid_indices) > 0:
                    error_original_segment = error_original_frame[valid_indices]
                    
                    segment_stats[segment_name] = {
                        'num_vertices': len(valid_indices),
                        'original_mean': np.mean(error_original_segment),
                        'original_std': np.std(error_original_segment),
                        'original_max': np.max(error_original_segment),
                        'indices': valid_indices
                    }
            
            # Print per-segment statistics
            print("\nPer-Segment Statistics:")
            print(f"{'Segment':<20} {'Vertices':<10} {'Mean':<12} {'Std':<12} {'Max':<12}")
            print("-" * 80)
            for segment_name, seg_stats in sorted(segment_stats.items(), key=lambda x: x[1]['original_mean'], reverse=True):
                print(f"{segment_name:<20} {seg_stats['num_vertices']:<10} {seg_stats['original_mean']:<12.4f} {seg_stats['original_std']:<12.4f} {seg_stats['original_max']:<12.4f}")
                
        except Exception as e:
            print(f"Warning: Could not load segmentation: {e}")
    
    # Create simplified comparison plots with segmentation coloring
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    title_str = f'Error Analysis: Original Frame'
    if job_name:
        title_str += f'\nJob: {job_name}'
    fig.suptitle(title_str, fontsize=14, fontweight='bold')
    
    # Left plot: Error by vertex index with segment coloring
    ax = axes[0]
    if segmentation is not None and segment_stats:
        # Plot with segment coloring
        colors_map = plt.cm.tab20(np.linspace(0, 1, len(segment_stats)))
        for idx, (segment_name, seg_stats) in enumerate(segment_stats.items()):
            indices = seg_stats['indices']
            ax.scatter(indices, error_original_frame[indices], s=5, alpha=0.6, label=segment_name, color=colors_map[idx])
    else:
        ax.plot(error_original_frame, linewidth=1.5, label='Original Frame', color='red', alpha=0.7)
    
    ax.set_xlabel('Vertex Index')
    ax.set_ylabel('Error (mm)')
    ax.set_title('Per-Vertex Error (with Segmentation)')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax.grid(alpha=0.3)
    
    # Right plot: Histogram
    ax = axes[1]
    ax.hist(error_original_frame, bins=50, alpha=0.7, label='Original Frame', color='red', edgecolor='black')
    ax.set_xlabel('Error (mm)')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution Histogram')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save the main plot if config is provided
    if config is not None:
        output_plot_path = os.path.join(config.object_dir, 'error_comparison.png')
        plt.savefig(output_plot_path, dpi=150, bbox_inches='tight')
        print(f"\nMain plot saved to: {output_plot_path}")
    else:
        plt.show()
    
    # Create individual segment plots
    if segmentation is not None and segment_stats:
        num_segments = len(segment_stats)
        num_cols = 3
        num_rows = (num_segments + num_cols - 1) // num_cols
        
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(18, 5*num_rows))
        if num_rows == 1 and num_cols == 1:
            axes = np.array([[axes]])
        elif num_rows == 1 or num_cols == 1:
            axes = axes.reshape(num_rows, num_cols)
        
        title_str = f'Segment-wise Error Analysis'
        if job_name:
            title_str += f'\nJob: {job_name}'
        fig.suptitle(title_str, fontsize=14, fontweight='bold')
        
        # Plot each segment
        for idx, (segment_name, seg_stats) in enumerate(sorted(segment_stats.items(), key=lambda x: x[1]['original_mean'], reverse=True)):
            row = idx // num_cols
            col = idx % num_cols
            ax = axes[row, col]
            
            indices = seg_stats['indices']
            error_original_segment = error_original_frame[indices]
            
            # Create line plot
            ax.plot(range(len(indices)), error_original_segment, linewidth=1.5, label='Original Frame', color='red', alpha=0.7)
            
            # Add title with statistics
            title = f"{segment_name}\n(Mean: {seg_stats['original_mean']:.2f}±{seg_stats['original_std']:.2f})"
            ax.set_title(title, fontsize=10, fontweight='bold')
            ax.set_xlabel('Vertex Index (within segment)')
            ax.set_ylabel('Error (mm)')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
        
        # Hide unused subplots
        for idx in range(num_segments, num_rows * num_cols):
            row = idx // num_cols
            col = idx % num_cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        # Save segment plots
        if config is not None:
            output_plot_path = os.path.join(config.object_dir, 'error_comparison_segments.png')
            plt.savefig(output_plot_path, dpi=150, bbox_inches='tight')
            print(f"Segment-wise plot saved to: {output_plot_path}")
        else:
            plt.show()
    
    # Print statistics summary
    print(f"\nError Statistics Summary:")
    print(f"  Total vertices analyzed: {len(error_original_frame)}")
    print(f"  Vertices with high error (> 2 * std): {np.sum(error_original_frame > stats_dict['mean'] + 2*stats_dict['std'])}")
    print(f"  Vertices with moderate error (> mean + 1*std): {np.sum(error_original_frame > stats_dict['mean'] + stats_dict['std'])}")
    
    return stats

# Load config from line number (change this to desired line)
LINE_NUMBER =150# Change this to the line number you want to process
config = load_config_from_line(LINE_NUMBER)


#best cases for four categories, 167, 165, 55, 52
# specifiy the path of the input mesh 
 
def main():

    ## input point cloud
    original_mesh = o3d.io.read_triangle_mesh(config.obj_file)
    original_vertices = np.asarray(original_mesh.vertices)
    original_faces = np.asarray(original_mesh.triangles)
    # Load model

    ## load correspondence and rearrange the original vertices 
    original_vertices  = original_vertices[np.load(config.correspondence_original_smpl)]

    # registered point cloud in original frame

    smpl_transformed_vertices = np.load(config.transformed_smpl_vertices)
     
    visualize_two_point_clouds_stable(original_vertices, smpl_transformed_vertices,m = 20, shift_distance=0)


    # ── Sanity-check coordinate ranges ────────────────────────────────────────
    print("\n── Coordinate ranges ──────────────────────────────────────────────────")
    print(f"  original_vertices      shape: {original_vertices.shape}")
    print(f"    X: {original_vertices[:,0].min():.4f}  to  {original_vertices[:,0].max():.4f}")
    print(f"    Y: {original_vertices[:,1].min():.4f}  to  {original_vertices[:,1].max():.4f}")
    print(f"    Z: {original_vertices[:,2].min():.4f}  to  {original_vertices[:,2].max():.4f}   (height ≈ {original_vertices[:,2].max()-original_vertices[:,2].min():.4f})")
    print(f"  smpl_transformed_vertices shape: {smpl_transformed_vertices.shape}")
    print(f"    X: {smpl_transformed_vertices[:,0].min():.4f}  to  {smpl_transformed_vertices[:,0].max():.4f}")
    print(f"    Y: {smpl_transformed_vertices[:,1].min():.4f}  to  {smpl_transformed_vertices[:,1].max():.4f}")
    print(f"    Z: {smpl_transformed_vertices[:,2].min():.4f}  to  {smpl_transformed_vertices[:,2].max():.4f}   (height ≈ {smpl_transformed_vertices[:,2].max()-smpl_transformed_vertices[:,2].min():.4f})")
    centroid_orig = original_vertices.mean(axis=0)
    centroid_smpl = smpl_transformed_vertices.mean(axis=0)
    print(f"  centroid offset (smpl - original): dX={centroid_smpl[0]-centroid_orig[0]:.4f}  dY={centroid_smpl[1]-centroid_orig[1]:.4f}  dZ={centroid_smpl[2]-centroid_orig[2]:.4f}")
    print("───────────────────────────────────────────────────────────────────────\n")

    ## Calculate errors in both frames
    error_original_frame = np.linalg.norm(smpl_transformed_vertices - original_vertices, axis=1)
    print(f"Calculated vertex-to-vertex errors in original frame for {len(error_original_frame)} vertices.")
    print(f"  Error range: {error_original_frame.min():.4f} to {error_original_frame.max():.4f} (units match vertex coordinates)")

    # ── Top-error diagnostic ───────────────────────────────────────────────────
    TOP_N = 10
    top_idx = np.argsort(error_original_frame)[-TOP_N:][::-1]   # highest first
    print(f"\n── Top {TOP_N} highest errors ──────────────────────────────────────────────")
    print(f"  {'idx':>7}  {'error':>8}  {'orig XYZ':>32}  {'smpl XYZ':>32}")
    for i in top_idx:
        ox, oy, oz = original_vertices[i]
        sx, sy, sz = smpl_transformed_vertices[i]
        print(f"  {i:>7}  {error_original_frame[i]:>8.4f}  "
              f"({ox:7.4f}, {oy:7.4f}, {oz:7.4f})  "
              f"({sx:7.4f}, {sy:7.4f}, {sz:7.4f})")
    # If orig and smpl XYZ are both near the mesh but far from each other,
    # the vertices are simply non-corresponding points (different topology order).
    # If one of them is near (0,0,0) or an outlier, it's a transform/save bug.
    print("───────────────────────────────────────────────────────────────────────\n")
    ## Analyze error frame using the dedicated function
    stats = compare_error_frames(error_original_frame, config=config, job_name=config.file_name)

    analyze_and_visualize_errors(smpl_transformed_vertices,original_vertices, error_original_frame, config,num_visual=10)

if __name__ == "__main__":
    main()