

import os
import sys
import numpy as np

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_slrum import *

# Specify the body model to use
model_name = 'smplh'  # Options: 'smpl', 'smplx', 'smplh'

# Debug mode and iteration settings
verbose = 1  # Set to True for verbose output, False for silent


# Function to load config from job list by line number
def load_config_from_line(line_number):
    """
    Load config from a specific line in the job list.
    
    Args:
        line_number: Line number (1-indexed) in job_list_sorted_by_error.txt
        
    Returns:
        config: Config object for that job
    """
    with open("./scripts/job_list_sorted_by_error.txt", "r") as file:
        for i, line in enumerate(file, start=1):
            if i == line_number:
                person_id, pose_id = line.strip().split(",")
                job_key = f"{person_id},{pose_id}"
                
                print(f"Loading job from line {line_number}: person_id = {person_id}, pose_id = {pose_id}")
                
                try:
                    paths = setup_paths(person_id, pose_id)
                    obj_file_name = paths['obj_file_name']
                    config = Config(
                        obj_file_name=obj_file_name,
                        input_dir=paths['input_dir'],
                        output_dir=paths['output_dir'],
                        gender=paths['gender'],
                        model_name='smplh'
                    )
                    return config
                except Exception as e:
                    print(f"Error processing {job_key}: {e}")
                    return None
    
    print(f"Line {line_number} not found in job list")
    return None


def compare_error_frames(error_smpl_frame, error_original_frame, config=None, job_name=""):
    """
    Compare error distributions between SMPL frame and original frame with segmentation analysis.
    
    Args:
        error_smpl_frame: Numpy array of errors in SMPL frame
        error_original_frame: Numpy array of errors in original frame
        config: Config object (optional, used for saving plot path)
        job_name: Name of the job for plot title (optional)
        
    Returns:
        stats: Dictionary containing statistics for both frames
    """
    import matplotlib.pyplot as plt
    import json
    
    print("\n" + "="*80)
    print("ERROR COMPARISON: SMPL FRAME vs ORIGINAL FRAME")
    print("="*80)
    
    # Compute statistics for both error distributions
    stats = {
        'SMPL Frame': {
            'mean': np.mean(error_smpl_frame),
            'std': np.std(error_smpl_frame),
            'min': np.min(error_smpl_frame),
            'max': np.max(error_smpl_frame),
            'median': np.median(error_smpl_frame),
            'q25': np.percentile(error_smpl_frame, 25),
            'q75': np.percentile(error_smpl_frame, 75)
        },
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
    for frame_type, stats_dict in stats.items():
        print(f"\n{frame_type}:")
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
                    error_smpl_segment = error_smpl_frame[valid_indices]
                    error_original_segment = error_original_frame[valid_indices]
                    
                    segment_stats[segment_name] = {
                        'num_vertices': len(valid_indices),
                        'smpl_mean': np.mean(error_smpl_segment),
                        'original_mean': np.mean(error_original_segment),
                        'smpl_std': np.std(error_smpl_segment),
                        'original_std': np.std(error_original_segment),
                        'smpl_max': np.max(error_smpl_segment),
                        'original_max': np.max(error_original_segment),
                        'indices': valid_indices
                    }
            
            # Print per-segment statistics
            print("\nPer-Segment Statistics:")
            print(f"{'Segment':<20} {'Vertices':<10} {'SMPL Mean':<12} {'Original Mean':<14} {'Difference':<12}")
            print("-" * 80)
            for segment_name, seg_stats in sorted(segment_stats.items(), key=lambda x: x[1]['original_mean'], reverse=True):
                diff = seg_stats['original_mean'] - seg_stats['smpl_mean']
                print(f"{segment_name:<20} {seg_stats['num_vertices']:<10} {seg_stats['smpl_mean']:<12.4f} {seg_stats['original_mean']:<14.4f} {diff:<12.4f}")
                
        except Exception as e:
            print(f"Warning: Could not load segmentation: {e}")
    
    # Create simplified comparison plots with segmentation coloring
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    title_str = f'Error Comparison: SMPL Frame vs Original Frame'
    if job_name:
        title_str += f'\nJob: {job_name}'
    fig.suptitle(title_str, fontsize=14, fontweight='bold')
    
    # Left plot: Overlay line plot of errors by vertex index with segment coloring
    ax = axes[0]
    if segmentation is not None and segment_stats:
        # Plot with segment coloring
        colors_map = plt.cm.tab20(np.linspace(0, 1, len(segment_stats)))
        for idx, (segment_name, seg_stats) in enumerate(segment_stats.items()):
            indices = seg_stats['indices']
            ax.scatter(indices, error_smpl_frame[indices], s=5, alpha=0.6, label=segment_name, color=colors_map[idx])
        ax.plot(error_original_frame, linewidth=2, label='Original Frame (ref)', color='red', alpha=0.8)
    else:
        ax.plot(error_smpl_frame, linewidth=1.5, label='SMPL Frame', color='blue', alpha=0.7)
        ax.plot(error_original_frame, linewidth=1.5, label='Original Frame', color='red', alpha=0.7)
    
    ax.set_xlabel('Vertex Index')
    ax.set_ylabel('Error (mm)')
    ax.set_title('Per-Vertex Error Comparison (with Segmentation)')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax.grid(alpha=0.3)
    
    # Right plot: Histogram overlay
    ax = axes[1]
    ax.hist(error_smpl_frame, bins=50, alpha=0.6, label='SMPL Frame', color='blue', edgecolor='black')
    ax.hist(error_original_frame, bins=50, alpha=0.6, label='Original Frame', color='red', edgecolor='black')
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
            error_smpl_segment = error_smpl_frame[indices]
            error_original_segment = error_original_frame[indices]
            
            # Create line plot with both errors
            ax.plot(range(len(indices)), error_smpl_segment, linewidth=1.5, label='SMPL Frame', color='blue', alpha=0.7)
            ax.plot(range(len(indices)), error_original_segment, linewidth=1.5, label='Original Frame', color='red', alpha=0.7)
            
            # Add title with statistics
            title = f"{segment_name}\n(SMPL: {seg_stats['smpl_mean']:.2f}±{seg_stats['smpl_std']:.2f}, Original: {seg_stats['original_mean']:.2f}±{seg_stats['original_std']:.2f})"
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
    
    # Calculate error difference for later analysis
    error_difference = error_original_frame - error_smpl_frame
    
    # Print additional analysis
    print(f"\nError Difference Statistics (Original - SMPL):")
    print(f"  Mean difference: {np.mean(error_difference):.6f}")
    print(f"  Std difference:  {np.std(error_difference):.6f}")
    print(f"  Max difference:  {np.max(error_difference):.6f}")
    print(f"  Min difference:  {np.min(error_difference):.6f}")
    
    # Count vertices with significant error difference
    threshold = 0.5  # mm
    significant_diff = np.sum(np.abs(error_difference) > threshold)
    print(f"\nVertices with |error difference| > {threshold}mm: {significant_diff} ({100*significant_diff/len(error_difference):.2f}%)")
    
    return stats

# Load config from line number (change this to desired line)
LINE_NUMBER =1# Change this to the line number you want to process
config = load_config_from_line(LINE_NUMBER)



# specifiy the path of the input mesh 
 
def main():
    # Load model
    bm, faces = load_body_model(config)
    

    # There are two versions of the registered mesh, one is in the smpl coordinate system and other one is in the original coordinate system. 
    
    # we first load the quantities in the smpl coordinate system, and then we will transform them to the original coordinate system using the transformation obtained from the UI.
    
    smpl_parameters = torch.load(config.parameter_file)
    
    print("################################")
    print("smpl parameters loaded from ", config.parameter_file)
    print("################################")
    # now creating smpl mesh by feeding the registered smpl parameters to the smpl model.
     
    body_output = bm(**smpl_parameters)

    # Extract faces
    faces = c2c(bm.f)
    
    # Create the mesh
    body_mesh = trimesh.Trimesh(
        vertices=c2c(body_output.v[0]), 
        faces=faces, 
        vertex_colors=np.tile(colors['grey'], (6890, 1))
    )
    
    # Extract vertices
    smpl_vertices = body_mesh.vertices
   
     
    # next we want to verify the entities in the original coordinate system. For that we do two comparisons
    #. 1. we compare the original mesh with the saved original registered vertices
    #. 2. We want to verify the transformation which maps the smpl to original frame. For that, we will load the transformation, then apply it to the smpl_vertices
    #  and compare that with the orignam registered vertices (saved in the original frame) 

    # 1. compare the orignal mesh with the saved original registered vertices. Sinc ethe orignal mesh is too dense, we will load it and then extract only the low resolution 
    # original mesh by using correspondence indices that are also saved. 


    ##-- loading the original mesh

    original_registered_vertices = np.load(config.registered_vertices)  # equivalent to np.load(config.registered_vertices) this is the original low resolution vertices
 
  
    import json 
    with open(config.transformation_path, 'r') as f:
        transformation = json.load(f)
    smpl_transformed_vertices= apply_inverse_transformation(smpl_vertices, transformation,transform_UI= False)

    ##     # Compare the transformed SMPL vertices with the original registered vertices
    #visualize_two_point_clouds_plain(smpl_vertices_transformed, original_vertices, verbose=verbose)
     
    
    smpl_transformed_vertices = smpl_transformed_vertices - smpl_transformed_vertices[0] + original_registered_vertices[0]  ## this is the original registered centroid which is the same as the original centroid. We want to align the centroids of the smpl transformed vertices and the original registered vertices, so we will shift the smpl transformed vertices by the difference between the two centroids.


    visualize_two_point_clouds_stable(original_registered_vertices, smpl_transformed_vertices,m = 20, shift_distance=0)


    ## Calculate errors in both frames
    error_original_frame = np.linalg.norm(smpl_transformed_vertices - original_registered_vertices, axis=1)
    error_smpl_frame = np.loadtxt(config.v2v_error_path)
    
    ## Compare error frames using the dedicated function
    stats = compare_error_frames(error_smpl_frame, error_original_frame, config=config, job_name=config.file_name)

    analyze_and_visualize_errors(smpl_transformed_vertices,original_registered_vertices, error_original_frame, config,num_visual=10)

if __name__ == "__main__":
    main()