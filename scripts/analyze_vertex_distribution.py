#!/usr/bin/env python3
"""
Analyze vertex distribution across body parts to understand potential bias in error metrics
"""

import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def analyze_vertex_bias(segmentation_file: str, results_csv: str):
    """
    Analyze how vertex count distribution might bias error metrics
    """
    
    # Load segmentation
    with open(segmentation_file, 'r') as f:
        segmentation = json.load(f)
    
    # Load results
    df = pd.read_csv(results_csv)
    
    # Analyze vertex distribution
    print("VERTEX DISTRIBUTION ANALYSIS")
    print("="*50)
    
    vertex_analysis = []
    
    # Extract vertex counts and errors for each body part
    for part_name, part_indices in segmentation.items():
        if len(part_indices) > 0:
            # Get error for this part from results
            chamfer_col = f'{part_name}_chamfer'
            vertex_col = f'{part_name}_vertex_count'
            
            if chamfer_col in df.columns:
                mean_error = df[chamfer_col].mean()
                std_error = df[chamfer_col].std()
                vertex_count = part_indices if isinstance(part_indices, int) else len(part_indices)
                
                vertex_analysis.append({
                    'body_part': part_name,
                    'vertex_count': vertex_count,
                    'mean_error': mean_error,
                    'std_error': std_error,
                    'error_per_vertex': mean_error / vertex_count if vertex_count > 0 else 0,
                    'total_error': mean_error * vertex_count  # Total error contribution
                })
    
    analysis_df = pd.DataFrame(vertex_analysis)
    analysis_df = analysis_df.sort_values('vertex_count', ascending=False)
    
    # Calculate relative sizes
    total_vertices = analysis_df['vertex_count'].sum()
    analysis_df['relative_size_percent'] = analysis_df['vertex_count'] / total_vertices * 100
    
    print(f"Total mesh vertices: {total_vertices:,}")
    print(f"\nVertex Distribution by Body Part:")
    print(f"{'Part':<20} {'Vertices':<10} {'%':<8} {'Mean Error':<12} {'Error/Vertex':<15} {'Total Impact':<15}")
    print("-" * 90)
    
    for _, row in analysis_df.iterrows():
        print(f"{row['body_part']:<20} {row['vertex_count']:<10,} {row['relative_size_percent']:<8.2f} "
              f"{row['mean_error']:<12.6f} {row['error_per_vertex']:<15.8f} {row['total_error']:<15.3f}")
    
    # Identify potential bias issues
    print(f"\nPOTENTIAL BIAS ANALYSIS:")
    print("-" * 30)
    
    # Large parts with high errors dominate
    large_parts = analysis_df[analysis_df['relative_size_percent'] > 5]
    print(f"\nLarge parts (>5% of vertices):")
    for _, row in large_parts.iterrows():
        bias_factor = row['total_error'] / analysis_df['total_error'].sum() * 100
        print(f"  {row['body_part']}: {row['relative_size_percent']:.1f}% vertices, "
              f"{bias_factor:.1f}% total error contribution")
    
    # Small parts with disproportionate influence
    small_parts = analysis_df[analysis_df['relative_size_percent'] < 1]
    if not small_parts.empty:
        print(f"\nSmall parts (<1% of vertices) - potential outliers:")
        for _, row in small_parts.iterrows():
            print(f"  {row['body_part']}: {row['vertex_count']} vertices, "
                  f"error: {row['mean_error']:.6f}")
    
    # Correlation analysis
    correlation = analysis_df['vertex_count'].corr(analysis_df['mean_error'])
    print(f"\nCorrelation between vertex count and error: {correlation:.3f}")
    
    if abs(correlation) > 0.3:
        print("⚠️  Strong correlation detected - vertex count may bias results!")
    else:
        print("✓ Low correlation - vertex count bias is minimal")
    
    return analysis_df

def suggest_weighting_schemes(analysis_df: pd.DataFrame):
    """
    Suggest different weighting schemes to address vertex bias
    """
    print(f"\nSUGGESTED WEIGHTING SCHEMES:")
    print("="*40)
    
    # Current approach (implicit vertex weighting)
    current_weighted = np.average(analysis_df['mean_error'], 
                                 weights=analysis_df['vertex_count'])
    
    # Equal weighting (each part contributes equally)
    equal_weighted = analysis_df['mean_error'].mean()
    
    # Area-based weighting (if area data available)
    # This would require surface area computation
    
    # Size-normalized weighting (inverse of vertex count)
    inv_weights = 1 / analysis_df['vertex_count']
    inv_weights = inv_weights / inv_weights.sum()
    size_normalized = np.average(analysis_df['mean_error'], weights=inv_weights)
    
    print(f"1. Current (vertex-weighted):     {current_weighted:.6f}")
    print(f"2. Equal weighting:               {equal_weighted:.6f}")
    print(f"3. Size-normalized (1/vertices):  {size_normalized:.6f}")
    
    print(f"\nDifference from current approach:")
    print(f"  Equal weighting: {((equal_weighted - current_weighted) / current_weighted * 100):+.2f}%")
    print(f"  Size-normalized: {((size_normalized - current_weighted) / current_weighted * 100):+.2f}%")
    
    # Recommendations
    print(f"\nRECOMMENDATIONS:")
    print("-" * 20)
    
    if abs((equal_weighted - current_weighted) / current_weighted) > 0.1:
        print("⚠️  Large difference between weighting schemes!")
        print("   Consider reporting multiple metrics:")
        print("   - Vertex-weighted (current): Overall mesh quality")
        print("   - Equal-weighted: Per-anatomical-region quality")
        print("   - Size-normalized: Intrinsic part quality")
    else:
        print("✓ Weighting schemes show similar results")
        print("  Current vertex-weighted approach is adequate")

def create_visualization(analysis_df: pd.DataFrame, output_dir: str = "evaluation_results"):
    """
    Create visualizations of vertex distribution and error relationships
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Vertex count by body part
    ax1 = axes[0, 0]
    top_parts = analysis_df.nlargest(10, 'vertex_count')
    ax1.barh(range(len(top_parts)), top_parts['vertex_count'])
    ax1.set_yticks(range(len(top_parts)))
    ax1.set_yticklabels(top_parts['body_part'])
    ax1.set_xlabel('Vertex Count')
    ax1.set_title('Vertex Count by Body Part (Top 10)')
    
    # 2. Error vs vertex count scatter
    ax2 = axes[0, 1]
    ax2.scatter(analysis_df['vertex_count'], analysis_df['mean_error'], alpha=0.7)
    ax2.set_xlabel('Vertex Count')
    ax2.set_ylabel('Mean Error')
    ax2.set_title('Error vs Vertex Count')
    
    # Add correlation line
    z = np.polyfit(analysis_df['vertex_count'], analysis_df['mean_error'], 1)
    p = np.poly1d(z)
    ax2.plot(analysis_df['vertex_count'], p(analysis_df['vertex_count']), "r--", alpha=0.8)
    
    # 3. Error per vertex
    ax3 = axes[1, 0]
    ax3.bar(range(len(analysis_df)), analysis_df['error_per_vertex'])
    ax3.set_xticks(range(len(analysis_df)))
    ax3.set_xticklabels(analysis_df['body_part'], rotation=45, ha='right')
    ax3.set_ylabel('Error per Vertex')
    ax3.set_title('Normalized Error (Error/Vertex)')
    
    # 4. Total error contribution
    ax4 = axes[1, 1]
    ax4.pie(analysis_df['total_error'], labels=analysis_df['body_part'], autopct='%1.1f%%')
    ax4.set_title('Total Error Contribution by Part')
    
    plt.tight_layout()
    plt.savefig(output_path / 'vertex_distribution_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path / 'vertex_distribution_analysis.png'}")
    
    return fig

def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--segmentation_file', 
                       default='support_data/json_files/smpl_vert_segmentation.json')
    parser.add_argument('--results_csv', 
                       default='evaluation_results/registration_evaluation_results_full_*.csv')
    parser.add_argument('--output_dir', default='evaluation_results')
    
    args = parser.parse_args()
    
    # Find the most recent results file if wildcard used
    if '*' in args.results_csv:
        from glob import glob
        files = glob(args.results_csv)
        if files:
            args.results_csv = max(files, key=lambda x: Path(x).stat().st_mtime)
        else:
            print("No results files found!")
            return
    
    print(f"Analyzing: {args.results_csv}")
    
    # Run analysis
    analysis_df = analyze_vertex_bias(args.segmentation_file, args.results_csv)
    suggest_weighting_schemes(analysis_df)
    create_visualization(analysis_df, args.output_dir)
    
    # Save analysis results
    output_path = Path(args.output_dir)
    analysis_df.to_csv(output_path / 'vertex_distribution_analysis.csv', index=False)
    print(f"\nAnalysis results saved to: {output_path / 'vertex_distribution_analysis.csv'}")

if __name__ == "__main__":
    main()