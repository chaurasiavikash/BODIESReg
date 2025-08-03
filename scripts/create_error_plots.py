#!/usr/bin/env python3
"""
Create beautiful error band plots for registration evaluation
Shows Chamfer and Hausdorff distances with error bands across all cases
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from scipy.ndimage import uniform_filter1d
import matplotlib.patches as patches

# Set style for publication-quality plots
plt.style.use('default')
sns.set_palette("husl")

def load_and_preprocess_data(csv_path: str):
    """Load and preprocess evaluation results"""
    df = pd.read_csv(csv_path)
    
    # Determine units and scale
    chamfer_values = df['chamfer_distance'].dropna()
    scale = 1000 if chamfer_values.max() < 0.1 else 1
    unit_str = "mm" if scale == 1000 else "units"
    
    # Scale distance metrics to appropriate units
    distance_cols = ['chamfer_distance', 'hausdorff_distance', 'rms_error', 'mae_error']
    for col in distance_cols:
        if col in df.columns:
            df[f'{col}_scaled'] = df[col] * scale
    
    # Add case index
    df['case_index'] = range(1, len(df) + 1)
    
    # Sort by chamfer distance for better visualization
    df_sorted = df.sort_values('chamfer_distance_scaled').reset_index(drop=True)
    df_sorted['sorted_case_index'] = range(1, len(df_sorted) + 1)
    
    return df, df_sorted, scale, unit_str

def create_error_band_plot(df_sorted: pd.DataFrame, unit_str: str, output_dir: Path):
    """Create main error band plot with Chamfer and Hausdorff distances"""
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    x = df_sorted['sorted_case_index']
    chamfer = df_sorted['chamfer_distance_scaled']
    hausdorff = df_sorted['hausdorff_distance_scaled']
    
    # Calculate rolling statistics for smooth error bands
    window_size = max(20, len(df_sorted) // 30)  # Adaptive window size
    
    def calculate_bands(values, window):
        """Calculate smooth error bands"""
        mean_smooth = uniform_filter1d(values, size=window, mode='nearest')
        std_smooth = pd.Series(values).rolling(window, center=True, min_periods=1).std()
        return mean_smooth, std_smooth
    
    # Chamfer distance plot
    chamfer_mean, chamfer_std = calculate_bands(chamfer, window_size)
    
    # Main line
    ax1.plot(x, chamfer, alpha=0.3, color='steelblue', linewidth=0.5, label='Individual cases')
    ax1.plot(x, chamfer_mean, color='darkblue', linewidth=2, label='Smoothed mean')
    
    # Error bands
    ax1.fill_between(x, chamfer_mean - chamfer_std, chamfer_mean + chamfer_std, 
                    alpha=0.3, color='lightblue', label='±1 std')
    ax1.fill_between(x, chamfer_mean - 2*chamfer_std, chamfer_mean + 2*chamfer_std, 
                    alpha=0.15, color='lightblue', label='±2 std')
    
    # Add performance thresholds
    threshold_15 = 15 if unit_str == 'mm' else 0.015
    threshold_20 = 20 if unit_str == 'mm' else 0.020
    
    ax1.axhline(y=threshold_15, color='green', linestyle='--', alpha=0.7, label='15mm threshold')
    ax1.axhline(y=threshold_20, color='orange', linestyle='--', alpha=0.7, label='20mm threshold')
    
    ax1.set_ylabel(f'Chamfer Distance ({unit_str})', fontsize=12, fontweight='bold')
    ax1.set_title('Registration Error Analysis: Chamfer Distance with Error Bands', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    
    # Hausdorff distance plot
    hausdorff_mean, hausdorff_std = calculate_bands(hausdorff, window_size)
    
    ax2.plot(x, hausdorff, alpha=0.3, color='darkred', linewidth=0.5, label='Individual cases')
    ax2.plot(x, hausdorff_mean, color='red', linewidth=2, label='Smoothed mean')
    
    # Error bands
    ax2.fill_between(x, hausdorff_mean - hausdorff_std, hausdorff_mean + hausdorff_std, 
                    alpha=0.3, color='lightcoral', label='±1 std')
    ax2.fill_between(x, hausdorff_mean - 2*hausdorff_std, hausdorff_mean + 2*hausdorff_std, 
                    alpha=0.15, color='lightcoral', label='±2 std')
    
    ax2.set_xlabel('Cases (sorted by Chamfer distance)', fontsize=12, fontweight='bold')
    ax2.set_ylabel(f'Hausdorff Distance ({unit_str})', fontsize=12, fontweight='bold')
    ax2.set_title('Hausdorff Distance (Worst-case Error) with Error Bands', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    
    # Add summary statistics text
    chamfer_stats = f"Chamfer: {chamfer.mean():.1f}±{chamfer.std():.1f} {unit_str}"
    hausdorff_stats = f"Hausdorff: {hausdorff.mean():.1f}±{hausdorff.std():.1f} {unit_str}"
    
    fig.suptitle(f'Registration Performance Summary (n={len(df_sorted)})\n{chamfer_stats} | {hausdorff_stats}', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    output_file = output_dir / 'error_bands_plot.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'error_bands_plot.pdf', bbox_inches='tight', facecolor='white')
    
    print(f"✅ Error band plot saved: {output_file}")
    return fig

def create_performance_distribution_plot(df: pd.DataFrame, unit_str: str, output_dir: Path):
    """Create distribution plots showing performance characteristics"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    chamfer = df['chamfer_distance_scaled']
    hausdorff = df['hausdorff_distance_scaled']
    
    # 1. Histogram with KDE
    ax1.hist(chamfer, bins=50, alpha=0.7, color='steelblue', density=True, label='Chamfer')
    ax1.hist(hausdorff, bins=50, alpha=0.5, color='red', density=True, label='Hausdorff')
    
    # Add KDE curves
    from scipy.stats import gaussian_kde
    chamfer_kde = gaussian_kde(chamfer)
    hausdorff_kde = gaussian_kde(hausdorff)
    
    x_chamfer = np.linspace(chamfer.min(), chamfer.max(), 200)
    x_hausdorff = np.linspace(hausdorff.min(), hausdorff.max(), 200)
    
    ax1.plot(x_chamfer, chamfer_kde(x_chamfer), color='darkblue', linewidth=2)
    ax1.plot(x_hausdorff, hausdorff_kde(x_hausdorff), color='darkred', linewidth=2)
    
    ax1.set_xlabel(f'Error ({unit_str})')
    ax1.set_ylabel('Density')
    ax1.set_title('Error Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Cumulative distribution
    sorted_chamfer = np.sort(chamfer)
    sorted_hausdorff = np.sort(hausdorff)
    p = np.arange(1, len(sorted_chamfer) + 1) / len(sorted_chamfer) * 100
    
    ax2.plot(sorted_chamfer, p, color='steelblue', linewidth=2, label='Chamfer')
    ax2.plot(sorted_hausdorff, p, color='red', linewidth=2, label='Hausdorff')
    
    # Add percentile lines
    for percentile, style in [(50, '--'), (95, ':')]:
        chamfer_val = np.percentile(chamfer, percentile)
        hausdorff_val = np.percentile(hausdorff, percentile)
        ax2.axvline(chamfer_val, color='steelblue', linestyle=style, alpha=0.7)
        ax2.axvline(hausdorff_val, color='red', linestyle=style, alpha=0.7)
        ax2.axhline(percentile, color='gray', linestyle=style, alpha=0.5)
    
    ax2.set_xlabel(f'Error ({unit_str})')
    ax2.set_ylabel('Cumulative Percentage (%)')
    ax2.set_title('Cumulative Error Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot comparison
    data_for_box = [chamfer, hausdorff]
    labels = ['Chamfer', 'Hausdorff']
    
    box_plot = ax3.boxplot(data_for_box, labels=labels, patch_artist=True, 
                          boxprops=dict(facecolor='lightblue', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2))
    
    ax3.set_ylabel(f'Error ({unit_str})')
    ax3.set_title('Error Distribution Comparison')
    ax3.grid(True, alpha=0.3)
    
    # 4. Scatter plot: Chamfer vs Hausdorff
    ax4.scatter(chamfer, hausdorff, alpha=0.6, s=20, color='purple')
    
    # Add correlation line
    correlation = np.corrcoef(chamfer, hausdorff)[0, 1]
    z = np.polyfit(chamfer, hausdorff, 1)
    p = np.poly1d(z)
    ax4.plot(chamfer, p(chamfer), "r--", alpha=0.8, linewidth=2)
    
    ax4.set_xlabel(f'Chamfer Distance ({unit_str})')
    ax4.set_ylabel(f'Hausdorff Distance ({unit_str})')
    ax4.set_title(f'Chamfer vs Hausdorff (r={correlation:.3f})')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_file = output_dir / 'performance_distribution.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'performance_distribution.pdf', bbox_inches='tight', facecolor='white')
    
    print(f"✅ Distribution plot saved: {output_file}")
    return fig

def create_body_part_comparison_plot(body_part_csv: str, unit_str: str, output_dir: Path):
    """Create body part performance comparison plots"""
    
    df_parts = pd.read_csv(body_part_csv)
    
    # Convert to numeric and scale if needed
    scale = 1000 if unit_str == 'mm' else 1
    df_parts['chamfer_mean_scaled'] = df_parts['chamfer_mean'] * scale
    df_parts['chamfer_std_scaled'] = df_parts['chamfer_std'] * scale
    df_parts['hausdorff_mean_scaled'] = df_parts['hausdorff_mean'] * scale
    df_parts['hausdorff_std_scaled'] = df_parts['hausdorff_std'] * scale
    
    # Sort by Chamfer error
    df_parts = df_parts.sort_values('chamfer_mean_scaled')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 1. Error bar plot
    x_pos = np.arange(len(df_parts))
    
    # Chamfer distances
    bars1 = ax1.barh(x_pos - 0.2, df_parts['chamfer_mean_scaled'], 0.4, 
                    xerr=df_parts['chamfer_std_scaled'], 
                    color='steelblue', alpha=0.7, label='Chamfer',
                    error_kw={'capsize': 3, 'capthick': 1})
    
    # Hausdorff distances  
    bars2 = ax1.barh(x_pos + 0.2, df_parts['hausdorff_mean_scaled'], 0.4,
                    xerr=df_parts['hausdorff_std_scaled'],
                    color='red', alpha=0.7, label='Hausdorff',
                    error_kw={'capsize': 3, 'capthick': 1})
    
    ax1.set_yticks(x_pos)
    ax1.set_yticklabels(df_parts['body_part'], fontsize=10)
    ax1.set_xlabel(f'Registration Error ({unit_str})', fontweight='bold')
    ax1.set_title('Body Part Registration Performance', fontweight='bold', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add performance zones
    if unit_str == 'mm':
        ax1.axvline(15, color='green', linestyle='--', alpha=0.5, label='15mm')
        ax1.axvline(25, color='orange', linestyle='--', alpha=0.5, label='25mm')
        ax1.axvline(40, color='red', linestyle='--', alpha=0.5, label='40mm')
    
    # 2. Heatmap of errors
    heatmap_data = df_parts[['chamfer_mean_scaled', 'hausdorff_mean_scaled']].T
    heatmap_data.columns = df_parts['body_part']
    
    im = ax2.imshow(heatmap_data, aspect='auto', cmap='Reds', interpolation='nearest')
    
    # Add text annotations
    for i in range(len(heatmap_data)):
        for j in range(len(heatmap_data.columns)):
            text = ax2.text(j, i, f'{heatmap_data.iloc[i, j]:.1f}',
                           ha="center", va="center", color="white" if heatmap_data.iloc[i, j] > heatmap_data.values.mean() else "black",
                           fontweight='bold', fontsize=8)
    
    ax2.set_xticks(range(len(df_parts)))
    ax2.set_xticklabels(df_parts['body_part'], rotation=45, ha='right', fontsize=9)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Chamfer', 'Hausdorff'], fontweight='bold')
    ax2.set_title('Error Heatmap by Body Part', fontweight='bold', fontsize=14)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label(f'Error ({unit_str})', fontweight='bold')
    
    plt.tight_layout()
    
    output_file = output_dir / 'body_part_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'body_part_comparison.pdf', bbox_inches='tight', facecolor='white')
    
    print(f"✅ Body part comparison saved: {output_file}")
    return fig

def create_summary_dashboard(df: pd.DataFrame, body_part_csv: str, unit_str: str, output_dir: Path):
    """Create a comprehensive dashboard summary"""
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    chamfer = df['chamfer_distance_scaled']
    hausdorff = df['hausdorff_distance_scaled']
    volume = df.get('volume_error', pd.Series([]))
    
    # 1. Main error trends (top row, spans 2 columns)
    ax1 = fig.add_subplot(gs[0, :2])
    x = range(1, len(df) + 1)
    
    ax1.plot(x, chamfer, alpha=0.6, color='steelblue', linewidth=1, label='Chamfer')
    ax1.plot(x, hausdorff, alpha=0.6, color='red', linewidth=1, label='Hausdorff')
    
    # Add rolling means
    window = max(20, len(df) // 30)
    chamfer_rolling = pd.Series(chamfer).rolling(window, center=True).mean()
    hausdorff_rolling = pd.Series(hausdorff).rolling(window, center=True).mean()
    
    ax1.plot(x, chamfer_rolling, color='darkblue', linewidth=3, label='Chamfer (trend)')
    ax1.plot(x, hausdorff_rolling, color='darkred', linewidth=3, label='Hausdorff (trend)')
    
    ax1.set_xlabel('Case Number')
    ax1.set_ylabel(f'Error ({unit_str})')
    ax1.set_title('Registration Error Trends Across All Cases', fontweight='bold', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Performance statistics (top right)
    ax2 = fig.add_subplot(gs[0, 2:])
    
    stats_text = f"""
    REGISTRATION PERFORMANCE SUMMARY
    
    📊 Dataset: {len(df)} human scans
    
    🎯 Chamfer Distance:
       Mean: {chamfer.mean():.1f} ± {chamfer.std():.1f} {unit_str}
       Median: {chamfer.median():.1f} {unit_str}
       95th percentile: {chamfer.quantile(0.95):.1f} {unit_str}
    
    📏 Hausdorff Distance:
       Mean: {hausdorff.mean():.1f} ± {hausdorff.std():.1f} {unit_str}
       Median: {hausdorff.median():.1f} {unit_str}
       95th percentile: {hausdorff.quantile(0.95):.1f} {unit_str}
    """
    
    if len(volume) > 0:
        stats_text += f"""
    📦 Volume Preservation:
       Mean error: {volume.mean():.1f}% ± {volume.std():.1f}%
       Median error: {volume.median():.1f}%
        """
    
    ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    ax2.axis('off')
    
    # 3. Error distributions (middle row)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(chamfer, bins=30, alpha=0.7, color='steelblue', density=True)
    ax3.set_xlabel(f'Chamfer Error ({unit_str})')
    ax3.set_ylabel('Density')
    ax3.set_title('Chamfer Distribution')
    ax3.grid(True, alpha=0.3)
    
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(hausdorff, bins=30, alpha=0.7, color='red', density=True)
    ax4.set_xlabel(f'Hausdorff Error ({unit_str})')
    ax4.set_ylabel('Density')
    ax4.set_title('Hausdorff Distribution')
    ax4.grid(True, alpha=0.3)
    
    # 4. Performance categories (middle right)
    ax5 = fig.add_subplot(gs[1, 2:])
    
    # Define performance thresholds
    if unit_str == 'mm':
        thresholds = [15, 20, 30]
        labels = ['Excellent (<15mm)', 'Good (15-20mm)', 'Acceptable (20-30mm)', 'Challenging (>30mm)']
    else:
        thresholds = [0.015, 0.020, 0.030]
        labels = ['Excellent', 'Good', 'Acceptable', 'Challenging']
    
    # Calculate categories
    excellent = (chamfer < thresholds[0]).sum()
    good = ((chamfer >= thresholds[0]) & (chamfer < thresholds[1])).sum()
    acceptable = ((chamfer >= thresholds[1]) & (chamfer < thresholds[2])).sum()
    challenging = (chamfer >= thresholds[2]).sum()
    
    sizes = [excellent, good, acceptable, challenging]
    colors = ['green', 'lightgreen', 'orange', 'red']
    
    wedges, texts, autotexts = ax5.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                      startangle=90, textprops={'fontsize': 10})
    ax5.set_title('Performance Categories', fontweight='bold')
    
    # 6. Top body parts (bottom row)
    if body_part_csv and Path(body_part_csv).exists():
        df_parts = pd.read_csv(body_part_csv)
        scale = 1000 if unit_str == 'mm' else 1
        df_parts['chamfer_scaled'] = df_parts['chamfer_mean'] * scale
        df_parts_sorted = df_parts.sort_values('chamfer_scaled')
        
        # Best performers
        ax6 = fig.add_subplot(gs[2, :2])
        top_5_best = df_parts_sorted.head(5)
        bars = ax6.barh(range(5), top_5_best['chamfer_scaled'], color='green', alpha=0.7)
        ax6.set_yticks(range(5))
        ax6.set_yticklabels(top_5_best['body_part'])
        ax6.set_xlabel(f'Chamfer Error ({unit_str})')
        ax6.set_title('Best Performing Body Parts', fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='x')
        
        # Worst performers
        ax7 = fig.add_subplot(gs[2, 2:])
        top_5_worst = df_parts_sorted.tail(5)
        bars = ax7.barh(range(5), top_5_worst['chamfer_scaled'], color='red', alpha=0.7)
        ax7.set_yticks(range(5))
        ax7.set_yticklabels(top_5_worst['body_part'])
        ax7.set_xlabel(f'Chamfer Error ({unit_str})')
        ax7.set_title('Most Challenging Body Parts', fontweight='bold')
        ax7.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle('Human 3D Registration: Comprehensive Performance Dashboard', 
                fontsize=18, fontweight='bold', y=0.98)
    
    output_file = output_dir / 'performance_dashboard.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'performance_dashboard.pdf', bbox_inches='tight', facecolor='white')
    
    print(f"✅ Performance dashboard saved: {output_file}")
    return fig

def main():
    parser = argparse.ArgumentParser(description='Create beautiful error plots for registration evaluation')
    parser.add_argument('--results_csv', 
                       default='evaluation_results/registration_evaluation_results_full_*.csv',
                       help='Path to results CSV file (can use wildcards)')
    parser.add_argument('--body_part_csv',
                       default='evaluation_results/body_part_summary_full_*.csv', 
                       help='Path to body part summary CSV file (can use wildcards)')
    parser.add_argument('--output_dir', default='evaluation_results/plots', 
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Find the most recent files if wildcards used
    from glob import glob
    import os
    
    def find_most_recent_file(pattern):
        """Find the most recent file matching the pattern"""
        files = glob(pattern)
        if not files:
            return None
        # Sort by modification time, return most recent
        return max(files, key=os.path.getmtime)
    
    # Handle wildcard patterns
    if '*' in args.results_csv:
        most_recent = find_most_recent_file(args.results_csv)
        if most_recent:
            args.results_csv = most_recent
            print(f"📁 Using most recent results file: {args.results_csv}")
        else:
            print(f"❌ No files found matching: {args.results_csv}")
            return
    
    if '*' in args.body_part_csv:
        most_recent = find_most_recent_file(args.body_part_csv)
        if most_recent:
            args.body_part_csv = most_recent
            print(f"📁 Using most recent body part file: {args.body_part_csv}")
        else:
            print(f"❌ No files found matching: {args.body_part_csv}")
            return
    
    # Check if files exist
    if not Path(args.results_csv).exists():
        print(f"❌ Results file not found: {args.results_csv}")
        return
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📊 Creating error plots from: {args.results_csv}")
    print(f"📁 Saving plots to: {output_dir}")
    
    try:
        # Load and preprocess data
        df, df_sorted, scale, unit_str = load_and_preprocess_data(args.results_csv)
        
        print(f"📈 Data loaded: {len(df)} cases, scale={scale}, units={unit_str}")
        
        # Create all plots
        print("\n🎨 Creating visualizations...")
        
        # 1. Main error band plot
        create_error_band_plot(df_sorted, unit_str, output_dir)
        
        # 2. Performance distributions
        create_performance_distribution_plot(df, unit_str, output_dir)
        
        # 3. Body part comparison (if available)
        if Path(args.body_part_csv).exists():
            create_body_part_comparison_plot(args.body_part_csv, unit_str, output_dir)
            
            # 4. Comprehensive dashboard
            create_summary_dashboard(df, args.body_part_csv, unit_str, output_dir)
        else:
            print(f"⚠️  Body part CSV not found: {args.body_part_csv}")
            print("Creating plots without body part analysis...")
        
        print(f"\n🎉 All plots created successfully!")
        print(f"📁 Check {output_dir} for:")
        print(f"   - error_bands_plot.png/pdf (Main error band visualization)")
        print(f"   - performance_distribution.png/pdf (Statistical distributions)")
        if Path(args.body_part_csv).exists():
            print(f"   - body_part_comparison.png/pdf (Anatomical analysis)")
            print(f"   - performance_dashboard.png/pdf (Comprehensive summary)")
            
    except Exception as e:
        print(f"❌ Error creating plots: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()