#!/usr/bin/env python3
"""
Plot body fat vs registration error with standard deviation envelopes.
Creates both combined and separate gender plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'results' / 'body_fat_error_analysis'
OUTPUT_DIR = DATA_DIR
FIGURE_DPI = 300

def load_combined_data():
    """Load combined data for both genders."""
    data = {}
    
    for gender in ['male', 'female']:
        file_path = DATA_DIR / f'{gender}_combined_data.csv'
        if file_path.exists():
            df = pd.read_csv(file_path)
            data[gender] = df
            print(f"✓ Loaded {gender} data: {len(df)} participants")
        else:
            print(f"✗ Data file not found: {file_path}")
            data[gender] = None
    
    return data


def create_body_fat_error_plot(data):
    """
    Create scatter plot of body fat vs mean error with error bars and envelopes.
    Creates both combined and separate gender plots.
    
    Args:
        data: Dict with 'male' and 'female' DataFrames
    """
    print("\n" + "="*80)
    print("STEP 4: CREATING VISUALIZATIONS")
    print("="*80)
    
    # Color scheme
    colors = {
        'male': '#1f77b4',      # Blue
        'female': '#ff7f0e'      # Orange
    }
    
    markers = {
        'male': 'o',
        'female': 's'
    }
    
    # ===== PLOT 1: COMBINED PLOT =====
    print("\n✓ Creating combined plot...")
    fig, ax = plt.subplots(figsize=(12, 8), dpi=FIGURE_DPI)
    
    # Plot data for each gender
    for gender in ['male', 'female']:
        df = data[gender]
        if df is None or len(df) == 0:
            continue
        
        # Sort by body fat for better visualization
        df = df.sort_values('BodyFat%')
        
        # Plot with error bars (standard deviation)
        ax.errorbar(df['BodyFat%'], df['MeanError'], 
                   yerr=df['Std'],
                   fmt=markers[gender],
                   color=colors[gender],
                   ecolor=colors[gender],
                   elinewidth=2,
                   capsize=5,
                   markersize=8,
                   alpha=0.7,
                   label=gender.capitalize(),
                   linestyle='none',
                   linewidth=2)
        
        # Add an envelope (shaded region showing ±1 std)
        sorted_indices = np.argsort(df['BodyFat%'].values)
        x_sorted = df['BodyFat%'].values[sorted_indices]
        y_sorted = df['MeanError'].values[sorted_indices]
        std_sorted = df['Std'].values[sorted_indices]
        
        ax.fill_between(x_sorted, 
                        y_sorted - std_sorted, 
                        y_sorted + std_sorted,
                        color=colors[gender],
                        alpha=0.15,
                        label=f'{gender.capitalize()} ±1 SD envelope')
    
    # Formatting
    ax.set_xlabel('Body Fat Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Registration Error (mm)', fontsize=12, fontweight='bold')
    ax.set_title('Registration Error vs Body Fat Composition\n(with ±1 Standard Deviation Envelope)', 
                 fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=11, loc='best', framealpha=0.95)
    
    plt.tight_layout()
    
    # Save combined figure
    output_file = OUTPUT_DIR / 'body_fat_vs_error_combined.png'
    plt.savefig(output_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"✓ Saved combined plot (PNG): {output_file}")
    
    # Also save as PDF
    output_pdf = OUTPUT_DIR / 'body_fat_vs_error_combined.pdf'
    plt.savefig(output_pdf, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"✓ Saved combined plot (PDF): {output_pdf}")
    
    plt.close()
    
    # ===== PLOT 2: SEPARATE GENDER PLOTS =====
    print("\n✓ Creating separate gender plots...")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=FIGURE_DPI)
    
    for idx, gender in enumerate(['male', 'female']):
        ax = axes[idx]
        df = data[gender]
        
        if df is None or len(df) == 0:
            ax.text(0.5, 0.5, f'No data for {gender}', 
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Sort by body fat
        df = df.sort_values('BodyFat%')
        
        # Plot with error bars
        ax.errorbar(df['BodyFat%'], df['MeanError'], 
                   yerr=df['Std'],
                   fmt=markers[gender],
                   color=colors[gender],
                   ecolor=colors[gender],
                   elinewidth=2.5,
                   capsize=6,
                   markersize=10,
                   alpha=0.8,
                   linestyle='none',
                   linewidth=2.5)
        
        # Add envelope
        sorted_indices = np.argsort(df['BodyFat%'].values)
        x_sorted = df['BodyFat%'].values[sorted_indices]
        y_sorted = df['MeanError'].values[sorted_indices]
        std_sorted = df['Std'].values[sorted_indices]
        
        ax.fill_between(x_sorted, 
                        y_sorted - std_sorted, 
                        y_sorted + std_sorted,
                        color=colors[gender],
                        alpha=0.2)
        
        # Formatting
        ax.set_xlabel('Body Fat Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mean Registration Error (mm)', fontsize=12, fontweight='bold')
        ax.set_title(f'{gender.capitalize()} (N={len(df)})', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Add correlation info
        if len(df) > 1:
            corr = df['BodyFat%'].corr(df['MeanError'])
            ax.text(0.05, 0.95, f'r = {corr:.3f}', 
                   transform=ax.transAxes, fontsize=11,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save separate plots
    output_file = OUTPUT_DIR / 'body_fat_vs_error_separate.png'
    plt.savefig(output_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"✓ Saved separate plots (PNG): {output_file}")
    
    output_pdf = OUTPUT_DIR / 'body_fat_vs_error_separate.pdf'
    plt.savefig(output_pdf, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"✓ Saved separate plots (PDF): {output_pdf}")
    
    plt.close()
    
    # Print statistics
    print("\n" + "-"*80)
    for gender in ['male', 'female']:
        df = data[gender]
        if df is None or len(df) == 0:
            continue
        
        corr = df['BodyFat%'].corr(df['MeanError'])
        n = len(df)
        print(f"\n{gender.upper()} Statistics (N={n}):")
        print(f"  Correlation (BodyFat vs MeanError): {corr:.3f}")
        print(f"  Body Fat range: {df['BodyFat%'].min():.1f} - {df['BodyFat%'].max():.1f}%")
        print(f"  Mean Error range: {df['MeanError'].min():.2f} - {df['MeanError'].max():.2f} mm")
        print(f"  Mean Error: {df['MeanError'].mean():.2f} ± {df['MeanError'].std():.2f} mm")
        print(f"  Error Std Dev range: {df['Std'].min():.2f} - {df['Std'].max():.2f} mm")


def create_summary_report(data):
    """Create a text summary of the analysis."""
    print("\n" + "="*80)
    print("GENERATING SUMMARY REPORT")
    print("="*80)
    
    summary_file = OUTPUT_DIR / 'analysis_summary.txt'
    
    with open(summary_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("BODY FAT vs REGISTRATION ERROR ANALYSIS\n")
        f.write("="*80 + "\n\n")
        
        f.write("EXCLUDED BODY PARTS:\n")
        f.write("  - rightHandIndex1\n")
        f.write("  - leftHandIndex1\n")
        f.write("  - rightHand\n")
        f.write("  - leftHand\n")
        f.write("  - rightFoot\n")
        f.write("  - leftFoot\n")
        f.write("  - rightToeBase\n")
        f.write("  - leftToeBase\n\n")
        
        f.write("POSE: A-pose only (sit-pose excluded)\n\n")
        
        f.write("DUPLICATE HANDLING:\n")
        f.write("  - For person IDs with _x2 suffix (duplicates), both body fat\n")
        f.write("    measurements and error statistics are averaged\n")
        f.write("  - Results stored under base person ID (without _x2)\n\n")
        
        for gender in ['male', 'female']:
            df = data[gender]
            if df is None or len(df) == 0:
                f.write(f"\n{gender.upper()}: No data\n")
                continue
            
            f.write(f"\n{gender.upper()}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Participants: {len(df)}\n")
            f.write(f"\nBody Fat Percentage:\n")
            f.write(f"  Mean: {df['BodyFat%'].mean():.2f}%\n")
            f.write(f"  Std Dev: {df['BodyFat%'].std():.2f}%\n")
            f.write(f"  Range: {df['BodyFat%'].min():.2f} - {df['BodyFat%'].max():.2f}%\n")
            
            f.write(f"\nMean Registration Error (mm):\n")
            f.write(f"  Mean: {df['MeanError'].mean():.2f}\n")
            f.write(f"  Std Dev: {df['MeanError'].std():.2f}\n")
            f.write(f"  Range: {df['MeanError'].min():.2f} - {df['MeanError'].max():.2f}\n")
            
            f.write(f"\nStandard Deviation of Error:\n")
            f.write(f"  Mean: {df['Std'].mean():.2f}\n")
            f.write(f"  Std Dev: {df['Std'].std():.2f}\n")
            f.write(f"  Range: {df['Std'].min():.2f} - {df['Std'].max():.2f}\n")
            
            corr = df['BodyFat%'].corr(df['MeanError'])
            f.write(f"\nCorrelation (Body Fat vs Mean Error): {corr:.3f}\n")
            
            f.write(f"\nDetailed Data:\n")
            f.write(df.to_string(index=False))
            f.write("\n\n")
    
    print(f"✓ Saved summary report: {summary_file}")


if __name__ == '__main__':
    print("\n" + "="*80)
    print("BODY FAT vs REGISTRATION ERROR - VISUALIZATION")
    print("="*80)
    
    # Load combined data
    data = load_combined_data()
    
    # Create visualization
    create_body_fat_error_plot(data)
    
    # Generate summary report
    create_summary_report(data)
    
    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE")
    print("="*80)
