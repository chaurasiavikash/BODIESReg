#!/usr/bin/env python3
"""
Extract body part mean errors from body_part_summary CSV - CLEAN VERSION
"""

import pandas as pd
import os

def extract_body_parts_from_summary():
    """
    Read body_part_summary.csv and extract the data for LaTeX table
    """
    
    # Use the body part summary CSV file
    csv_file = "evaluation_results/body_part_summary_full_20250802_194438.csv"
    
    if not os.path.exists(csv_file):
        print(f"File not found: {csv_file}")
        return
    
    # Load the summary CSV
    df = pd.read_csv(csv_file)
    
    print(f"Loaded {len(df)} body parts from summary file")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check if data is in meters (convert to mm)
    sample_chamfer = df['chamfer_mean'].mean()
    if sample_chamfer < 0.1:
        scale = 1000  # Convert to mm
        print("Converting from meters to millimeters")
    else:
        scale = 1
    
    # Extract and sort by error
    body_parts = []
    for _, row in df.iterrows():
        part_name = row['body_part']
        mean_error = row['chamfer_mean'] * scale
        body_parts.append((part_name, mean_error))
    
    # Sort by error (best to worst)
    body_parts.sort(key=lambda x: x[1])
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Save for TikZ
    with open('data/body_part_means.txt', 'w') as f:
        for _, mean_error in body_parts:
            f.write(f"{mean_error:.2f}\n")
    
    with open('data/body_part_names.txt', 'w') as f:
        for part_name, _ in body_parts:
            clean_name = part_name.replace('_', ' ').title()
            f.write(f"{clean_name}\n")
    
    # Print results
    print(f"\nBody part errors (sorted from best to worst):")
    for part_name, mean_error in body_parts:
        print(f"  {part_name:<20}: {mean_error:.1f} mm")
    
    print(f"\nFiles created:")
    print(f"  - data/body_part_means.txt")
    print(f"  - data/body_part_names.txt")
    
    return body_parts

if __name__ == "__main__":
    extract_body_parts_from_summary()