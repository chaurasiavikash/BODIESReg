#!/usr/bin/env python3
"""
Simple script: Read CSV, extract chamfer_distance column, save to txt file
"""

import pandas as pd

def extract_chamfer_distance(csv_file):
    """
    Read CSV and save chamfer_distance column to txt file
    """
    # Load the CSV
    df = pd.read_csv(csv_file)
    
    # Get the chamfer_distance column
    chamfer_distances = df['chamfer_distance']
    
    # Check if data is in meters (convert to mm)
    if chamfer_distances.mean() < 0.1:
        chamfer_distances = chamfer_distances * 1000  # Convert to mm
        print("Converted from meters to millimeters")
    
    # Save to txt file
    chamfer_distances.to_csv('chamfer_distance.txt', index=False, header=False)
    
    print(f"Extracted {len(chamfer_distances)} chamfer distances")
    print(f"Saved to: chamfer_distance.txt")
    print(f"Range: {chamfer_distances.min():.2f} to {chamfer_distances.max():.2f}")
    print(f"Mean: {chamfer_distances.mean():.2f}")

if __name__ == "__main__":
    # Update this path to your CSV file
    csv_file = "evaluation_results/registration_evaluation_results_full_20250802_194438.csv"
    
    try:
        extract_chamfer_distance(csv_file)
    except FileNotFoundError:
        print(f"File not found: {csv_file}")
        print("Please update the csv_file path in the script")
    except Exception as e:
        print(f"Error: {e}")