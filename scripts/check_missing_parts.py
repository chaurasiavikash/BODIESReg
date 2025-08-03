#!/usr/bin/env python3
"""
Check which body parts are missing from CSV and why
"""

import pandas as pd

def check_missing_parts(csv_file):
    """
    Check which body parts are present/missing in CSV
    """
    # Load the CSV
    df = pd.read_csv(csv_file)
    
    # Expected 24 body parts
    expected_parts = ['rightHand', 'rightUpLeg', 'leftArm', 'leftLeg', 'leftToeBase', 'leftFoot', 
                     'spine1', 'spine2', 'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 
                     'rightArm', 'leftHandIndex1', 'rightLeg', 'rightHandIndex1', 'leftForeArm', 
                     'rightForeArm', 'neck', 'rightToeBase', 'spine', 'leftUpLeg', 'leftHand', 'hips']
    
    print(f"Expected: {len(expected_parts)} body parts")
    
    # Check which parts have chamfer columns in CSV
    present_parts = []
    missing_parts = []
    
    for part in expected_parts:
        chamfer_col = f"{part}_chamfer"
        if chamfer_col in df.columns:
            present_parts.append(part)
        else:
            missing_parts.append(part)
    
    print(f"Present in CSV: {len(present_parts)} parts")
    print(f"Missing from CSV: {len(missing_parts)} parts")
    
    if missing_parts:
        print(f"\nMissing parts:")
        for part in missing_parts:
            print(f"  - {part}")
        print(f"\nThese parts were likely excluded during evaluation!")
        
    if present_parts:
        print(f"\nPresent parts:")
        for part in present_parts:
            print(f"  - {part}")
    
    # Check if missing parts have any data at all
    all_columns = df.columns.tolist()
    missing_with_data = []
    for part in missing_parts:
        part_columns = [col for col in all_columns if col.startswith(part + '_')]
        if part_columns:
            missing_with_data.append((part, part_columns))
    
    if missing_with_data:
        print(f"\nMissing parts that have other data columns:")
        for part, columns in missing_with_data:
            print(f"  {part}: {columns}")
    
    return present_parts, missing_parts

if __name__ == "__main__":
    csv_file = "evaluation_results/registration_evaluation_results_full_20250802_181428.csv"
    
    try:
        present, missing = check_missing_parts(csv_file)
    except FileNotFoundError:
        print(f"File not found: {csv_file}")
        print("Please update the csv_file path")
    except Exception as e:
        print(f"Error: {e}")