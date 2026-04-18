#!/usr/bin/env python3
"""
Analyze body fat vs. registration error for male and female participants.
Handles _x2 duplicates by averaging their statistics.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import csv

sys.path.append('/home/vchaurasia/projects/FastReg')
sys.path.append('/home/vchaurasia/projects/FastReg/scripts')
sys.path.append('/home/vchaurasia/projects/FastReg/utils_python')

from utils_python.utils_main import *
from utils_python.utils_pose_correction import *
from utils_python.utils_slrum import *

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
ANTHROPOMETRIC_FILE = PROJECT_ROOT / 'support_data' / 'Anthropometrics.csv'
SEGMENTATION_FILE = PROJECT_ROOT / 'support_data' / 'json_files' / 'smpl_vert_segmentation.json'
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'body_fat_error_analysis'
JOB_LIST_FILE = PROJECT_ROOT / 'scripts' / 'job_list.txt'

# Excluded body parts for error calculation
EXCLUDE_PARTS = ['rightHandIndex1', 'leftHandIndex1', 'rightHand', 'leftHand', 
                 'rightFoot', 'leftFoot', 'rightToeBase', 'leftToeBase']


def extract_body_fat_data():
    """
    Extract body fat data from Anthropometrics.csv and create gender-specific files.
    Handles _x2 duplicates by averaging.
    
    Returns:
        dict: {gender: {person_id: body_fat_percent}}
    """
    print("\n" + "="*80)
    print("STEP 1: EXTRACTING BODY FAT DATA")
    print("="*80)
    
    # Read anthropometric data
    df = pd.read_csv(ANTHROPOMETRIC_FILE)
    print(f"Loaded anthropometric data: {len(df)} records")
    
    # Parse participant IDs and body fat
    # Group by base ID (without _x2 suffix)
    duplicates = defaultdict(list)
    
    for idx, row in df.iterrows():
        participant_id = str(row['Participant ID']).strip()
        body_fat = row['Body fat percentage']
        
        # Skip empty or NaN values
        if pd.isna(participant_id) or pd.isna(body_fat):
            continue
        
        # Remove _x2 suffix to get base ID (ABC and ABC_x2 are treated as same person)
        if participant_id.endswith('_x2'):
            base_id = participant_id[:-3]
        else:
            base_id = participant_id
        
        duplicates[base_id].append(body_fat)
    
    # Average duplicate measurements
    final_body_fat = {}
    for person_id, values in duplicates.items():
        avg_fat = np.mean(values)
        final_body_fat[person_id] = avg_fat
        if len(values) > 1:
            print(f"  Averaged {len(values)} measurements for {person_id}: {avg_fat:.2f}%")
    
    print(f"Extracted body fat data for {len(final_body_fat)} unique participants")
    
    # Determine gender from job list
    gender_mapping = assign_gender_from_scans()
    
    # Organize by gender
    body_fat_data = defaultdict(dict)
    for person_id, body_fat in final_body_fat.items():
        if person_id in gender_mapping:
            gender = gender_mapping[person_id]
            body_fat_data[gender][person_id] = body_fat
    
    # Create output files
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for gender in ['male', 'female']:
        data = body_fat_data[gender]
        if data:
            # Sort by body fat in decreasing order
            sorted_data = sorted(data.items(), key=lambda x: x[1], reverse=True)
            
            output_file = OUTPUT_DIR / f'{gender}_bodyfa.txt'
            with open(output_file, 'w') as f:
                f.write(f"PersonID\tBodyFat%\n")
                for person_id, body_fat in sorted_data:
                    f.write(f"{person_id}\t{body_fat:.2f}\n")
            
            print(f"✓ Saved {gender.capitalize()} body fat data: {output_file}")
            print(f"  {len(sorted_data)} participants")
    
    return body_fat_data


def assign_gender_from_scans():
    """
    Determine gender for each person ID by reading job_list.txt and checking first digit.
    Person IDs starting with 0 are female, starting with 1 are male.
    
    Returns:
        dict: {person_id_str: gender}
    """
    gender_mapping = {}
    
    # Read job list and extract unique person IDs
    if not JOB_LIST_FILE.exists():
        print(f"Warning: Job list file not found: {JOB_LIST_FILE}")
        return gender_mapping
    
    try:
        with open(JOB_LIST_FILE, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 1:
                    person_id = parts[0].strip()
                    
                    # Determine gender from first digit
                    first_digit = person_id[0]
                    if first_digit == '0':
                        gender = "female"
                    elif first_digit == '1':
                        gender = "male"
                    else:
                        continue
                    
                    gender_mapping[person_id] = gender
    except Exception as e:
        print(f"Error reading job list: {e}")
    
    return gender_mapping


def load_segmentation():
    """Load SMPL segmentation data."""
    if not SEGMENTATION_FILE.exists():
        print(f"Error: Segmentation file not found: {SEGMENTATION_FILE}")
        return None
    
    with open(SEGMENTATION_FILE) as f:
        segmentation = json.load(f)
    
    return segmentation


def get_excluded_vertex_indices(segmentation, exclude_parts):
    """
    Get vertex indices to exclude based on body part names.
    
    Args:
        segmentation: Dict mapping part names to vertex indices
        exclude_parts: List of part names to exclude
        
    Returns:
        set: Vertex indices to exclude
    """
    excluded_vertices = set()
    
    for part in exclude_parts:
        if part in segmentation:
            excluded_vertices.update(segmentation[part])
            print(f"  Excluding {part}: {len(segmentation[part])} vertices")
        else:
            print(f"  Warning: Part '{part}' not found in segmentation")
    
    return excluded_vertices


def calculate_error_stats(config, excluded_vertices):
    """
    Calculate mean and std of errors, excluding specified vertices.
    Loads error from config.v2v_error_path_original (txt file format).
    
    Args:
        config: Config object with v2v_error_path_original path
        excluded_vertices: Set of vertex indices to exclude
        
    Returns:
        tuple: (mean, std) or (None, None) if file doesn't exist
    """
    error_file = config.v2v_error_path_original
    
    if not os.path.exists(error_file):
        return None, None
    
    try:
        # Load error as txt file (using np.loadtxt like categorized_error_analysis.py)
        errors = np.loadtxt(error_file)
        
        # Create mask for vertices to include
        mask = np.ones(len(errors), dtype=bool)
        for idx in excluded_vertices:
            if idx < len(mask):
                mask[idx] = False
        
        # Calculate statistics on included vertices
        included_errors = errors[mask]
        
        if len(included_errors) == 0:
            return None, None
        
        mean_error = np.mean(included_errors)
        std_error = np.std(included_errors)
        
        return mean_error, std_error
    except Exception as e:
        print(f"  Error reading {error_file}: {e}")
        return None, None


def calculate_registration_errors():
    """
    Calculate registration errors for each participant (A-pose only).
    Uses setup_paths to correctly locate error files.
    Handles _x2 duplicates by averaging both mean and std.
    A-pose: pose_id = 01 or 02
    Sit-pose: pose_id = 03 (EXCLUDED)
    
    Returns:
        dict: {gender: {person_id: {'mean': float, 'std': float}}}
    """
    print("\n" + "="*80)
    print("STEP 2: CALCULATING REGISTRATION ERRORS (A-POSE ONLY)")
    print("="*80)
    print("Note: A-pose includes pose_id 01 and 02. Sit-pose (03) is excluded.\n")
    
    segmentation = load_segmentation()
    if segmentation is None:
        return {}
    
    excluded_vertices = get_excluded_vertex_indices(segmentation, EXCLUDE_PARTS)
    print(f"Total excluded vertices: {len(excluded_vertices)}\n")
    
    error_data = defaultdict(lambda: defaultdict(list))
    
    # Read job list and process each job
    if not JOB_LIST_FILE.exists():
        print(f"Error: Job list file not found: {JOB_LIST_FILE}")
        return {}
    
    try:
        with open(JOB_LIST_FILE, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 2:
                    continue
                
                person_id = parts[0].strip()
                pose_id = parts[1].strip()
                
                # Only process A-pose (pose_id = 01 or 02)
                # Skip sit-pose (pose_id = 03)
                if pose_id == '03':
                    continue
                
                try:
                    # Determine gender from first digit
                    first_digit = person_id[0]
                    if first_digit == '0':
                        gender = "female"
                    elif first_digit == '1':
                        gender = "male"
                    else:
                        continue
                    
                    # Use setup_paths to get correct paths (from utils_slrum)
                    paths = setup_paths(person_id, pose_id)
                    
                    # Create config object to get v2v_error_path_original
                    config = Config(
                        obj_file_name=paths['obj_file_name'],
                        input_dir=paths['input_dir'],
                        output_dir=paths['output_dir'],
                        gender=paths['gender'],
                        model_name='smplh'
                    )
                    
                    # Calculate error stats using config
                    mean_err, std_err = calculate_error_stats(config, excluded_vertices)
                    
                    if mean_err is not None:
                        # Store error statistics
                        error_data[gender][person_id].append({'mean': mean_err, 'std': std_err})
                        print(f"✓ {person_id}_{pose_id}: mean={mean_err:.2f}, std={std_err:.2f}")
                    else:
                        print(f"  Warning: Could not calculate error for {person_id}_{pose_id}")
                
                except Exception as e:
                    print(f"  Error processing {person_id}_{pose_id}: {e}")
    
    except Exception as e:
        print(f"Error reading job list: {e}")
    
    # Average duplicate _x2 entries
    final_error_data = defaultdict(dict)
    for gender, person_errors in error_data.items():
        for person_id, error_list in person_errors.items():
            if len(error_list) > 1:
                # Average duplicates (both mean and std)
                avg_mean = np.mean([e['mean'] for e in error_list])
                avg_std = np.mean([e['std'] for e in error_list])
                final_error_data[gender][person_id] = {'mean': avg_mean, 'std': avg_std}
                print(f"  Averaged {len(error_list)} duplicates for {gender}_{person_id}: "
                      f"mean={avg_mean:.2f}, std={avg_std:.2f}")
            else:
                final_error_data[gender][person_id] = error_list[0]
    
    print(f"\nExtracted error data:")
    for gender in ['male', 'female']:
        count = len(final_error_data[gender])
        print(f"  {gender.capitalize()}: {count} participants")
    
    return final_error_data


def merge_and_save_combined_data(body_fat_data, error_data):
    """
    Merge body fat and error data, save combined files.
    
    Args:
        body_fat_data: Dict from extract_body_fat_data()
        error_data: Dict from calculate_registration_errors()
        
    Returns:
        dict: {gender: DataFrame with columns [PersonID, BodyFat%, MeanError, Std]}
    """
    print("\n" + "="*80)
    print("STEP 3: MERGING DATA")
    print("="*80)
    
    combined_data = {}
    
    for gender in ['male', 'female']:
        body_fat = body_fat_data.get(gender, {})
        errors = error_data.get(gender, {})
        
        # Create merged dataset
        records = []
        for person_id in body_fat.keys():
            if person_id in errors:
                records.append({
                    'PersonID': person_id,
                    'BodyFat%': body_fat[person_id],
                    'MeanError': errors[person_id]['mean'],
                    'Std': errors[person_id]['std']
                })
        
        if records:
            df = pd.DataFrame(records)
            df = df.sort_values('BodyFat%', ascending=False).reset_index(drop=True)
            combined_data[gender] = df
            
            # Save to CSV
            output_file = OUTPUT_DIR / f'{gender}_combined_data.csv'
            df.to_csv(output_file, index=False)
            print(f"✓ Saved combined data: {output_file}")
            print(f"  {len(df)} matched participants")
            print(df.to_string())
        else:
            print(f"  No matching data for {gender}")
    
    return combined_data


if __name__ == '__main__':
    print("\n" + "="*80)
    print("BODY FAT vs REGISTRATION ERROR ANALYSIS")
    print("="*80)
    
    # Step 1: Extract body fat data
    body_fat_data = extract_body_fat_data()
    
    # Step 2: Calculate registration errors (A-pose only)
    error_data = calculate_registration_errors()
    
    # Step 3: Merge and save combined data
    combined_data = merge_and_save_combined_data(body_fat_data, error_data)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Output directory: {OUTPUT_DIR}")
