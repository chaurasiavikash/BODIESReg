 


def extract_representative_indices(json_file_path, output_json_path):
    """
    Extract representative indices from each body part in a JSON file.
    For each part, takes the first 10 and last 10 indices (or all if fewer than 20).
    
    Args:
        json_file_path: Path to input JSON file with body part indices
        output_json_path: Path to save the output JSON file
        
    Returns:
        representative_indices: Dictionary of representative indices for each part
    """
    import json
    
    # Load the body part indices from JSON file
    with open(json_file_path, 'r') as f:
        body_parts = json.load(f)
    
    representative_indices = {}
    all_selected_indices = []
    
    print(f"Processing body parts from {json_file_path}")
    
    # Process each body part
    for part_name, indices in body_parts.items():
        print(f"Processing {part_name} with {len(indices)} indices")
        
        # If fewer than 20 indices, take all
        if len(indices) <= 20:
            selected = indices
        else:
            # Take first 10 and last 10 indices
            selected = indices[:10] + indices[-10:]
        
        # Store in the dictionary
        representative_indices[part_name] = selected
        
        # Add to the combined list
        all_selected_indices.extend(selected)
        
        print(f"  Selected {len(selected)} indices for {part_name}")
    
    # Store the combined list as a special entry
    representative_indices["all_combined"] = all_selected_indices
    
    # Save to output JSON file
    with open(output_json_path, 'w') as f:
        json.dump(representative_indices, f, indent=2)
    
    print(f"Saved representative indices to {output_json_path}")
    print(f"Total selected indices: {len(all_selected_indices)}")
    
    return representative_indices


json_file_path = 'smpl_vert_segmentation.json'
output_json_path = 'smpl_low_segmentation.json'


extract_representative_indices(json_file_path, output_json_path)