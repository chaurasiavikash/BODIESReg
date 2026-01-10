#!/bin/bash

# Script to process a single person_id,pose_id combination
# Called by SLURM job array

echo "=== SLURM Job Array Task $SLURM_ARRAY_TASK_ID ==="
echo "Node: $HOSTNAME"
echo "Start time: $(date)"
echo "Working directory: $PWD"

# Get the job list file and current array task ID
JOB_LIST="job_list.txt"
TASK_ID=${SLURM_ARRAY_TASK_ID}

# Check if job list exists
if [ ! -f "$JOB_LIST" ]; then
    echo "ERROR: Job list file not found: $JOB_LIST"
    exit 1
fi

# Extract the specific line for this task
JOB_LINE=$(sed -n "${TASK_ID}p" "$JOB_LIST")

if [ -z "$JOB_LINE" ]; then
    echo "ERROR: No job found for task ID $TASK_ID"
    echo "Job list has $(wc -l < "$JOB_LIST") lines"
    exit 1
fi

# Parse person_id and pose_id
PERSON_ID=$(echo "$JOB_LINE" | cut -d',' -f1)
POSE_ID=$(echo "$JOB_LINE" | cut -d',' -f2)

echo "Processing: Person ID = $PERSON_ID, Pose ID = $POSE_ID"

# Validate inputs
if [[ ! "$PERSON_ID" =~ ^[0-9]{3}$ ]]; then
    echo "ERROR: Invalid person_id format: $PERSON_ID (expected 3 digits)"
    exit 1
fi

if [[ ! "$POSE_ID" =~ ^(01|03)$ ]]; then
    echo "ERROR: Invalid pose_id: $POSE_ID (expected 01 or 03)"
    exit 1
fi

# Record start time
start_time=$(date +%s)

# Navigate to your project directory
PROJECT_DIR="/home/vchaurasia/projects/FastReg"
cd "$PROJECT_DIR"

echo "Changed to project directory: $PROJECT_DIR"

# Add your project to Python path
export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/scripts:$PROJECT_DIR/utils_python:$PYTHONPATH"

echo "Running Python pipeline..."

# Run your pipeline using Python
python -c "
import sys
import os
sys.path.append('$PROJECT_DIR')
sys.path.append('$PROJECT_DIR/scripts')
sys.path.append('$PROJECT_DIR/utils_python')

# Import required modules 
from utils_python.utils_slrum import *
 
# Setup paths
person_id = '$PERSON_ID'
pose_id = '$POSE_ID'

print(f'Setting up paths for person_id={person_id}, pose_id={pose_id}')

try:
    paths = setup_paths(person_id, pose_id)
    
    # Extract path components
    obj_file_name = paths['obj_file_name']
    input_dir = paths['input_dir']
    output_dir = paths['output_dir']
    gender = paths['gender']
    model_name = 'smplh'
    
    print(f'Configuration:')
    print(f'  obj_file_name: {obj_file_name}')
    print(f'  input_dir: {input_dir}')
    print(f'  output_dir: {output_dir}')
    print(f'  gender: {gender}')
    print(f'  model_name: {model_name}')
    
    # Create config and run pipeline
    config = Config(obj_file_name=obj_file_name, input_dir=input_dir, output_dir=output_dir, gender=gender, model_name=model_name)
    
    print('Starting main_for_slrum...')
    main_for_slrum(config)
    print('Pipeline completed successfully!')
    
except Exception as e:
    print(f'ERROR: Pipeline failed with exception: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
"

# Check if Python script succeeded
if [ $? -eq 0 ]; then
    echo "✅ Pipeline completed successfully"
    pipeline_status="SUCCESS"
else
    echo "❌ Pipeline failed"
    pipeline_status="FAILED"
fi

# Calculate processing time
end_time=$(date +%s)
duration=$((end_time - start_time))

echo "Processing completed in ${duration} seconds"
echo "Status: $pipeline_status"
echo "End time: $(date)"

# Log the completion status
echo "=== SLURM Task $TASK_ID Summary ===" 
echo "Person ID: $PERSON_ID"
echo "Pose ID: $POSE_ID"
echo "Status: $pipeline_status"
echo "Duration: ${duration} seconds"
echo "Node: $HOSTNAME"
echo "Start: $(date -d @$start_time)"
echo "End: $(date -d @$end_time)"

if [ "$pipeline_status" = "FAILED" ]; then
    echo "=== Task $TASK_ID FAILED ==="
    exit 1
else
    echo "=== Task $TASK_ID completed successfully ==="
fi