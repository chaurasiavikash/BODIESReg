#!/bin/bash

# Script to find all person_id and pose_id combinations in SkinMeshes folder
# Creates a job list with format: person_id,pose_id

DATA_FOLDER="/scratch/vchaurasia/SkinMeshes"
JOB_LIST="job_list.txt"

echo "=== Finding all person_id and pose_id combinations ==="
echo "Scanning data folder: $DATA_FOLDER"
echo "Creating job list: $JOB_LIST"

# Clear existing job list
> "$JOB_LIST"

# Counter for jobs
job_count=0

# Check if data folder exists
if [ ! -d "$DATA_FOLDER" ]; then
    echo "ERROR: Data folder does not exist: $DATA_FOLDER"
    exit 1
fi

echo ""
echo "Scanning for person_id folders..."

# Find all person_id folders (3-digit numbers)
for person_folder in "$DATA_FOLDER"/[0-9][0-9][0-9]; do
    if [ -d "$person_folder" ]; then
        # Extract person_id from folder name
        person_id=$(basename "$person_folder")
        
        echo "Found person_id: $person_id"
        
        # Look for 3DScan_person_id folder
        scan_folder="$person_folder/3DScan_$person_id"
        
        if [ -d "$scan_folder" ]; then
            echo "  Found scan folder: 3DScan_$person_id"
            
            # Check for pose_id folders (01 and 03)
            for pose_id in "01" "03"; do
                # Check both regular and x2 variants
                pose_folder_regular="$scan_folder/3DScan_${person_id}_${pose_id}"
                pose_folder_x2="$scan_folder/3DScan_${person_id}_${pose_id}_x2"
                
                # Check if either variant exists
                if [ -d "$pose_folder_regular" ] || [ -d "$pose_folder_x2" ]; then
                    if [ -d "$pose_folder_regular" ]; then
                        echo "    Found pose folder: 3DScan_${person_id}_${pose_id}"
                    else
                        echo "    Found pose folder: 3DScan_${person_id}_${pose_id}_x2"
                    fi
                    
                    # Add to job list
                    echo "$person_id,$pose_id" >> "$JOB_LIST"
                    job_count=$((job_count + 1))
                fi
            done
        else
            echo "  WARNING: Scan folder not found: 3DScan_$person_id"
        fi
        
        echo ""
    fi
done

# Final summary
total_jobs=$(wc -l < "$JOB_LIST" 2>/dev/null || echo "0")
echo "=== SUMMARY ==="
echo "Total person_id folders scanned: $(find "$DATA_FOLDER" -maxdepth 1 -type d -name '[0-9][0-9][0-9]' | wc -l)"
echo "Total jobs created: $total_jobs"
echo "Job list saved to: $JOB_LIST"

if [ $total_jobs -eq 0 ]; then
    echo "WARNING: No valid person_id/pose_id combinations found!"
    echo "Please check your data folder structure."
    exit 1
fi

echo ""
echo "First 10 entries in job list:"
head -10 "$JOB_LIST"

echo ""
echo "Job list format: person_id,pose_id"
echo "Example: 002,01 means person_id='002' and pose_id='01'"
echo ""
echo "Next steps:"
echo "1. Review the job list: cat $JOB_LIST"
echo "2. Create test subset: head -2 $JOB_LIST > test_job_list.txt"
echo "3. Submit jobs: ./manage_jobs.sh submit"