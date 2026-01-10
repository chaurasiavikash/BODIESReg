#!/bin/bash

# Job management script for FastReg HPC pipeline

JOB_LIST="job_list.txt"
TEST_JOB_LIST="test_job_list.txt"
SBATCH_SCRIPT="submit_jobs.sbatch"

# Function to create test job list
create_test_list() {
    local num_test=${1:-2}
    
    if [ ! -f "$JOB_LIST" ]; then
        echo "ERROR: Job list file $JOB_LIST not found!"
        echo "Run ./find_inputs.sh first to create the job list."
        exit 1
    fi
    
    echo "Creating test job list with $num_test jobs..."
    head -n $num_test "$JOB_LIST" > "$TEST_JOB_LIST"
    
    echo "Test job list created: $TEST_JOB_LIST"
    echo "Test jobs:"
    cat "$TEST_JOB_LIST"
}

# Function to submit jobs
submit_jobs() {
    local use_test=${1:-false}
    local job_file="$JOB_LIST"
    local script_suffix=""
    
    if [ "$use_test" = "test" ]; then
        job_file="$TEST_JOB_LIST"
        script_suffix="_test"
        
        if [ ! -f "$job_file" ]; then
            echo "Test job list not found. Creating with 2 jobs..."
            create_test_list 2
        fi
    fi
    
    if [ ! -f "$job_file" ]; then
        echo "ERROR: Job list file $job_file not found!"
        if [ "$use_test" = "test" ]; then
            echo "Run './manage_jobs.sh test' to create test list first."
        else
            echo "Run './find_inputs.sh' to create the job list first."
        fi
        exit 1
    fi
    
    # Count total jobs
    NUM_JOBS=$(wc -l < "$job_file")
    echo "Found $NUM_JOBS jobs to submit from $job_file"
    
    # Create logs directory
    mkdir -p logs
    
    # Create temporary sbatch script with correct job count
    TEMP_SCRIPT="submit_jobs${script_suffix}_temp.sbatch"
    sed "s/PLACEHOLDER_NUM_JOBS/$NUM_JOBS/g" "$SBATCH_SCRIPT" > "$TEMP_SCRIPT"
    
    # Update job list path in temp script if using test
    if [ "$use_test" = "test" ]; then
        sed -i "s/job_list.txt/$TEST_JOB_LIST/g" "$TEMP_SCRIPT"
        sed -i "s/--time=00:30:00/--time=00:15:00/g" "$TEMP_SCRIPT"
        sed -i "s/--job-name=FastReg_pipeline/--job-name=FastReg_test/g" "$TEMP_SCRIPT"
    fi
    
    echo "Submitting job array with $NUM_JOBS tasks..."
    echo "SLURM script: $TEMP_SCRIPT"
    
    # Submit the job
    JOB_ID=$(sbatch "$TEMP_SCRIPT" | grep -o '[0-9]*')
    
    if [ -n "$JOB_ID" ]; then
        echo "✅ Job array submitted with ID: $JOB_ID"
        echo "$JOB_ID" > current_job_id.txt
        
        echo ""
        echo "Monitor with:"
        echo "  ./manage_jobs.sh status"
        echo "  ./manage_jobs.sh monitor"
        echo "  watch 'squeue -u \$USER'"
    else
        echo "❌ Job submission failed!"
        exit 1
    fi
    
    # Clean up temp file
    rm "$TEMP_SCRIPT"
}

# Function to check job status
check_status() {
    if [ ! -f "current_job_id.txt" ]; then
        echo "No current job ID found. Have you submitted jobs yet?"
        echo "Use: ./manage_jobs.sh submit [test]"
        return
    fi
    
    JOB_ID=$(cat current_job_id.txt | grep -o '[0-9]*')
    echo "Checking status for job array: $JOB_ID"
    echo ""
    
    # Show job array summary
    echo "=== Current Jobs in Queue ==="
    squeue -j "$JOB_ID" --format="%.18i %.9P %.20j %.8u %.8T %.10M %.6D %R" 2>/dev/null
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "=== Job State Summary ==="
        squeue -j "$JOB_ID" -h -o "%T" | sort | uniq -c
        
        echo ""
        echo "=== Recent Completed Jobs ==="
        sacct -j "$JOB_ID" --format=JobID,JobName,State,ExitCode,Start,End,Elapsed -P | grep -v "JobID" | head -10
    else
        echo "Job $JOB_ID not found in queue. Checking completed jobs..."
        echo ""
        echo "=== Completed Jobs Summary ==="
        sacct -j "$JOB_ID" --format=JobID,State,ExitCode -P | grep -v "JobID" | head -10
    fi
}

# Function to monitor jobs in real-time
monitor_jobs() {
    if [ ! -f "current_job_id.txt" ]; then
        echo "No current job ID found. Have you submitted jobs yet?"
        return
    fi
    
    JOB_ID=$(cat current_job_id.txt | grep -o '[0-9]*')
    echo "Monitoring job array: $JOB_ID"
    echo "Press Ctrl+C to stop monitoring"
    echo ""
    
    while true; do
        clear
        echo "=== FastReg Pipeline Status (Updated: $(date)) ==="
        echo "Job ID: $JOB_ID"
        echo ""
        
        # Check if jobs are still running
        if squeue -j "$JOB_ID" -h &>/dev/null; then
            echo "=== Active Jobs ==="
            squeue -j "$JOB_ID" --format="%.10i %.8T %.10M %.20j %R" | head -20
            
            echo ""
            echo "=== Job State Counts ==="
            squeue -j "$JOB_ID" -h -o "%T" | sort | uniq -c
        else
            echo "No jobs currently in queue."
            echo ""
            echo "=== Final Job Status ==="
            sacct -j "$JOB_ID" --format=JobID,State,ExitCode -P | grep -v "JobID" | head -15
            
            # Count final states
            echo ""
            echo "=== Final State Summary ==="
            sacct -j "$JOB_ID" --format=State -P | grep -v "State" | sort | uniq -c
            
            echo ""
            echo "All jobs completed. Exiting monitor."
            break
        fi
        
        sleep 30
    done
}

# Function to cancel jobs
cancel_jobs() {
    if [ ! -f "current_job_id.txt" ]; then
        echo "No current job ID found."
        return
    fi
    
    JOB_ID=$(cat current_job_id.txt | grep -o '[0-9]*')
    echo "Cancelling job array: $JOB_ID"
    
    read -p "Are you sure you want to cancel all jobs? (y/N): " confirm
    if [[ $confirm == [yY] || $confirm == [yY][eE][sS] ]]; then
        scancel "$JOB_ID"
        echo "✅ Jobs cancelled."
    else
        echo "Cancelled. Jobs are still running."
    fi
}

# Function to show failed jobs
check_failures() {
    if [ ! -f "current_job_id.txt" ]; then
        echo "No current job ID found."
        return
    fi
    
    JOB_ID=$(cat current_job_id.txt | grep -o '[0-9]*')
    echo "Checking for failed jobs in array: $JOB_ID"
    echo ""
    
    echo "=== Failed Jobs ==="
    sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed -P | grep -E "(FAILED|CANCELLED|TIMEOUT)" | head -20
    
    echo ""
    echo "=== Error Log Locations ==="
    echo "Check error logs in: logs/job_${JOB_ID}_<task_id>.err"
    echo "Check output logs in: logs/job_${JOB_ID}_<task_id>.out"
    echo ""
    echo "Example commands:"
    echo "  ls logs/job_${JOB_ID}_*.err"
    echo "  cat logs/job_${JOB_ID}_1.err"
}

# Main script logic
case "$1" in
    "test")
        create_test_list ${2:-2}
        ;;
    "submit")
        if [ "$2" = "test" ]; then
            submit_jobs test
        else
            submit_jobs
        fi
        ;;
    "status")
        check_status
        ;;
    "monitor")
        monitor_jobs
        ;;
    "cancel")
        cancel_jobs
        ;;
    "failures")
        check_failures
        ;;
    *)
        echo "FastReg HPC Pipeline Manager"
        echo ""
        echo "Usage: $0 {test|submit|status|monitor|cancel|failures}"
        echo ""
        echo "Commands:"
        echo "  test [N]         - Create test job list with N jobs (default: 2)"
        echo "  submit [test]    - Submit all jobs or test jobs"
        echo "  status           - Check current job status"
        echo "  monitor          - Monitor jobs in real-time"
        echo "  cancel           - Cancel all running jobs"
        echo "  failures         - Show failed jobs and log locations"
        echo ""
        echo "Example workflow:"
        echo "  1. ./find_inputs.sh                    # Scan for all inputs"
        echo "  2. ./manage_jobs.sh test 2             # Create test list"
        echo "  3. ./manage_jobs.sh submit test        # Submit test jobs"
        echo "  4. ./manage_jobs.sh monitor            # Monitor progress"
        echo "  5. ./manage_jobs.sh submit             # Submit all jobs"
        ;;
esac