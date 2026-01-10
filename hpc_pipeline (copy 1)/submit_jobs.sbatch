#!/bin/bash
#SBATCH --job-name=FastReg_pipeline
#SBATCH --output=logs/job_%A_%a.out
#SBATCH --error=logs/job_%A_%a.err
#SBATCH --array=1-PLACEHOLDER_NUM_JOBS
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --account=innovation

# DelftBlue SLURM job array for FastReg pipeline
# Based on measured resource usage: ~8min, ~2.6GB RAM, ~3.6GB GPU
# Allocated: 30min, 8GB RAM, 1 GPU with safety margins

echo "=== DelftBlue FastReg Job Array ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $HOSTNAME"
echo "Start time: $(date)"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"
echo "Allocated Memory: $SLURM_MEM_PER_NODE MB"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Load DelftBlue modules
module purge
module load 2023r1
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.1.1

# Optional: Load additional modules if needed
# module load PyTorch/2.0.1-foss-2023a-CUDA-12.1.1
# module load OpenCV/4.8.0-foss-2023a-contrib

echo "Loaded modules:"
module list

# Show available resources
echo ""
echo "=== Resource Information ==="
echo "Available CPU cores: $SLURM_CPUS_PER_TASK"
echo "Available memory: $SLURM_MEM_PER_NODE MB"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
echo "Working directory: $PWD"

# Activate conda environment if you have one
# source activate your_environment_name
# Or activate virtual environment
# source /path/to/your/venv/bin/activate

# Set any environment variables
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_LAUNCH_BLOCKING=1  # For better CUDA error reporting

# Run the processing script
echo ""
echo "=== Starting Pipeline ==="
bash process_single.sh

# Capture exit status
EXIT_STATUS=$?

echo ""
echo "=== Job Array Task $SLURM_ARRAY_TASK_ID Summary ==="
echo "End time: $(date)"
echo "Exit status: $EXIT_STATUS"

if [ $EXIT_STATUS -eq 0 ]; then
    echo "✅ Task completed successfully"
else
    echo "❌ Task failed with exit code $EXIT_STATUS"
fi

exit $EXIT_STATUS