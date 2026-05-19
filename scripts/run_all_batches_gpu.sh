#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_all_batches_gpu.sh  GPU_ID
#
# Like run_all_batches.sh but targets a specific GPU and a per-GPU file list.
# Designed to be launched twice in parallel (GPU 0 and GPU 1) by run_dual_gpu.sh
#
# Usage:
#   ./scripts/run_all_batches_gpu.sh 0   # runs on GPU 0
#   ./scripts/run_all_batches_gpu.sh 1   # runs on GPU 1
# ─────────────────────────────────────────────────────────────────────────────

GPU_ID="${1}"
if [[ -z "$GPU_ID" || ( "$GPU_ID" != "0" && "$GPU_ID" != "1" ) ]]; then
    echo "Usage: $0 <GPU_ID>   (GPU_ID must be 0 or 1)"
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ── Per-GPU lockfile ──────────────────────────────────────────────────────────
LOCKFILE="/tmp/fastreg_batch_runner_gpu${GPU_ID}.lock"
if [ -e "$LOCKFILE" ] && kill -0 "$(cat $LOCKFILE)" 2>/dev/null; then
    echo "ERROR [GPU $GPU_ID]: Another instance is already running (PID $(cat $LOCKFILE)). Aborting."
    exit 1
fi
echo $$ > "$LOCKFILE"
trap "rm -f $LOCKFILE" EXIT
# ─────────────────────────────────────────────────────────────────────────────

# ── Per-GPU file list & processed log ────────────────────────────────────────
BASE_DIR='/home/vikash/Documents/imar_project'
export FASTREG_FILE_LIST="${BASE_DIR}/obj_file_list_gpu${GPU_ID}.txt"
export FASTREG_PROCESSED_LOG="${BASE_DIR}/processed_files_no_pose_gpu${GPU_ID}.txt"

if [ ! -f "$FASTREG_FILE_LIST" ]; then
    echo "ERROR [GPU $GPU_ID]: File list not found: $FASTREG_FILE_LIST"
    echo "  Run 'python -m scripts.split_file_list' first."
    exit 1
fi

# ── Route all computation to the assigned GPU ─────────────────────────────────
export CUDA_VISIBLE_DEVICES="$GPU_ID"

# ── Tuneable ──────────────────────────────────────────────────────────────────
CONDA_ENV="FastReg"
CONDA_BIN="/opt/anaconda3/bin/conda"
PYTHON_CMD="$CONDA_BIN run --no-capture-output -n $CONDA_ENV python -m scripts.main_CHI3D"
SLEEP_BETWEEN_BATCHES=5
MAX_ERRORS=5
# ─────────────────────────────────────────────────────────────────────────────

echo "============================================================"
echo "  FastReg – GPU $GPU_ID Batch Runner"
echo "  File list : $FASTREG_FILE_LIST"
echo "  Log       : $FASTREG_PROCESSED_LOG"
echo "  Started   : $(date)"
echo "============================================================"

batch_num=0
error_streak=0
total_start=$(date +%s)

while true; do
    batch_num=$((batch_num + 1))
    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "  [GPU $GPU_ID] Batch $batch_num  |  $(date)"
    echo "────────────────────────────────────────────────────────────"

    $PYTHON_CMD
    exit_code=$?

    case $exit_code in
        99)
            echo ""
            echo "============================================================"
            echo "🎉 [GPU $GPU_ID] ALL FILES PROCESSED!"
            total_end=$(date +%s)
            elapsed=$(( (total_end - total_start) / 60 ))
            echo "   Total batches : $batch_num"
            echo "   Total time    : ~${elapsed} minutes"
            echo "   Finished      : $(date)"
            echo "============================================================"
            exit 0
            ;;
        0)
            echo "✅ [GPU $GPU_ID] Batch $batch_num done. Sleeping ${SLEEP_BETWEEN_BATCHES}s..."
            error_streak=0
            sleep $SLEEP_BETWEEN_BATCHES
            ;;
        *)
            echo "⚠️  [GPU $GPU_ID] Batch $batch_num exited with code $exit_code."
            error_streak=$((error_streak + 1))
            if [ $error_streak -ge $MAX_ERRORS ]; then
                echo "❌ [GPU $GPU_ID] $MAX_ERRORS consecutive errors. Stopping."
                exit 1
            fi
            echo "   Retrying after ${SLEEP_BETWEEN_BATCHES}s (error streak: $error_streak/$MAX_ERRORS)..."
            sleep $SLEEP_BETWEEN_BATCHES
            ;;
    esac
done
