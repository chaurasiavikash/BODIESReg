#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_dual_gpu.sh
#
# Launches two independent FastReg batch runners in parallel, one per GPU.
# Each runner has its own file list, processed-files log, and lockfile —
# so no file is ever processed twice.
#
# Step 1 – splits the master file list into two non-overlapping halves
#           (safe to re-run; skips re-split if lists already exist)
# Step 2 – starts GPU 0 and GPU 1 runners in the background
# Step 3 – waits for both to finish and reports overall result
#
# Usage:
#   chmod +x scripts/run_dual_gpu.sh
#   ./scripts/run_dual_gpu.sh                        # output to terminal
#   ./scripts/run_dual_gpu.sh 2>&1 | tee dual_run.log
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CONDA_ENV="FastReg"
CONDA_BIN="/opt/anaconda3/bin/conda"

echo "============================================================"
echo "  FastReg – Dual-GPU Launcher"
echo "  Started : $(date)"
echo "============================================================"

# ── Step 1: Split the file list (idempotent — safe to re-run) ─────────────────
echo ""
echo "── Step 1: Splitting file list ──────────────────────────────"
$CONDA_BIN run --no-capture-output -n $CONDA_ENV python -m scripts.split_file_list
split_exit=$?
if [ $split_exit -ne 0 ]; then
    echo "❌ File list split failed (exit $split_exit). Aborting."
    exit 1
fi
echo "✅ Split done."

# ── Step 2: Launch both GPU runners in the background ────────────────────────
echo ""
echo "── Step 2: Launching runners ────────────────────────────────"

LOG_GPU0="gpu0_run.log"
LOG_GPU1="gpu1_run.log"

bash "$SCRIPT_DIR/run_all_batches_gpu.sh" 0 2>&1 | tee "$LOG_GPU0" &
PID_GPU0=$!
echo "  GPU 0 runner started (PID $PID_GPU0) → log: $LOG_GPU0"

bash "$SCRIPT_DIR/run_all_batches_gpu.sh" 1 2>&1 | tee "$LOG_GPU1" &
PID_GPU1=$!
echo "  GPU 1 runner started (PID $PID_GPU1) → log: $LOG_GPU1"

echo ""
echo "  Both runners are live. Waiting for completion..."
echo "  (You can monitor progress with:)"
echo "    tail -f $LOG_GPU0"
echo "    tail -f $LOG_GPU1"
echo "────────────────────────────────────────────────────────────"

# ── Step 3: Wait and report ───────────────────────────────────────────────────
wait $PID_GPU0
EXIT_GPU0=$?

wait $PID_GPU1
EXIT_GPU1=$?

echo ""
echo "============================================================"
echo "  FastReg – Dual-GPU Run Complete"
echo "  Finished : $(date)"
echo "  GPU 0 exit code : $EXIT_GPU0"
echo "  GPU 1 exit code : $EXIT_GPU1"

if [ $EXIT_GPU0 -eq 0 ] && [ $EXIT_GPU1 -eq 0 ]; then
    echo "  Result  : 🎉 BOTH GPUs finished successfully"
    exit 0
else
    echo "  Result  : ⚠️  One or both runners exited with an error"
    exit 1
fi
echo "============================================================"
