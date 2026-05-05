#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_all_batches.sh
#
# Repeatedly runs main_CHI3D.py (BATCH_SIZE files per run) until all files
# in the dataset are processed.
#
# Exit-code contract with main_CHI3D.py:
#   99  → all files processed, nothing left to do  → shell runner stops
#   0   → batch completed normally, more files remain → continue looping
#   1+  → unexpected error                          → stop after MAX_ERRORS
#
# Usage:
#   chmod +x scripts/run_all_batches.sh
#   ./scripts/run_all_batches.sh                         # prints to stdout
#   ./scripts/run_all_batches.sh 2>&1 | tee run.log      # also saves a log
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"   # one level up from scripts/

# Always run from the project root so utils_python is importable
cd "$PROJECT_ROOT"

# ── Lockfile: prevent two instances running simultaneously ────────────────────
LOCKFILE="/tmp/fastreg_batch_runner.lock"
if [ -e "$LOCKFILE" ] && kill -0 "$(cat $LOCKFILE)" 2>/dev/null; then
    echo "ERROR: Another instance is already running (PID $(cat $LOCKFILE)). Aborting."
    exit 1
fi
echo $$ > "$LOCKFILE"
trap "rm -f $LOCKFILE" EXIT   # remove lock on exit (clean or crash)
# ─────────────────────────────────────────────────────────────────────────────

CONDA_ENV="FastReg"
CONDA_BIN="/opt/anaconda3/bin/conda"
PYTHON_CMD="$CONDA_BIN run --no-capture-output -n $CONDA_ENV python -m scripts.main_CHI3D"

# ── Tuneable ──────────────────────────────────────────────────────────────────
SLEEP_BETWEEN_BATCHES=5   # seconds between batches (GPU cooldown)
MAX_ERRORS=5              # stop if this many consecutive batches return non-0/99
# ─────────────────────────────────────────────────────────────────────────────

echo "============================================================"
echo "  FastReg – Automatic Batch Runner"
echo "  Command : $PYTHON_CMD"
echo "  Started : $(date)"
echo "============================================================"

batch_num=0
error_streak=0
total_start=$(date +%s)

while true; do
    batch_num=$((batch_num + 1))
    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "  Batch $batch_num  |  $(date)"
    echo "────────────────────────────────────────────────────────────"

    $PYTHON_CMD
    exit_code=$?

    case $exit_code in
        99)
            # ── All done ─────────────────────────────────────────────────
            echo ""
            echo "============================================================"
            echo "🎉 ALL FILES PROCESSED!"
            total_end=$(date +%s)
            elapsed=$(( (total_end - total_start) / 60 ))
            echo "   Total batches : $batch_num"
            echo "   Total time    : ~${elapsed} minutes"
            echo "   Finished      : $(date)"
            echo "============================================================"
            exit 0
            ;;
        0)
            # ── Batch done, more files remain ────────────────────────────
            echo "✅ Batch $batch_num done. Sleeping ${SLEEP_BETWEEN_BATCHES}s for GPU cooldown..."
            error_streak=0
            sleep $SLEEP_BETWEEN_BATCHES
            ;;
        *)
            # ── Unexpected error ─────────────────────────────────────────
            echo "⚠️  Batch $batch_num exited with unexpected code $exit_code."
            error_streak=$((error_streak + 1))
            if [ $error_streak -ge $MAX_ERRORS ]; then
                echo "❌ $MAX_ERRORS consecutive error exits. Stopping."
                exit 1
            fi
            echo "   Retrying after ${SLEEP_BETWEEN_BATCHES}s (error streak: $error_streak/$MAX_ERRORS)..."
            sleep $SLEEP_BETWEEN_BATCHES
            ;;
    esac
done
