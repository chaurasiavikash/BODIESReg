#!/bin/bash

# Body Fat vs Error Analysis Pipeline
# This script runs the complete analysis in order

set -e  # Exit on error

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS_DIR="$PROJECT_ROOT/scripts"

echo "================================================================================"
echo "BODY FAT vs REGISTRATION ERROR ANALYSIS PIPELINE"
echo "================================================================================"

# Activate conda environment if needed
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)"
    # Activate your environment if it exists
    if conda env list | grep -q "fastreg\|base"; then
        # Try to activate fastreg, fallback to base
        if conda env list | grep -q "fastreg"; then
            conda activate fastreg 2>/dev/null || true
        fi
    fi
fi

echo ""
echo "Step 1-3: Extract body fat data, calculate errors, and merge..."
python3 "$SCRIPTS_DIR/body_fat_error_analysis.py"

echo ""
echo "Step 4: Create visualization..."
python3 "$SCRIPTS_DIR/plot_body_fat_error.py"

echo ""
echo "================================================================================"
echo "PIPELINE COMPLETE"
echo "================================================================================"
echo ""
echo "Output files:"
echo "  - results/body_fat_error_analysis/male_bodyfa.txt"
echo "  - results/body_fat_error_analysis/female_bodyfa.txt"
echo "  - results/body_fat_error_analysis/male_combined_data.csv"
echo "  - results/body_fat_error_analysis/female_combined_data.csv"
echo "  - results/body_fat_error_analysis/body_fat_vs_error.png"
echo "  - results/body_fat_error_analysis/body_fat_vs_error.pdf"
echo "  - results/body_fat_error_analysis/analysis_summary.txt"
echo ""
