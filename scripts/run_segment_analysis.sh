#!/bin/bash

# Segment Error Analysis Launcher
# Performs per-segment registration error analysis across all jobs

cd /home/vchaurasia/projects/FastReg

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate FastReg

echo "=================================="
echo "Segment Error Analysis"
echo "=================================="
echo ""

python scripts/segment_error_analysis.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Analysis completed successfully!"
    echo ""
    echo "Output files:"
    echo "  - results/segment_error_analysis/segment_accuracy_table.tex"
    echo "  - results/segment_error_analysis/segment_accuracy_table.txt"
    echo "  - results/segment_error_analysis/segment_statistics.csv"
    echo "  - results/segment_error_analysis/per_job_segment_statistics.csv"
    echo ""
else
    echo "✗ Analysis failed!"
    exit 1
fi
