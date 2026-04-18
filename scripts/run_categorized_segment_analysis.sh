#!/bin/bash

# Categorized Segment Error Analysis Launcher
# Generates per-segment error tables for each of the 4 categories

cd /home/vchaurasia/projects/FastReg

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate FastReg

echo "=================================="
echo "Categorized Segment Error Analysis"
echo "=================================="
echo ""

python scripts/categorized_segment_analysis.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Analysis completed successfully!"
    echo ""
    echo "Output files in results/categorized_segment_analysis/:"
    echo "  - CATEGORIZED_SEGMENT_ANALYSIS.md"
    echo "  - male_A-pose_segment_errors.csv"
    echo "  - female_A-pose_segment_errors.csv"
    echo "  - male_sit-pose_segment_errors.csv"
    echo "  - female_sit-pose_segment_errors.csv"
    echo "  - category_segment_summary.csv"
    echo ""
else
    echo "✗ Analysis failed!"
    exit 1
fi
