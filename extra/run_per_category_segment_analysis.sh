#!/bin/bash

# Per-Category Segment Error Analysis Launcher
# Generates per-segment error statistics for each of the 4 categories

cd /home/vchaurasia/projects/FastReg

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate FastReg

echo "=================================="
echo "Per-Category Segment Error Analysis"
echo "=================================="
echo ""

python scripts/per_category_segment_analysis.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Analysis completed successfully!"
    echo ""
    echo "Output files:"
    echo "  - results/categorized_segment_analysis/SEGMENT_ANALYSIS_BY_CATEGORY.md"
    echo "  - results/categorized_segment_analysis/male_A-pose_segment_errors.csv"
    echo "  - results/categorized_segment_analysis/female_A-pose_segment_errors.csv"
    echo "  - results/categorized_segment_analysis/male_sit-pose_segment_errors.csv"
    echo "  - results/categorized_segment_analysis/female_sit-pose_segment_errors.csv"
    echo ""
else
    echo "✗ Analysis failed!"
    exit 1
fi
