#!/bin/bash
# Quick start script for categorized error analysis

echo "========================================================================"
echo "Categorized Error Analysis - Quick Start"
echo "========================================================================"
echo ""
echo "This script will analyze error data for all 184 jobs and categorize"
echo "them into 4 groups based on gender and pose type."
echo ""
echo "Categories:"
echo "  1. Male, A-pose"
echo "  2. Male, Sit-pose"
echo "  3. Female, A-pose"
echo "  4. Female, Sit-pose"
echo ""
echo "========================================================================"
echo ""

# Check if job_list.txt exists
if [ ! -f "./scripts/job_list.txt" ]; then
    echo "ERROR: ./scripts/job_list.txt not found!"
    echo "Please ensure you're in the FastReg project root directory."
    exit 1
fi

echo "Prerequisites check:"
echo "  ✓ Found job_list.txt"

# Count jobs
job_count=$(wc -l < ./scripts/job_list.txt)
echo "  ✓ Found $job_count jobs to process"
echo ""

echo "Starting analysis..."
echo "This may take a few minutes depending on system performance."
echo ""

# Run the main analysis script
cd /home/vchaurasia/projects/FastReg
python scripts/categorized_error_analysis.py

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "✓ Analysis completed successfully!"
    echo "========================================================================"
    echo ""
    echo "Output files created in: ./results/categorized_error_analysis/"
    echo ""
    echo "Key files:"
    echo "  1. manuscript_table.txt"
    echo "     - Copy this into your paper!"
    echo ""
    echo "  2. category_summary_statistics.csv"
    echo "     - Import into Excel/spreadsheet tools"
    echo ""
    echo "  3. Per-category folders with detailed reports:"
    echo "     - male_A-pose/"
    echo "     - male_sit-pose/"
    echo "     - female_A-pose/"
    echo "     - female_sit-pose/"
    echo ""
    echo "Each category folder contains:"
    echo "  - job_list_sorted_by_error.txt (for further analysis)"
    echo "  - error_analysis_report.csv (detailed per-job statistics)"
    echo ""
    echo "View the manuscript table:"
    echo "  cat ./results/categorized_error_analysis/manuscript_table.txt"
    echo ""
else
    echo ""
    echo "ERROR: Analysis failed!"
    echo "Check the error messages above for details."
    exit 1
fi
