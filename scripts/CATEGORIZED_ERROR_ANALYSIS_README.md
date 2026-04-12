# Categorized Error Analysis Script

## Overview
This script processes error analysis data from all jobs in your job list and categorizes them into 4 categories:
1. Male, A-pose
2. Male, Sit-pose
3. Female, A-pose
4. Female, Sit-pose

## How It Works

### Gender Detection
- **Male**: Person ID starts with `1` (e.g., 101, 112, 120)
- **Female**: Person ID starts with `0` (e.g., 058, 026, 029)

### Pose Detection
- **Sit-pose**: Pose ID starts with `03` (e.g., 03, 03_x2)
- **A-pose**: Any other pose ID (e.g., 01, 02, 01_x2, 02_x2)

### Examples of Categorization
- `101,03` → Male, Sit-pose
- `101,01_x2` → Male, A-pose
- `058,03` → Female, Sit-pose
- `026,02_x2` → Female, A-pose

## Output Structure

The script creates the following structure in `./results/categorized_error_analysis/`:

```
categorized_error_analysis/
├── male_A-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
├── male_sit-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
├── female_A-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
├── female_sit-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
├── manuscript_table.txt
└── category_summary_statistics.csv
```

## Output Files

### Per-Category Files
1. **job_list_sorted_by_error.txt**
   - Lists all jobs in the category sorted by maximum error (descending)
   - Can be used for further analysis or visualization

2. **error_analysis_report.csv**
   - Detailed error statistics for each job in the category
   - Columns: job_key, mean_error, std_error, median_error, max_error, min_error, p95_error

### Summary Files
1. **manuscript_table.txt**
   - Summary statistics for each category
   - Ready to copy into your manuscript
   - Format matches your required table:
     ```
     Class                 Samples    Mean       Std        Median     Max        95%ile
     male, A-pose          29         9.05       4.14       8.58       41.18      16.33
     male, sit-pose        29         8.76       4.05       8.30       63.21      15.74
     female, A-pose        28         10.11      4.75       9.56       59.54      18.15
     female, sit-pose      26         9.31       4.32       8.78       61.06      16.88
     ```

2. **category_summary_statistics.csv**
   - Same statistics in CSV format for easy import into spreadsheets

## Statistics Computed

For each category, the script computes:
- **Mean**: Average of all vertex errors
- **Std**: Standard deviation of all vertex errors
- **Median**: Median of all vertex errors
- **Max**: Maximum error across all vertices
- **95%ile**: 95th percentile of all vertex errors
- **Min**: Minimum error across all vertices
- **Samples**: Number of jobs in the category

## Usage

Run the script from the FastReg project root:

```bash
cd /home/vchaurasia/projects/FastReg
python scripts/categorized_error_analysis.py
```

The script will:
1. Read jobs from `./scripts/job_list.txt`
2. Load error data for each job
3. Categorize jobs by gender and pose
4. Generate reports and statistics for each category
5. Produce a manuscript-ready summary table

## Notes

- The script ignores the `_x2` suffix in pose IDs (e.g., `01_x2` is treated as `01`)
- Jobs that fail to load will be reported but won't stop the analysis
- Error statistics are computed from all vertex errors in each category (not averages of job means)
- Errors are loaded from `config.v2v_error_path_original` (original frame errors)
