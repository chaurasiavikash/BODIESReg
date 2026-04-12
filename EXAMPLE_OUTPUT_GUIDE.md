# Categorized Error Analysis - Example Output Guide

## What You'll Get

After running the script, you'll have organized error analysis reports categorized by gender and pose type.

## Output Directory Structure

```
./results/categorized_error_analysis/
├── male_A-pose/
│   ├── job_list_sorted_by_error.txt
│   │   # Lists all male A-pose jobs sorted by max error
│   │   # Example:
│   │   #   120,03  <- This will be in male_sit-pose, not here
│   │   #   101,03
│   │   #   ...
│   └── error_analysis_report.csv
│       # Detailed statistics for each job
│       # Columns: job_key, mean_error, std_error, median_error, max_error, min_error, p95_error
│
├── male_sit-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
│
├── female_A-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
│
├── female_sit-pose/
│   ├── job_list_sorted_by_error.txt
│   └── error_analysis_report.csv
│
├── manuscript_table.txt                 ⭐ READY FOR YOUR PAPER
│   # Example content:
│   # Class                 Samples    Mean       Std        Median     Max        95%ile
│   # male, A-pose          29         9.05       4.14       8.58       41.18      16.33
│   # male, sit-pose        29         8.76       4.05       8.30       63.21      15.74
│   # female, A-pose        28         10.11      4.75       9.56       59.54      18.15
│   # female, sit-pose      26         9.31       4.32       8.78       61.06      16.88
│
└── category_summary_statistics.csv      # Same data in CSV format
    # For importing into Excel/spreadsheet applications
```

## Understanding the Statistics

### Per-Job Statistics (in CSV files)
- **mean_error**: Average error across all vertices in that job
- **std_error**: Standard deviation of errors in that job
- **median_error**: Median error value
- **max_error**: Maximum error in that job (outliers)
- **min_error**: Minimum error in that job
- **p95_error**: 95th percentile of errors (robust upper bound)

Example row from error_analysis_report.csv:
```
job_key,mean_error,std_error,median_error,max_error,min_error,p95_error
101,03,8.67,10.58,7.42,163.13,0.0,31.45
```

### Category-Level Statistics (manuscript table)
These are computed from **ALL vertex errors** in the category:

- **Samples**: Number of jobs in the category
- **Mean**: Average of all vertex errors across all jobs
- **Std**: Standard deviation of all vertex errors
- **Median**: Median error across all vertices
- **Max**: Highest single vertex error in any job
- **95%ile**: 95th percentile (useful for excluding extreme outliers)

## Example Manuscript Table

```
Class                 Samples    Mean       Std        Median     Max        95%ile
─────────────────────────────────────────────────────────────────────────────────────
male, A-pose          29         9.05       4.14       8.58       41.18      16.33
male, sit-pose        29         8.76       4.05       8.30       63.21      15.74
female, A-pose        28         10.11      4.75       9.56       59.54      18.15
female, sit-pose      26         9.31       4.32       8.78       61.06      16.88
```

### Interpretation
- **Mean**: Average registration error per vertex (in mm)
- **Std**: Typical variation in error
- **Median**: Middle value (less affected by outliers than mean)
- **Max**: Worst-case error in the category
- **95%ile**: 95% of vertices have error below this value

## How Categorization Works

### Gender Detection
```python
person_id[0] == '0'  →  Female
person_id[0] == '1'  →  Male

Examples:
  058 → Female (starts with 0)
  101 → Male   (starts with 1)
  046 → Female (starts with 0)
  147 → Female (starts with 1) <- NO! This should be 1, so Male
```

### Pose Detection
```python
pose_id[:2] == '03'  →  Sit-pose
pose_id[:2] != '03'  →  A-pose

Examples:
  01      →  A-pose
  02      →  A-pose
  03      →  Sit-pose
  01_x2   →  A-pose   (ignores _x2 suffix)
  02_x2   →  A-pose   (ignores _x2 suffix)
  03_x2   →  Sit-pose (ignores _x2 suffix)
```

### Complete Examples
```
Job Key     Person Gender  Pose Code  Pose Type   Final Category
─────────────────────────────────────────────────────────────────
058,01      058    Female  01         A-pose      female, A-pose
058,03      058    Female  03         Sit-pose    female, sit-pose
101,01_x2   101    Male    01         A-pose      male, A-pose
101,03      101    Male    03         Sit-pose    male, sit-pose
046,02_x2   046    Female  02         A-pose      female, A-pose
120,03      120    Male    03         Sit-pose    male, sit-pose
```

## Example: Viewing Results

### View manuscript table in terminal
```bash
cat ./results/categorized_error_analysis/manuscript_table.txt
```

### View top 10 worst jobs for male A-pose category
```bash
head -10 ./results/categorized_error_analysis/male_A-pose/job_list_sorted_by_error.txt
```

### View detailed statistics for male A-pose jobs
```bash
cat ./results/categorized_error_analysis/male_A-pose/error_analysis_report.csv | head -20
```

## Tips for Your Paper

1. **Use the manuscript_table.txt** - It's already formatted for your paper
2. **Report category sizes** - Include sample counts (29, 29, 28, 26)
3. **Use median/95%ile** - More robust than mean for reporting registration quality
4. **Save the CSV** - Reviewers may ask for detailed statistics
5. **Note outliers** - Max errors show worst-case scenarios

## Expected Sample Distribution

Based on your job_list_sorted_by_error.txt:
- **Male subjects**: Person IDs 101-159 (odd hundreds)
- **Female subjects**: Person IDs 001-099 (even/zero hundreds)
- **A-pose**: Pose IDs 01, 02, etc.
- **Sit-pose**: Pose ID 03

Expected rough distribution:
- ~29 male A-pose jobs
- ~29 male sit-pose jobs
- ~28 female A-pose jobs
- ~26 female sit-pose jobs
- **Total**: ~112 unique jobs (some with _x2 variants)
