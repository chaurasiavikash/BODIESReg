# Categorized Error Analysis - Implementation Summary

## Files Created

### 1. Main Script
- **`categorized_error_analysis.py`** - Complete error analysis pipeline

### 2. Documentation
- **`CATEGORIZED_ERROR_ANALYSIS_README.md`** - Detailed usage guide

## Key Features

### Automatic Categorization
The script automatically categorizes all 184 jobs into 4 categories based on:

```
Gender Detection:
  - Male: person_id[0] == '1'
  - Female: person_id[0] == '0'

Pose Detection:
  - Sit-pose: pose_id[:2] == '03'
  - A-pose: All others
```

### Per-Category Organization
For each category, the script generates:
1. **job_list_sorted_by_error.txt** - Jobs sorted by maximum error
2. **error_analysis_report.csv** - Detailed statistics per job

### Summary Statistics (for Manuscript)
Overall statistics computed from **all vertex errors** in each category:
- Mean error
- Standard deviation
- Median error
- Maximum error
- 95th percentile error
- Sample count

### Output Structure
```
results/categorized_error_analysis/
├── male_A-pose/
├── male_sit-pose/
├── female_A-pose/
├── female_sit-pose/
├── manuscript_table.txt          ← Ready for your paper
└── category_summary_statistics.csv
```

## How It Works

### Step 1: Load Jobs
Reads `./scripts/job_list.txt` and processes each job

### Step 2: Categorize
- Extracts person_id and pose_id
- Determines gender and pose type
- Assigns to appropriate category

### Step 3: Compute Statistics
- Loads error data from `config.v2v_error_path_original`
- Computes per-job statistics (mean, std, median, max, min, 95%ile)
- Aggregates all vertex errors for category-level statistics

### Step 4: Generate Reports
- Creates category folders
- Saves sorted job lists
- Exports detailed CSV reports
- Generates manuscript table

## Example Output (Manuscript Table)

```
Class                 Samples    Mean       Std        Median     Max        95%ile
male, A-pose          29         9.05       4.14       8.58       41.18      16.33
male, sit-pose        29         8.76       4.05       8.30       63.21      15.74
female, A-pose        28         10.11      4.75       9.56       59.54      18.15
female, sit-pose      26         9.31       4.32       8.78       61.06      16.88
```

## Usage

```bash
cd /home/vchaurasia/projects/FastReg
python scripts/categorized_error_analysis.py
```

## Integration with Existing Code

The script uses the same infrastructure as your existing tools:
- `setup_paths()` - For path configuration
- `Config` class - For file paths and parameters
- `utils_main` - For utility functions

This ensures compatibility with your existing data structure and configuration.

## Notes

- The `_x2` suffix in pose IDs is ignored (e.g., `01_x2` → `01`)
- Error statistics are computed from **all vertex errors** in each category (not averaged per-job)
- Failed job loads are reported but don't halt the analysis
- All output files are saved in organized folder structure for easy access
