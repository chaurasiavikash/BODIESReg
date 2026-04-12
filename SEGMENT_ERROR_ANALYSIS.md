# Segment Error Analysis by Anatomical Region

## Overview

The `segment_error_analysis.py` script performs detailed per-segment registration accuracy analysis across all cases. It analyzes all registered body meshes and computes error statistics for 24 anatomical regions, comparing them against clinical and apparel industry tolerances. The analysis produces publication-ready LaTeX tables and comprehensive CSV files for downstream analysis.

## Quick Start

```bash
cd /home/vchaurasia/projects/FastReg
bash scripts/run_segment_analysis.sh
```

Or run directly:
```bash
source $(conda info --base)/etc/profile.d/conda.sh
conda activate FastReg
python scripts/segment_error_analysis.py
```

## What It Does

1. **Processes all jobs** from `scripts/job_list.txt` sequentially
2. **Loads segmentation data** from `config.template_segmentation` (SMPL template segmentation JSON)
3. **Extracts per-segment errors** by mapping vertex errors to anatomical regions using segmentation indices
4. **Aggregates errors** across all jobs and vertices for each segment
5. **Computes statistics** for each anatomical region:
   - Mean ± Standard Deviation
   - Median, Min, Max
   - 95th percentile
   - Total vertex count analyzed
   - Clinical tolerance compliance
   
6. **Generates output files**:
   - **segment_accuracy_table.tex**: Publication-ready LaTeX table with color-coded rows
   - **segment_accuracy_table.txt**: Plain-text formatted table for easy viewing
   - **segment_statistics.csv**: Detailed statistics for each anatomical region
   - **per_job_segment_statistics.csv**: Per-job per-segment breakdown for detailed analysis

## How It Works

### Data Flow

```
job_list.txt
    ↓
For each job (person_id, pose_id):
    ├─ Load v2v_error_original.txt (vertex-to-vertex errors)
    ├─ Load template_segmentation.json (segment → vertex indices mapping)
    └─ For each segment in segmentation:
        ├─ Extract vertex indices for that segment
        ├─ Get errors for those vertices
        └─ Accumulate in segment_errors[segment_id]
    ↓
Aggregate all vertex errors per segment
    ↓
Compute statistics (mean, std, median, max, min, p95)
    ↓
Generate tables and CSV files
```

### Segmentation Mapping

The segmentation JSON file uses camelCase names that are automatically mapped to numeric IDs:

```python
SEGMENT_NAME_MAP = {
    "head": 1,
    "neck": 2,
    "leftShoulder": 3,
    "rightShoulder": 4,
    ... (24 segments total)
}
```

### Tolerance Assessment

Each anatomical region has clinical and apparel industry tolerances:

- **Clinical Tolerance**: Maximum acceptable error for clinical applications (strictest requirement)
- **Apparel Tolerance**: Maximum acceptable error for apparel fitting
- **Status**: ✓ if mean error ≤ clinical tolerance, ✗ otherwise

## Anatomical Regions (24 segments)

| ID | Region | Clinical Tol. | Apparel Tol. | Primary Applications |
|----|--------|:-------------:|:------------:|----------------------|
| 1 | Head | <2 mm | <4 mm | Craniofacial surgery, orthodontics |
| 2 | Neck | <2 mm | <4 mm | Postural analysis, ergonomics |
| 3 | Left Shoulder | <5 mm | <10 mm | Gait analysis, biomechanics |
| 4 | Right Shoulder | <5 mm | <10 mm | Gait analysis, biomechanics |
| 5 | Left Arm | <5 mm | <10 mm | Gait analysis, biomechanics |
| 6 | Right Arm | <5 mm | <10 mm | Gait analysis, biomechanics |
| 7 | Left Forearm | <5 mm | <10 mm | Gait analysis, biomechanics |
| 8 | Right Forearm | <5 mm | <10 mm | Gait analysis, biomechanics |
| 9 | Left Hand | <3 mm | <5 mm | Prosthetics, orthotics |
| 10 | Right Hand | <3 mm | <5 mm | Prosthetics, orthotics |
| 11 | Left Hand Index | <3 mm | <5 mm | Prosthetics, orthotics |
| 12 | Right Hand Index | <3 mm | <5 mm | Prosthetics, orthotics |
| 13 | Spine | <5 mm | <10 mm | Postural analysis, orthopedics |
| 14 | Spine 1 | <5 mm | <10 mm | Postural analysis, orthopedics |
| 15 | Spine 2 | <5 mm | <10 mm | Postural analysis, orthopedics |
| 16 | Hips | <5 mm | <10 mm | Body composition, orthopedics |
| 17 | Left Upper Leg | <5 mm | <10 mm | Gait analysis, biomechanics |
| 18 | Right Upper Leg | <5 mm | <10 mm | Gait analysis, biomechanics |
| 19 | Left Leg | <5 mm | <10 mm | Gait analysis, biomechanics |
| 20 | Right Leg | <5 mm | <10 mm | Gait analysis, biomechanics |
| 21 | Left Foot | <3 mm | <5 mm | Footwear design, orthotics |
| 22 | Right Foot | <3 mm | <5 mm | Footwear design, orthotics |
| 23 | Left Toe Base | <3 mm | <5 mm | Footwear design, orthotics |
| 24 | Right Toe Base | <3 mm | <5 mm | Footwear design, orthotics |

## Output Files

All outputs are saved to `results/segment_error_analysis/`:

### 1. segment_accuracy_table.tex
Publication-ready LaTeX table with:
- **24 rows**: One per anatomical region
- **6 columns**: Region name, Error (Mean ± SD), Clinical tolerance, Apparel tolerance, Applications, Status
- **Color coding**: Rows are color-graded from green (good) to red (poor) based on error-to-tolerance ratio
- **Ready for publication**: Copy directly into your manuscript

Example row:
```latex
\rowcolor{green!20} Right Forearm & 5.3 $\pm$ 3.4 & <5 & <10 & Gait analysis, biomechanics & ✗ \\
```

### 2. segment_accuracy_table.txt
Plain-text formatted table (120 characters wide) for:
- Quick viewing without LaTeX
- Easy copy-paste into reports
- Reference and documentation

### 3. segment_statistics.csv
Detailed statistics for each anatomical region with columns:
- `segment_id`: Numeric ID (1-24)
- `region_name`: Anatomical region name
- `samples`: Total number of vertices analyzed across all jobs
- `mean`: Average registration error (mm)
- `std`: Standard deviation (mm)
- `median`: Median error (mm)
- `min`, `max`: Minimum and maximum errors
- `p95`: 95th percentile error (mm)
- `clinical_tolerance`, `apparel_tolerance`: Reference tolerances (mm)
- `applications`: Primary use cases for this region
- `meets_clinical`: "Yes" or "No" - whether mean error ≤ clinical tolerance

### 4. per_job_segment_statistics.csv
Per-job per-segment breakdown with columns:
- `job_key`: Job identifier (person_id,pose_id)
- `segment_id`: Segment ID
- `region_name`: Region name
- `mean_error`, `std_error`, `median_error`, `max_error`, `min_error`: Per-job statistics

This file is useful for:
- Identifying which jobs have problematic regions
- Gender/pose-based analysis (combine with job metadata)
- Detailed error distribution studies

## Usage Examples

### View the Results

```bash
# View as plain text
cat results/segment_error_analysis/segment_accuracy_table.txt

# View detailed statistics
head -30 results/segment_error_analysis/segment_statistics.csv

# View per-job analysis
head results/segment_error_analysis/per_job_segment_statistics.csv
```

### Use in Python

```python
import pandas as pd

# Load segment statistics
df = pd.read_csv('results/segment_error_analysis/segment_statistics.csv')

# Find regions that exceed clinical tolerance
problem_regions = df[df['meets_clinical'] == 'No']
print(problem_regions[['region_name', 'mean', 'clinical_tolerance']])

# Calculate percentage of regions meeting tolerance
pass_rate = (df['meets_clinical'] == 'Yes').sum() / len(df) * 100
print(f"Regions meeting clinical tolerance: {pass_rate:.1f}%")

# Find worst and best performing regions
print("\nBest performing regions:")
print(df.nsmallest(5, 'mean')[['region_name', 'mean']])

print("\nWorst performing regions:")
print(df.nlargest(5, 'mean')[['region_name', 'mean']])

# Filter for specific applications
gait_regions = df[df['applications'].str.contains('Gait')]
print(f"\nGait analysis regions (n={len(gait_regions)}):")
print(f"  Mean error: {gait_regions['mean'].mean():.2f}±{gait_regions['mean'].std():.2f} mm")
```

### Use in LaTeX

```latex
% In your manuscript preamble
\usepackage{xcolor}
\usepackage{booktabs}

% In your document
\documentclass{article}
\usepackage{xcolor}
\usepackage{booktabs}

\begin{document}

% Option 1: Include the generated file directly
\input{results/segment_error_analysis/segment_accuracy_table.tex}

% Option 2: Copy the table content into your document

\end{document}
```

## Customization

### Modify Segment Names or Tolerances

Edit the top of `segment_error_analysis.py`:

```python
SEGMENT_NAME_MAP = {
    "head": 1,
    "neck": 2,
    # ... modify as needed
}

TOLERANCES = {
    1: {"clinical": 2, "apparel": 4, "applications": "..."},
    # ... modify as needed
}
```

### Change Color Coding

The `get_color_code()` function determines LaTeX color based on error-to-tolerance ratio:

```python
def get_color_code(mean_error, clinical_tolerance):
    ratio = mean_error / clinical_tolerance
    if ratio <= 2.0:
        return "green!20"
    elif ratio <= 2.5:
        return "green!25"
    # ... modify thresholds as needed
```

## Performance Notes

- **Memory**: Loads all vertex errors for all jobs into memory (~500MB for typical dataset)
- **Processing**: ~5-10 minutes for 100+ jobs depending on mesh density
- **Output size**: CSV files ~1-2 MB

For very large datasets, consider:
- Processing jobs in batches
- Using only high-error regions
- Downsampling vertex errors
