# Categorized Error Analysis - Complete Implementation

## 🎯 What This Does

This is a complete error analysis pipeline that:

1. ✅ Reads all 184 jobs from `job_list.txt`
2. ✅ Automatically categorizes each job by:
   - **Gender**: Male (person_id[0]='1') or Female (person_id[0]='0')
   - **Pose**: A-pose (default) or Sit-pose (pose_id starts with '03')
3. ✅ Computes error statistics per job and per category
4. ✅ Generates organized reports for each category
5. ✅ **Creates a manuscript-ready table** with summary statistics

## 📦 Files Created

| File | Location | Purpose |
|------|----------|---------|
| `categorized_error_analysis.py` | `scripts/` | Main analysis script |
| `run_categorized_analysis.sh` | `scripts/` | Quick-start bash script |
| `CATEGORIZED_ERROR_ANALYSIS_README.md` | `scripts/` | Detailed documentation |
| `CATEGORIZED_ANALYSIS_SUMMARY.md` | Root | Implementation summary |
| `EXAMPLE_OUTPUT_GUIDE.md` | Root | Output examples & guide |

## 🚀 How to Run

### Option 1: Run Python Script Directly
```bash
cd /home/vchaurasia/projects/FastReg
python scripts/categorized_error_analysis.py
```

### Option 2: Use Bash Quick-Start
```bash
cd /home/vchaurasia/projects/FastReg
bash scripts/run_categorized_analysis.sh
```

## 📊 What You'll Get

### Directory Structure
```
results/categorized_error_analysis/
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
├── manuscript_table.txt          ⭐ COPY THIS TO YOUR PAPER
└── category_summary_statistics.csv
```

### Sample Manuscript Table Output
```
Class                 Samples    Mean       Std        Median     Max        95%ile
male, A-pose          29         9.05       4.14       8.58       41.18      16.33
male, sit-pose        29         8.76       4.05       8.30       63.21      15.74
female, A-pose        28         10.11      4.75       9.56       59.54      18.15
female, sit-pose      26         9.31       4.32       8.78       61.06      16.88
```

## 🔍 Categorization Logic

### Gender Detection
```
Person ID First Digit → Gender
0, 2, 4, 6, 8        → Female
1, 3, 5, 7, 9        → Male
```

Examples:
- 058 → Female ✓
- 101 → Male ✓
- 046 → Female ✓

### Pose Detection
```
Pose ID First Two Characters → Pose Type
03 or 03_x2                  → Sit-pose
01, 02, 01_x2, 02_x2        → A-pose
```

Examples:
- 058,03 → Sit-pose ✓
- 101,01_x2 → A-pose ✓
- 046,02_x2 → A-pose ✓

### Complete Mapping Examples
| Job Key | Gender | Pose | Category |
|---------|--------|------|----------|
| 058,03 | Female | Sit-pose | female, sit-pose |
| 058,01 | Female | A-pose | female, A-pose |
| 101,03 | Male | Sit-pose | male, sit-pose |
| 101,01_x2 | Male | A-pose | male, A-pose |
| 147,02_x2 | Female | A-pose | female, A-pose |

## 📈 Statistics Explained

### Per-Job Statistics (in CSV)
- **mean_error**: Average registration error
- **std_error**: Variation in errors
- **median_error**: Middle value (robust estimate)
- **max_error**: Worst single error
- **min_error**: Best single error
- **p95_error**: 95th percentile (99% confidence bound)

### Category Statistics (manuscript table)
- **Samples**: Number of jobs in category
- **Mean**: Average error across all vertices in category
- **Std**: Standard deviation of all category errors
- **Median**: Median of all category errors
- **Max**: Highest error in entire category
- **95%ile**: 95th percentile threshold

## 🎓 Key Features

### Automatic Gender Detection
✅ Based on person_id first digit
✅ Handles all naming conventions

### Automatic Pose Detection
✅ Recognizes pose_id "03" as sit-pose
✅ Ignores "_x2" suffix automatically
✅ All other poses treated as A-pose

### Robust Statistics
✅ Computes from ALL vertex errors (not per-job averages)
✅ Includes median and percentile for robustness
✅ Provides both sample and population statistics

### Well-Organized Output
✅ Separate folder per category
✅ Manuscript-ready table
✅ Detailed CSV for further analysis
✅ Sorted job lists for investigation

## 💡 Tips

1. **For your manuscript**: Use `manuscript_table.txt`
2. **For detailed analysis**: Check per-category CSV files
3. **For outlier investigation**: Use sorted job lists
4. **For statistics**: Both mean and median are valuable

## ⚡ Performance

- Processing ~184 jobs takes ~5-10 minutes
- Depends on system I/O speed
- Results are automatically saved

## 🐛 Troubleshooting

If the script fails:
1. Check that `job_list.txt` exists in `scripts/`
2. Verify all job data files are accessible
3. Check error messages in console output
4. Missing jobs will be reported but won't stop the analysis

## 📚 Documentation

- **Detailed guide**: `scripts/CATEGORIZED_ERROR_ANALYSIS_README.md`
- **Output examples**: `EXAMPLE_OUTPUT_GUIDE.md`
- **Implementation notes**: `CATEGORIZED_ANALYSIS_SUMMARY.md`

## ✅ Checklist

Before running:
- [ ] You're in the FastReg project root directory
- [ ] `job_list.txt` exists in `scripts/`
- [ ] All job data is accessible
- [ ] Python dependencies are installed

After running:
- [ ] Check `results/categorized_error_analysis/manuscript_table.txt`
- [ ] Verify category folders are created
- [ ] Review summary statistics
- [ ] Copy manuscript table to your paper!

---

**Ready to run?** Just execute:
```bash
cd /home/vchaurasia/projects/FastReg
python scripts/categorized_error_analysis.py
```
