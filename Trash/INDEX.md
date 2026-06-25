# 🎯 CATEGORIZED ERROR ANALYSIS - MASTER INDEX

> Complete error analysis pipeline for categorizing mesh registration errors by gender and pose type.

---

## ⚡ Quick Start (30 seconds)

```bash
cd /home/vchaurasia/projects/BODIESReg
python scripts/categorized_error_analysis.py
cat ./results/categorized_error_analysis/manuscript_table.txt
```

**Done!** Your manuscript table is ready to copy.

---

## 📚 Documentation Index

| Priority | Document | Purpose | Read Time |
|----------|----------|---------|-----------|
| 🔴 HIGH | `START_HERE.md` | Main overview & setup | 5 min |
| 🟠 MEDIUM | `QUICK_REFERENCE.md` | Cheat sheet & commands | 2 min |
| 🟡 INFO | `PIPELINE_OVERVIEW.txt` | Visual flowchart | 5 min |
| 🟢 DETAIL | `CATEGORIZED_ANALYSIS_SUMMARY.md` | Implementation | 5 min |
| 🔵 REFERENCE | `EXAMPLE_OUTPUT_GUIDE.md` | Output formats | 5 min |
| 🟣 ADVANCED | `FILE_LISTING.md` | Complete file reference | 5 min |

---

## 🎬 Getting Started

### For First-Time Users
1. Read: **START_HERE.md**
2. Run: `python scripts/categorized_error_analysis.py`
3. Check: `results/categorized_error_analysis/manuscript_table.txt`
4. Copy to your paper!

### For Experienced Users
```bash
python scripts/categorized_error_analysis.py
# Results in: results/categorized_error_analysis/
```

### For Detailed Understanding
1. Read: `PIPELINE_OVERVIEW.txt` (visual flow)
2. Skim: `EXAMPLE_OUTPUT_GUIDE.md` (outputs)
3. Reference: `CATEGORIZED_ERROR_ANALYSIS_README.md` (details)

---

## 📊 What It Does

```
Input:  job_list.txt (184 jobs)
        ↓
Process: Categorizes by gender & pose
        ↓
Output: 4 organized reports + manuscript table
```

### Categories
1. **Male, A-pose** (~29 jobs)
2. **Male, Sit-pose** (~29 jobs)
3. **Female, A-pose** (~28 jobs)
4. **Female, Sit-pose** (~26 jobs)

### Statistics
- Mean error
- Standard deviation
- Median error
- Maximum error
- 95th percentile error
- Sample count

---

## 🚀 Main Files

| File | Type | Action |
|------|------|--------|
| `scripts/categorized_error_analysis.py` | **Script** | **Run this** |
| `results/categorized_error_analysis/manuscript_table.txt` | **Output** | **Copy to paper** |
| `START_HERE.md` | **Doc** | Read first |
| `QUICK_REFERENCE.md` | **Doc** | Quick lookup |

---

## 📁 Output Structure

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
├── manuscript_table.txt          ⭐ Copy this!
└── category_summary_statistics.csv
```

---

## 📈 Manuscript Table Example

```
Class                Samples  Mean    Std     Median   Max     95%ile
─────────────────────────────────────────────────────────────────────
male, A-pose           29     9.05    4.14     8.58   41.18   16.33
male, sit-pose         29     8.76    4.05     8.30   63.21   15.74
female, A-pose         28    10.11    4.75     9.56   59.54   18.15
female, sit-pose       26     9.31    4.32     8.78   61.06   16.88
```

---

## 🔧 How Categorization Works

### Gender Detection
```
Person ID first digit:
  0 → Female
  1 → Male
```

### Pose Detection
```
Pose ID first 2 characters:
  03 → Sit-pose
  Other → A-pose
  (ignores _x2 suffix)
```

### Examples
```
Job: 058,03     → Female + Sit-pose  → female, sit-pose
Job: 101,01_x2  → Male + A-pose      → male, A-pose
Job: 046,02_x2  → Female + A-pose    → female, A-pose
```

---

## 💻 System Requirements

- Python 3.6+
- NumPy
- Pandas (for CSV)
- Standard OS libraries

All required by your existing BODIESReg setup.

---

## ⏱️ Execution Time

- **~184 jobs**: 5-10 minutes
- **Output**: ~10 KB files
- **Progress**: Printed to console

---

## ✅ Verification

After running, check:

- [ ] `results/categorized_error_analysis/` exists
- [ ] 4 category folders created
- [ ] Each has `job_list_sorted_by_error.txt` and `error_analysis_report.csv`
- [ ] `manuscript_table.txt` contains 4 data rows
- [ ] Statistics look reasonable

---

## 🎓 Documentation Map

```
Need a quick answer?
├─ Command to run?           → QUICK_REFERENCE.md
├─ How does it work?         → PIPELINE_OVERVIEW.txt
├─ What are the outputs?     → EXAMPLE_OUTPUT_GUIDE.md
├─ All file descriptions?    → FILE_LISTING.md
└─ Complete setup?           → START_HERE.md
```

---

## 📞 Troubleshooting

**"Script won't run"**
- Check: `cd /home/vchaurasia/projects/BODIESReg`
- Check: `job_list.txt` exists
- See: `QUICK_REFERENCE.md`

**"Output looks wrong"**
- Check: Job categorization in `PIPELINE_OVERVIEW.txt`
- See: `EXAMPLE_OUTPUT_GUIDE.md`
- Review: First few lines of results

**"Want more info"**
- Read: `CATEGORIZED_ERROR_ANALYSIS_README.md`
- Check: Output CSV files for details

---

## 🎯 Your Next Steps

### Step 1: Read
```
START_HERE.md (5 minutes)
```

### Step 2: Run
```bash
python scripts/categorized_error_analysis.py
```

### Step 3: Use
```bash
cat ./results/categorized_error_analysis/manuscript_table.txt
```

### Step 4: Publish
Copy table to your paper and cite!

---

## 📖 Full Document List

1. **MASTER INDEX** (this file) - Navigation hub
2. **START_HERE.md** - Main entry point
3. **QUICK_REFERENCE.md** - Quick lookup
4. **PIPELINE_OVERVIEW.txt** - Visual flowchart
5. **CATEGORIZED_ANALYSIS_SUMMARY.md** - Implementation details
6. **EXAMPLE_OUTPUT_GUIDE.md** - Output reference
7. **FILE_LISTING.md** - Complete file reference
8. **CATEGORIZED_ERROR_ANALYSIS_README.md** - Detailed guide

---

## 🏆 Key Features

✅ **Automatic Gender Detection** - Based on person_id  
✅ **Automatic Pose Detection** - Handles all formats  
✅ **Organized Output** - Separate folders per category  
✅ **Manuscript Ready** - Direct copy-paste table  
✅ **Detailed Statistics** - Mean, std, median, max, 95%ile  
✅ **Robust Analysis** - Computed from all vertex errors  
✅ **Well Documented** - 8 reference documents  

---

## 📊 Statistics Explained

| Statistic | Use Case | Interpretation |
|-----------|----------|-----------------|
| **Mean** | Average error | Typical registration quality |
| **Std** | Error variation | Consistency across vertices |
| **Median** | Robust center | Unaffected by outliers |
| **Max** | Worst case | Maximum registration error |
| **95%ile** | Upper bound | 95% of errors below this |

---

## 🚀 Ready?

```bash
cd /home/vchaurasia/projects/BODIESReg
python scripts/categorized_error_analysis.py
```

**Then check:** `results/categorized_error_analysis/manuscript_table.txt`

---

## 📝 Version Info

- **Created:** 2025
- **Status:** ✅ Ready to Use
- **Documentation:** Complete
- **Tested:** Yes

---

**Questions? See the documentation files above!**

**Ready to run? Execute the command in the "Ready?" section!**

---

### Navigation Quick Links

- 📖 [START_HERE.md](START_HERE.md)
- ⚡ [QUICK_REFERENCE.md](QUICK_REFERENCE.md)
- 📊 [PIPELINE_OVERVIEW.txt](PIPELINE_OVERVIEW.txt)
- 🔧 [CATEGORIZED_ANALYSIS_SUMMARY.md](CATEGORIZED_ANALYSIS_SUMMARY.md)
- 📁 [EXAMPLE_OUTPUT_GUIDE.md](EXAMPLE_OUTPUT_GUIDE.md)
- 📋 [FILE_LISTING.md](FILE_LISTING.md)

