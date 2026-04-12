# Quick Reference Card

## 🚀 Quick Start (60 seconds)

```bash
cd /home/vchaurasia/projects/FastReg
python scripts/categorized_error_analysis.py
```

Done! Your manuscript table is in:
```
./results/categorized_error_analysis/manuscript_table.txt
```

## 📋 What Gets Categorized

| Aspect | Detection Rule | Examples |
|--------|---|---|
| **Gender** | First digit of person_id | 0→Female, 1→Male |
| **Pose** | First 2 chars of pose_id | 03→Sit-pose, 01/02→A-pose |
| **_x2 Suffix** | Ignored automatically | 02_x2 treated as 02 |

## 📊 Output Files

| File | Location | Purpose |
|------|----------|---------|
| `manuscript_table.txt` | `results/categorized_error_analysis/` | **Your paper's table** |
| `error_analysis_report.csv` | Each category folder | Detailed per-job stats |
| `job_list_sorted_by_error.txt` | Each category folder | Jobs sorted by error |

## 📈 Statistics in the Table

- **Samples**: Number of jobs in category
- **Mean**: Average error (mm)
- **Std**: Standard deviation
- **Median**: Middle value (robust)
- **Max**: Worst error
- **95%ile**: 95% of errors below this

## 🎯 Categories Generated

1. `male_A-pose` (gender=male, pose=A)
2. `male_sit-pose` (gender=male, pose=sit)
3. `female_A-pose` (gender=female, pose=A)
4. `female_sit-pose` (gender=female, pose=sit)

## 🔍 Example Categorization

```
Job: 101,03_x2
├─ Person: 101 → Gender: Male (1st digit=1)
├─ Pose: 03_x2 → Pose: Sit-pose (1st 2 chars=03)
└─ Result: male, sit-pose ✓
```

## ⏱️ Expected Runtime

- **~184 jobs**: 5-10 minutes
- Depends on I/O and system speed
- Progress printed to console

## ✅ Verification

After completion, you should have:
```
results/categorized_error_analysis/
├── male_A-pose/
├── male_sit-pose/
├── female_A-pose/
├── female_sit-pose/
├── manuscript_table.txt          ← Check this!
└── category_summary_statistics.csv
```

## 💡 Pro Tips

1. **Copy manuscript_table.txt** directly to your paper
2. **Use median/95%ile** for robust reporting
3. **Check sorted job lists** to investigate outliers
4. **Save the CSV** for reviewer requests

## 📚 Documentation

| Document | Content |
|----------|---------|
| `START_HERE.md` | Overview & quick start |
| `PIPELINE_OVERVIEW.txt` | Visual pipeline diagram |
| `EXAMPLE_OUTPUT_GUIDE.md` | Output structure & examples |
| `CATEGORIZED_ANALYSIS_SUMMARY.md` | Implementation details |

## 🐛 Troubleshooting

**Script won't run?**
- Ensure `job_list.txt` exists in `scripts/`
- Check file permissions
- Verify Python dependencies

**Missing categories?**
- Verify job_list.txt is not empty
- Check person_id and pose_id format
- Some categories may have zero jobs

**Want more details?**
- Check `error_analysis_report.csv` in each category
- View `job_list_sorted_by_error.txt` for outliers

## 📞 Support

For detailed information, see:
- `scripts/CATEGORIZED_ERROR_ANALYSIS_README.md`
- `EXAMPLE_OUTPUT_GUIDE.md`

---

**Ready? Run now:**
```bash
python scripts/categorized_error_analysis.py
```
