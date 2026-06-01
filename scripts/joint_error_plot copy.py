import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH       = '/home/vikash/Documents/imar_project/joint_error_analysis_report.csv'
OUTPUT_PNG_MAX = '/home/vikash/Documents/imar_project/joint_error_max_sorted_plot.png'
OUTPUT_PDF_MAX = '/home/vikash/Documents/imar_project/joint_error_max_sorted_plot.pdf'
OUTPUT_PNG_MEAN = '/home/vikash/Documents/imar_project/joint_error_mean_sorted_plot.png'
OUTPUT_PDF_MEAN = '/home/vikash/Documents/imar_project/joint_error_mean_sorted_plot.pdf'
TIKZ_PASS_TXT  = '/home/vikash/Documents/imar_project/tikz_passed.txt'
TIKZ_FAIL_TXT  = '/home/vikash/Documents/imar_project/tikz_failed.txt'
FAILURE_MAX_MM = 200.0

# ── Publication style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.size':        11,
    'axes.linewidth':   0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.direction':  'in',
    'ytick.direction':  'in',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'figure.dpi':       150,
})

# ── Load & sort by max_error_mm ───────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
# Ensure we have the right column names from the updated analysis
if 'max_error_mm' not in df.columns:
    print("ERROR: Expected 'max_error_mm' column in CSV")
    exit(1)

df_sorted = df.sort_values('max_error_mm').reset_index(drop=True)

n        = len(df_sorted)
n_failed = int(df_sorted['failed'].sum())
n_good   = n - n_failed

passed = df_sorted[df_sorted['failed'] == 0]
failed = df_sorted[df_sorted['failed'] == 1]

rank_pass  = passed.index + 1
rank_fail  = failed.index + 1

# Max error data
max_err_pass = passed['max_error_mm'].values
max_err_fail = failed['max_error_mm'].values

# Mean error data
mean_err_pass = passed['mean_error_mm'].values
mean_err_fail = failed['mean_error_mm'].values

# ── Save TikZ data (for max error) ────────────────────────────────────────────
np.savetxt(TIKZ_PASS_TXT, np.column_stack([rank_pass, max_err_pass]),
           header='rank  max_error_mm', fmt='%d %.2f', comments='% ')
np.savetxt(TIKZ_FAIL_TXT, np.column_stack([rank_fail, max_err_fail]),
           header='rank  max_error_mm', fmt='%d %.2f', comments='% ')
print(f"TikZ data (max) → {TIKZ_PASS_TXT}")
print(f"TikZ data (max) → {TIKZ_FAIL_TXT}")

# ── Figure 1: Max Joint Error (log-log) ──────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(12, 6))

ax1.scatter(rank_pass, max_err_pass, s=10, color='#16a34a', alpha=0.6, 
            linewidths=0.5, edgecolors='#15803d', zorder=3, label=f'Passed ({len(passed)})')
ax1.scatter(rank_fail, max_err_fail, s=14, color='#dc2626', alpha=0.8, 
            linewidths=0.5, edgecolors='#991b1b', zorder=4, label=f'Failed ({len(failed)})')

ax1.axhline(y=FAILURE_MAX_MM, color='#f59e0b', linewidth=2, linestyle='--', 
            label=f'{FAILURE_MAX_MM:.0f} mm threshold', zorder=5)

# Region shading
ax1.fill_between([0.5, n+100], 0.5, FAILURE_MAX_MM, alpha=0.02, color='#16a34a', zorder=1)
ax1.fill_between([0.5, n+100], FAILURE_MAX_MM, 10000, alpha=0.02, color='#dc2626', zorder=1)

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlim(0.5, n + 100)
ax1.set_ylim(1, max(max_err_fail.max() * 2, 1000))
ax1.set_xlabel('Registration rank (sorted by max joint error, log scale)', fontsize=12)
ax1.set_ylabel('Max joint error (mm, log scale)', fontsize=12)
ax1.grid(which='major', linestyle=':', linewidth=0.6, alpha=0.5)
ax1.grid(which='minor', linestyle=':', linewidth=0.3, alpha=0.3)
ax1.legend(fontsize=11, framealpha=0.95, edgecolor='#d1d5db', loc='lower right')
ax1.set_title('Maximum Joint Error across All CHI3D Registrations (log-log)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_PNG_MAX, dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_PDF_MAX, bbox_inches='tight')
print(f"Max error plot (log-log) → {OUTPUT_PNG_MAX}")
print(f"Max error plot (log-log) → {OUTPUT_PDF_MAX}")

# ── Figure 2: Mean Joint Error (log-log) ──────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(12, 6))

ax2.scatter(rank_pass, mean_err_pass, s=10, color='#16a34a', alpha=0.6, 
            linewidths=0.5, edgecolors='#15803d', zorder=3, label=f'Passed ({len(passed)})')
ax2.scatter(rank_fail, mean_err_fail, s=14, color='#dc2626', alpha=0.8, 
            linewidths=0.5, edgecolors='#991b1b', zorder=4, label=f'Failed ({len(failed)})')

# Visual threshold reference (100 mm for bad joints)
ax2.axhline(y=100.0, color='#f97316', linewidth=1.8, linestyle='--', 
            label='100 mm (bad joint threshold)', zorder=5, alpha=0.8)

ax2.fill_between([0.5, n+100], 0.5, 100.0, alpha=0.02, color='#16a34a', zorder=1)
ax2.fill_between([0.5, n+100], 100.0, 10000, alpha=0.02, color='#dc2626', zorder=1)

ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlim(0.5, n + 100)
ax2.set_ylim(1, max(mean_err_fail.max() * 2, 500))
ax2.set_xlabel('Registration rank (sorted by max joint error, log scale)', fontsize=12)
ax2.set_ylabel('Mean joint error (mm, log scale)', fontsize=12)
ax2.grid(which='major', linestyle=':', linewidth=0.6, alpha=0.5)
ax2.grid(which='minor', linestyle=':', linewidth=0.3, alpha=0.3)
ax2.legend(fontsize=11, framealpha=0.95, edgecolor='#d1d5db', loc='lower right')
ax2.set_title('Mean Joint Error across All CHI3D Registrations (log-log)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_PNG_MEAN, dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_PDF_MEAN, bbox_inches='tight')
print(f"Mean error plot (log-log) → {OUTPUT_PNG_MEAN}")
print(f"Mean error plot (log-log) → {OUTPUT_PDF_MEAN}")

# ── Display plots interactively ───────────────────────────────────────────────
print("\nDisplaying plots interactively...")
plt.show()

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"Total registrations analysed: {n}")
print(f"  Passed: {n_good} ({100*n_good/n:.1f}%)")
print(f"  Failed: {n_failed} ({100*n_failed/n:.1f}%)")
print(f"\nMax error stats:")
print(f"  Min: {df_sorted['max_error_mm'].min():.1f} mm")
print(f"  Mean: {df_sorted['max_error_mm'].mean():.1f} mm")
print(f"  Max: {df_sorted['max_error_mm'].max():.1f} mm")
print(f"\nMean error stats:")
print(f"  Min: {df_sorted['mean_error_mm'].min():.1f} mm")
print(f"  Mean: {df_sorted['mean_error_mm'].mean():.1f} mm")
print(f"  Max: {df_sorted['mean_error_mm'].max():.1f} mm")
 