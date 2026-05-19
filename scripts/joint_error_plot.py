import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH       = '/home/vikash/Documents/imar_project/joint_error_analysis_report.csv'
OUTPUT_PNG     = '/home/vikash/Documents/imar_project/joint_error_sorted_plot.png'
OUTPUT_PDF     = '/home/vikash/Documents/imar_project/joint_error_sorted_plot.pdf'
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

# ── Load & sort ───────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
if 'mpjpe' not in df.columns and 'mean_error' in df.columns:
    df = df.rename(columns={'mean_error': 'mpjpe'})
df = df.sort_values('max_error').reset_index(drop=True)

n        = len(df)
n_failed = int(df['failed'].sum())
n_good   = n - n_failed

passed = df[df['failed'] == 0]
failed = df[df['failed'] == 1]

rank_pass  = passed.index + 1
err_pass   = passed['max_error'].values * 1000   # → mm
rank_fail  = failed.index + 1
err_fail   = failed['max_error'].values * 1000

# ── Save TikZ data ────────────────────────────────────────────────────────────
np.savetxt(TIKZ_PASS_TXT, np.column_stack([rank_pass, err_pass]),
           header='rank  max_error_mm', fmt='%d %.4f', comments='% ')
np.savetxt(TIKZ_FAIL_TXT, np.column_stack([rank_fail, err_fail]),
           header='rank  max_error_mm', fmt='%d %.4f', comments='% ')
print(f"TikZ data → {TIKZ_PASS_TXT}")
print(f"TikZ data → {TIKZ_FAIL_TXT}")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4),
                         gridspec_kw={'width_ratios': [2.5, 1]})

# ── Left: log-log scatter ─────────────────────────────────────────────────────
ax = axes[0]

ax.scatter(rank_pass, err_pass, s=6,  color='#16a34a', alpha=0.5, linewidths=0, zorder=3)
ax.scatter(rank_fail, err_fail, s=10, color='#dc2626', alpha=0.8, linewidths=0, zorder=4)

ax.axhline(y=FAILURE_MAX_MM, color='#f59e0b', linewidth=1.2, linestyle='--', zorder=5)

# Minimal region shading
ax.axhspan(1,              FAILURE_MAX_MM, alpha=0.04, color='#16a34a')
ax.axhspan(FAILURE_MAX_MM, 1200,           alpha=0.04, color='#dc2626')

# Threshold label directly on line
ax.text(n * 0.98, FAILURE_MAX_MM * 1.15, f'{FAILURE_MAX_MM:.0f} mm threshold',
        ha='right', va='bottom', fontsize=9, color='#b45309')

# Pass/fail counts as text box
ax.text(0.03, 0.97,
        f'Passed: {n_good} ({100*n_good/n:.0f}%)\nFailed:   {n_failed} ({100*n_failed/n:.0f}%)',
        transform=ax.transAxes, va='top', ha='left', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#d1d5db', linewidth=0.6))

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(1, n + 20)
ax.set_ylim(1, 1200)
ax.set_xlabel('Rank (sorted by max joint error)', fontsize=11)
ax.set_ylabel('Max joint error (mm)', fontsize=11)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f'{y:.0f}'))
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x)}'))
ax.grid(which='major', linestyle=':', linewidth=0.5, alpha=0.5)
ax.grid(which='minor', linestyle=':', linewidth=0.3, alpha=0.3)

# ── Right: bad-joint histogram ────────────────────────────────────────────────
ax2 = axes[1]

bins = np.arange(-0.5, int(df['n_bad_joints'].max()) + 1.5, 1)
ax2.hist(passed['n_bad_joints'], bins=bins, color='#16a34a', alpha=0.7,
         edgecolor='white', linewidth=0.3, label='Passed')
ax2.hist(failed['n_bad_joints'], bins=bins, color='#dc2626', alpha=0.7,
         edgecolor='white', linewidth=0.3, label='Failed')

ax2.axvline(x=2.5, color='#f59e0b', linewidth=1.2, linestyle='--')
ax2.set_xlabel('No. of joints $>$ 100 mm', fontsize=11)
ax2.set_ylabel('Count', fontsize=11)
ax2.legend(fontsize=9, framealpha=0.8, edgecolor='#d1d5db')
ax2.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.5)
ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax2.set_xlim(-0.5, bins[-1])

plt.tight_layout(pad=1.2)
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_PDF,           bbox_inches='tight')
print(f"Saved → {OUTPUT_PNG}")
print(f"Saved → {OUTPUT_PDF}")
 