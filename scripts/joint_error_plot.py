import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH              = '/home/vikash/Documents/imar_project/joint_error_analysis_report.csv'
SORTED_FILE_LIST_PATH = '/home/vikash/Documents/imar_project/processed_files_sorted_by_max_joint_error.txt'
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

# ── Load CSV with all error data ──────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)

# ── Load sorted file list (already sorted by max error in analysis script) ────
with open(SORTED_FILE_LIST_PATH, 'r') as f:
    sorted_files = [line.strip() for line in f if line.strip()]

# Create a lookup dict from CSV for quick access
file_to_errors = {}
for _, row in df.iterrows():
    file_to_errors[row['file']] = {
        'max_error_mm': row['max_error_mm'],
        'mean_error_mm': row['mean_error_mm'],
        'failed': row['failed']
    }

# ── Build arrays in the sorted order ──────────────────────────────────────────
max_errors = []
failed_flags = []
for fname in sorted_files:
    if fname in file_to_errors:
        data = file_to_errors[fname]
        max_errors.append(data['max_error_mm'])
        failed_flags.append(data['failed'])

max_errors = np.array(max_errors)
failed_flags = np.array(failed_flags)

# Separate passed and failed
rank_all = np.arange(1, len(sorted_files) + 1)
rank_pass = rank_all[failed_flags == 0]
rank_fail = rank_all[failed_flags == 1]
max_err_pass = max_errors[failed_flags == 0]
max_err_fail = max_errors[failed_flags == 1]

n = len(sorted_files)
n_good = np.sum(failed_flags == 0)
n_failed = np.sum(failed_flags == 1)

print(f"Total cases: {n}")
print(f"Passed: {n_good} ({100*n_good/n:.1f}%)")
print(f"Failed: {n_failed} ({100*n_failed/n:.1f}%)\n")

# ── Save sorted errors to txt (rank, max_error_mm) ────────────────────────────
TXT_OUT = '/home/vikash/Documents/imar_project/max_joint_error_sorted.txt'
with open(TXT_OUT, 'w') as f:
    f.write('rank\tmax_error_mm\n')
    for rank, err in enumerate(max_errors, 1):
        f.write(f'{rank}\t{err:.2f}\n')
print(f"Sorted errors saved → {TXT_OUT}")

# ── Find where the jump starts (first rank where error > 50 mm) ───────────────
jump_start = 600#int(np.argmax(max_errors > 50))   # adjust threshold if needed
print(f"Error starts rising noticeably at rank ≈ {jump_start}")

# ── Two-panel figure ──────────────────────────────────────────────────────────
# Left:  full overview (all 746)
# Right: zoomed into the transition + failure zone (jump_start onward)
fig, (ax_full, ax_zoom) = plt.subplots(
    1, 2, figsize=(15, 6),
    gridspec_kw={'width_ratios': [1, 1.4]},
    sharey=False
)
fig.suptitle('Max Joint Error across All CHI3D Registrations', fontsize=13, fontweight='bold')

def _scatter(ax, rp, ep, rf, ef):
    ax.scatter(rp, ep, s=10, color='#16a34a', alpha=0.6,
               linewidths=0, zorder=3, label=f'Passed ({len(rp)})')
    ax.scatter(rf, ef, s=14, color='#dc2626', alpha=0.8,
               linewidths=0, zorder=4, label=f'Failed ({len(rf)})')
    ax.axhline(y=FAILURE_MAX_MM, color='#f59e0b', linewidth=1.5, linestyle='--',
               label=f'{FAILURE_MAX_MM:.0f} mm', zorder=5)
    ax.grid(which='major', linestyle=':', linewidth=0.5, alpha=0.5)
    ax.legend(fontsize=9, framealpha=0.95, edgecolor='#d1d5db')

# ── Left panel: full range, log-y ────────────────────────────────────────────
_scatter(ax_full, rank_pass, max_err_pass, rank_fail, max_err_fail)
ax_full.set_yscale('log')
ax_full.set_xlim(0, n + 5)
ax_full.set_ylim(1, max_errors.max() * 2)
ax_full.set_xlabel('Rank (1 = lowest error)', fontsize=11)
ax_full.set_ylabel('Max joint error (mm, log scale)', fontsize=11)
ax_full.set_title('Full range (log-y)', fontsize=11)
# Shade the zoomed region
ax_full.axvspan(jump_start, n, alpha=0.07, color='#7c3aed', label='Zoomed →')
ax_full.legend(fontsize=9, framealpha=0.95)

# ── Right panel: zoomed transition zone, linear-y ────────────────────────────
# Only ranks >= jump_start
mask_pass = rank_pass >= jump_start
mask_fail = rank_fail >= jump_start
_scatter(ax_zoom,
         rank_pass[mask_pass], max_err_pass[mask_pass],
         rank_fail[mask_fail], max_err_fail[mask_fail])
ax_zoom.set_xlim(jump_start - 5, n + 5)
ax_zoom.set_ylim(0, max_errors.max() * 1.05)
ax_zoom.set_xlabel(f'Rank (zoomed: {jump_start}–{n})', fontsize=11)
ax_zoom.set_ylabel('Max joint error (mm)', fontsize=11)
ax_zoom.set_title('Transition & failure zone (linear-y)', fontsize=11)
# Rank tick every 10 for easy lookup
ax_zoom.xaxis.set_major_locator(plt.MultipleLocator(20))
ax_zoom.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()
 