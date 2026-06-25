# Session Discussion Notes

## Context
Postdoc code cleanup for publication. Folder is a ZIP download (no .git), not a clone.
Repo lives on GitHub: feature/chi3d branch.

## Plan: Dev to Published Transition

1. Clone repo fresh (Option B) to preserve full git history
2. Checkout feature/chi3d branch
3. Create new branch: `git checkout -b release/v1.0`
4. Manually copy cleaned-up files from this folder into the clone
5. Merge into main with `--no-ff` to preserve history
6. Tag: `git tag v1.0.0`
7. DO NOT squash commits - preserves years of work

## Attribution When Professor Forks
Add these BEFORE she forks (they survive into fork):
- `CITATION.cff` - GitHub renders as "Cite this repo", include ORCID
- `LICENSE` - put `Copyright (c) 2024 Vikash Chaurasia` at top
- `README.md` - add Author section with name and ORCID

GitHub fork shows "forked from yourusername/bodiesreg" permanently.
Every commit has author email baked in forever.

## Current Folder Structure (this ZIP download)

Keep for publication:
- scripts/         - main pipeline (main.py, pipeline_runner.py, etc.)
- utils_python/    - core utilities
- utils_html/      - visualization tools
- data/            - reference data files
- requirements.txt, README.md, LICENSE, INSTALLATION.md

Exclude from pub branch:
- graphify-out/    - tool cache, not code
- evaluation_results/ - research outputs (put on Zenodo or separate data repo)
- extra/           - dev/experimental scripts (user decides)
- **/__pycache__/  - add to .gitignore
- REFACTORING_SUMMARY.md, addons/analysis/REMOVED_FUNCTIONS.md - internal notes

## Mac M1 + Open3D Issues

### 1. comp_device: add MPS support
Wherever comp_device is defined (not in utils_main.py, check scripts/):
```python
if torch.cuda.is_available():
    comp_device = torch.device("cuda")
elif torch.backends.mps.is_available():
    comp_device = torch.device("mps")
else:
    comp_device = torch.device("cpu")
```

### 2. Open3D visualization must run on main thread (Mac)
utils_main.py uses only o3d.io and o3d.geometry - no threading fix needed here.
Check other files (scripts/main_gui.py etc.) for o3d.visualization calls in threads.
Fix pattern:
```python
# If visualization is called from a background thread on Mac, it crashes.
# Move o3d.visualization.draw_geometries() calls to main thread.
app = o3d.visualization.gui.Application.instance
app.post_to_main_thread(window, lambda: your_viz_function())
```

### 3. Python multiprocessing start method
```python
import multiprocessing
multiprocessing.set_start_method('fork')  # match Linux behavior
```

## Bugs Found in utils_python/utils_main.py

### Bug 1: line 290 - print_gpu_memory() called at module level, never defined
Crashes on import. Remove or define it.

### Bug 2: lines 952 and 1204 - load_align_and_transform_mesh_with_mass_preservation defined twice
Second definition silently overwrites first. Line 952 version is dead code. Delete it.

## Next Steps
1. Clone repo: `git clone <repo_url>`
2. `git checkout feature/chi3d`
3. `git checkout -b release/v1.0`
4. Copy cleaned files from this folder manually
5. Add CITATION.cff + update LICENSE copyright
6. Fix comp_device for MPS (find where it is defined in scripts/)
7. Fix two bugs in utils_main.py (lines 290 and 952)
8. Check scripts/main_gui.py for Open3D threading issues
9. Add .gitignore (exclude __pycache__, evaluation_results/, graphify-out/)
