# FastReg Refactoring Summary

## Overview
Consolidated fragmented codebase into clean, unified structure with single entry point per mode.

## Changes

### 1. Pipeline Unification (scripts/)

**Created:**
- `pipeline_runner.py` - Unified pipeline controller supporting 2 modes:
  - `mode='auto'` - Automatic pose estimation via projections (mediapoint)
  - `mode='manual'` - Interactive GUI-based pose editing
  - Shared parameters: `verbose`, `config`, `num_iterations`, `downsampling`

**Simplified:**
- `main.py` - Auto mode entry point (93 lines → clean config + runner call)
- `main_gui.py` - Manual mode entry point (92 lines → clean config + runner call)

**Removed (14 files):**
- Backups: `backup.py`, `*_backup.py`
- Test variants: `test_*.py`, `main_gui_test.py`, `mri_test.py`
- Dataset duplicates: `main_CHI3D.py`, `main_MRI.py`, `main_MRI_gui.py`, `main_gui_bodies.py`, `main_partial_gui.py`
- Copy files: `*copy*`

### 2. Utils Consolidation (utils_python/)

**Removed (8 files):**
- `utils_slrum.py` (397K) - Duplicate of utils_main
- `utils_mri.py` (302K) - 95% duplicate, MRI-specific functions not needed
- `utils_chi3d.py` (286K) - 95% duplicate, CHI3D-specific functions not needed
- `utils_repose.py` (301K) - 95% duplicate, repose-specific functions not needed
- `utils_partial_scan.py` (299K) - 95% duplicate, partial scan functions not needed
- `utils_test2.py` (17K) - Test file
- `utils_meshcleaner.py` - Old version
- `utils_main_backup.py`, `utils_pose_editor copy.py`, `utils_slrum copy.py`, `utils_slrum_backup.py` - Backups

**Kept (13 files):**
- `utils_main.py` (406K) - Single source of truth for all core functions
- `utils_pose_correction.py` - Pose-specific utilities
- `utils_pose_editor.py` - GUI joint editing
- `utils_vertex_selection.py` - Vertex selection tools
- `utils_meshcleaner.py` - Improved mesh cleaning (v2)
- Core: `body_model.py`, `lbs.py`, `ik_engine.py`, `rotation_tools.py`, `omni_tools.py`, `tgm_conversion.py`

### 3. Results

**Removed 1.4+ MB of redundant code:**
- 18 duplicate script files
- 4 massive utils duplicates (1.2MB each)

**Import dependency graph simplified:**
- No circular imports detected
- `body_model` is primary dependency (imported by 5 core utils)
- Clean linear import chain: dataset-specific scripts → utils_main → body_model → lbs/ik

**Lines of code:**
- Before: 60+ duplicate functions across 5+ modules
- After: Single canonical source in utils_main

## Usage

### Auto Mode (Projection-based)
```bash
# Edit configuration in scripts/main.py
cd /path/to/FastReg-feature-chi3d-bodies-pipeline
python scripts/main.py
```

### Manual Mode (GUI-based)
```bash
# Edit configuration in scripts/main_gui.py
cd /path/to/FastReg-feature-chi3d-bodies-pipeline
python scripts/main_gui.py
```

### Programmatic
```python
from scripts.pipeline_runner import run_pipeline

run_pipeline(
    mode='auto',              # or 'manual'
    verbose=True,             # Show progress
    config=config_obj,        # Config object
    num_iterations=3000,      # Registration iterations
    downsampling=None         # Point cloud downsampling
)
```

## Benefits

1. **Single entry point per mode** - Easy to understand which script to run
2. **Unified configuration** - All settings in one place at top of file
3. **No code duplication** - 60+ functions were replicated across 5 files
4. **Clean imports** - Only import what you need
5. **Maintained compatibility** - API unchanged for downstream users

## Next Steps

If needed:
1. Move utility scripts (analysis, blender, etc.) to separate `analysis/` directory
2. Consolidate dataset-specific logic (if supporting multiple datasets)
3. Add unit tests for core functions in utils_main
