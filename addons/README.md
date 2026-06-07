# BodiesReg Addons

Optional utilities and tools for error analysis, dataset exploration, and development.

These are **not required** for the core pipeline but are helpful for:
- Analyzing registration errors
- Comparing results across datasets
- Debugging and development
- Processing batches of scans

## Contents

### analysis/
Error analysis, advanced visualization, and statistics utilities.

```
analysis/
├── analysis_utils.py      - 87 utility functions for analysis
├── error_analysis.py      - Error metrics and visualization
├── visualization_tools.py - Advanced 3D plotting
└── dataset_tools.py       - Dataset exploration
```

**Examples:**
```python
from addons.analysis.analysis_utils import chamfer_distance, analyze_spatial_anatomical_features

# Compute error metrics
error = chamfer_distance(registered_mesh, ground_truth)

# Analyze anatomical features
features = analyze_spatial_anatomical_features(mesh)
```

### dataset_variants/
Dataset-specific utilities (MRI, CHI3D, repose, partial scans).

Archived versions of removed utils modules for reference:
- `utils_mri.py` - MRI-specific registration functions
- `utils_chi3d.py` - CHI3D dataset handling
- `utils_repose.py` - Repose-specific tools
- `utils_partial_scan.py` - Partial/incomplete scan processing

Note: Core pipeline uses only SMPL with BODIES dataset patterns.

### blender/
Blender integration and visualization scripts.

```
blender/
├── blender_obj_smpl.py
├── blender_bodies_texture.py
└── [other blender automation tools]
```

### scripts/
Convenience scripts for batch processing and development.

```
scripts/
├── batch_processor.py     - Process multiple scans
├── prepare_parameters.py  - Batch parameter preparation
├── mesh_cleaner.py        - Mesh cleaning utilities
└── [other development scripts]
```

---

## Installation

```bash
# Core pipeline (no addons)
pip install -e .

# With addons support
pip install -e ".[addons]"
```

---

## Usage

### From Python
```python
# Core pipeline (always available)
from scripts.pipeline_runner import run_pipeline
run_pipeline(mode='auto', verbose=True, config=config)

# Optional: Analysis functions
from addons.analysis.analysis_utils import chamfer_distance
error = chamfer_distance(mesh1, mesh2)
```

### From Command Line
```bash
# Core pipeline
python scripts/main.py
python scripts/main_gui.py

# Optional: Batch processing
python addons/scripts/batch_processor.py --input data/ --output results/

# Optional: Error analysis
python addons/analysis/error_analysis.py --results results/
```

---

## For Developers

If you need functions that were removed from utils_main.py, check:
1. `addons/analysis/analysis_utils.py` - Most removed functions live here
2. `addons/dataset_variants/` - Dataset-specific code
3. `addons/scripts/` - Development utilities

To use them:
```python
import sys
sys.path.insert(0, 'addons')
from analysis.analysis_utils import my_function
```

---

## See Also

- **CODEBASE_STRUCTURE.md** - Architecture and design
- **REFACTORING_SUMMARY.md** - What was cleaned up and why
- **../README.md** - Main pipeline documentation
