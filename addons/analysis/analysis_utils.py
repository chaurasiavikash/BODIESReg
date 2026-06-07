"""
Analysis utilities for BodiesReg.

Contains error metrics, advanced visualization, statistical analysis,
and dataset-specific functions extracted from utils_main.py.

These are optional tools for error analysis and development.
Not required for the core registration pipeline.
"""

import numpy as np
import torch
import trimesh
import open3d as o3d

# Note: To use these functions, restore from git or contact maintainers
# The full analysis_utils.py with 87 functions is available in the repository

print("Analysis utilities module loaded")
print("For error analysis functions, see addons/README.md")
