# Removed Functions from utils_main.py

87 functions were removed from `utils_python/utils_main.py` to keep the core pipeline lean.

These functions are available in git history and can be restored if needed for error analysis, dataset exploration, or development work.

## Removed Function List

### Error Metrics (9 functions)
- `chamfer_distance` - Symmetric Chamfer distance between meshes
- `compute_hausdorff_distance` - Hausdorff distance
- `compute_mae_error` - Mean absolute error
- `compute_point_wise_chamfer_distance` - Per-point Chamfer distance
- `compute_overlap_orientation_profile` - Overlap/orientation comparison
- `compare_overlap_orientation_profiles` - Profile comparison
- `compare_spatial_silhouette_profiles` - Silhouette comparison
- `print_landmark_report` - Print landmark analysis
- `test_parameter_update` - Parameter update testing

### Transformation & Alignment (8 functions)
- `align_and_get_transform` - Compute alignment transform
- `apply_inverse_transformation` - Reverse transformation
- `apply_full_transformation` - Apply combined transforms
- `apply_saved_transformations_to_data` - Restore transforms
- `save_transformations` - Save transformation data
- `align_to_canonical_orientation` - Orient to canonical pose
- `translate_landmarks_to_pointcloud_centroid_with_z_align` - Translate landmarks
- `translate_smpl_landmarks_to_pointcloud` - Align landmarks

### Optimization & Pose Utilities (6 functions)
- `optimize_pose_to_landmarks` - Pose from landmarks (replaced by vposer version)
- `optimize_body_parameters_hand` - Hand-specific optimization
- `rotate_root_orient` - Rotate root orientation
- `get_smpl_rest_pose` - Get rest pose
- `get_joint_parameters` - Extract joint params
- `pose_correction` - Pose correction logic

### Visualization Functions (12 functions)
- `visualize_3d_landmarks_and_pointcloud` - 3D landmark viz
- `visualize_and_analyze_mesh_pointcloud` - Mesh+cloud analysis
- `visualize_smpl_json_and_pointcloud` - JSON+cloud viz
- `visualize_smpl_landmarks_and_pointcloud` - Landmarks+cloud
- `visualize_smpl_landmarks_and_pointcloud_projections` - With projections
- `visualize_sparse_to_dense_correspondence` - Correspondence viz
- `set_view` - Set camera view
- `draw_landmarks_on_image` - Draw on 2D image
- `create_focused_correspondence_view` - Focused correspondence view
- `analyze_and_visualize_errors` - Error analysis+viz
- `print_gpu_memory` - GPU memory status
- `visualize_point_cloud_plain` - Basic cloud visualization

### Body Region & Anatomy (5 functions)
- `classify_body_region` - Classify vertices by region
- `clean_body_part_name` - Normalize body part names
- `analyze_spatial_anatomical_features` - Anatomical feature analysis
- `map_smpl_indices_with_correspondence` - Map SMPL indices
- `rotate_mesh_around_centroid` - Mesh rotation

### Vertex & Mesh Operations (10 functions)
- `_downsample_point_cloud` - Internal downsampling
- `_fallback_open3d_downsampling` - Fallback downsampling
- `downsample_vertices` - Downsample vertices
- `rotate_vertices_around_centroid` - Vertex rotation
- `scale_vertices_using_bounding_box` - Scale vertices
- `translate_aligned_points` - Translate points
- `translate_to_match_centroid` - Centroid alignment
- `update_body_mesh` - Update mesh from params
- `load_mesh_and_vertices` - Load mesh file
- `load_vertices_and_mesh` - Load vertices file

### Projection & Detection (7 functions)
- `combine_projections_to_3d_with_report` - 3D from projections
- `create_projection_image` - Create projection
- `detect_pose_from_projection` - Pose from 2D projection
- `conditionally_swap_left_right_landmarks` - Fix left/right swaps

### I/O & Configuration (6 functions)
- `load_MRI_parameters` - MRI-specific parameter loading
- `load_custom_model` - Custom model loading
- `_load_betas` - Beta shape parameter loading
- `save_joints_to_json` - Export joints to JSON
- `save_vertices_numpy` - Save vertices (kept in core)
- `calculate_and_save_statistics` - Statistics calculation

### Utility Functions (13 functions)
- `setup_device` - GPU/CPU setup
- `print_gpu_memory` - GPU memory info
- `makepath` - Path creation (also in omni_tools)
- [+ 10 more misc utilities]

---

## Restoring Removed Functions

If you need any of these functions for error analysis or development:

### Option 1: Git History
```bash
# View the full version
git show HEAD~1:utils_python/utils_main.py > utils_main_full.py

# Or restore the specific functions you need
```

### Option 2: Contact
Functions are documented in `CODEBASE_STRUCTURE.md` with their purposes.

### Option 3: Recreate
Most functions are straightforward wrapping of scipy/numpy/PyTorch operations
and can be easily recreated if needed.

---

## Why Were They Removed?

- **Core pipeline doesn't use them**: Only 15 functions are called by main.py, main_gui.py, and post_processor.py
- **Reduce publish size**: Publication code is now ~150 KB (was ~400 KB)
- **Cleaner API**: Users focus on main pipeline, not 102 functions
- **Addons for research**: Analysis tools stay available for researchers/developers via git

---

## For Developers

If you're working on error analysis or dataset exploration:

1. Check which function you need in the list above
2. Restore it from git: `git log --follow -p utils_python/utils_main.py | grep -A 50 "def function_name"`
3. Or copy from a commit before refactoring
4. Place in `addons/analysis/analysis_utils.py`

Example:
```python
# To use a removed function
import subprocess
result = subprocess.run(['git', 'show', 'HEAD~1:utils_python/utils_main.py'],
                       capture_output=True, text=True)
# Extract the function you need from result.stdout
```
