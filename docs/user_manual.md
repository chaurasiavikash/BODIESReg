# BODIESReg User Manual

This manual explains how the registration pipeline works and which settings usually matter. It is meant for users who already completed installation and ran one example.

## Table Of Contents

- [Main Entry Points](#main-entry-points)
- [Core Settings In `scripts/main.py`](#core-settings-in-scriptsmainpy)
- [Pipeline Overview](#pipeline-overview)
- [Coordinate Frames And Transformations](#coordinate-frames-and-transformations)
- [Outputs At A Glance](#outputs-at-a-glance)
- [Step 1: Load Body Model And Initial Parameters](#step-1-load-body-model-and-initial-parameters)
- [Step 2: Unit Normalization And Alignment](#step-2-unit-normalization-and-alignment)
- [Step 3-5: Auto Mode](#step-3-5-auto-mode)
- [Step 3-5: Manual Mode](#step-3-5-manual-mode)
- [Manual Tools](#manual-tools)
- [Step 6: Full-Body Optimization](#step-6-full-body-optimization)
- [Step 7: Dense Correspondence](#step-7-dense-correspondence)
- [Step 8: Fine Tuning](#step-8-fine-tuning)
- [Step 9: Save Results](#step-9-save-results)
- [Runtime Settings](#runtime-settings)
- [Reusing Parameters And Transformations](#reusing-parameters-and-transformations)
- [Batch Processing](#batch-processing)
- [Create A Custom Pose](#create-a-custom-pose)
- [Visualize Saved Registration](#visualize-saved-registration)
- [Post-Processing](#post-processing)
- [Segment Error Analysis](#segment-error-analysis)
- [Extra Tools](#extra-tools)
- [Developer Checks](#developer-checks)
- [Practical Defaults](#practical-defaults)
- [Common Failure Modes](#common-failure-modes)
- [Development Notes](#development-notes)

## Main Entry Points

Run one scan or a simple sequential batch:

```bash
python scripts/main.py
```

Run restartable batch processing:

```bash
python scripts/batch_processor.py
```

Inspect saved registration:

```bash
python scripts/load_registered_data.py
```

Compute measurements:

```bash
python scripts/post_processor.py
```

Compute per-segment errors:

```bash
python error_analysis/error_analysis.py
```

Create a custom pose:

```bash
python extra/create_new_pose.py
```

## Core Settings In `scripts/main.py`

Model and data:

```python
MODEL_NAME = "smplh"          # "smpl", "smplh", or "smplx"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "subject01.obj"
INPUT_UNIT = "auto"           # "auto", "m", "cm", or "mm"
GENDER = "neutral"
MODE = "auto"                 # "auto" or "manual"
```

Optimization:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
FINE_TUNE_ITERATIONS = 1000
```

Optional reuse:

```python
CUSTOM_PARAMETERS = None
CUSTOM_TRANSFORMATION = None
CUSTOM_TRANSFORMATION_UI = None
```

## Pipeline Overview

The main registration work happens in `scripts/pipeline_runner.py`.

![BODIESReg registration pipeline](assets/images/pipeline_overview_readme.jpg)

At a high level:

```text
input mesh
  -> unit normalization
  -> alignment to SMPL frame
  -> pose initialization
  -> full-body optimization
  -> dense correspondence
  -> fine tuning
  -> inverse transform to original frame
  -> saved outputs
```

## Coordinate Frames And Transformations

BODIESReg uses two coordinate frames during registration.

| Frame | Meaning | Typical files |
| --- | --- | --- |
| Original frame | Coordinate system and units of the input scan. This is the frame users usually want for exported results. | `transformed_smpl_vertices.npy`, `registered_vertices_original_frame.npy`, `joints_original.json`, `v2v_error_original.txt` |
| SMPL frame | Internal fitting frame used during optimization. The scan is placed near the SMPL-family template before fitting. | `aligned_vertices.npy`, `smpl_vertices.npy`, `joints_smpl.json`, `v2v_error.txt` |

The base transformation is saved as:

```text
transformation.json
```

It maps the original scan frame into the SMPL fitting frame. Manual mode can add a second transformation:

```text
transformation_UI.json
```

This file stores manual adjustment from the vertex aligner. It is saved only when the manual vertex aligner is used.

Forward order during fitting:

```text
original scan frame
  -> transformation.json
  -> transformation_UI.json, if present
  -> SMPL fitting frame
```

Inverse order when saving original-frame outputs:

```text
SMPL fitting frame
  -> inverse transformation_UI.json, if present
  -> inverse transformation.json
  -> original scan frame
```

This order matters. If both transformations exist, applying them in the wrong order shifts or rotates the final result even if registration in SMPL frame looked correct.

## Outputs At A Glance

Each scan writes one result folder:

```text
results/<mesh_name>/
```

Most users need these files first:

| File | Use |
| --- | --- |
| `transformed_smpl_vertices.npy` | Registered SMPL-family body in the original scan frame. Use this for visualization or export in the scan coordinate system. |
| `faces.npy` | Triangle topology for `transformed_smpl_vertices.npy` and `smpl_vertices.npy`. |
| `parameters.pt` | Optimized SMPL, SMPL-H, or SMPL-X parameters. Use this to reload or reuse the registered body model. |
| `registered_vertices_original_frame.npy` | Input scan vertices matched to SMPL vertex order, in the original scan frame. Useful for pointwise comparisons. |
| `v2v_error_original.txt` | Per-vertex error in the original scan frame. Use this for practical registration error reporting. |
| `segmentation.json` | Registered body segmentation labels. |

Files with `smpl` in the name usually live in the internal SMPL fitting frame unless the name also says `transformed`. Files ending in `_original` or `_original_frame` are mapped back to the input scan frame.

## Step 1: Load Body Model And Initial Parameters

The pipeline loads SMPL, SMPL-H, or SMPL-X using `MODEL_NAME` and `GENDER`.

Model files are expected under:

```text
support_data/
|-- body_models/
|   |-- smpl/
|   |   |-- basicmodel_f_lbs_10_207_0_v1.1.0.pkl
|   |   |-- basicmodel_m_lbs_10_207_0_v1.1.0.pkl
|   |   `-- basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
|   |-- smplh/
|   |   |-- female/             # AMASS extended layout
|   |   |   `-- model.npz
|   |   |-- male/
|   |   |   `-- model.npz
|   |   |-- neutral/
|   |   |   `-- model.npz
|   |   |-- SMPLH_FEMALE.npz    # or 300-beta flat layout
|   |   |-- SMPLH_MALE.npz
|   |   `-- SMPLH_NEUTRAL.npz
|   |-- smplx/
|   |   |-- SMPLX_FEMALE.npz
|   |   |-- SMPLX_MALE.npz
|   |   `-- SMPLX_NEUTRAL.npz
|   `-- dmpls/
|       |-- neutral/
|       |   `-- model.npz
|       |-- male/
|       |   `-- model.npz
|       `-- female/
|           `-- model.npz
|-- pose_detector/
|   `-- pose_landmarker_heavy.task
|-- json_files/
|   |-- smpl_part_colors.json
|   |-- smpl_vert_segmentation.json
|   |-- smplx_part_colors.json
|   `-- smplx_vert_segmentation.json
`-- vposer_v2_05/
    |-- V02_05.yaml
    `-- snapshots/
        `-- V02_05_epoch=08_val_loss=0.03.ckpt
```

For SMPL, open the extracted `smpl/models/` folder and copy the three `.pkl`
files into `support_data/body_models/smpl/`; the other extracted SMPL folders
are not needed. SMPL-H is accepted in either downloaded layout: the AMASS
extended model uses gender folders, while the 300-beta model uses flat
`SMPLH_FEMALE.npz`, `SMPLH_MALE.npz`, and `SMPLH_NEUTRAL.npz`. Do not mix both
SMPL-H layouts for the same gender. For SMPL-X, copy the extracted
`models/smplx/` folder. For DMPLs, copy the downloaded `female/`, `male/`, and
`neutral/` folders into `support_data/body_models/dmpls/`. No file renaming is
needed.

Extract the VPoser 2.0 archive directly into `support_data/vposer_v2_05/`.
The archive may contain multiple checkpoint files. BODIESReg loads
`snapshots/V02_05_epoch=08_val_loss=0.03.ckpt` explicitly and ignores the
others. To test another compatible checkpoint, rename it to the expected
filename; the downloaded default is recommended.

By default, registration starts from the selected body model's static rest pose.
A fixed 90-degree rotation about the X axis establishes the BODIESReg coordinate
convention: Z points upward, XZ is the front projection, and YZ is the side
projection. Body pose, translation, shape, and dynamic coefficients start at
zero. No AMASS motion sample is required. A user-provided `CUSTOM_PARAMETERS`
file can override these defaults.

If `CUSTOM_PARAMETERS` is used, tensor shapes are checked against the selected model before calling the body model. This catches common errors such as loading SMPL-H parameters with an SMPL-X model.

### Shape And Dynamic Shape Settings

Advanced users can change shape-coefficient settings in
`utils_python/utils_config.py`:

```python
self.num_betas = 16
self.num_dmpls = None
```

`num_betas` controls how many body-shape coefficients are passed to the selected
SMPL-family model and optimized during registration. The intended default is
`16`, which is conservative and works across the supported model families. Users
can lower this value for a more constrained fit, or raise it up to the capacity
of the downloaded model when more detailed shape variation is needed.

The body model caps `num_betas` at the number of shape directions available in
the downloaded file. For example, requesting `300` on a 16-beta SMPL-H model
still uses 16 coefficients. To inspect the dimensions available in local model
files, run:

```bash
python tests/inspect_parameter_dimensions.py
```

`num_dmpls` controls optional dynamic shape coefficients. The main BODIESReg
pipeline leaves this as `None`, so DMPLs are disabled. Keep this default unless
you intentionally add DMPL-based fitting or transfer for a compatible SMPL or
SMPL-H workflow.

## Step 2: Unit Normalization And Alignment

Raw scan units are often unknown. BODIESReg estimates whether the scan is in meters, centimeters, or millimeters using the largest robust mesh extent. Extents below `10` are interpreted as meters, extents from `10` up to but excluding `500` as centimeters, and extents of at least `500` as millimeters. These boundaries separate the expected numerical ranges of full-body scans. Set `INPUT_UNIT` to `"m"`, `"cm"`, or `"mm"` when the unit is known or the scan is incomplete.

Unit conversion is applied directly:

```text
vertices_m = vertices_raw * unit_scale_to_meters
```

No centroid shift is used for unit conversion. Units and translation must be scaled together.

After conversion, automatic detection checks that the robust scan extent lies between `0.5` and `3.0` meters. Values outside this range stop the run with a message requesting an explicit `INPUT_UNIT`. An explicit unit is always respected, although an implausible extent produces a warning.

After unit conversion, the input mesh is aligned to the SMPL frame. The transform is saved as:

```text
transformation.json
```

Manual mode may add a second transform from the vertex aligner:

```text
transformation_UI.json
```

The forward and inverse order are explained in [Coordinate Frames And Transformations](#coordinate-frames-and-transformations).

## Step 3-5: Auto Mode

Auto mode is selected with:

```python
MODE = "auto"
```

Auto mode does three things:

1. renders front and side mesh projections
2. estimates 2D pose landmarks in those projections with MediaPipe
3. combines the two projected views into 3D keypoint coordinates, then fits SMPL joints with VPoser-based inverse kinematics

Auto mode is fastest when the scan pose is clear and MediaPipe landmarks are reasonable. It can fail on severe contact, unusual poses, or missing body parts. In those cases, use manual mode.

## Step 3-5: Manual Mode

Manual mode is selected with:

```python
MODE = "manual"
```

Manual mode opens three tools.

## Manual Tools

Manual mode uses three small tools before full-body optimization. Each tool handles one part of the problem: coarse alignment, pose initialization, and local correspondence.

### Vertex Aligner

The vertex aligner adjusts scan position, rotation, and scale in the SMPL frame. It is useful when the automatic Step 2 alignment is close but not good enough.

The returned UI transform is stored separately from the base transform. This matters because the final inverse mapping must undo both transforms in reverse order.

Tutorial video: [Aligner](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/aligner.mp4)

[![Aligner tutorial](assets/images/thumb_aligner.jpg)](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/aligner.mp4)

Typical use:

- align the scan and template roughly by eye
- use X, Y, Z, and Free views to inspect overlap
- click Apply when scan and template are close enough for pose editing

### Pose Editor

The pose editor lets the user drag SMPL joints to better match the scan. The edited landmarks are passed to inverse-kinematics pose fitting.

Tutorial video: [Pose editor](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/pose_editor.mp4)

[![Pose editor tutorial](assets/images/thumb_pose_editor.jpg)](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/pose_editor.mp4)

Typical use:

- drag major joints first, especially shoulders, elbows, hips, knees, and wrists
- focus on pose direction, not exact surface fit
- close the editor when the skeleton matches the scan pose well enough

### Correspondence Selector

The correspondence selector lets the user mark matching body regions on the scan and SMPL mesh. These manual correspondences act as local anchors before global Chamfer fitting.

Tutorial video: [Correspondence selector](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/correspondence_selector.mp4)

[![Correspondence selector tutorial](assets/images/thumb_correspondence_selector.jpg)](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/correspondence_selector.mp4)

Typical use:

- select the same body region on target and template
- append each correspondence group before selecting the next region
- use clear body regions first, such as torso, upper arms, thighs, and lower legs

## Step 6: Full-Body Optimization

Step 6 fits SMPL vertices to the aligned scan.

Loss terms:

- base loss: geometric fit between SMPL vertices and scan vertices
- regularization loss: penalty for moving parameters away from the initialization

Higher `param_weights` mean stronger penalty for changing that parameter. These weights do not directly tell Adam where to search. They affect the loss function by making some parameter changes more expensive.

Chamfer direction depends on runtime:

- CPU default: `smpl_to_scan`
- CUDA default: bidirectional
- MPS/CPU-safe mode: conservative settings

The implementation uses chunked `torch.cdist` Chamfer to avoid allocating one full distance matrix.

Optimizer schedule:

```text
Adam iterations = NUM_ADAM_ITERATIONS
LBFGS iterations = NUM_ITERATIONS - NUM_ADAM_ITERATIONS
```

Use Adam-only for conservative behavior:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 500
```

Use Adam plus LBFGS for faster final convergence:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
```

## Step 7: Dense Correspondence

After Step 6, the pipeline finds one input vertex for each SMPL vertex. This gives ordered target vertices for final fine tuning and saved error files.

The current correspondence search is spatial filtering, not KD-tree search.

## Step 8: Fine Tuning

Step 8 optimizes against ordered dense correspondences from Step 7.

Set the budget in `scripts/main.py`:

```python
FINE_TUNE_ITERATIONS = 1000
```

Use fewer iterations for tests. Use more iterations for final runs when visual quality still improves.

## Step 9: Save Results

Outputs are saved under:

```text
results/<mesh_name>/
```

Coordinate-frame summary:

- SMPL frame is the internal frame used during registration.
- Original frame is the input scan coordinate system, in the original scan units.
- `transformation.json` maps original frame to SMPL frame.
- `transformation_UI.json` stores the extra manual alignment from the vertex aligner, when used.

See [Coordinate Frames And Transformations](#coordinate-frames-and-transformations) for the transform order.

Common files:

```text
results/<mesh_name>/
|-- parameters.pt                          # optimized SMPL-family parameters
|-- faces.npy                              # selected model's triangle topology
|-- aligned_vertices.npy                   # target vertices in SMPL frame
|-- smpl_vertices.npy                      # registered SMPL vertices in SMPL frame
|-- transformed_smpl_vertices.npy          # registered SMPL vertices in original frame
|-- registered_vertices_original_frame.npy # matched scan vertices in original frame
|-- correspondence_aligned_smpl.npy        # SMPL-to-aligned-target correspondence
|-- correspondence_original_smpl.npy       # SMPL-to-original-target correspondence
|-- joints_smpl.json                       # joints in SMPL frame
|-- joints_original.json                   # joints in original frame
|-- transformation.json                    # base original-to-SMPL transform
|-- transformation_UI.json                 # optional manual UI transform
|-- v2v_error.txt                          # SMPL-frame vertex error
|-- v2v_error_original.txt                 # original-frame vertex error
|-- front_view.png                         # front projection used by auto mode
|-- side_view.png                          # side projection used by auto mode
|-- original_registration_cloud.png        # final original-frame overlay
|-- error.png                              # error visualization
`-- segmentation.json                      # registered segmentation
```

File meanings:

| File | Meaning |
| --- | --- |
| `parameters.pt` | Optimized SMPL, SMPL-H, or SMPL-X parameters. Use this to reload the registered body model. |
| `faces.npy` | Triangle topology from the selected body model, compatible with the saved SMPL-family vertices. |
| `aligned_vertices.npy` | Downsampled target vertices in SMPL frame, reordered by correspondence to match SMPL vertex order. |
| `smpl_vertices.npy` | Registered SMPL vertices in SMPL frame. |
| `transformed_smpl_vertices.npy` | Registered SMPL vertices mapped back to the original scan frame. |
| `registered_vertices_original_frame.npy` | Matched scan vertices in original frame, obtained from `original_vertices[correspondence]`. |
| `joints_smpl.json` | Registered SMPL joints in SMPL frame. |
| `joints_original.json` | Registered SMPL joints mapped back to original scan frame. |
| `transformation.json` | Base transform from original scan frame to SMPL frame. |
| `transformation_UI.json` | Extra manual transform from vertex aligner. This file is saved only when manual UI alignment is used. |
| `correspondence_aligned_smpl.npy` | Correspondence between SMPL vertices and aligned target vertices in SMPL frame. |
| `correspondence_original_smpl.npy` | Correspondence between SMPL vertices and original target vertices. |
| `v2v_error.txt` | Per-vertex error in SMPL frame. Useful for internal checks. |
| `v2v_error_original.txt` | Per-vertex error in original scan frame. This is usually the most meaningful error for users. |
| `front_view.png`, `side_view.png` | Projection images used during automatic pose detection. |
| `original_registration_cloud.png` | Overlay of matched scan vertices and registered SMPL vertices in original frame. |
| `segmentation.json` | SMPL segmentation mapped to the registered output. |

Use `v2v_error_original.txt` when reporting practical registration error in the scan coordinate system. Use `v2v_error.txt` when a check must stay in SMPL frame.

Unit convention:

- `aligned_vertices.npy`, `smpl_vertices.npy`, `joints_smpl.json`, and `v2v_error.txt` are in SMPL frame.
- `registered_vertices_original_frame.npy`, `transformed_smpl_vertices.npy`, `joints_original.json`, and `v2v_error_original.txt` are in the original scan frame and original scan units.

This distinction is important. The pipeline may normalize units internally, but final original-frame outputs are mapped back to the coordinate system and units of the input scan.

## Runtime Settings

Device selection:

```bash
BODIESREG_DEVICE=cpu python scripts/main.py
BODIESREG_DEVICE=cuda python scripts/main.py
BODIESREG_DEVICE=mps python scripts/main.py
```

Disable MPS:

```bash
BODIESREG_DISABLE_MPS=1 python scripts/main.py
```

Thread mode:

```bash
BODIESREG_THREAD_MODE=safe python scripts/main.py
BODIESREG_THREAD_MODE=balanced python scripts/main.py
BODIESREG_THREAD_MODE=max python scripts/main.py
```

Recommended use:

- `safe`: most stable, one CPU thread
- `balanced`: moderate CPU use
- `max`: benchmarking only

Advanced downsampling override:

BODIESReg chooses a hardware-aware registration point count automatically. To override it for speed or quality experiments:

```bash
BODIESREG_DOWNSAMPLING=10000 python scripts/main.py
```

Use `BODIESREG_DOWNSAMPLING=0` to disable this runtime downsampling override.

## Reusing Parameters And Transformations

Saved parameters and transformations are useful when one registration should initialize later registrations.

Use:

```python
CUSTOM_PARAMETERS = "./results/example/parameters.pt"
CUSTOM_TRANSFORMATION = "./results/example/transformation.json"
CUSTOM_TRANSFORMATION_UI = "./results/example/transformation_UI.json"
```

Use cases:

- start from a non-standard pose instead of the default AMASS pose
- reuse one careful manual registration as initialization for similar scans
- batch-process scans acquired in a similar scanner coordinate system

Recommended batch workflow:

1. Register one representative scan manually.
2. Inspect the result.
3. Reuse its `parameters.pt`, `transformation.json`, and optional `transformation_UI.json`.
4. Run later scans in automatic mode.

This works best when scans have similar pose and similar coordinate system. Small translation, rotation, and height differences are acceptable because optimization can still correct them.

Important caveat:

Do not use `CUSTOM_PARAMETERS` alone for scanner-batch initialization. Even when poses are similar, Step 2 may choose a different original-to-SMPL alignment for each scan, including a different 180-degree flip. If the pose parameters come from one alignment but the new scan uses another alignment, registration can fail.

For batch processing, use one of these two options:

- no custom initialization
- `CUSTOM_PARAMETERS`, `CUSTOM_TRANSFORMATION`, and `CUSTOM_TRANSFORMATION_UI` together

If the representative registration did not use the manual vertex aligner, set:

```python
CUSTOM_TRANSFORMATION_UI = None
```

The saved base transformation is still required when reusing custom parameters across scans from the same setup.

## Batch Processing

Use `scripts/batch_processor.py` for larger datasets.

Important settings:

```python
BATCH_PARALLEL = True
BATCH_WORKERS = None
BATCH_DEVICE = "cpu"
BATCH_THREAD_MODE = "safe"
INPUT_UNIT = "auto"
BATCH_SKIP_COMPLETED = True
BATCH_USE_LOCKFILES = True
```

Lock files prevent duplicate processing when several workers or launchers see the same input folder.

Batch state:

```text
results/.batch_state/
|-- file_list.txt                  # files discovered for this batch
|-- locks/                         # active worker lock files
|-- done/                          # completed scan markers
|-- logs/                          # per-scan stdout, stderr, and traceback
`-- batch_summary.csv              # one-row summary per scan
```

If a process crashes, a lock can remain. Remove only stale lock files:

```bash
rm results/.batch_state/locks/*.lock
```

`done/` stores successful scans. Delete it only when rerunning completed files.

Batch output is intentionally quieter than `scripts/main.py`. The terminal shows start, done, failed, and final count messages. Full details go to the per-file log under `results/.batch_state/logs/`.

If a file fails, first open its log. The log usually tells whether the problem was a missing result folder, a missing model file, a parameter/model mismatch, or a native crash. The summary CSV records file name, status, runtime, and log path.

## Create A Custom Pose

Run:

```bash
python extra/create_new_pose.py
```

This script opens the pose editor on a default SMPL-family template. The user drags joints manually, then the script optimizes body parameters to match the edited joint locations.

Edit the user configuration at the top of the file:

```python
MODEL_NAME = "smpl"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "subject01.obj"
GENDER = "neutral"
SAVE_NAME = "custom_pose"
```

The input file name is used to choose the result folder. The scan itself is not registered by this script.

Outputs are saved under:

```text
results/<mesh_name>/
|-- custom_pose_params.pt
`-- custom_pose.obj
```

The parameter file can be reused as an initial pose, a teaching example, or a manually created annotation target.

The pose editor also supports reference images. Double-click the XZ or YZ view to load a background image, then adjust image position and scale with the image controls. This helps when a desired pose is easier to specify from an image than from a scan.

## Visualize Saved Registration

Run:

```bash
python scripts/load_registered_data.py
```

Use this script when a saved result needs to be inspected without rerunning registration.

It loads:

- `parameters.pt`
- `aligned_vertices.npy`
- `smpl_vertices.npy`
- `transformed_smpl_vertices.npy`
- `registered_vertices_original_frame.npy`
- `joints_smpl.json`
- `joints_original.json`

It then shows the main consistency checks:

- registered SMPL vertices and joints in SMPL frame
- matched original scan vertices and joints in original frame
- transformed SMPL vertices and joints in original frame

This is the fastest way to debug frame errors. If `transformed_smpl_vertices.npy` overlaps the original scan but `joints_original.json` is shifted, the issue is usually in joint inverse transformation. If both are shifted, inspect `transformation.json` and `transformation_UI.json`.

Edit the user configuration at the top of the file:

```python
MODEL_NAME = "smplh"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "subject01.obj"
GENDER = "neutral"
```

## Post-Processing

Post-processing reads saved registration outputs and writes measurement data.

Run:

```bash
python scripts/post_processor.py
```

Available quantities:

```python
COMPUTE_QUANTITIES = ["lengths", "volumes", "cross_sections"]
```

Cross-section requests are set in `CROSS_SECTION_REQUESTS`. Use relative positions such as `0.50` for mid-segment measurements.

## Segment Error Analysis

Run:

```bash
python error_analysis/error_analysis.py
```

Set:

```python
MODEL_NAME = "smplh"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = ""
```

Empty `OBJ_FILE_NAME` means batch analysis over all mesh files in `INPUT_DIR`.

The script reads `v2v_error.txt` from each result folder, groups errors by segmentation JSON, and writes:

```text
error_analysis/segment_error_results/
|-- segment_error_summary.csv
|-- segment_error_summary.md
|-- segment_error_table.tex
`-- failed_files.txt
```

SMPL and SMPL-H use:

```text
support_data/json_files/smpl_vert_segmentation.json
```

SMPL-X uses:

```text
support_data/json_files/smplx_vert_segmentation.json
```

## Extra Tools

The `extra/` folder contains optional utilities for preparing meshes, creating poses, exporting data, and reusing registration results.

```text
extra/
|-- blender_results.py  # Blender overlay of original scan and registered SMPL
|-- chi3d_smplx_extractor.py  # CHI3D SMPL-X JSON to colored point clouds
|-- create_new_pose.py  # create and save a custom SMPL-family pose
|-- mesh_upsampler.py   # increase triangle-mesh resolution
|-- npy_exporter.py     # export NPY vertices to OBJ, PLY, or STL
|-- repose.py           # copy pose from one registration to another
`-- reshape.py          # copy shape from one registration to another
```

### Blender Results Viewer

Run:

```bash
blender --python extra/blender_results.py
```

Edit the user configuration at the top of the file:

```python
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "subject01.obj"
RESULT_NAME = None
```

The script loads:

- original scan mesh from `INPUT_DIR / OBJ_FILE_NAME`
- registered SMPL vertices from `results/<mesh_name>/transformed_smpl_vertices.npy`
- model-specific faces from `results/<mesh_name>/faces.npy`
- optional segmentation from `results/<mesh_name>/segmentation.json`

Default display:

- original scan as blue points
- registered SMPL as red mesh

Display modes:

```python
ORIGINAL_DISPLAY_MODE = "points"      # "points", "wireframe", or "solid"
REGISTERED_DISPLAY_MODE = "solid"     # "points", "wireframe", or "solid"
```

Large scans can be displayed as a downsampled point cloud:

```python
DOWNSAMPLE_ORIGINAL = True
ORIGINAL_TARGET_POINTS = 10000
```

The viewer normalizes the Blender display to meters and centers the scene for inspection. This display normalization does not change saved result files.

Scan parts can be hidden using registered SMPL segment boxes:

```python
SCAN_PARTS_TO_HIDE = ["head"]
SCAN_PART_HIDE_MARGIN = 0.02
```

This scan-part removal is approximate because the raw scan has no direct segmentation.

### CHI3D SMPL-X Extractor

Run:

```bash
python extra/chi3d_smplx_extractor.py
```

Use this script to construct colored point clouds from CHI3D train SMPL-X JSON files.

Edit:

```python
TRAIN_JSON_ROOT = "./datasets/chi3d/train"
SMPLX_MODEL_DIR = "./smplx_body_models/smplx"
OUTPUT_DIR = "./data/chi3d_smplx_point_clouds"
```

Expected common input layout:

```text
datasets/chi3d/train/
|-- s03/
|   `-- smplx/
|       `-- action_name.json
`-- s04/
    `-- smplx/
        `-- action_name.json
```

Outputs are saved as colored PLY and OBJ point clouds:

```text
data/chi3d_smplx_point_clouds/
|-- ply/
`-- obj/
```

By default the script writes point clouds without faces. Set:

```python
WRITE_FACES = True
```

only when mesh faces are needed for another viewer.

### Mesh Upsampler

Run:

```bash
python extra/mesh_upsampler.py
```

Use this script to increase triangle-mesh density through midpoint subdivision. Edit:

```python
INPUT_MESH_PATH = "./data/low_resolution.obj"
OUTPUT_OBJ_PATH = "./data/high_resolution.obj"
TARGET_VERTICES = 10000
```

The input must contain triangle faces. Subdivision adds vertices on the existing surface but cannot recover missing geometric detail. Open3D may return a vertex count close to, rather than exactly equal to, the requested count.

### NPY Exporter

Run:

```bash
python extra/npy_exporter.py
```

Use this script to export an `(N, 3)` NumPy vertex array to OBJ, PLY, or STL:

```python
INPUT_NPY_PATH = "./results/subject01/transformed_smpl_vertices.npy"
OUTPUT_PATH = "./data/subject01.obj"
OUTPUT_FORMAT = "obj"
FACES_NPY_PATH = "./results/subject01/faces.npy"
```

OBJ and PLY can store vertices without faces. STL requires `FACES_NPY_PATH`. Faces are also optional for OBJ and PLY mesh output.

### Repose

Run:

```bash
python extra/repose.py
```

Use this when one registered subject should keep its body shape but adopt another registration's pose.

Edit:

```python
SOURCE_OBJ_FILE_NAME = "source.obj"
POSE_DONOR_OBJ_FILE_NAME = "pose_donor.obj"
```

The script loads:

- source `parameters.pt`
- donor `parameters.pt`
- source `transformation.json`
- optional source `transformation_UI.json`

By default it copies:

```python
POSE_KEYS_TO_COPY = ["root_orient", "pose_body", "pose_hand", "trans"]
```

Remove `"trans"` if the source should keep its own global translation in SMPL frame.

Outputs are saved under:

```text
results/<source>/reposed_to_<pose_donor>/
|-- parameters.pt
|-- smpl_vertices.npy
|-- transformed_smpl_vertices.npy
|-- smpl_vertices.obj
|-- transformed_smpl_vertices.obj
`-- before_after_repose_original_frame.png
```

`smpl_vertices.npy` is in SMPL frame. `transformed_smpl_vertices.npy` is mapped back to the source original frame.

### Reshape

Run:

```bash
python extra/reshape.py
```

Use this when one registered subject should keep its pose but adopt another registration's body shape.

Edit:

```python
SOURCE_OBJ_FILE_NAME = "source.obj"
SHAPE_DONOR_OBJ_FILE_NAME = "shape_donor.obj"
```

By default it copies:

```python
SHAPE_KEYS_TO_COPY = ["betas"]
```

Add `"dmpls"` only if DMPL transfer is intended and both registrations use a compatible SMPL-family model.

Outputs are saved under:

```text
results/<source>/reshaped_to_<shape_donor>/
|-- parameters.pt
|-- smpl_vertices.npy
|-- transformed_smpl_vertices.npy
|-- smpl_vertices.obj
|-- transformed_smpl_vertices.obj
`-- before_after_reshape_original_frame.png
```

`smpl_vertices.npy` is in SMPL frame. `transformed_smpl_vertices.npy` is mapped back to the source original frame.

## Developer Checks

These checks are useful after editing GUI or utility code.

Run the test suite:

```bash
python -m pytest tests
```

Run Python syntax checks:

```bash
python -m py_compile scripts/*.py utils_python/utils_*.py error_analysis/*.py extra/*.py
```

These checks do not validate registration quality. They catch broken imports, syntax errors, and missing module-level dependencies before running a longer pipeline.

## Practical Defaults

For first tests:

```python
MODE = "auto"
NUM_ITERATIONS = 20
NUM_ADAM_ITERATIONS = 10
FINE_TUNE_ITERATIONS = 100
```

For better final runs:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
FINE_TUNE_ITERATIONS = 1000
```

For manual mode stability:

```bash
BODIESREG_DEVICE=cpu BODIESREG_DISABLE_MPS=1 BODIESREG_THREAD_MODE=safe python scripts/main.py
```

## Common Failure Modes

Missing model file:

- check `support_data/body_models/`
- make sure selected `MODEL_NAME` and `GENDER` match downloaded filenames
- keep only one matching file for each model and gender

Wrong saved parameters:

- `CUSTOM_PARAMETERS` must match selected body model family
- SMPL, SMPL-H, and SMPL-X have different parameter dimensions

Open3D GUI crash:

- use CPU-safe manual mode
- on Linux, `BODIESREG_GUI_BACKEND=auto` uses X11/XWayland for manual GUI workers when Wayland and `DISPLAY` are both present
- if Open3D still crashes with `Segmentation fault (core dumped)`, run `echo $XDG_SESSION_TYPE`; for `wayland`, log in with an Xorg session and rerun manual mode
- advanced override: `BODIESREG_GUI_BACKEND=wayland` keeps Wayland, `BODIESREG_GUI_BACKEND=x11` forces X11/XWayland
- clear stale Python cache if old GUI code appears

MPS error:

- force CPU with `BODIESREG_DEVICE=cpu BODIESREG_DISABLE_MPS=1`

Bad auto pose:

- switch to manual mode
- use pose editor and correspondence selector

## Development Notes

Open3D works with NumPy arrays. PyTorch optimization works with tensors. Transfers between NumPy and tensors are expected at pipeline boundaries. Avoid adding `.cpu().numpy()` or `.item()` calls inside optimization loops unless needed for logging.

The project avoids KD-tree fitting in the optimization path. Chamfer distance remains the geometric fitting loss.
