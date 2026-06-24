# BODIESReg User Manual

This manual explains how the registration pipeline works and which settings usually matter. It is meant for users who already completed installation and ran one example.

## Table Of Contents

- [Main Entry Points](#main-entry-points)
- [Core Settings In `scripts/main.py`](#core-settings-in-scriptsmainpy)
- [Pipeline Overview](#pipeline-overview)
- [Step 1: Load Body Model And Initial Parameters](#step-1-load-body-model-and-initial-parameters)
- [Step 2: Unit Normalization And Alignment](#step-2-unit-normalization-and-alignment)
- [Step 3-5: Auto Mode](#step-3-5-auto-mode)
- [Step 3-5: Manual Mode](#step-3-5-manual-mode)
- [Step 6: Full-Body Optimization](#step-6-full-body-optimization)
- [Step 7: Dense Correspondence](#step-7-dense-correspondence)
- [Step 8: Fine Tuning](#step-8-fine-tuning)
- [Step 9: Save Results](#step-9-save-results)
- [Runtime Settings](#runtime-settings)
- [Reusing Parameters And Transformations](#reusing-parameters-and-transformations)
- [Batch Processing](#batch-processing)
- [Post-Processing](#post-processing)
- [Segment Error Analysis](#segment-error-analysis)
- [Common Failure Modes](#common-failure-modes)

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
python error_analysis/categorized_segment_analysis.py
```

## Core Settings In `scripts/main.py`

Model and data:

```python
MODEL_NAME = "smplh"          # "smpl", "smplh", or "smplx"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "subject01.obj"
GENDER = "neutral"
MODE = "auto"                 # "auto" or "manual"
```

Optimization:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
FINE_TUNE_ITERATIONS = 1000
DOWNSAMPLING = None
```

Optional reuse:

```python
CUSTOM_PARAMETERS = None
CUSTOM_TRANSFORMATION = None
CUSTOM_TRANSFORMATION_UI = None
```

## Pipeline Overview

The main registration work happens in `scripts/pipeline_runner.py`.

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

## Step 1: Load Body Model And Initial Parameters

The pipeline loads SMPL, SMPL-H, or SMPL-X using `MODEL_NAME` and `GENDER`.

Model files are expected under:

```text
support_data/
|-- body_models/
|   |-- smpl/
|   |   `-- neutral/
|   |       `-- basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
|   |-- smplh/
|   |   `-- neutral/
|   |       `-- model.npz
|   |-- smplx/
|   |   `-- neutral/
|   |       `-- model.npz
|   `-- dmpls/
|       `-- neutral/
|           `-- model.npz
|-- pretrained_models/
|   |-- pose_landmarker_heavy.task
|   `-- amass_sample.npz
`-- vposer_v2_05/
    |-- V02_05.yaml
    `-- snapshots/
        `-- V02_05_epoch=08_val_loss=0.03.ckpt
```

Initial parameters come from one of two places:

1. default AMASS/sample parameters in `support_data/pretrained_models/`
2. user-provided `CUSTOM_PARAMETERS`

If `CUSTOM_PARAMETERS` is used, tensor shapes are checked against the selected model before calling the body model. This catches common errors such as loading SMPL-H parameters with an SMPL-X model.

## Step 2: Unit Normalization And Alignment

Raw scan units are often unknown. BODIESReg estimates whether the scan is in meters, centimeters, or millimeters using robust mesh extent. It then converts coordinates to meters.

Unit conversion is applied directly:

```text
vertices_m = vertices_raw * unit_scale_to_meters
```

No centroid shift is used for unit conversion. Units and translation must be scaled together.

After unit conversion, the input mesh is aligned to the SMPL frame. The transform is saved as:

```text
transformation.json
```

Manual mode may add a second transform from the vertex aligner:

```text
transformation_UI.json
```

Forward order:

```text
transformation first, then transformation_UI
```

Inverse order:

```text
transformation_UI inverse first, then transformation inverse
```

## Step 3-5: Auto Mode

Auto mode is selected with:

```python
MODE = "auto"
```

Auto mode does three things:

1. renders mesh projections
2. estimates pose landmarks with MediaPipe
3. fits SMPL joints to detected landmarks using VPoser-based pose correction

Auto mode is fastest when the scan pose is clear and MediaPipe landmarks are reasonable. It can fail on severe contact, unusual poses, or missing body parts. In those cases, use manual mode.

## Step 3-5: Manual Mode

Manual mode is selected with:

```python
MODE = "manual"
```

Manual mode opens three tools.

### Vertex Aligner

The vertex aligner adjusts scan position, rotation, and scale in the SMPL frame. It is useful when the automatic Step 2 alignment is close but not good enough.

The returned UI transform is stored separately from the base transform. This matters because the final inverse mapping must undo both transforms in reverse order.

### Pose Editor

The pose editor lets the user drag SMPL joints to better match the scan. The edited landmarks are passed to inverse-kinematics pose fitting.

### Correspondence Selector

The correspondence selector lets the user mark matching body regions on the scan and SMPL mesh. These manual correspondences act as local anchors before global Chamfer fitting.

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

Coordinate frames:

- SMPL frame is the internal frame used during registration.
- Original frame is the input scan coordinate system, in the original scan units.
- `transformation.json` maps original frame to SMPL frame.
- `transformation_UI.json` stores the extra manual alignment from the vertex aligner, when used.

Forward order is:

```text
transformation.json, then transformation_UI.json
```

Inverse order is:

```text
transformation_UI.json inverse, then transformation.json inverse
```

Common files:

```text
results/<mesh_name>/
|-- parameters.pt                          # optimized SMPL-family parameters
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

## Runtime Settings

Device selection:

```bash
FASTREG_DEVICE=cpu python scripts/main.py
FASTREG_DEVICE=cuda python scripts/main.py
FASTREG_DEVICE=mps python scripts/main.py
```

Disable MPS:

```bash
FASTREG_DISABLE_MPS=1 python scripts/main.py
```

Thread mode:

```bash
FASTREG_THREAD_MODE=safe python scripts/main.py
FASTREG_THREAD_MODE=balanced python scripts/main.py
FASTREG_THREAD_MODE=max python scripts/main.py
```

Recommended use:

- `safe`: most stable, one CPU thread
- `balanced`: moderate CPU use
- `max`: benchmarking only

Downsampling override:

```bash
FASTREG_DOWNSAMPLING=10000 python scripts/main.py
```

In `scripts/main.py`, `DOWNSAMPLING = None` means runtime defaults are used.

## Reusing Parameters And Transformations

For scans from the same scanner setup, a saved transform can give a good first alignment without recalculating Step 2.

Use:

```python
CUSTOM_PARAMETERS = "./results/example/parameters.pt"
CUSTOM_TRANSFORMATION = "./results/example/transformation.json"
CUSTOM_TRANSFORMATION_UI = "./results/example/transformation_UI.json"
```

Use `CUSTOM_PARAMETERS` when a previous registration is a good initialization. Use saved transforms when several scans share the same coordinate system.

## Batch Processing

Use `scripts/batch_processor.py` for larger datasets.

Important settings:

```python
BATCH_PARALLEL = True
BATCH_WORKERS = None
BATCH_DEVICE = "cpu"
BATCH_THREAD_MODE = "safe"
BATCH_SKIP_COMPLETED = True
BATCH_USE_LOCKFILES = True
```

Lock files prevent duplicate processing when several workers or launchers see the same input folder.

Batch state:

```text
results/.batch_state/
|-- file_list.txt                  # files discovered for this batch
|-- locks/                         # active worker lock files
`-- done/                          # completed scan markers
```

If a process crashes, a lock can remain. Remove only stale lock files:

```bash
rm results/.batch_state/locks/*.lock
```

`done/` stores successful scans. Delete it only when rerunning completed files.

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
python error_analysis/categorized_segment_analysis.py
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
FASTREG_DEVICE=cpu FASTREG_DISABLE_MPS=1 FASTREG_THREAD_MODE=safe python scripts/main.py
```

## Common Failure Modes

Missing model file:

- check `support_data/body_models/`
- make sure selected `MODEL_NAME` and `GENDER` match folder names
- keep one model file per model/gender folder

Wrong saved parameters:

- `CUSTOM_PARAMETERS` must match selected body model family
- SMPL, SMPL-H, and SMPL-X have different parameter dimensions

Open3D GUI crash:

- use CPU-safe manual mode
- clear stale Python cache if old GUI code appears

MPS error:

- force CPU with `FASTREG_DEVICE=cpu FASTREG_DISABLE_MPS=1`

Bad auto pose:

- switch to manual mode
- use pose editor and correspondence selector

## Development Notes

Open3D works with NumPy arrays. PyTorch optimization works with tensors. Transfers between NumPy and tensors are expected at pipeline boundaries. Avoid adding `.cpu().numpy()` or `.item()` calls inside optimization loops unless needed for logging.

The project avoids KD-tree fitting in the optimization path. Chamfer distance remains the geometric fitting loss.
