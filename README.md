# BODIESReg: Human Body Model Registration

## Overview

BODIESReg registers 3D human scans to parametric body models such as SMPL, SMPL-H, and SMPL-X. The pipeline supports automatic registration and manual correction tools for difficult scans and poses.

The priority is reliability. Defaults are conservative so the code runs on typical research workstations and laptops. Users can enable faster hardware settings when their machine is stable.

## Key Features

- Auto and manual registration workflows.
- SMPL, SMPL-H, and SMPL-X model loading.
- Open3D-based mesh handling and visualization.
- Chunked `torch.cdist` Chamfer loss for differentiable fitting.
- Optional Adam plus LBFGS optimization schedule.
- Post-processing tools for body measurements.
- CPU, CUDA, and Apple Silicon MPS runtime support.

## Basic Usage

Edit user settings in:

```bash
scripts/main.py
```

Then run:

```bash
conda activate FastReg
python scripts/main.py
```

Post-processing:

```bash
python scripts/post_processor.py
```

## Hardware Selection

BODIESReg chooses a device automatically:

1. CUDA GPU, if available.
2. Apple MPS, if available on Apple Silicon.
3. CPU fallback.

Environment variables currently use the `FASTREG_` prefix for backward compatibility.

Default:

```bash
python scripts/main.py
```

Force CPU:

```bash
FASTREG_DEVICE=cpu python scripts/main.py
```

Force CUDA:

```bash
FASTREG_DEVICE=cuda python scripts/main.py
```

Force MPS:

```bash
FASTREG_DEVICE=mps python scripts/main.py
```

Disable MPS and fall back to CPU when CUDA is unavailable:

```bash
FASTREG_DISABLE_MPS=1 python scripts/main.py
```

MPS can be fast on Apple Silicon, but some PyTorch operations may behave differently across versions. If a machine shows instability, use CPU.

## Thread Modes

`FASTREG_THREAD_MODE` controls CPU thread usage.

Safe mode:

```bash
FASTREG_THREAD_MODE=safe python scripts/main.py
```

Uses one CPU thread. Most stable. Best option if segmentation faults or native GUI/threading issues appear.

Balanced mode:

```bash
FASTREG_THREAD_MODE=balanced python scripts/main.py
```

Uses up to four CPU threads. Faster on many machines, usually still conservative.

Max mode:

```bash
FASTREG_THREAD_MODE=max python scripts/main.py
```

Uses all CPU cores. Best for benchmarking. Higher risk of thread contention or native-library instability.

Recommended policy:

- Use default settings first.
- If you need more speed, try `FASTREG_THREAD_MODE=balanced`.
- If segmentation faults occur, use `FASTREG_THREAD_MODE=safe`.
- Use `max` only for controlled experiments.

## Troubleshooting

### Stale Python Cache

If code was recently edited and Python still appears to run old behavior, for example an old GUI message or an old traceback line, remove stale bytecode caches:

```bash
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
```

Then run normally:

```bash
python scripts/main.py
```

During active development, this can also be used as a temporary check:

```bash
python -B scripts/main.py
```

`-B` tells Python not to use or write bytecode cache files. It should not be required for normal use after caches are cleaned.

## Optimization Settings

Step 6 registration settings live in `scripts/main.py`:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
FINE_TUNE_ITERATIONS = 1000
```

Meaning:

```text
LBFGS iterations = NUM_ITERATIONS - NUM_ADAM_ITERATIONS
```

Examples:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 500
```

Adam only.

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
```

450 Adam iterations, then 50 LBFGS iterations.

Users should tune these values based on scan quality, pose difficulty, and visual inspection.

## Batch Processing

For sequential or parallel batch registration, edit:

```text
scripts/batch_processor.py
```

Then run:

```bash
python scripts/batch_processor.py
```

Useful settings:

```python
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = ""          # empty means process every non-hidden file in INPUT_DIR
BATCH_PARALLEL = True
BATCH_WORKERS = None        # None uses automatic worker count
BATCH_DEVICE = "cpu"        # most reliable for many parallel workers
BATCH_THREAD_MODE = "safe"
```

Batch mode creates state files here:

```text
results/.batch_state/
  file_list.txt
  locks/
  done/
```

Meaning:

- `file_list.txt` records files discovered for batch.
- `locks/` prevents two workers or two launched batch processors from running same file.
- `done/` records successfully completed files, so reruns can skip completed work.

If a hard crash or segmentation fault leaves stale locks, delete lock files:

```bash
rm results/.batch_state/locks/*.lock
```

Do not delete `done/` unless you want completed files to run again.

For maximum hardware experiments:

```python
BATCH_DEVICE = "auto"       # or "cuda", "mps", "cpu"
BATCH_THREAD_MODE = "balanced"
BATCH_WORKERS = 4
```

If crashes happen, return to:

```python
BATCH_DEVICE = "cpu"
BATCH_THREAD_MODE = "safe"
```

## Model Files

Place body model files under `support_data/body_models`.

Each model and gender folder should contain exactly one model file:

- `.npz` for SMPL-H and SMPL-X style models.
- `.pkl` for classic SMPL models.

Examples:

```text
support_data/body_models/smplh/neutral/model.npz
support_data/body_models/smplx/male/model.npz
support_data/body_models/smpl/models/female/basicmodel_f_lbs_10_207_0_v1.1.0.pkl
```

If multiple model files exist in one model/gender folder, BODIESReg stops with a clear error.

## Installation

Recommended Python version: `3.10`.

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate BODIESReg
```

Install PyTorch separately before project dependencies. Choose the command from the official PyTorch installer for your platform:

- CPU
- NVIDIA CUDA
- macOS MPS

Then install remaining dependencies:

```bash
pip install -r requirements.txt
```

Model files are not redistributed with this project. Obtain SMPL, SMPL-H, and SMPL-X models from their official sources and follow their licenses.

## Notes On Data Transfers

Some transfers between PyTorch tensors and NumPy arrays are unavoidable because Open3D and GUI tools operate on NumPy data. These transfers are acceptable at pipeline boundaries.

Avoid adding tensor-to-NumPy conversions inside optimization loops. Device synchronization inside loops can slow CUDA or MPS execution.

## Dependencies

- PyTorch
- Open3D
- NumPy
- SciPy
- MediaPipe
- Matplotlib

## Acknowledgments

- SMPL, SMPL-H, and SMPL-X model authors.
- AMASS project.
- Open3D project.
- MediaPipe team.

## License

Check repository license and third-party model licenses before academic or commercial use.
