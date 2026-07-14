# Installation

Recommended Python version: `3.10`.

BODIESReg depends on PyTorch, Open3D, PyMeshLab, MediaPipe, NumPy, SciPy, Matplotlib, and a small set of supporting packages. The tested dependency versions are pinned in `requirements.txt`; keep these pins unless you are intentionally retesting the optimizer stack.

## 1. Create Environment

Using conda:

```bash
conda env create -f environment.yml
conda activate BODIESReg
python -m pip install --no-build-isolation chumpy==0.70
```

Or create your own Python 3.10 environment:

```bash
conda create -n BODIESReg python=3.10
conda activate BODIESReg
```

## 2. Install Project Dependencies

```bash
pip install -r requirements.txt
python -m pip install --no-build-isolation chumpy==0.70
```

`chumpy` is required when loading older SMPL `.pkl` model files. Install it as
the separate command above because its legacy setup can fail under modern pip
build isolation.

This installs `torch==2.8.0`, which is the version used to validate the current LBFGS pose-fitting behavior.

## 3. Install Support Data

Model files are not redistributed with this repository. Download SMPL, SMPL-H, SMPL-X, VPoser 2.0, and the MediaPipe pose landmarker from the official sources and follow their licenses.

Expected folder pattern:

```text
support_data/body_models/smpl/{gender}/model_file.pkl
support_data/body_models/smplh/{gender}/model.npz
support_data/body_models/smplx/{gender}/model.npz
support_data/pose_detector/pose_landmarker_heavy.task
support_data/vposer_v2_05/V02_05.yaml
support_data/vposer_v2_05/snapshots/V02_05_epoch=08_val_loss=0.03.ckpt
```

Each model/gender folder should contain exactly one `.pkl` or `.npz` model file.

## 4. Verify Installation

```bash
python -c "import torch; assert torch.__version__.startswith('2.8.0'), torch.__version__; print(torch.__version__)"
python -c "import open3d; print(open3d.__version__)"
python -c "import pymeshlab; print(pymeshlab.__version__)"
python -c "import mediapipe; print(mediapipe.__version__)"
python -c "import mediapipe.framework"
python scripts/main.py
```

## Notes

- Use Python 3.10 for best compatibility.
- Keep `torch==2.8.0` until the pose optimizer is retested against newer PyTorch versions.
- PyMeshLab is required for scan downsampling. It preserves noisy MRI-like mesh structure better than Open3D-only quadric decimation in this pipeline.
- If manual GUI mode is unstable on macOS, run with CPU-safe settings as documented in `README.md`.
- On Linux, manual Open3D GUI workers use `BODIESREG_GUI_BACKEND=auto`. Wayland sessions use X11/XWayland when `DISPLAY` is available, because Open3D can segfault on some Wayland setups.
