# Installation

Recommended Python version: `3.10`.

BODIESReg depends on PyTorch, Open3D, PyMeshLab, MediaPipe, NumPy, SciPy, Matplotlib, and a small set of supporting packages. PyTorch is installed separately because CPU, CUDA, and macOS MPS builds use different wheels.

## 1. Create Environment

Using conda:

```bash
conda env create -f environment.yml
conda activate BODIESReg
```

Or create your own Python 3.10 environment:

```bash
conda create -n BODIESReg python=3.10
conda activate BODIESReg
```

## 2. Install PyTorch

Install PyTorch using the command recommended by the official PyTorch installer for your platform:

```bash
pip install torch torchvision torchaudio
```

For NVIDIA CUDA, use the matching CUDA wheel from the PyTorch website. For macOS Apple Silicon, the standard PyTorch wheel includes MPS support.

## 3. Install Project Dependencies

```bash
pip install -r requirements.txt
```

## 4. Install Body Models

Model files are not redistributed with this repository. Download SMPL, SMPL-H, and SMPL-X from the official sources and follow their licenses.

Expected folder pattern:

```text
support_data/body_models/smpl/{gender}/model_file.pkl
support_data/body_models/smplh/{gender}/model.npz
support_data/body_models/smplx/{gender}/model.npz
```

For SMPL `.pkl` files, each model/gender folder should contain exactly one model file.

## 5. Verify Installation

```bash
python -c "import torch; print(torch.__version__)"
python -c "import open3d; print(open3d.__version__)"
python -c "import pymeshlab; print(pymeshlab.__version__)"
python -c "import mediapipe; print(mediapipe.__version__)"
python scripts/main.py
```

## Notes

- Use Python 3.10 for best compatibility.
- Keep PyTorch install separate from `requirements.txt`.
- PyMeshLab is required for scan downsampling. It preserves noisy MRI-like mesh structure better than Open3D-only quadric decimation in this pipeline.
- If manual GUI mode is unstable on macOS, run with CPU-safe settings as documented in `README.md`.
