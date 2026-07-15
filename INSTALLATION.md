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

### Windows long-path fallback

If Windows reports a long filename error during `conda env create -f environment.yml`,
extract the repository to a short path such as `C:\src\BODIESReg` and install with
manual conda plus pip:

```powershell
cd C:\src\BODIESReg
conda create -n BODIESReg python=3.10
conda activate BODIESReg
pip install -r requirements.txt
python -m pip install --no-build-isolation chumpy==0.70
```

This avoids many Windows path-length failures caused by deeply nested pip
temporary files. If the error mentions Windows long path support even from a
short path, enable long paths from an Administrator PowerShell and restart:

```powershell
Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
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
support_data/body_models/smpl/basicmodel_f_lbs_10_207_0_v1.1.0.pkl
support_data/body_models/smpl/basicmodel_m_lbs_10_207_0_v1.1.0.pkl
support_data/body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
support_data/body_models/smplh/female/model.npz
support_data/body_models/smplh/male/model.npz
support_data/body_models/smplh/neutral/model.npz
# or, for the SMPL-H 300-beta download:
support_data/body_models/smplh/SMPLH_FEMALE.npz
support_data/body_models/smplh/SMPLH_MALE.npz
support_data/body_models/smplh/SMPLH_NEUTRAL.npz
support_data/body_models/smplx/SMPLX_FEMALE.npz
support_data/body_models/smplx/SMPLX_MALE.npz
support_data/body_models/smplx/SMPLX_NEUTRAL.npz
support_data/body_models/dmpls/{gender}/model.npz
support_data/pose_detector/pose_landmarker_heavy.task
support_data/vposer_v2_05/V02_05.yaml
support_data/vposer_v2_05/snapshots/V02_05_epoch=08_val_loss=0.03.ckpt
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
