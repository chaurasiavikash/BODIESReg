# BODIESReg

BODIESReg registers 3D human scans to SMPL, SMPL-H, and SMPL-X body models. It uses projection-based keypoint detection for pose-aligned initialization, then refines the body model with geometric optimization.

![BODIESReg registration pipeline](docs/assets/images/pipeline_overview_readme.jpg)

The pipeline supports automatic registration, manual correction for difficult scans, dataset processing, registration visualization, and post-registration body measurements.

## Table Of Contents

- [Installation](#installation)
- [Support Data](#support-data)
- [Quickstart](#quickstart)
- [Core Idea](#core-idea)
- [Pipeline Flow](#pipeline-flow)
- [Manual Tool Tutorials](#manual-tool-tutorials)
- [Register One Scan](#register-one-scan)
- [Register A Dataset Folder](#register-a-dataset-folder)
- [Visualize Saved Registration](#visualize-saved-registration)
- [Post-Processing](#post-processing)
- [Create A Custom Pose](#create-a-custom-pose)
- [Runtime Settings](#runtime-settings)
- [Optimization Settings](#optimization-settings)
- [Reusing Transformations](#reusing-transformations)
- [Repository Layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [User Manual](#more-details)
- [Contact](#contact)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)
- [License](#license)

## Installation

Recommended Python version: `3.10`.

Dependency versions are pinned in `requirements.txt`. Keep these pins unless you are intentionally retesting the optimizer stack; `torch==2.8.0` is required for the current validated LBFGS pose-fitting behavior.

### Option 1: Conda

```bash
conda env create -f environment.yml
conda activate BODIESReg
python -m pip install --no-build-isolation chumpy==0.70
```

If you created the environment manually, install the pinned dependencies:

```bash
pip install -r requirements.txt
python -m pip install --no-build-isolation chumpy==0.70
```

`chumpy` is installed as a separate post-step because older SMPL `.pkl` model
files require it during unpickling, but its legacy package setup can fail under
modern pip build isolation.

### Option 2: Python venv

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the pinned dependencies:

```bash
pip install -r requirements.txt
python -m pip install --no-build-isolation chumpy==0.70
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

If Windows reports a long filename or long path support error during install,
extract the repository to a short path such as `C:\src\BODIESReg` and use the
manual conda plus pip commands in [INSTALLATION.md](INSTALLATION.md).

## Support Data

Model files are not redistributed with this repository. Download them from the official sources and follow their licenses.

Required external files:

- **SMPL Models**: [Download SMPL Python v1.1.0](https://download.is.tue.mpg.de/download.php?domain=smpl&sfile=SMPL_python_v.1.1.0.zip)
- **SMPL-H Models**: [Download here](https://mano.is.tue.mpg.de/download.php)
- **SMPL-X Models**: [Download full SMPL-X v1.1 model](https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=models_smplx_v1_1.zip)
- **VPoser**: [Download VPoser 2.0](https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=V02_05.zip)
- **MediaPipe Pose Task**: [pose_landmarker_heavy.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task)

More information on MediaPipe can be explored here : [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/guide)

Extract the downloaded VPoser 2.0 contents into
`support_data/vposer_v2_05/`. The archive may contain multiple checkpoints;
BODIESReg uses the recommended
`snapshots/V02_05_epoch=08_val_loss=0.03.ckpt` file and ignores other
checkpoints. Advanced users can substitute another compatible checkpoint by
renaming it to this expected filename, but the provided default is recommended.
 

### VPoser-Guided Pose Fitting

BODIESReg uses the pretrained VPoser checkpoint for pose-aligned initialization via inverse kinematics.

VPoser was developed by Nima Ghobrani as a part of Human Body Prior. See [their implementation](https://github.com/nghorbani/human_body_prior) for additional functionalities of VPoser.

Users need to download the official SMPL-family model files and VPoser
checkpoint listed above. Those assets remain subject to their original license
and citation requirements.

Default registration uses a static rest pose with a fixed 90-degree X-axis root
rotation. This establishes Z as upward, XZ as the front projection, and YZ as
the side projection.

Required project support files:

- `support_data/json_files/smpl_vert_segmentation.json`
- `support_data/json_files/smplx_vert_segmentation.json`
- `support_data/json_files/smpl_part_colors.json`
- `support_data/json_files/smplx_part_colors.json`

Expected folder pattern:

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
|-- json_files/
|   |-- smpl_part_colors.json
|   |-- smpl_vert_segmentation.json
|   |-- smplx_part_colors.json
|   `-- smplx_vert_segmentation.json
|-- pose_detector/
|   `-- pose_landmarker_heavy.task
`-- vposer_v2_05/
    |-- V02_05.yaml
    `-- snapshots/
        `-- V02_05_epoch=08_val_loss=0.03.ckpt
```

For SMPL, open the extracted `smpl/models/` folder and copy the three `.pkl` files into `support_data/body_models/smpl/`; the other extracted SMPL folders are not needed. SMPL-H is accepted in either downloaded layout: the AMASS extended model uses `smplh/female/model.npz`, `smplh/male/model.npz`, and `smplh/neutral/model.npz`, while the 300-beta model uses flat `SMPLH_FEMALE.npz`, `SMPLH_MALE.npz`, and `SMPLH_NEUTRAL.npz`. For SMPL-X, copy the extracted `models/smplx/` folder so the final path is `support_data/body_models/smplx/`. For DMPLs, copy the downloaded `female/`, `male/`, and `neutral/` folders into `support_data/body_models/dmpls/`. No file renaming is needed.

BODIESReg selects the file matching `MODEL_NAME` and `GENDER`. Do not mix both SMPL-H layouts for the same gender. If multiple files match the same model and gender, BODIESReg stops and prints a clear error.

After copying support data, check the installation with:

```bash
python tests/check_support_data.py
```

The script reports which model families and genders are ready. Missing SMPL-H,
SMPL-X, or DMPL files are fine if you do not plan to use them, but VPoser,
MediaPipe, bundled JSON metadata, and at least one SMPL-family model are
required.

Advanced users can adjust shape-coefficient settings such as `num_betas` and
`num_dmpls` in `utils_python/utils_config.py`; see
[docs/user_manual.md](docs/user_manual.md#shape-and-dynamic-shape-settings).

Multiple VPoser checkpoint files may remain in `snapshots/`; BODIESReg selects
`V02_05_epoch=08_val_loss=0.03.ckpt` explicitly.

Each registration result stores model-specific topology in `faces.npy` beside
the registered vertices. This avoids sharing SMPL face indices with SMPL-H or
SMPL-X results.

## Quickstart

The `data/` folder contains three small example files:

- `colored_data.obj`: vertex-only OBJ with vertex colors
- `colorless_data.obj`: vertex-only OBJ without vertex colors
- `mri.obj`: downsampled MRI-derived example mesh

These are included so users can test that BODIESReg works with colored, colorless, and MRI-derived point-cloud-style OBJ files.

To run one example:

1. Open `scripts/main.py`.
2. Set:

```python
MODEL_NAME = "smplh"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "colored_data.obj"
INPUT_UNIT = "auto"
GENDER = "neutral"
MODE = "auto"
```

3. Run:

```bash
python scripts/main.py
```

The output is saved under:

```text
results/colored_data/
```

## Core Idea

BODIESReg projects the input 3D scan into two orthogonal 2D views, estimates body-keypoint coordinates in each 2D projection, combines the two views into 3D keypoint coordinates, and uses inverse kinematics with VPoser to obtain a pose-aligned SMPL-family initialization. The initialized body is then refined against the scan with geometric optimization.

When automatic pose detection is unreliable, manual tools can correct coarse alignment, pose, and local correspondences before optimization.

## Pipeline Flow

```mermaid
flowchart TD
    A["Input scan mesh"] --> B["Detect unit and convert working copy to meters"]
    B --> C{"Mode"}
    C -->|Auto| D["Render front and side projections"]
    D --> E["Detect 2D keypoints"]
    E --> F["Combine views into 3D keypoint coordinates"]
    F --> G["Fit pose with inverse kinematics"]
    G --> H2["Pose-aligned initialization"]
    C -->|Manual| H["Vertex aligner"]
    H --> I["Pose editor"]
    I --> J["Correspondence selector"]
    H2 --> K["Full-body optimization"]
    J --> K
    K --> L["Dense correspondence"]
    L --> M["Fine tuning"]
    M --> N["Save registered body, errors, and segmentation"]
```

Plain-text fallback:

```text
input scan
  -> unit normalization
  -> auto keypoint-based pose initialization or manual correction
  -> full-body optimization
  -> dense correspondence and fine tuning
  -> saved vertices, joints, errors, and segmentation
```

The implementation maps scans into a fitting frame during optimization and maps saved outputs back to the input scan frame. See the [user manual](docs/user_manual.md) for coordinate-frame details.

## Manual Tool Tutorials

The manual tools are shown in short tutorial videos. Click any preview to download the video.

| Aligner | Pose Editor | Correspondence Selector |
| --- | --- | --- |
| [![Aligner tutorial](docs/assets/images/thumb_aligner.jpg)](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/aligner.mp4) | [![Pose editor tutorial](docs/assets/images/thumb_pose_editor.jpg)](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/pose_editor.mp4) | [![Correspondence selector tutorial](docs/assets/images/thumb_correspondence_selector.jpg)](https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/correspondence_selector.mp4) |

## Register One Scan

Edit `scripts/main.py`.

Common settings:

```python
MODEL_NAME = "smplh"          # "smpl", "smplh", or "smplx"
INPUT_DIR = "./data/"
OUTPUT_DIR = "./results/"
OBJ_FILE_NAME = "subject01.obj"
INPUT_UNIT = "auto"           # "auto", "m", "cm", or "mm"
GENDER = "neutral"
MODE = "auto"                 # "auto" or "manual"
```

`INPUT_UNIT = "auto"` detects meters, centimeters, or millimeters from robust full-body extent. Set the unit explicitly for incomplete scans or when the acquisition unit is known.

Run:

```bash
python scripts/main.py
```

Use manual mode when automatic pose initialization is not reliable:

```python
MODE = "manual"
```

Manual mode opens three tools:

1. vertex aligner
2. pose editor
3. correspondence selector

Manual mode uses CPU-safe defaults because GUI libraries and native threading can be unstable on some machines.

## Register A Dataset Folder

For simple sequential batch mode, leave `OBJ_FILE_NAME` empty in `scripts/main.py`:

```python
OBJ_FILE_NAME = ""
```

Then run:

```bash
python scripts/main.py
```

For larger datasets, use `scripts/batch_processor.py`:

```bash
python scripts/batch_processor.py
```

Useful batch settings:

```python
BATCH_PARALLEL = True
BATCH_WORKERS = None
BATCH_DEVICE = "cpu"
BATCH_THREAD_MODE = "safe"
INPUT_UNIT = "auto"           # "auto", "m", "cm", or "mm"
BATCH_SKIP_COMPLETED = True
BATCH_USE_LOCKFILES = True
```

Batch state is written to:

```text
results/.batch_state/
  file_list.txt
  locks/
  done/
```

If a hard crash leaves stale locks, delete lock files:

```bash
rm results/.batch_state/locks/*.lock
```

Do not delete `done/` unless completed files should run again.

## Visualize Saved Registration

After a scan is registered, edit `scripts/load_registered_data.py` to point to the result folder, then run:

```bash
python scripts/load_registered_data.py
```

This script helps inspect:

- SMPL vertices and joints in SMPL frame
- registered vertices and joints in original scan frame
- transformed SMPL vertices against original registered vertices

## Post-Processing

Edit `scripts/post_processor.py`, then run:

```bash
python scripts/post_processor.py
```

Available measurements:

- segment lengths
- segment volumes
- cross-section areas

For per-segment registration error analysis:

```bash
python error_analysis/error_analysis.py
```

This writes CSV, Markdown, and LaTeX-ready segment error summaries.

## Create A Custom Pose

Edit `extra/create_new_pose.py`, then run:

```bash
python extra/create_new_pose.py
```

This opens the pose editor on a default SMPL-family template and saves the
edited pose parameters and mesh. See [Create A Custom Pose](docs/user_manual.md#create-a-custom-pose)
for configuration and output details.

Custom poses can be created directly from the default SMPL-family template or
by loading a reference image, such as a Ministry of Silly Walks frame, and
adjusting the skeleton relative to that image.

| Create Custom Pose | Create Custom Pose From Image |
| --- | --- |
| <a href="https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/create_custom_pose.mp4"><img src="docs/assets/images/thumb_create_custom_pose.jpg" alt="Create custom pose tutorial" width="300"></a> | <a href="https://github.com/chaurasiavikash/BODIESReg/releases/download/v1.0.0/create_custom_pose_image.mp4"><img src="docs/assets/images/thumb_create_custom_pose_image.jpg" alt="Create custom pose from image tutorial" width="300"></a> |

## Runtime Settings

BODIESReg chooses hardware automatically:

1. CUDA, if available
2. Apple MPS, if available
3. CPU

Useful overrides:

```bash
BODIESREG_DEVICE=cpu python scripts/main.py
BODIESREG_DEVICE=cuda python scripts/main.py
BODIESREG_DEVICE=mps python scripts/main.py
BODIESREG_DISABLE_MPS=1 python scripts/main.py
```

Thread modes:

```bash
BODIESREG_THREAD_MODE=safe python scripts/main.py
BODIESREG_THREAD_MODE=balanced python scripts/main.py
BODIESREG_THREAD_MODE=max python scripts/main.py
```

Use `safe` if segmentation faults occur. Use `balanced` when more speed is needed. Use `max` only for controlled benchmarking.

## Optimization Settings

Step 6 settings live in `scripts/main.py`:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
FINE_TUNE_ITERATIONS = 1000
```

Meaning:

```text
LBFGS iterations = NUM_ITERATIONS - NUM_ADAM_ITERATIONS
```

For Adam-only behavior:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 500
```

For Adam followed by LBFGS:

```python
NUM_ITERATIONS = 500
NUM_ADAM_ITERATIONS = 450
```

Tune these values using visual inspection and error summaries.

## Reusing Transformations

If many scans come from the same scanner coordinate system, one saved transformation can initialize later scans.

In `scripts/main.py`:

```python
CUSTOM_PARAMETERS = "./results/example/parameters.pt"
CUSTOM_TRANSFORMATION = "./results/example/transformation.json"
CUSTOM_TRANSFORMATION_UI = "./results/example/transformation_UI.json"
```

For batch processing, avoid using `CUSTOM_PARAMETERS` alone. Use either no custom initialization, or use `CUSTOM_PARAMETERS`, `CUSTOM_TRANSFORMATION`, and optional `CUSTOM_TRANSFORMATION_UI` together. This avoids inconsistent original-to-SMPL alignment across scans.

Forward order is:

```text
transformation first, then transformation_UI
```

Inverse mapping uses reverse order when saving original-frame outputs.

## Repository Layout

```text
BODIESReg/
|-- README.md                     # installation and quickstart
|-- environment.yml               # optional Conda environment
|-- requirements.txt              # pinned pip dependencies
|-- data/                         # example input meshes
|-- docs/
|   |-- assets/
|   |   |-- images/               # README and manual figures
|   |   `-- videos/               # local tutorial-video sources
|   `-- user_manual.md            # detailed pipeline notes
|-- results/                      # output folders, one per input mesh
|-- scripts/
|   |-- main.py                   # single scan or simple sequential batch
|   |-- batch_processor.py        # restartable parallel batch processing
|   |-- load_registered_data.py   # visualize saved registration outputs
|   |-- pipeline_runner.py        # registration pipeline steps
|   `-- post_processor.py         # body measurements after registration
|-- tests/                        # pytest characterization and utility tests
|-- error_analysis/
|   `-- error_analysis.py         # per-segment registration errors
|-- extra/
|   |-- blender_results.py        # inspect registration in Blender
|   |-- chi3d_smplx_extractor.py  # convert CHI3D SMPL-X JSON data
|   |-- create_new_pose.py        # create a custom SMPL-family pose
|   |-- mesh_upsampler.py         # increase triangle-mesh resolution
|   |-- npy_exporter.py           # export NPY vertices to mesh formats
|   |-- repose.py                 # transfer pose between registrations
|   `-- reshape.py                # transfer shape between registrations
|-- support_data/
|   |-- body_models/              # SMPL, SMPL-H, SMPL-X files, user supplied
|   |-- json_files/               # segmentation and display-color files
|   |-- pose_detector/            # MediaPipe pose detector model
|   `-- vposer_v2_05/             # VPoser model files
`-- utils_python/                 # pipeline implementation
```

## Troubleshooting

### Stale Python Cache

If Python appears to run old code, remove bytecode caches:

```bash
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
```

Temporary cache-free run:

```bash
python -B scripts/main.py
```

### Manual GUI Instability

If manual mode crashes on macOS or during Open3D GUI launch:

```bash
BODIESREG_DEVICE=cpu BODIESREG_DISABLE_MPS=1 BODIESREG_THREAD_MODE=safe python scripts/main.py
```

On Linux, the manual Open3D GUI backend is selected automatically. Wayland
sessions use the X11/XWayland display path when `DISPLAY` is available, because
Open3D's Filament GUI can segfault on some Wayland setups. If Open3D still
crashes, check the session and try an Xorg login session:

```bash
echo $XDG_SESSION_TYPE
```

Advanced override:

```bash
BODIESREG_GUI_BACKEND=wayland python scripts/main.py  # keep Wayland
BODIESREG_GUI_BACKEND=x11 python scripts/main.py      # force X11/XWayland
```

### MPS Issues

MPS can speed up some PyTorch operations on Apple Silicon, but behavior depends on PyTorch version. If a run fails with an MPS device error, force CPU:

```bash
BODIESREG_DEVICE=cpu BODIESREG_DISABLE_MPS=1 python scripts/main.py
```

## More Details

See [docs/user_manual.md](docs/user_manual.md) for pipeline steps, settings, output files, and batch behavior.

## Contact

BODIESReg was developed by Vikash Chaurasia at Delft University of Technology as part of the [BODIES lab](https://bodieslab.com/) and [Cognitive Robotics Lab](https://www.tudelft.nl/en/staff/j.m.prendergast/).

For questions about the code, contact Vikash Chaurasia at `chaurasiavik@gmail.com` or `e.vanderkruk@tudelft.nl`.

- Personal website: https://chaurasiavikash.github.io/
- BODIES Lab website: https://bodieslab.com/


## Acknowledgments

BODIESReg uses ideas and software from several projects. Please follow their license and citation requirements.

- SMPL, SMPL-H, and SMPL-X body models
- [VPoser](https://github.com/nghorbani/human_body_prior)
- [Close Human Interaction 3D (CHI3D)](https://ci3d.imar.ro) 
- MediaPipe 
- Open3D
- PyTorch

We used Close Human Interaction Dataset for evaluation which provides json files corresponding to SMPLX model. The JSON files can be downloaded at 
- [CHI3D](https://ci3d.imar.ro/chi3d)

To convert the CHI3D SMPL-X JSON files into colored PLY/OBJ point clouds:

```bash
python extra/chi3d_smplx_extractor.py
```

See [docs/user_manual.md](docs/user_manual.md#chi3d-smpl-x-extractor) for setup details.

## Citation

If you use BODIESReg in a publication, please cite the associated manuscript and the body models used in your work.

The manuscript has been submitted to *Computers in Biology and Medicine*. Until publication details are available, use:

```bibtex
@misc{chaurasia_bodiesreg_2026,
  author = {Chaurasia, Vikash and {Cueto Fernandez}, Judit and Prendergast, Micah and {van der Kruk}, Eline},
  title = {{BODIESReg}: An Open-Source Pipeline for Registering 3D Body Scans Using Pose-Aligned Initialization},
  year = {2026},
  eprint = {2607.15463},
  archivePrefix = {arXiv},
  primaryClass = {q-bio.QM},
  url = {https://arxiv.org/abs/2607.15463}
}
``` 

## License

See `LICENSE`. Body model files have separate licenses from their original providers.
