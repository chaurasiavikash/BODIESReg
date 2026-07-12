# BODIESReg

BODIESReg registers 3D human scans to SMPL, SMPL-H, and SMPL-X body models. It supports automatic registration and manual correction for scans where pose, contact, missing surface, or scanner artifacts make full automation unreliable.

The code is written for research use. Defaults favor stable runs on laptops and workstations. Faster hardware settings are available when a machine is known to be stable.

## Table Of Contents

- [Usage](#usage)
- [Tutorial Videos](#tutorial-videos)
- [Pipeline Idea](#pipeline-idea)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Support Data](#support-data)
- [Quickstart](#quickstart)
- [Register One Scan](#register-one-scan)
- [Register A Dataset Folder](#register-a-dataset-folder)
- [Visualize Saved Registration](#visualize-saved-registration)
- [Post-Processing](#post-processing)
- [Create A Custom Pose](#create-a-custom-pose)
- [Runtime Settings](#runtime-settings)
- [Optimization Settings](#optimization-settings)
- [Reusing Transformations](#reusing-transformations)
- [Troubleshooting](#troubleshooting)
- [User Manual](#more-details)
- [Contact](#contact)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)
- [License](#license)

## Usage

BODIESReg supports:

- registration of human body scans to SMPL-family models
- single-scan and dataset-level processing
- visual and quantitative assessment of registration accuracy
- post-registration calculation of body measurements
- manual correction when automatic pose estimation fails

## Tutorial Videos

![BODIESReg registration pipeline](docs/assets/images/pipeline_overview_readme.jpg)

The manual tools are shown in short tutorial videos. Click any preview to open the MP4.

[![Aligner tutorial](docs/assets/images/thumb_aligner.jpg)](https://raw.githubusercontent.com/chaurasiavikash/BODIESReg/main/docs/assets/videos/aligner.mp4)

[![Pose editor tutorial](docs/assets/images/thumb_pose_editor.jpg)](https://raw.githubusercontent.com/chaurasiavikash/BODIESReg/main/docs/assets/videos/pose_editor.mp4)

[![Correspondence selector tutorial](docs/assets/images/thumb_correspondence_selector.jpg)](https://raw.githubusercontent.com/chaurasiavikash/BODIESReg/main/docs/assets/videos/correspondence_selector.mp4)

[![MRI registration demo](docs/assets/images/thumb_mri.jpg)](https://raw.githubusercontent.com/chaurasiavikash/BODIESReg/main/docs/assets/videos/mri.mp4)

## Pipeline Idea

BODIESReg first maps the input scan into the SMPL coordinate frame, performs registration there, then maps the registered body back to the original scan frame.

This matters because raw scan coordinates can be far from the SMPL template and may use different units, such as millimeters, centimeters, or meters. Direct optimization would then spend many iterations searching for global translation, rotation, and scale before fitting pose and shape. BODIESReg records this initial transform explicitly:

```text
original scan frame -> SMPL frame -> registration -> original scan frame
```

The saved files reflect this design:

- `transformation.json` maps original scan frame to SMPL frame.
- `transformation_UI.json` stores optional manual correction from the vertex aligner.
- `smpl_vertices.npy` stores registered vertices in SMPL frame.
- `transformed_smpl_vertices.npy` stores registered vertices mapped back to original scan frame.
- `faces.npy` stores topology from the selected SMPL-family model.

```mermaid
flowchart TD
    A["Input scan mesh"] --> B["Detect unit and convert working copy to meters"]
    B --> C["Estimate original-to-SMPL transform"]
    C --> D["Apply transform to scan"]
    D --> E["Aligned scan in SMPL frame"]
    E --> F{"Mode"}
    F -->|Auto| G["Projection images and MediaPipe landmarks"]
    G --> H["Pose initialization"]
    F -->|Manual| I["Vertex aligner"]
    I --> J["Pose editor"]
    J --> K["Correspondence selector"]
    H --> L["Step 6 full-body optimization"]
    K --> L
    L --> M["Step 7 dense correspondence"]
    M --> N["Step 8 fine tuning"]
    N --> O["Registered SMPL in SMPL frame"]
    O --> P["Apply inverse UI transform if used"]
    P --> Q["Apply inverse base transform"]
    Q --> R["Registered body in original scan frame"]
    R --> S["Save vertices, joints, errors, segmentation"]
```

Plain-text fallback:

```text
input scan
  -> unit normalization
  -> original-to-SMPL transform
  -> aligned scan in SMPL frame
  -> auto pose or manual tools
  -> full-body optimization
  -> dense correspondence and fine tuning
  -> inverse transforms
  -> registered body in original scan frame
  -> saved vertices, joints, errors, and segmentation
```

For scanner batches, the saved transform can be reused when scans share a similar coordinate system. This is why `CUSTOM_PARAMETERS`, `CUSTOM_TRANSFORMATION`, and optional `CUSTOM_TRANSFORMATION_UI` are useful together.

## Repository Layout

```text
BODIESReg/
|-- README.md                     # installation and quickstart
|-- environment.yml              # optional Conda environment
|-- requirements.txt             # pip dependencies except PyTorch
|-- data/                         # example input meshes
|-- docs/
|   |-- assets/
|   |   |-- images/               # README and manual figures
|   |   `-- videos/               # tutorial and demo videos
|   `-- user_manual.md            # detailed pipeline notes
|-- results/                      # output folders, one per input mesh
|-- scripts/
|   |-- main.py                   # single scan or simple sequential batch
|   |-- batch_processor.py        # restartable parallel batch processing
|   |-- load_registered_data.py   # visualize saved registration outputs
|   |-- pipeline_runner.py        # registration pipeline steps
|   |-- post_processor.py         # body measurements after registration
|   `-- smoke_vertex_aligner.py   # standalone vertex-aligner smoke test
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

## Installation

Recommended Python version: `3.10`.

PyTorch is installed separately because CPU, CUDA, and macOS MPS builds use different wheels. Install PyTorch first, then install the remaining dependencies.

### Option 1: Conda

```bash
conda env create -f environment.yml
conda activate BODIESReg
```

Install PyTorch using the command recommended by the official PyTorch installer for your platform:

```bash
pip install torch torchvision torchaudio
```

For NVIDIA CUDA, use the CUDA-specific command from the PyTorch website. For Apple Silicon, the standard PyTorch wheel includes MPS support.

Install remaining dependencies:

```bash
pip install -r requirements.txt
```

### Option 2: Python venv

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch first:

```bash
pip install torch torchvision torchaudio
```

Then install BODIESReg dependencies:

```bash
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

## Support Data

Model files are not redistributed with this repository. Download them from the official sources and follow their licenses. Replace the placeholders below with the final links before release.

Required external files:

- **SMPL Models**: [Download here](https://smpl.is.tue.mpg.de/download.php)
- **SMPL-H Models**: [Download here](https://mano.is.tue.mpg.de/download.php)
- **SMPL-X Models**: [Download here](https://smpl-x.is.tue.mpg.de/download.php)
- **VPoser**: [Download VPoser 2.0](https://download.is.tue.mpg.de/download.php?domain=smplx&sfile=V02_05.zip)
- **MediaPipe Pose Task**: [pose_landmarker_heavy.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task)

More information on MediaPipe can be explored here : [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/guide)

Extract the downloaded VPoser 2.0 contents into
`support_data/vposer_v2_05/`. The archive may contain multiple checkpoints;
BODIESReg uses the recommended
`snapshots/V02_05_epoch=08_val_loss=0.03.ckpt` file and ignores other
checkpoints. Advanced users can substitute another compatible checkpoint by
renaming it to this expected filename, but the provided default is recommended.

### Body Model and Pose Prior

The registration pipeline includes SMPL-family model evaluation, linear blend
skinning, rotation conversion, and VPoser-compatible checkpoint inference.

### VPoser-Guided Pose Fitting

BODIESReg uses the pretrained VPoser checkpoint for pose-aligned initialization via inverse kinematics.

VPoser was developed by Nima Ghobrani as a part of Human Body Prior. See [their implementation](https://github.com/nghorbani/human_body_prior) for additional functionalities of VPoser.

Users   need to download the official SMPL-family model files and VPoser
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
|   |   |-- neutral/
|   |   |   `-- basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
|   |   |-- male/
|   |   |   `-- basicmodel_m_lbs_10_207_0_v1.1.0.pkl
|   |   `-- female/
|   |       `-- basicmodel_f_lbs_10_207_0_v1.1.0.pkl
|   |-- smplh/
|   |   `-- neutral/
|   |       `-- model.npz
|   |-- smplx/
|   |   `-- neutral/
|   |       `-- model.npz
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

Each model and gender folder should contain exactly one model file. If multiple model files exist in one folder, BODIESReg stops and prints a clear error.

Multiple VPoser checkpoint files may remain in `snapshots/`; BODIESReg selects
`V02_05_epoch=08_val_loss=0.03.ckpt` explicitly.

Each registration result stores model-specific topology in `faces.npy` beside
the registered vertices. This avoids sharing SMPL face indices with SMPL-H or
SMPL-X results.

## Quickstart

The `data/` folder contains two small example files:

- `colored_data.obj`: vertex-only OBJ with vertex colors
- `colorless_data.obj`: vertex-only OBJ without vertex colors

Both are included so users can test that BODIESReg works with colored and colorless point-cloud-style OBJ files.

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

### MPS Issues

MPS can speed up some PyTorch operations on Apple Silicon, but behavior depends on PyTorch version. If a run fails with an MPS device error, force CPU:

```bash
BODIESREG_DEVICE=cpu BODIESREG_DISABLE_MPS=1 python scripts/main.py
```

## More Details

See [docs/user_manual.md](docs/user_manual.md) for pipeline steps, settings, output files, and batch behavior.

## Contact

BODIESReg was developed by Vikash Chaurasia at Delft University of Technology as part of the [BODIES lab](https://bodieslab.com/) and [Cognitive Robotics Lab](https://www.tudelft.nl/en/staff/j.m.prendergast/).

For questions about the code, contact Vikash Chaurasia at `chaurasiavik@gmail.com`.

- Personal website: https://chaurasiavikash.github.io/
- BODIESLab website: https://bodieslab.com/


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

The manuscript is in preparation for submission to *Computers in Biology and Medicine*. Until publication details are available, use:

```bibtex
@unpublished{chaurasia_bodiesreg_2026,
  author = {Chaurasia, Vikash and {Cueto Fernandez}, Judit and Prendergast, Micah and van der Kruk, Eline},
  title = {{BODIESReg}: An open-source pipeline for registering 3D body scans using pose-aligned initialization},
  year = {2026},
  note = {Manuscript submitted  to Computers in Biology and Medicine}
}
``` 

## License

See `LICENSE`. Body model files have separate licenses from their original providers.
