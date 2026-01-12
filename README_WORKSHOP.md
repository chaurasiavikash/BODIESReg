# FastReg Workshop Guide

A quick-start guide for the FastReg 3D body scan registration pipeline.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/chaurasiavikash/FastReg.git
cd FastReg
```

### 2. Create Conda Environment

```bash
conda create -n FastReg python=3.10.16 -y
conda activate FastReg
```

### 3. Install Requirements

```bash
pip install -r requirements.txt
```

### 4. PyTorch & CUDA (if needed)

Sometimes PyTorch and CUDA versions don't match. If you get CUDA errors:

```bash
# Check your CUDA version
nvidia-smi

# Then install the matching PyTorch version
# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For CPU only:
pip install torch torchvision torchaudio
```

You can also check [PyTorch's official install page](https://pytorch.org/get-started/locally/) for the right command.

---

## Data Setup

### 1. Download Body Models

Download the required body models from:  
[REMOVED PRIVATE COLLABORATOR LINK]

After downloading, unzip and copy the **contents** into the `support_data/` folder:

```bash
# Unzip the downloaded file
unzip <downloaded_file>.zip -d temp_folder

# Copy contents into support_data
cp -r temp_folder/* support_data/

# Clean up
rm -rf temp_folder
```

Your `support_data/` folder should contain the body model files (smpl, smplh, smplx folders, etc.).

### 2. Download Sample Input Files

Download sample scan files from:  
[REMOVED PRIVATE COLLABORATOR LINK]

Place these files in the `input/` folder.

---

## Running the Pipeline

Run all scripts from the **root folder** using module form:

```bash
# Make sure you're in the FastReg root directory
cd FastReg
```

**Important:** Before running, open the script and modify the input/output paths to match your setup:

```python
# Example - modify these in the script:
obj_file_name = 'your_scan.obj'       # Your input file name
input_dir = 'input/A_pose/'           # Where your input files are located
```

### Option 1: Fully Automatic Pipeline (Single/Batch)

For clean, colored 3D scans in A-pose. Runs without user interaction.

```bash
python -m scripts.main
```

### Option 2: GUI Pipeline (Manual Registration)

For sparse point clouds or scans that need manual alignment. Opens interactive tools for keypoint editing and correspondence selection.

```bash
python -m scripts.main_gui
```

### Option 3: MRI Skin Registration (GUI)

For registering MRI-derived skin surfaces. These are typically colorless and may have holes.

```bash
python -m scripts.main_MRI_gui
```

### Option 4: MRI Batch Processing

Fully automatic batch processing for MRI skin data (after initial setup).

```bash
python -m scripts.batch_processor_MRI
```

### Option 5: Reposing

Transfer a registered mesh from one pose to another (e.g., from A-pose to MRI pose).

```bash
python -m scripts.repose
```

---

## Quick Reference: Which Script to Use?

| Data Type | Colored | Clean/Watertight | Script |
|-----------|---------|------------------|--------|
| 3D Scanner (A-pose) | Yes | Yes | `main.py` |
| 3D Scanner (unusual pose) | Yes | Yes | `main_gui.py` |
| Sparse point cloud | No | No | `main_gui.py` |
| MRI skin surface | No | No (holes) | `main_MRI_gui.py` |
| MRI batch processing | No | No | `batch_processor_MRI.py` |
| Change pose of registered mesh | - | - | `repose.py` |

---

## Configuration

Each script has a configuration section at the top. Key parameters:

```python
obj_file_name = 'your_file.obj'      # Input file name
input_dir = 'input/A_pose/'          # Input directory
gender = 'male'                       # 'male', 'female', or 'neutral'
model_name = 'smplh'                  # 'smpl', 'smplx', or 'smplh'
verbose = 1                           # 1 for visual output, 0 for silent
num_iterations = 3000                 # Optimization iterations
```

---

## Output

Results are saved in the `results/` folder:
- `*_parameters.pt` - Optimized SMPL parameters
- `*_vertices.npy` - Registered vertex positions
- `*_joints_original.json` - Joint locations in original coordinates
- `*_correspondence.npy` - Vertex correspondence mapping
- `*_error.png` - Registration error visualization

---

## Troubleshooting

**CUDA out of memory**: Reduce `num_iterations` or enable `downsampling` in the config.

**PyTorch/CUDA mismatch**: Reinstall PyTorch with the correct CUDA version (see step 4).

**Missing body models**: Make sure you copied the contents of the zip file into `support_data/`, not the zip file itself.

**MediaPipe errors**: Make sure your input mesh is properly aligned (Z-up, facing forward).

---

## Need Help?

Contact: chaurasiavik@gmail.com