# 🧑‍🔬 FastReg: Efficient Human Mesh Registration

## 📌 Overview

FastReg is an advanced human mesh registration framework designed to accurately align 3D human scans with parametric body models. The project leverages state-of-the-art techniques in computer vision and geometric processing to provide robust mesh alignment.

## 🚀 Key Features

### Comprehensive Registration Pipeline
1. **Input Flexibility**: 
   - Accept clean 3D human scans in any pose
   - Specify gender: Male, Female, or Neutral

2. **Advanced Processing Steps**:
   - Intelligent model selection based on gender
   - Precise scaling and orientation alignment
   - Multi-view projection analysis
   - Pose detection using MediaPipe
   - Advanced keypoint transformation

3. **Optimization Techniques**:
   - Two-stage optimization process
     - Pose correction
     - Full mesh alignment
   - Efficient vertex correspondence establishment

## 🛠️ Technical Workflow

### Detailed Registration Process

1. 3D Scan Input
   - User provides a high-resolution 3D human scan

2. Model Selection
   - Load appropriate SMPL model based on specified gender

3. Projection and Pose Analysis
   - Generate XZ and YZ plane projections
   - Detect pose using MediaPipe

4. Keypoint Transformation
   - Convert MediaPipe keypoints to SMPL kinematic chain
   - Extract 3D joint coordinates

5. Optimization Stages
   - **Stage 1**: Pose Parameter Optimization
     - Deform SMPL mesh to match detected pose
   - **Stage 2**: Full Model Optimization
     - Align SMPL mesh with entire 3D scan

6. Vertex Correspondence
   - Efficient nearest-vertex matching
   - Masked domain search for performance

## 🌟 Advantages

- 🚀 **Fast Convergence**: 
  - Pose correction provides an excellent initial guess
  - Prevents optimization from getting stuck in local extrema

- 🎯 **Accurate Alignment**: 
  - Sophisticated two-stage optimization
  - Robust to variations in pose and scan quality

## 🔍 Limitations

- Currently supports registration of 6,890 vertices
- Designed for SMPL model resolution
- May not capture full detail of high-resolution scans (500,000+ vertices)

## 🔗 Model Dependencies

- [SMPL Model](https://smpl.is.tue.mpg.de/)
- [SMPLH Model](https://mano.is.tue.mpg.de/)
- [SMPLX Model](https://github.com/vchoutas/smplx)

## 📦 Installation

### Prerequisites
- Python 3.10+
- pip
- Virtual environment recommended

### Setup
```bash
# Clone the repository
git clone https://github.com/chaurasiavikash/FastReg.git

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 🧪 Usage Example

```python
from fastmesh import register_scan

# Basic usage
scan_path = 'path/to/3d_scan.obj'
gender = 'male'  # or 'female', 'neutral'

# Perform mesh registration
registered_mesh = register_scan(scan_path, gender)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Contact

- **Vikash Chaurasia**
  - 📧 Email: [chaurasiavik@gmail.com](mailto:chaurasiavik@gmail.com)
  - 🔗 GitHub: [chaurasiavikash](https://github.com/chaurasiavikash)

## 📜 License

[Insert License Information]

## 🙏 Acknowledgments

Special thanks to:
- [AMASS Project](https://github.com/nghorbani/amass)
- Micheal Black Research Group
- MediaPipe Team

---

**Note**: This project is a research implementation and may require academic or commercial licensing for certain model components.