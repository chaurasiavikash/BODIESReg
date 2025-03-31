# 🚀 Project Installation Guide

## 📋 Overview
Comprehensive setup instructions for our cutting-edge project, supporting both CPU and GPU environments.

## 🛠️ Prerequisites
- 🐍 Python 3.10
- 🐧 Linux Operating System (Ubuntu/Debian recommended)
- 🔧 Git
- 📦 Virtual Environment (recommended)

## 🔬 Setup Instructions

### 1. 💻 Prepare Development Environment

```bash
# Update system packages
sudo apt update && sudo apt upgrade -y

# Install essential development tools
sudo apt install -y python3.10 python3.10-venv python3.10-dev build-essential

# Create a project directory
mkdir -p ~/project_name
cd ~/project_name

# Create a virtual environment
python3.10 -m venv venv
source venv/bin/activate
```

### 2. 🔥 PyTorch Installation

#### 💻 For CPU Users
```bash
# Install PyTorch for CPU
pip install torch torchvision torchaudio
```

#### 🚀 For GPU Users

##### 🔍 CUDA Version Check and Installation
```bash
# Check NVIDIA GPU
nvidia-smi

# Recommended steps to determine CUDA version
# 1. Check your NVIDIA driver version
nvidia-smi

# 2. Determine compatible CUDA version
# Example for CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 3. 📦 Project Dependencies Installation
```bash
# Clone the project repository
git clone <your_repository_url>
cd <project_directory>

# Install requirements
pip install -r requirements.txt
```

### 4. 🤖 Additional Model Downloads

#### 💪 Body Models Setup
```bash
# Create directory structure
mkdir -p support_data/body_models/smpl
mkdir -p support_data/body_models/smplh
mkdir -p support_data/body_models/smplx
```

##### 🧍 SMPL Models
1. Visit https://smpl.is.tue.mpg.de/index.html
2. Request access and download models
3. Place in `support_data/body_models/smpl/`
   - Male models in `male/`
   - Female models in `female/`
   - Neutral models in `neutral/`

##### 🤲 SMPLH Models
1. Visit https://mano.is.tue.mpg.de/
2. Request access and download models
3. Place in `support_data/body_models/smplh/`
   - Male, female, and neutral subdirectories

##### 🌟 SMPLX Models
1. Visit https://github.com/vchoutas/smplx
2. Download models
3. Place in `support_data/body_models/smplx/`
   - Male, female, and neutral subdirectories

### 5. ✅ Verification
```bash
# Verify installations
python -c "import torch; print(torch.cuda.is_available())"
python -c "import numpy; print(numpy.__version__)"
```

## 🙏 Acknowledgments

This project builds upon and gratefully acknowledges the following resources:

- 🔬 [AMASS Project](https://github.com/nghorbani/amass) by Nima Ghorbani and collaborators
- 🧬 Body Model Libraries by the Micheal Black research group at the Max Planck Institute for Intelligent Systems

### 📜 Licensing Notes
- Ensure you have appropriate licenses for SMPL, SMPLH, and SMPLX models
- Some models require academic or commercial licensing

## 🆘 Troubleshooting
- Ensure all model downloads are completed
- Check CUDA and GPU compatibility
- Verify Python and pip versions
- Consult project documentation for specific setup requirements

## 📞 Contact & Support

### 📧 Email Support
For any queries, please contact:
- 📬 Vikash Chaurasia: [chaurasiavik@gmail.com](mailto:chaurasiavik@gmail.com)

### 🌐 GitHub Repository
- 🔗 Project Repository: [https://github.com/chaurasiavikash](https://github.com/chaurasiavikash)
- 🐞 Issues and Discussions: Feel free to open an issue or start a discussion on the GitHub repository

## 💡 Pro Tips
- 🔒 Always use a virtual environment
- 🔄 Keep your dependencies updated
- 📖 Read the documentation carefully
- 🤝 Reach out to the community for support

---
 