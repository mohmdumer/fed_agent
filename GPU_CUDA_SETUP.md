# GPU/CUDA Setup Guide for Federated Multi-Agent IoT System

This guide provides step-by-step instructions to set up and run the Federated Multi-Agent Tool-Using IoT System on **GPU with CUDA** on another laptop.

## Table of Contents
1. [System Requirements](#system-requirements)
2. [NVIDIA Driver & CUDA Installation](#nvidia-driver--cuda-installation)
3. [Python Environment Setup](#python-environment-setup)
4. [Repository Clone & Dependencies](#repository-clone--dependencies)
5. [Verify GPU Setup](#verify-gpu-setup)
6. [Running the System](#running-the-system)
7. [Troubleshooting](#troubleshooting)

---

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU (RTX 2060 or better recommended)
  - For testing: RTX 2060, 2080, 3060, 3080, A100, etc.
  - V100/A100 for production scale-up
- **RAM**: Minimum 8 GB (16 GB recommended for full-dataset)
- **Storage**: 20 GB free space (includes dataset: ~4.8M samples)
- **CPU**: Modern multi-core processor (Intel i5/i7 or AMD equivalent)

### Software
- **Windows 10/11** or **Linux** (Ubuntu 20.04+ recommended for Linux)
- **Python**: 3.8 or 3.9 (3.10+ may have compatibility issues with older PyTorch)
- **NVIDIA Components**:
  - NVIDIA Driver: ≥450.0
  - CUDA Toolkit: 11.x or 12.x
  - cuDNN: 8.x

---

## NVIDIA Driver & CUDA Installation

### Step 1: Check Current GPU Support
```powershell
# Windows
nvidia-smi

# Linux
nvidia-smi
```
If `nvidia-smi` is not found, proceed with installation.

### Step 2: Install NVIDIA Driver (Windows)

1. **Download NVIDIA Driver**:
   - Visit: https://www.nvidia.com/Download/driverDetails.aspx
   - Select your GPU model
   - Download the latest driver

2. **Install Driver**:
   ```powershell
   # Run the downloaded .exe file
   # Follow the installer
   # Restart computer
   ```

3. **Verify Installation**:
   ```powershell
   nvidia-smi
   # Output should show GPU name, driver version, and CUDA capability
   ```

### Step 3: Install NVIDIA Driver (Linux - Ubuntu)

```bash
# Update package list
sudo apt update

# Install NVIDIA driver (automatic detection)
sudo apt install nvidia-driver-525
# Or specific version: nvidia-driver-530

# Reboot
sudo reboot

# Verify
nvidia-smi
```

### Step 4: Install CUDA Toolkit (Windows)

1. **Download CUDA Toolkit**:
   - Visit: https://developer.nvidia.com/cuda-downloads
   - Select: OS → Windows, Architecture → x86_64, Version → 11.8 (recommended) or 12.1
   - Download the local installer

2. **Install CUDA**:
   ```powershell
   # Run the installer
   # Choose: Custom installation
   # Keep all default components
   # Restart computer
   ```

3. **Verify CUDA Installation**:
   ```powershell
   # Check CUDA version
   nvcc --version
   
   # Expected output: CUDA release 11.8 or 12.1
   ```

### Step 5: Install CUDA Toolkit (Linux - Ubuntu)

```bash
# Method 1: Using apt (recommended)
sudo apt-get install nvidia-cuda-toolkit
# Or specific version:
sudo apt install cuda-11-8

# Method 2: Using runfile (advanced)
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
sudo sh cuda_11.8.0_520.61.05_linux.run

# Verify
nvcc --version
```

### Step 6: Install cuDNN (CUDA Deep Neural Network Library)

1. **Download cuDNN**:
   - Visit: https://developer.nvidia.com/cudnn (requires free NVIDIA account)
   - Download cuDNN 8.x for CUDA 11.x/12.x

2. **Extract & Install (Windows)**:
   ```powershell
   # Extract the zip file
   # Copy contents to CUDA installation directory
   # CUDA_PATH is usually: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
   
   Copy-Item "cudnn-windows-x86_64-8.9.x\bin\*" -Destination "$env:CUDA_PATH\bin" -Recurse
   Copy-Item "cudnn-windows-x86_64-8.9.x\include\*" -Destination "$env:CUDA_PATH\include" -Recurse
   Copy-Item "cudnn-windows-x86_64-8.9.x\lib\x64\*" -Destination "$env:CUDA_PATH\lib\x64" -Recurse
   ```

3. **Extract & Install (Linux)**:
   ```bash
   # Extract
   tar -xzvf cudnn-linux-x86_64-8.9.x.tgz
   
   # Copy to CUDA directory (usually /usr/local/cuda)
   sudo cp cudnn-linux-x86_64-8.9.x/include/* /usr/local/cuda/include/
   sudo cp cudnn-linux-x86_64-8.9.x/lib/* /usr/local/cuda/lib64/
   sudo chmod a+r /usr/local/cuda/lib64/libcudnn*
   ```

### Step 7: Set Environment Variables

**Windows**:
```powershell
# PowerShell (Admin)
[Environment]::SetEnvironmentVariable("CUDA_PATH", "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8", "Machine")
[Environment]::SetEnvironmentVariable("PATH", $env:PATH + ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin", "Machine")

# Restart PowerShell for changes to take effect
```

**Linux**:
```bash
# Add to ~/.bashrc
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

---

## Python Environment Setup

### Step 1: Install Python (if not already installed)

**Windows**:
- Download from: https://www.python.org/downloads/
- Choose Python 3.9.x
- **Important**: Check "Add Python to PATH" during installation
- Verify: `python --version`

**Linux**:
```bash
sudo apt install python3.9 python3.9-venv python3-pip
python3.9 --version
```

### Step 2: Create Virtual Environment

**Windows**:
```powershell
cd h:\path\to\Agent_PPr_Imp

# Create virtual environment
python -m venv gpu_env

# Activate
.\gpu_env\Scripts\Activate.ps1
```

**Linux**:
```bash
cd /path/to/Agent_PPr_Imp

# Create virtual environment
python3.9 -m venv gpu_env

# Activate
source gpu_env/bin/activate
```

### Step 3: Upgrade pip

```bash
# Windows & Linux
pip install --upgrade pip setuptools wheel
```

---

## Repository Clone & Dependencies

### Step 1: Clone from GitHub

```bash
# Navigate to desired directory
cd path/to/projects

# Clone the repository
git clone https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git
cd Agent_PPr_Imp

# Activate virtual environment (from above step)
# Windows: .\gpu_env\Scripts\Activate.ps1
# Linux: source gpu_env/bin/activate
```

### Step 2: Install Dependencies (GPU Version)

```bash
# Install GPU-enabled PyTorch + other dependencies
pip install -r requirements-gpu.txt
```

**What's in requirements-gpu.txt**:
- `torch` with CUDA 11.8 support
- `torchvision`, `torchaudio`
- `numpy`, `pandas`, `scikit-learn`
- `matplotlib`, `seaborn` (for visualization)

### Step 3: Download Dataset

The dataset (~4.8M samples, 3GB) can be:

**Option A: Download & Extract (if provided)**:
```bash
# Extract the dataset zip file
unzip Agent_Project_Dataset.zip -d data/

# Verify structure
ls data/  # Should show: raw, processed, etc.
```

**Option B: Generate from Raw Data**:
```bash
# If you have raw N-BaIoT dataset files
python preprocessing/run_preprocessing.py

# Then split into full-dataset version
python create_full_dataset_splits.py
```

---

## Verify GPU Setup

### Step 1: Check CUDA/GPU Access in Python

```python
# Run this in Python
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

**Expected Output**:
```
True
NVIDIA GeForce RTX 3080  # (or your GPU model)
```

### Step 2: Create GPU Test Script

**File: `test_gpu_setup.py`**:
```python
import torch
import numpy as np

print("="*60)
print("GPU SETUP VERIFICATION")
print("="*60)

# Check CUDA availability
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Device Count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")
    print(f"CUDA Compute Capability: {torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}")
    
    # Test GPU computation
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print(f"GPU Computation Test: PASSED ✓")
else:
    print("WARNING: CUDA not available. System will run on CPU (much slower)")

print("="*60)
```

**Run**:
```bash
python test_gpu_setup.py
```

---

## Running the System

### Option 1: Run on Full Dataset (GPU Accelerated)

```bash
# Ensure virtual environment is activated
# Windows: .\gpu_env\Scripts\Activate.ps1
# Linux: source gpu_env/bin/activate

# Run the system with full dataset (~4.8M samples)
python main.py --dataset full_dataset
```

**Execution Flow**:
1. **PHASE 1**: Load & normalize 311K training samples across 9 clients (GPU speedup: data loading)
2. **PHASE 2**: Train tools on each client (GPU speedup: ~3-5x faster)
3. **PHASE 5**: Local training - 100 epochs per agent (GPU speedup: ~5-10x faster)
4. **PHASE 6**: Pre-FL evaluation
5. **PHASE 7**: Federated Learning - 50 rounds (GPU speedup: ~5-10x faster)
6. **PHASE 8**: Post-FL evaluation
7. **PHASE 9**: Results analysis
8. **PHASE 10**: Save results to `logs/run_YYYYMMDD_HHMMSS/`

**Expected Runtime**:
- CPU (i7-10700): ~1-2 hours
- GPU (RTX 3080): ~10-15 minutes
- **Speedup**: 6-8x faster on GPU

### Option 2: Run on Smaller Dataset (for testing)

```bash
# Smaller dataset (~22K samples) for quick testing
python main.py --dataset multiclass

# Expected runtime on GPU: ~30-60 seconds
```

---

## Model Configuration (Optional)

To adjust GPU-specific settings, edit `config/settings.py`:

```python
# Use GPU if available
self.device = "cuda" if torch.cuda.is_available() else "cpu"

# Batch size (increase for larger GPU memory)
self.batch_size = 32  # GPU with 8GB VRAM: 32, 12GB+: 64-128

# Model size (increase for larger GPU)
self.model_hidden_size = 128  # Larger GPU: 256, 512

# Number of FL rounds
self.num_rounds = 50  # Increase for more thorough training
```

---

## Results & Output

After execution, results are saved to:
```
logs/run_YYYYMMDD_HHMMSS/
├── fl_convergence.json       # FL accuracy over 50 rounds
├── fl_convergence.csv        # CSV version for Excel
├── pre_fl_metrics.json       # Pre-FL baseline (local training)
├── post_fl_metrics.json      # Post-FL results (federated)
├── summary.txt               # Human-readable summary
└── metadata.json             # Experiment configuration
```

---

## Troubleshooting

### Issue 1: `nvidia-smi` command not found

**Solution**:
```powershell
# Windows: Reinstall NVIDIA driver
# Check if NVIDIA driver is installed: Settings → Device Manager → Display adapters

# Linux: Install nvidia-utils
sudo apt install nvidia-utils
```

### Issue 2: `CUDA out of memory` error

**Solutions**:
1. Reduce batch size in `config/settings.py`:
   ```python
   self.batch_size = 16  # from 32
   ```

2. Reduce model size:
   ```python
   self.model_hidden_size = 64  # from 128
   ```

3. Run on smaller dataset:
   ```bash
   python main.py --dataset multiclass
   ```

### Issue 3: PyTorch not using GPU (still using CPU)

**Check**:
```python
python -c "import torch; print(torch.cuda.is_available())"
```

**If False**:
1. Reinstall PyTorch with CUDA support:
   ```bash
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. Verify CUDA installation:
   ```bash
   nvcc --version
   ```

### Issue 4: `No module named 'torch'` or other imports

**Solution**:
```bash
# Make sure virtual environment is activated
# Windows: .\gpu_env\Scripts\Activate.ps1
# Linux: source gpu_env/bin/activate

# Reinstall requirements
pip install -r requirements-gpu.txt
```

### Issue 5: Git clone fails

**Solution**:
```bash
# Install git if needed
# Windows: https://git-scm.com/download/win
# Linux: sudo apt install git

# Configure git
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Try cloning again
git clone https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git
```

---

## Performance Monitoring (Optional)

Monitor GPU usage during training:

**Windows (separate terminal)**:
```powershell
# Real-time GPU monitoring
nvidia-smi -l 1  # Update every 1 second
```

**Linux (separate terminal)**:
```bash
watch -n 1 nvidia-smi
```

**Python-based monitoring**:
```bash
pip install gpustat
gpustat --watch
```

---

## Production Deployment

For large-scale federated learning:

1. **Multi-GPU Setup**:
   ```python
   # Modify config/settings.py
   self.device = "cuda:0"  # Specify GPU ID
   # Or use DataParallel for multi-GPU
   ```

2. **Distributed Training**:
   - Use PyTorch Distributed Data Parallel (DDP)
   - Requires cluster setup (beyond scope of this guide)

3. **Memory Optimization**:
   - Enable mixed precision training
   - Use gradient checkpointing
   - Implement gradient accumulation

---

## Additional Resources

- **PyTorch CUDA Documentation**: https://pytorch.org/docs/stable/cuda.html
- **NVIDIA CUDA Documentation**: https://docs.nvidia.com/cuda/
- **cuDNN Documentation**: https://docs.nvidia.com/deeplearning/cudnn/
- **System Requirements**: https://docs.nvidia.com/cuda/cuda-system-requirements/

---

## Quick Start Checklist

- [ ] NVIDIA Driver installed (`nvidia-smi` works)
- [ ] CUDA Toolkit installed (`nvcc --version` works)
- [ ] cuDNN installed (libraries in CUDA path)
- [ ] Python 3.9 installed
- [ ] Virtual environment created and activated
- [ ] Repository cloned from GitHub
- [ ] `pip install -r requirements-gpu.txt` completed
- [ ] `test_gpu_setup.py` returns "PASSED ✓"
- [ ] Dataset extracted or generated
- [ ] `python main.py --dataset full_dataset` runs successfully

---

**Support**: For issues, check the troubleshooting section or create an issue on the GitHub repository.
