# GitHub Upload & Setup Instructions

This document provides step-by-step instructions to upload the Federated Multi-Agent IoT System to GitHub.

## Table of Contents
1. [Create GitHub Repository](#create-github-repository)
2. [Push Code to GitHub](#push-code-to-github)
3. [Clone & Run on Another Machine](#clone--run-on-another-machine)
4. [Repository Structure](#repository-structure)

---

## Create GitHub Repository

### Step 1: Create GitHub Account (if you don't have one)

1. Go to: https://github.com/signup
2. Enter email, password, username
3. Verify email address
4. Complete setup

### Step 2: Create New Repository on GitHub

1. **Login** to GitHub: https://github.com/login
2. **Click** the "+" icon (top-right) → "New repository"
3. **Fill in details**:
   - Repository name: `Agent_PPr_Imp` (or your preferred name)
   - Description: `Federated Multi-Agent Tool-Using IoT System with Architecture Components`
   - Visibility: **Public** (unless you want private)
   - **Do NOT initialize** with README (we have our own)

4. **Click** "Create repository"

5. **Copy the repository URL**:
   - You'll see: `https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git`
   - Save this URL (needed in next steps)

---

## Push Code to GitHub

### Step 1: Install Git (if not already installed)

**Windows**:
- Download: https://git-scm.com/download/win
- Run installer with default settings
- Restart terminal/PowerShell

**Linux**:
```bash
sudo apt install git
```

### Step 2: Configure Git

```bash
git config --global user.name "Your Full Name"
git config --global user.email "your.email@example.com"

# Verify
git config --list
```

### Step 3: Navigate to Project Directory

```powershell
# Windows
cd h:\MS\sem_4\Agentic_AI\assignments\Agent_PPr_Imp

# Linux
cd /path/to/Agent_PPr_Imp
```

### Step 4: Check Current Git Status

```bash
git status
```

**Expected output**: Shows modified files and untracked files

### Step 5: Add Remote GitHub Repository

```bash
# Replace YOUR_USERNAME and REPO_NAME with your actual values
git remote add origin https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git

# Or if you already have origin:
git remote set-url origin https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git

# Verify
git remote -v
```

### Step 6: Add All Relevant Files to Git

```bash
# Add all files (respects .gitignore)
git add .

# Verify what will be committed
git status
```

**Should show**:
- ✓ `main.py`
- ✓ `config/settings.py`
- ✓ `agents/iot_agent.py`
- ✓ `tools/`, `training/`, `preprocessing/` directories
- ✓ `README.md`, `IMPLEMENTATION_SUMMARY.md`
- ✓ `GPU_CUDA_SETUP.md`, `GITHUB_SETUP.md`
- ✓ `requirements.txt`, `requirements-gpu.txt`
- ✓ `.gitignore`, `LICENSE`
- ✓ `architecture_overview.md`, `.env`

**Should NOT show**:
- ✗ `data/` directory
- ✗ `logs/` directory
- ✗ `checkpoints/` directory
- ✗ `*.zip` files
- ✗ `__pycache__/`

### Step 7: Commit Changes

```bash
git commit -m "Initial commit: Federated Multi-Agent IoT System with GPU support

- Complete architecture: Planner, Memory, Communicator, ToolExecutor
- 9 agents with 4 tools each (StatsAnalyzer, AnomalyDetector, AttackClassifier, APILookup)
- Federated learning simulation (50 rounds)
- Support for full dataset (4.8M samples) and multiclass (22K samples)
- GPU/CUDA optimization guide included
- Data normalization and early stopping implemented"
```

### Step 8: Push to GitHub

```bash
# Push to main branch
git branch -M main
git push -u origin main

# If you get authentication error:
# - GitHub now requires personal access token or SSH key
# - See "Authentication" section below
```

---

## Authentication: GitHub Token or SSH

### Option A: Personal Access Token (Recommended for Beginners)

**Create Token**:
1. Go to: https://github.com/settings/tokens
2. Click "Generate new token" → "Generate new token (classic)"
3. **Token name**: `Local_Development`
4. **Expiration**: 90 days (or No expiration)
5. **Scopes**: Check `repo` (full control of repositories)
6. **Generate token** and copy it (you won't see it again!)

**Use Token for Push**:
```bash
# When prompted for password, paste the token instead
git push -u origin main

# Or cache the token
git config credential.helper store
# Now enter token as password (will be saved locally)
```

### Option B: SSH Key (More Secure)

**Generate SSH Key** (if you don't have one):
```bash
# Windows PowerShell (as Admin)
ssh-keygen -t ed25519 -C "your.email@example.com"

# Linux/Mac
ssh-keygen -t ed25519 -C "your.email@example.com"

# Follow prompts (press Enter for default location)
# Don't set passphrase (or remember it)
```

**Add SSH Key to GitHub**:
1. Go to: https://github.com/settings/keys
2. Click "New SSH key"
3. **Copy SSH public key**:
   ```bash
   # Windows
   Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub | Set-Clipboard
   
   # Linux/Mac
   cat ~/.ssh/id_ed25519.pub | pbcopy
   ```
4. **Paste** into GitHub and save

**Update Remote to Use SSH**:
```bash
git remote set-url origin git@github.com:YOUR_USERNAME/Agent_PPr_Imp.git
git push -u origin main
```

---

## Verify Push Success

After `git push`:

1. **Go to your GitHub repository**: https://github.com/YOUR_USERNAME/Agent_PPr_Imp
2. **Verify you see**:
   - All source code files
   - `.env`, `requirements.txt`, `requirements-gpu.txt`
   - Documentation files (README.md, GPU_CUDA_SETUP.md, etc.)
   - `.gitignore` (should hide `data/`, `logs/`)

3. **Verify you DON'T see**:
   - `data/` folder (entire directory hidden)
   - `logs/` folder
   - `checkpoints/` folder
   - `*.zip` files

---

## Clone & Run on Another Machine

### Step 1: Clone Repository

On the new machine:

```bash
# Navigate to desired directory
cd /path/to/projects

# Clone the repository
git clone https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git
cd Agent_PPr_Imp
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv gpu_env
.\gpu_env\Scripts\Activate.ps1

# Linux/Mac
python3 -m venv gpu_env
source gpu_env/bin/activate
```

### Step 3: Install GPU Dependencies

```bash
# Install GPU-enabled PyTorch + dependencies
pip install -r requirements-gpu.txt

# Or CPU-only version (slower):
# pip install -r requirements.txt
```

### Step 4: Download Dataset

The dataset is NOT in the GitHub repository (it's too large: ~3GB).

**Option A: Download from Original Source**:
```bash
# If you have the dataset file
unzip Agent_Project_Dataset.zip -d data/
```

**Option B: Generate from Raw Data**:
```bash
# If you have raw N-BaIoT dataset files
python preprocessing/run_preprocessing.py
python create_full_dataset_splits.py
```

### Step 5: Verify GPU Setup

```bash
python test_gpu_setup.py
# Should output: "GPU Computation Test: PASSED ✓"
```

### Step 6: Run the System

```bash
# Run with full dataset on GPU
python main.py --dataset full_dataset

# Or multiclass for quick testing
python main.py --dataset multiclass
```

---

## Repository Structure (What's Uploaded)

```
Agent_PPr_Imp/
├── main.py                      # Main orchestrator
├── config/
│   └── settings.py              # Configuration management
├── agents/
│   ├── iot_agent.py            # IoT agent implementation
│   └── tool_selector_model.py  # Neural network training
├── tools/
│   ├── __init__.py
│   ├── api_tool.py             # API lookup tool
│   ├── anomaly_detector.py      # Anomaly detection
│   ├── attack_classifier.py     # Attack classification
│   └── stats_analyzer.py        # Statistical analysis
├── training/
│   ├── __init__.py
│   ├── agent_trainer.py         # Agent training logic
│   ├── results_manager.py       # Results persistence
│   └── fl_aggregator.py         # Federated learning aggregation
├── preprocessing/
│   ├── __init__.py
│   ├── data_loader.py           # Data loading utilities
│   ├── run_preprocessing.py     # Data preprocessing pipeline
│   └── generate_tool_labels.py  # Label generation
├── fl/
│   ├── __init__.py
│   └── aggregation_server.py    # FL aggregation server
├── create_full_dataset_splits.py    # Full dataset generator
├── create_multiclass_splits.py      # Multiclass dataset generator
├── retrain_tools.py                 # Tool retraining utility
├── test_agent.py                    # Agent testing
├── test_tools.py                    # Tool testing
├── test_train_local.py              # Local training testing
│
├── .env                         # Environment variables
├── .gitignore                   # Git ignore rules
├── README.md                    # Project overview
├── IMPLEMENTATION_SUMMARY.md    # Implementation details
├── architecture_overview.md     # Architecture diagram
├── GPU_CUDA_SETUP.md           # ← GPU/CUDA installation guide
├── GITHUB_SETUP.md             # ← This file (GitHub upload guide)
├── requirements.txt             # CPU dependencies
├── requirements-gpu.txt        # ← GPU dependencies (new)
├── LICENSE                      # MIT License
├── project_checklist.txt        # Feature checklist
│
├── data/                        # ❌ NOT uploaded (too large)
│   ├── raw/                     # Raw data files
│   └── splits/                  # Train/val/test splits
│       ├── multiclass/
│       └── full_dataset/
│
├── logs/                        # ❌ NOT uploaded (generated at runtime)
│   └── run_YYYYMMDD_HHMMSS/    # Results per run
│
└── checkpoints/                 # ❌ NOT uploaded (generated at runtime)
    └── agent_*.pt              # Model checkpoints
```

---

## Useful Git Commands

### Update Local Repository
```bash
# Pull latest changes from GitHub
git pull origin main
```

### Make Changes & Push

```bash
# Check what changed
git status

# Add specific files
git add config/settings.py

# Or add all changes
git add .

# Commit with message
git commit -m "Update: Fixed normalization bug"

# Push to GitHub
git push origin main
```

### View Commit History
```bash
git log --oneline -10
```

### Create a Branch (for experimental features)
```bash
# Create and switch to new branch
git checkout -b feature/gpu-optimization

# Make changes and commit
git add .
git commit -m "Add mixed precision training"

# Push branch to GitHub
git push origin feature/gpu-optimization

# Later: Create Pull Request on GitHub to merge back to main
```

---

## Repository Visibility & Collaboration

### Make Repository Public (allow others to see)
- GitHub repo page → Settings → Visibility → "Public"

### Allow Others to Contribute
- GitHub repo page → Settings → Collaborators → Add collaborators by GitHub username

### Create Release (for milestones)
1. Go to: GitHub repo → Releases → Draft new release
2. Tag version: `v1.0.0` (semantic versioning)
3. Title: `v1.0.0 - Initial Release`
4. Description: List features/improvements
5. Publish

---

## Troubleshooting GitHub Upload

### Issue 1: `fatal: not a git repository`
**Solution**:
```bash
# Make sure you're in the correct directory
cd h:\MS\sem_4\Agentic_AI\assignments\Agent_PPr_Imp

# Check git status
git status
```

### Issue 2: Authentication failed
**Solution**:
- Use Personal Access Token instead of password
- Or setup SSH key (see "Authentication" section)

### Issue 3: `data/` folder accidentally uploaded
**Solution**:
```bash
# Remove from git (but keep local files)
git rm -r --cached data/
git commit -m "Remove dataset from repo (too large)"
git push origin main
```

### Issue 4: Large files rejected
**Error**: `This exceeds GitHub's file size limit of 100.00 MB`

**Solution**:
- Add to `.gitignore` and commit
- Or use Git LFS for large files: https://git-lfs.github.com/

---

## What to Share with Others

After uploading to GitHub, you can share:

**Public Link**: `https://github.com/YOUR_USERNAME/Agent_PPr_Imp`

**Clone Command**: 
```bash
git clone https://github.com/YOUR_USERNAME/Agent_PPr_Imp.git
```

**Setup Instructions**:
1. Follow "Clone & Run on Another Machine" section above
2. Or point them to `GPU_CUDA_SETUP.md` for full environment setup

---

## Next Steps

After successfully uploading:

1. ✅ Share GitHub link with classmates/advisors
2. ✅ Enable GitHub Pages for documentation (optional)
   - Settings → Pages → Select main branch
3. ✅ Create Issues for future improvements
4. ✅ Use Projects/Wiki for documentation
5. ✅ Monitor Insights → Traffic to see who clones/visits

---

**Questions?** Check GitHub Help: https://help.github.com/
