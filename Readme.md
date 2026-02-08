# MyAutoPano — Complete Project Guide (Phase 1 & Phase 2)

This document provides a **complete, copy-paste-ready guide** for executing the entire MyAutoPano panorama stitching pipeline, from traditional feature-based methods to deep learning homography estimation.

---

## 📌 Project Overview

MyAutoPano is an end-to-end computer vision pipeline designed to automate the creation of panoramas. This repository explores the evolution of image alignment, comparing **Traditional Feature-Based Geometry** with modern **Deep Learning Homography Estimation**.

The project is divided into two distinct philosophies:

- **Phase 1 - The Classical Pipeline**: Leveraging corner detection, descriptor matching, and robust estimation (RANSAC).
- **Phase 2 - The Deep Learning Pipeline**: Utilizing supervised and unsupervised Convolutional Neural Networks (CNNs) to predict homographic transformations directly from image patches.

---

## 🛠 Features

### Phase 1: The Traditional Pipeline

- **Feature Detection**: Harris Corner Detection with Adaptive Non-Maximal Suppression (ANMS) for even feature distribution.
- **Robust Matching**: Feature descriptor extraction and matching with outlier rejection via RANSAC.
- **Blending**: Seamless image warping and stitching to create high-resolution panoramic vistas.

### Phase 2: The Deep Learning Approach

- **Data Generation**: Automated GPU-accelerated pipeline for creating synthetic warped datasets for training.
- **Supervised Learning**: Regression-based CNN (HomographyNet) trained to minimize L2 loss between predicted and ground-truth corner displacements (H4Pt).
- **Unsupervised Learning**: Spatial Transformer Network (STN) with photometric loss, requiring no ground-truth labels.
- **Dual Inference Pipelines**:
  1. **Deep-only** (deep overlap scoring + deep homography)
  2. **Classical matching + deep homography**

---

## 💻 System Configuration

- **OS**: Ubuntu (Linux x86_64)
- **GPU**: NVIDIA GeForce RTX 4080 Laptop
- **Compute**: CUDA 12.8 (nvcc V12.8.93)
- **Environment**: Python 3.8+

### Core Dependencies

| Library | Version |
|---------|---------|
| numpy | 2.2.6 |
| opencv-python | 4.12.0 |
| torch | 2.9.1+cu128 |
| torchvision | 0.24.1+cu128 |
| matplotlib | 3.10.8 |
| kornia | latest |
| tqdm | latest |

---

## 📁 Complete Folder Structure

Your directory layout must match the following:

```text
MyAutoPano/
├── Phase1/
│   └── Code/
│       └── Wrapper.py
│
├── Phase2/
│   ├── Code/
│   │   ├── DataGen/
│   │   │   ├── __init__.py
│   │   │   └── HomographyDataGen_GPU.py
│   │   ├── Network/
│   │   │   ├── __init__.py
│   │   │   └── Network.py
│   │   ├── Misc/
│   │   ├── TxtFiles/
│   │   ├── Train.py
│   │   ├── Test.py
│   │   ├── wrapper_deeplearning.py
│   │   └── Wrapper.py
│   │
│   ├── Data/
│   │   ├── Train.zip   / Train/
│   │   ├── Val.zip     / Val/
│   │   ├── patch_train/        (generated)
│   │   ├── patch_val/          (generated)
│   │   └── unity_hall/         (example panorama dataset)
│   │
│   ├── Checkpoints/
│   │   ├── supervised/
│   │   └── unsupervised/
│   │
│   └── Logs/
│       ├── supervised/
│       └── unsupervised/
│
├── Data/                       # Shared input images
│   ├── Train/
│   │   ├── CustomSet1
│   │   ├── CustomSet2
│   │   ├── Set1
│   │   ├── Set2
│   │   └── Set3
│   └── Test/
│       ├── TestSet1
│       ├── TestSet2
│       ├── TestSet3
│       └── TestSet4
│
├── OutputImages/               # Phase 1 outputs (auto-generated)
│   ├── anms/
│   ├── blend/
│   ├── corners/
│   ├── descriptors/
│   ├── matching/
│   └── panoramas/
│
├── corner.jpg
├── anms_img.jpg
├── Harris corners_bs_2.png
├── Harris corners_bs_3_dilation.png
├── Harris corners_bs_3.png
├── harris_anms_img_1.jpg
├── harris_anms_img_2.jpg
├── harris_anms_img_3.jpg
├── mypano_CustomSet1.png
├── mypano_CustomSet2_with_bundle_adjustment.png
├── mypano_Set1_with_bundle_adjustment.png
├── mypano_Set2_with_bundle_adjustment.png
├── mypano_Set3_with_bundle_adjustment.png
├── CV_P1_Report.pdf
└── README.md
```

---

## 🚀 Getting Started

### Step 1: Create Conda Environment

Open your terminal (Linux/Mac) or Anaconda Prompt (Windows) and run:

```bash
# Create new conda environment with Python 3.10
conda create -n cv_project python=3.10 -y

# Activate the environment
conda activate cv_project
```

**Verify activation:**
```bash
# Should show: cv_project
conda env list
```

**Alternative: Using Python Virtual Environment**

From the project root, create and activate a virtual environment:

```bash
# Create environment
python3 -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows PowerShell)
# venv\Scripts\Activate.ps1
```

---

### Step 2: Install PyTorch with CUDA Support

**Visit the official PyTorch website to get the installation command for your system:**

🔗 **https://pytorch.org/get-started/locally/**

Select your preferences (OS, Package Manager, Python version, CUDA version) and copy the generated command.

**Example for CUDA 12.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

---

### Step 3: Install All Dependencies

```bash
pip install --upgrade pip
pip install numpy opencv-python matplotlib tqdm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install kornia
```

**Verify CUDA (for Phase 2):**
```bash
python - <<EOF
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
EOF
```

---

## 🎯 Phase 1: Traditional Pipeline Execution

### Running Phase 1

**⚠️ Important**: Run all Phase 1 commands from the `Phase1/` directory.

```bash
cd Phase1/
python Code/Wrapper.py
```

### What Phase 1 Does

1. Loads image sets from `Data/Train/` and `Data/Test/`
2. Performs cylindrical warping (optional)
3. Detects corners using Shi-Tomasi
4. Applies Adaptive Non-Maximal Suppression (ANMS)
5. Extracts feature descriptors
6. Matches features between image pairs
7. Estimates homographies using RANSAC
8. Performs bundle adjustment (optional)
9. Stitches images into panoramas
10. Saves all intermediate results in `OutputImages/`

### Phase 1 Outputs

After execution, you'll find:

```plaintext
OutputImages/
├── anms/              # ANMS visualization results
├── corners/           # Shi-Tomasi corner detections
├── descriptors/       # Feature descriptor outputs
├── matching/          # Feature matching visualizations
├── blend/             # Blending intermediate steps
└── panoramas/         # Final stitched panoramas
```

Plus root-level outputs:
- `mypano_*.png` - Final panorama images
- Various corner and ANMS visualization files

---

## 🎯 Phase 2: Deep Learning Pipeline Execution

**⚠️ Important**: All Phase 2 commands assume you run them from `PHASE2/Code/`.

```bash
cd PHASE2/Code
```

---

### 1️⃣ Data Generation (GPU-Accelerated)

#### What This Does

`HomographyDataGen_GPU.py`:
- Reads images from `PHASE2/Data/Train` and `PHASE2/Data/Val`
- Auto-extracts `Train.zip` / `Val.zip` if needed
- Generates multiple random homography-warped patch pairs per image
- Saves:
  - Patch A / Patch B images
  - Ground-truth H4Pt labels
  - Metadata (CA, CB, HAB, HBA, xy)

#### Run Data Generation

```bash
python3 DataGen/HomographyDataGen_GPU.py \
  --gray \
  --samples_per_image 10 \
  --batch_size 50 \
  --device cuda
```

#### Common Variations

**Generate more data:**
```bash
python3 DataGen/HomographyDataGen_GPU.py \
  --gray \
  --samples_per_image 30 \
  --batch_size 80
```

**Disable translation augmentation:**
```bash
python3 DataGen/HomographyDataGen_GPU.py \
  --gray \
  --no_translation
```

#### Output After DataGen

```plaintext
PHASE2/Data/
├── patch_train/
│   ├── *_PA.png
│   ├── *_PB.png
│   ├── *_H4Pt.npy
│   └── *_meta.npz
└── patch_val/
    ├── *_PA.png
    ├── *_PB.png
    ├── *_H4Pt.npy
    └── *_meta.npz
```

---

### 2️⃣ Training

#### 2.1 Supervised Training

Uses H4Pt ground truth labels.

```bash
python3 Train.py \
  --mode supervised \
  --NumEpochs 50 \
  --MiniBatchSize 64 \
  --lr 1e-4
```

**Outputs:**
```plaintext
PHASE2/Checkpoints/supervised/
├── best.pt
├── 0model.ckpt
├── 1model.ckpt
└── ...

PHASE2/Logs/supervised/
```

**Resume training:**
```bash
python3 Train.py --mode supervised --LoadCheckPoint 1
```

#### 2.2 Unsupervised Training

Uses photometric loss (no labels required during training).

```bash
python3 Train.py \
  --mode unsupervised \
  --NumEpochs 50 \
  --MiniBatchSize 64 \
  --lr 1e-4 \
  --rho 32 \
  --bound_mode clamp
```

**Outputs:**
```plaintext
PHASE2/Checkpoints/unsupervised/
PHASE2/Logs/unsupervised/
```

---

### 3️⃣ TensorBoard Monitoring (Optional)

```bash
tensorboard --logdir ../Logs
```

Open the printed URL in your browser to monitor training progress.

---

### 4️⃣ Testing / Evaluation (Patch-Level)

⚠️ **Note**: If you see `ERROR: patch_test does not exist`, use `patch_val` instead.

#### Supervised Model Evaluation

```bash
python3 Test.py \
  --ModelType supervised \
  --ModelPath ../Checkpoints/supervised/best.pt \
  --BasePath ../Data/patch_val \
  --Mode with_h4pt \
  --SavePath ../TestResults_Supervised_Val \
  --Segregate
```

#### Unsupervised Model Evaluation

```bash
python3 Test.py \
  --ModelType unsupervised \
  --ModelPath ../Checkpoints/unsupervised/best.pt \
  --BasePath ../Data/patch_val \
  --Mode with_h4pt \
  --SavePath ../TestResults_Unsupervised_Val \
  --Segregate
```

---

### 5️⃣ Panorama Stitching (Inference)

You have **two independent panorama pipelines** in Phase 2:

#### Pipeline A: Deep-Only Panorama

Uses:
- Deep overlap scoring
- Deep homography estimation
- No classical features

```bash
python3 wrapper_deeplearning.py \
  --ImagePath ../Data/unity_hall/ \
  --ModelPath ../Checkpoints/supervised/best.pt \
  --OutputPath unity_sup_pano.png \
  --ResizeScale 0.25 \
  --OrderResize 1.0 \
  --grid_n 5 \
  --search_step 16 \
  --candidates_cap 100 \
  --keep_top_k 80 \
  --batch_size 128
```

#### Pipeline B: Classical Matching + Deep Homography

Uses:
- Shi-Tomasi + custom descriptors for ordering
- Deep homography estimation for warping

```bash
python3 Wrapper.py \
  --ImagePath ../Data/unity_hall/ \
  --ModelPath ../Checkpoints/supervised/best.pt \
  --OutputPath unity_sup_pano.png \
  --Device cuda \
  --MaxDimension 480 \
  --NumFeatures 1000 \
  --RatioThresh 0.75
```

---

## 📝 Implementation Notes

### Phase 1 Notes

- **Homography**: The DLT (Direct Linear Transform) implementation is written from scratch in NumPy to ensure compliance with geometric constraints.
- **Entry Point**: Use `Wrapper.py` as the main execution script. It handles the complete pipeline from data loading to result visualization.
- **OutputImages folder** is automatically created when running `Wrapper.py`
- Each subfolder contains processed images from both train and test sets

### Phase 2 Notes

- **GPU Acceleration**: Data generation leverages CUDA for 10-50x speedup
- **Model Architecture**: HomographyNet is a lightweight CNN with 4 convolutional layers
- **Patch Size**: Default 128x128 patches with 32-pixel perturbation range
- **Loss Functions**:
  - Supervised: L2 loss on H4Pt corner displacements
  - Unsupervised: Photometric loss using spatial transformer networks

---

## 🔍 Troubleshooting

### Common Issues

1. **CUDA not available**: 
   - Ensure CUDA toolkit is installed and compatible with your PyTorch version
   - Check GPU drivers are up to date
   - Verify with `nvidia-smi` command

2. **Import errors**: 
   - Verify all dependencies are installed in the active environment
   - Check Python version compatibility (3.8+)

3. **Missing data**: 
   - Check that the `Data/` folder contains the required images
   - For Phase 2, ensure `Train.zip` and `Val.zip` are present

4. **Relative path errors**:
   - **Phase 1**: Always run from `Phase1/` directory
   - **Phase 2**: Always run from `PHASE2/Code/` directory

5. **Out of memory errors**:
   - Reduce `--MiniBatchSize` during training
   - Reduce `--batch_size` during data generation
   - Lower `--samples_per_image` count

6. **Poor panorama quality**:
   - Try different blending modes in Phase 1
   - Adjust feature detection parameters
   - For Phase 2, train longer or try different learning rates

---

## 🎓 Learning Resources

- **Phase 1 Concepts**: Feature detection, RANSAC, homography estimation
- **Phase 2 Concepts**: CNNs, spatial transformers, supervised vs unsupervised learning
- **Report**: See `CV_P1_Report.pdf` for detailed methodology and results

---