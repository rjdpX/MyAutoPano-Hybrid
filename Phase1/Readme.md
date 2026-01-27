# MyAutoPano — Project 1 (Phase 1 & Phase 2)

The project implements a full panorama stitching pipeline including cylindrical warping, feature detection, Adaptive Non-Maximal Suppression (ANMS), feature description, feature matching, homography estimation using RANSAC, and multiple blending strategies.

---

## 📌 Project Overview

MyAutoPano is an end-to-end computer vision pipeline designed to automate the creation of panoramas. This repository explores the evolution of image alignment, comparing **Traditional Feature-Based Geometry** with modern **Deep Learning Homography Estimation**.

The project is divided into two distinct philosophies:

- **The Classical Pipeline**: Leveraging corner detection, descriptor matching, and robust estimation (RANSAC).
- **The Deep Learning Pipeline**: Utilizing supervised and unsupervised Convolutional Neural Networks (CNNs) to predict homographic transformations directly from image patches.

---

## 🛠 Features

### Phase 1: The Traditional Pipeline

- **Feature Detection**: Harris Corner Detection with Adaptive Non-Maximal Suppression (ANMS) for even feature distribution.
- **Robust Matching**: Feature descriptor extraction and matching with outlier rejection via RANSAC.
- **Blending**: Seamless image warping and stitching to create high-resolution panoramic vistas.

### Phase 2: The Deep Learning Approach

- **Data Generation**: Automated pipeline for creating synthetic warped datasets for training.
- **Supervised Learning**: Regression-based CNN trained to minimize L2 loss between predicted and ground-truth corner displacements.
- **Unsupervised Learning**: Spatial Transformer Network (STN) with photometric loss, requiring no ground-truth labels.

---

## 📂 Repository Structure

```plaintext            
Group4_p1.zip/
├── Phase1/              # Traditional CV algorithms (Corner detection, RANSAC, Blending)
│   └── Code/
│       ├── Wrapper.py
│       └── (additional modules)
├── Phase2/              # Deep Learning models (Supervised & Unsupervised)
│   ├── Code/
│   │   └── Wrapper.py
│   ├── Data_Gen/        # Scripts for synthetic data creation
│   ├── Models/          # Model architectures and weights
│   └── Training/        # Training loops and loss function implementations
├── Data/                # Input images and datasets
├── Results/             # Visual comparisons of stitching outputs
└── Report.pdf           # Detailed technical analysis and performance metrics
```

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

---

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install numpy opencv-python torch torchvision matplotlib
```

---

## 🎯 Execution Guide

To ensure relative paths function correctly, **run scripts from the Phase1 directory**.

### Running Phase 1 

```bash
python Code/Wrapper.py
```

---

## 📁 Project Structure After Execution

After running the project, the directory structure will expand to include generated outputs:

```plaintext
Group_p1.zip/
├── Phase1/
│   ├── Code/
│   │   └── Wrapper.py
│   │   
│   └── R/             
│       ├── panorama_1.jpg
│       ├── feature_matches.jpg
│       └── (intermediate visualizations)
│
├── Phase2/
│   └── Code/
│       ├── Wrapper.py
│       ├── Train.py
│       └── Test.py
│
├── Data/                       # Input images (must be populated)
│   ├── Train/
|   |      ├── CustomSet1
|   |      ├── CustomSet2
|   |      ├── Set1
|   |      ├── Set2
|   |      └── Set3
│   └── Test/
|         ├── TestSet1
|         ├── TestSet2
|         ├── TestSet3
|         └── TestSet4
├── OutputImges
|         ├── anms
|         ├── blend
|         ├── corners
|         ├── descriptors
|         ├── matching
|         └── panaromas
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
├── Report.pdf
└── README.md
```

**Key Points:**
- **OutputImages folder** is automatically created when running `Wrapper.py` in Phase 1
  - Each subfolder contains processed images from both train and test sets
  - `anms/`: Images showing Adaptive Non-Maximal Suppression results
  - `corners/`: Harris corner detection visualizations
  - `descriptors/`: Feature descriptor extraction outputs
  - `matching/`: Feature matching visualizations between image pairs
  - `blend/`: Intermediate blending results
  - `panoramas/`: Final stitched panoramic images


---

## 📝 Implementation Notes

- **Homography**: The DLT (Direct Linear Transform) implementation is written from scratch in NumPy to ensure compliance with geometric constraints.

- **Entry Points**: Use `Wrapper.py` as the main execution script for phase 1. It handles the complete pipeline from data loading to result visualization.

---

## 🔍 Troubleshooting

### Common Issues

1. **CUDA not available**: Ensure CUDA toolkit is installed and compatible with your PyTorch version.
2. **Import errors**: Verify all dependencies are installed in the active environment.
4. **Missing data**: Check that the `Data/` folder contains the required images.
