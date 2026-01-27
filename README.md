# MyAutoPano-Hybrid: A Dual-Generational Approach to Image Stitching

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
├── Phase1               # Traditional CV algorithms (Corner detection, RANSAC, Blending)
│   └── Code
│       ├── Wrapper.py
│       └── (additional subfolders/files)
├── Phase2/              # Deep Learning models (Supervised & Unsupervised)
│   ├── Data_Gen/        # Scripts for synthetic data creation
│   ├── Models/          # Model architectures and weights
│   └── Training/        # Training loops and loss function implementations
├── Results/             # Visual comparisons of stitching outputs
└── Report.pdf           # Detailed technical analysis and performance metrics

```

# Project Setup and Execution Guide

This repository contains the code and report for **Phase 1** and **Phase 2** of the project. The primary entry point for execution is the `Wrapper.py` file inside the respective `Code/` directories.

This README explains how to:

1. Create and activate a Python virtual environment
2. Install dependencies
3. Run the `Wrapper.py` script correctly

---

## Directory Structure


💻 System Configuration

    OS: Ubuntu (Linux x86_64)

    GPU: NVIDIA GeForce RTX 4080 Laptop

    Compute: CUDA 12.8 (nvcc V12.8.93)

    Environment: Python 3.8+

Core Dependencies
Library	Version
numpy	2.2.6
opencv-python	4.12.0
torch	2.9.1+cu128
torchvision	0.24.1+cu128
matplotlib	3.10.8
🚀 Getting Started
1. Environment Setup

From the project root, create and activate a virtual environment:
Bash

# Create environment
python3 -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows PowerShell)
# venv\Scripts\Activate.ps1

2. Install Dependencies
Bash

pip install --upgrade pip
pip install numpy opencv-python torch torchvision matplotlib

3. Execution Guide

To ensure relative paths function correctly, always run scripts from the project root.
Running Phase 1 (Classical)
Bash

python Phase1/Code/Wrapper.py

Running Phase 2 (Deep Learning)
Bash

python Phase2/Code/Wrapper.py

📝 Implementation Notes

    GPU Acceleration: To verify your GPU is accessible by PyTorch, run nvidia-smi and check torch.cuda.is_available() in Python.

    Data Paths: Ensure your Data/ folder is populated before running Phase 2. The Wrapper.py scripts are designed as the primary drivers—avoid running Train.py or Test.py in isolation unless performing specific experiments.

    Homography: The DLT implementation is written from scratch in NumPy to ensure compliance with geometric constraints.

✉️ Contact

For technical inquiries or issues regarding the implementation, please refer to the Report.pdf or contact the project author.

Happy experimenting! 🚀
