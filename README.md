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
├── Phase1/              # Traditional CV algorithms (Corner detection, RANSAC, Blending)
├── Phase2/              # Deep Learning models (Supervised & Unsupervised)
│   ├── Data_Gen/        # Scripts for synthetic data creation
│   ├── Models/          # Model architectures and weights
│   └── Training/        # Training loops and loss function implementations
├── Results/             # Visual comparisons of stitching outputs
└── Report.pdf           # Detailed technical analysis and performance metrics
