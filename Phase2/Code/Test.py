#!/usr/bin/env python3
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code

Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute

Integrated Testing Script for Unsupervised Homography Estimation
- Tests on synthetic pairs generated from real images
- Computes End-Point Error (EPE) metrics
- Works with Network.py module
- Supports both supervised and unsupervised models
"""

import cv2
import os
import sys
import glob
import numpy as np
import argparse
import torch
import torch.nn as nn
from tqdm import tqdm
import time
from pathlib import Path

# Import from Network module
from Network.Network import Homographynet

# Don't generate pyc codes
sys.dont_write_bytecode = True


# ============================================================================
# SETUP AND UTILITIES
# ============================================================================
def SetupAll(BasePath):
    """
    Setup testing environment and discover test images.
    
    Args:
        BasePath: Path to directory containing test images
    
    Returns:
        ImageSize: Size configuration [H, W, C]
        TestImagePaths: List of paths to test images
    """
    PatchSize = 128
    ImageSize = [PatchSize, PatchSize, 1]  # Grayscale
    
    # Get all test images (supports .jpg, .png, .jpeg)
    TestImagePaths = []
    if os.path.isdir(BasePath):
        for ext in ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG']:
            for ImagePath in glob.glob(os.path.join(BasePath, ext)):
                TestImagePaths.append(ImagePath)
    
    if len(TestImagePaths) == 0:
        print(f"ERROR: No test images found in {BasePath}")
        sys.exit(1)
    
    # Sort for reproducibility
    TestImagePaths.sort()
    
    print(f"Found {len(TestImagePaths)} test images")
    
    return ImageSize, TestImagePaths


def ReadAndPreprocessImage(ImagePath, PatchSize=128):
    """
    Read and preprocess image for testing.
    
    Args:
        ImagePath: Path to image file
        PatchSize: Size of patches to extract
    
    Returns:
        ImageColor: Original color image
        ImageGray: Grayscale version
    """
    Image = cv2.imread(ImagePath)
    if Image is None:
        print(f"ERROR: Cannot read image {ImagePath}")
        return None, None
    
    ImageGray = cv2.cvtColor(Image, cv2.COLOR_BGR2GRAY)
    
    return Image, ImageGray


# ============================================================================
# SYNTHETIC PAIR GENERATION
# ============================================================================
def GenerateSyntheticPair(ImageGray, PatchSize=128, Rho=32):
    """
    Generate synthetic patch pair with known homography for testing.
    
    This mimics the training data generation process:
    1. Extract random patch PA from image
    2. Apply random corner perturbations
    3. Warp image with inverse homography
    4. Extract PB from warped image at same location
    
    Args:
        ImageGray: Grayscale source image
        PatchSize: Size of patches (default: 128)
        Rho: Maximum corner perturbation in pixels (default: 32)
    
    Returns:
        PA: Source patch (H, W)
        PB: Target patch (H, W)
        H4Pt_GT: Ground truth corner displacements (8,)
        CA: Original corner positions (4, 2)
    """
    H, W = ImageGray.shape
    
    # Ensure image is large enough for patch extraction after perturbation
    if H < PatchSize + 2*Rho or W < PatchSize + 2*Rho:
        # Resize image if too small
        scale = max((PatchSize + 2*Rho) / H, (PatchSize + 2*Rho) / W)
        NewH = int(H * scale) + 10
        NewW = int(W * scale) + 10
        ImageGray = cv2.resize(ImageGray, (NewW, NewH))
        H, W = ImageGray.shape
    
    # Random patch location in valid region (avoids boundary issues)
    y = np.random.randint(Rho, H - PatchSize - Rho)
    x = np.random.randint(Rho, W - PatchSize - Rho)
    
    # Extract patch A
    PA = ImageGray[y:y+PatchSize, x:x+PatchSize].copy()
    
    # Define corners of patch A in image coordinates
    # Corner order: [TL, TR, BR, BL]
    CA = np.array([
        [x, y],                          # Top-left
        [x + PatchSize, y],              # Top-right
        [x + PatchSize, y + PatchSize],  # Bottom-right
        [x, y + PatchSize]               # Bottom-left
    ], dtype=np.float32)
    
    # Random perturbation for each corner
    perturbation = np.random.randint(-Rho, Rho+1, size=(4, 2)).astype(np.float32)
    CB = CA + perturbation
    
    # Compute H4Pt ground truth (corner displacements)
    H4Pt_GT = (CB - CA).reshape(-1)  # Shape: (8,)
    
    # Compute homography from CA to CB
    H_AB = cv2.getPerspectiveTransform(CA, CB)
    H_BA = np.linalg.inv(H_AB)
    
    # Warp entire image with inverse homography
    IB = cv2.warpPerspective(ImageGray, H_BA, (W, H))
    
    # Extract patch B at same location as PA
    PB = IB[y:y+PatchSize, x:x+PatchSize].copy()
    
    return PA, PB, H4Pt_GT, CA


# ============================================================================
# EVALUATION METRICS
# ============================================================================
def ComputeEPE(H4Pt_pred, H4Pt_GT):
    """
    Compute End-Point Error (EPE) - average L2 distance between
    predicted and ground truth corner positions.
    
    Args:
        H4Pt_pred: Predicted corner displacements (8,)
        H4Pt_GT: Ground truth corner displacements (8,)
    
    Returns:
        EPE: Average L2 error across 4 corners in pixels
    """
    # Reshape to (4, 2) for easier computation
    pred_corners = H4Pt_pred.reshape(4, 2)
    gt_corners = H4Pt_GT.reshape(4, 2)
    
    # Compute L2 distance for each corner
    distances = np.linalg.norm(pred_corners - gt_corners, axis=1)
    
    # Average across 4 corners
    EPE = np.mean(distances)
    
    return EPE


def ComputePerCornerError(H4Pt_pred, H4Pt_GT):
    """
    Compute per-corner L2 errors.
    
    Args:
        H4Pt_pred: Predicted corner displacements (8,)
        H4Pt_GT: Ground truth corner displacements (8,)
    
    Returns:
        errors: L2 error for each corner (4,)
    """
    pred_corners = H4Pt_pred.reshape(4, 2)
    gt_corners = H4Pt_GT.reshape(4, 2)
    
    errors = np.linalg.norm(pred_corners - gt_corners, axis=1)
    
    return errors


# ============================================================================
# TESTING OPERATION
# ============================================================================
def TestOperation(ImageSize, ModelPath, TestImagePaths, NumTestsPerImage=5):
    """
    Main testing operation - evaluates model on synthetic pairs.
    
    Args:
        ImageSize: Image size configuration
        ModelPath: Path to trained model checkpoint
        TestImagePaths: List of test image paths
        NumTestsPerImage: Number of synthetic pairs per image
    
    Returns:
        mean_epe: Mean EPE across all test samples
    """
    PatchSize = ImageSize[0]
    
    # Check if CUDA is available
    Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {Device}")
    
    # Load model
    print(f"\nLoading model from: {ModelPath}")
    model = Homographynet(in_channels=2)
    model = model.to(Device)
    
    # Load checkpoint
    CheckPoint = torch.load(ModelPath, map_location=Device)
    if "model_state_dict" in CheckPoint:
        model.load_state_dict(CheckPoint["model_state_dict"])
        if "epoch" in CheckPoint:
            print(f"  Loaded from epoch: {CheckPoint['epoch']}")
        if "val_loss" in CheckPoint:
            print(f"  Validation loss: {CheckPoint['val_loss']:.6f}")
    else:
        model.load_state_dict(CheckPoint)
    
    model.eval()
    
    print(f"Model loaded successfully!")
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,}")
    
    # Statistics storage
    all_epes = []
    all_corner_errors = []
    all_times = []
    
    print(f"\n{'='*60}")
    print(f"Testing on {len(TestImagePaths)} images...")
    print(f"Generating {NumTestsPerImage} synthetic pairs per image")
    print(f"{'='*60}\n")
    
    # Test on each image
    for img_idx, ImagePath in enumerate(tqdm(TestImagePaths, desc="Testing Images")):
        ImageName = os.path.basename(ImagePath)
        
        # Read image
        ImageColor, ImageGray = ReadAndPreprocessImage(ImagePath, PatchSize)
        if ImageGray is None:
            continue
        
        image_epes = []
        
        # Generate multiple synthetic pairs per image
        for test_idx in range(NumTestsPerImage):
            # Generate synthetic pair with ground truth
            PA, PB, H4Pt_GT, CA = GenerateSyntheticPair(ImageGray, PatchSize, Rho=32)
            
            # Normalize to [0, 1]
            PA_norm = PA.astype(np.float32) / 255.0
            PB_norm = PB.astype(np.float32) / 255.0
            
            # Create input tensor [1, 2, H, W]
            # Channel 0: PA, Channel 1: PB
            Input = np.stack([PA_norm, PB_norm], axis=0)
            Input = torch.from_numpy(Input).unsqueeze(0).float().to(Device)
            
            # Forward pass
            with torch.no_grad():
                start_time = time.time()
                H4Pt_pred = model(Input)
                inference_time = time.time() - start_time
            
            # Convert to numpy
            H4Pt_pred = H4Pt_pred.cpu().numpy().squeeze()
            
            # Compute metrics
            epe = ComputeEPE(H4Pt_pred, H4Pt_GT)
            corner_errors = ComputePerCornerError(H4Pt_pred, H4Pt_GT)
            
            image_epes.append(epe)
            all_epes.append(epe)
            all_corner_errors.extend(corner_errors)
            all_times.append(inference_time * 1000)  # Convert to ms
    
    # Convert to numpy arrays for statistics
    all_epes = np.array(all_epes)
    all_corner_errors = np.array(all_corner_errors)
    all_times = np.array(all_times)
    
    # Compute overall statistics
    mean_epe = np.mean(all_epes)
    std_epe = np.std(all_epes)
    median_epe = np.median(all_epes)
    min_epe = np.min(all_epes)
    max_epe = np.max(all_epes)
    
    mean_corner_error = np.mean(all_corner_errors)
    std_corner_error = np.std(all_corner_errors)
    
    mean_time = np.mean(all_times)
    std_time = np.std(all_times)
    
    # Print results
    print("\n" + "="*60)
    print("TESTING RESULTS")
    print("="*60)
    print(f"Total test samples: {len(all_epes)}")
    print(f"Images tested: {len(TestImagePaths)}")
    print(f"Tests per image: {NumTestsPerImage}")
    print("-"*60)
    print(f"EPE Statistics (pixels):")
    print(f"  Mean:   {mean_epe:.2f} ± {std_epe:.2f}")
    print(f"  Median: {median_epe:.2f}")
    print(f"  Min:    {min_epe:.2f}")
    print(f"  Max:    {max_epe:.2f}")
    print("-"*60)
    print(f"Per-Corner Error (pixels):")
    print(f"  Mean:   {mean_corner_error:.2f} ± {std_corner_error:.2f}")
    print("-"*60)
    print(f"Inference Performance:")
    print(f"  Time:       {mean_time:.2f} ± {std_time:.2f} ms")
    print(f"  Throughput: {1000.0/mean_time:.1f} samples/sec")
    print("="*60)
    
    # Save results to file
    SaveDir = Path(ModelPath).parent
    ResultsPath = SaveDir / 'test_results.txt'
    
    with open(ResultsPath, 'w') as f:
        f.write("="*60 + "\n")
        f.write("UNSUPERVISED HOMOGRAPHY TESTING RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"Model: {ModelPath}\n")
        f.write(f"Test images: {len(TestImagePaths)}\n")
        f.write(f"Total samples: {len(all_epes)}\n")
        f.write(f"Tests per image: {NumTestsPerImage}\n")
        f.write("-"*60 + "\n")
        f.write(f"EPE Statistics (pixels):\n")
        f.write(f"  Mean:   {mean_epe:.2f} ± {std_epe:.2f}\n")
        f.write(f"  Median: {median_epe:.2f}\n")
        f.write(f"  Min:    {min_epe:.2f}\n")
        f.write(f"  Max:    {max_epe:.2f}\n")
        f.write("-"*60 + "\n")
        f.write(f"Per-Corner Error (pixels):\n")
        f.write(f"  Mean:   {mean_corner_error:.2f} ± {std_corner_error:.2f}\n")
        f.write("-"*60 + "\n")
        f.write(f"Inference Performance:\n")
        f.write(f"  Time:       {mean_time:.2f} ± {std_time:.2f} ms\n")
        f.write(f"  Throughput: {1000.0/mean_time:.1f} samples/sec\n")
        f.write("="*60 + "\n")
    
    print(f"\nResults saved to: {ResultsPath}")
    
    return mean_epe


# ============================================================================
# MAIN
# ============================================================================
def main():
    """
    Main function to test homography model.
    
    Supports both supervised and unsupervised models.
    Generates synthetic test pairs from real images.
    Computes EPE and timing metrics.
    """
    # Parse command line arguments
    Parser = argparse.ArgumentParser(
        description="Test unsupervised homography estimation model"
    )
    
    # Model configuration
    Parser.add_argument(
        '--ModelType',
        dest='ModelType',
        default='unsupervised',
        choices=['supervised', 'unsupervised'],
        help='Model type: supervised or unsupervised (default: unsupervised)'
    )
    Parser.add_argument(
        '--ModelPath',
        dest='ModelPath',
        default=None,
        help='Path to trained model checkpoint. If None, uses default based on ModelType'
    )
    
    # Data configuration
    Parser.add_argument(
        '--BasePath',
        dest='BasePath',
        default='../Data/Phase2',
        help='Path to test images directory (default: ../Data/Phase2)'
    )
    
    # Testing parameters
    Parser.add_argument(
        '--NumTestsPerImage',
        type=int,
        default=5,
        help='Number of synthetic test pairs per image (default: 5)'
    )
    
    Args = Parser.parse_args()
    
    # Setup paths
    ModelType = Args.ModelType
    BasePath = Args.BasePath
    NumTestsPerImage = Args.NumTestsPerImage
    
    # Determine model path
    if Args.ModelPath is None:
        # Use default paths based on model type
        if ModelType == 'unsupervised':
            ModelPath = '../Checkpoints/best.pt'
        else:
            ModelPath = '../Checkpoints/supervised/best.pt'
    else:
        ModelPath = Args.ModelPath
    
    # Convert to absolute path
    ModelPath = Path(ModelPath).expanduser().resolve()
    BasePath = Path(BasePath).expanduser().resolve()
    
    # Print configuration
    print("\n" + "="*60)
    print("TEST CONFIGURATION")
    print("="*60)
    print(f"Model type: {ModelType}")
    print(f"Model path: {ModelPath}")
    print(f"Test images path: {BasePath}")
    print(f"Tests per image: {NumTestsPerImage}")
    print("="*60)
    
    # Check if model exists
    if not ModelPath.is_file():
        print(f"\nERROR: Model checkpoint does not exist at {ModelPath}")
        sys.exit(1)
    
    # Setup test data
    ImageSize, TestImagePaths = SetupAll(str(BasePath))
    
    # Run testing
    mean_epe = TestOperation(
        ImageSize,
        str(ModelPath),
        TestImagePaths,
        NumTestsPerImage
    )
    
    print(f"\n{'='*60}")
    print(f"Testing completed successfully!")
    print(f"Average EPE: {mean_epe:.2f} pixels")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()