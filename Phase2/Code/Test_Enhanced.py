#!/usr/bin/env python3
"""
Enhanced Unified Testing Script for Homography Estimation
Supports both Supervised and Unsupervised models
Features:
- Automatic H4Pt generation if not available
- Comprehensive visualizations with bounding boxes
- Research-level metrics and reporting
- Comparison grids and detailed error analysis

Author: Combined and Enhanced Version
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
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import seaborn as sns

# Import from Network module
from Network.Network import Homographynet, SupervisedLoss

# Don't generate pyc codes
sys.dont_write_bytecode = True


# ============================================================================
# SETUP AND UTILITIES
# ============================================================================
def SetupAll(BasePath, Mode="test"):
    """
    Setup testing environment and discover test images/data.

    Args:
        BasePath: Path to directory containing test data
        Mode: "images_only" or "with_h4pt"

    Returns:
        ImageSize: Size configuration [H, W, C]
        TestData: Dictionary containing test information
    """
    PatchSize = 128
    ImageSize = [PatchSize, PatchSize, 1]  # Grayscale

    TestData = {
        "mode": Mode,
        "image_paths": [],
        "stems": [],
        "coordinates": [],
        "patch_path": None,
    }

    if Mode == "with_h4pt":
        # Load pre-generated patches with H4Pt files
        patch_path = BasePath
        if not os.path.exists(patch_path):
            print(f"ERROR: Path {patch_path} does not exist!")
            sys.exit(1)

        # Get all stems
        stems = [
            f.name.replace("_H4Pt.npy", "") for f in Path(patch_path).glob("*_H4Pt.npy")
        ]

        if len(stems) == 0:
            print(
                f"ERROR: No H4Pt files found in {patch_path}. Use --Mode images_only instead."
            )
            sys.exit(1)

        # Load ground truth coordinates
        coordinates = [
            np.load(os.path.join(patch_path, f"{s}_H4Pt.npy")) for s in stems
        ]

        TestData["stems"] = stems
        TestData["coordinates"] = coordinates
        TestData["patch_path"] = patch_path

        print(f"Found {len(stems)} samples with H4Pt ground truth")

    else:  # images_only
        # Get all test images
        TestImagePaths = []
        if os.path.isdir(BasePath):
            for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG"]:
                for ImagePath in glob.glob(os.path.join(BasePath, ext)):
                    TestImagePaths.append(ImagePath)

        if len(TestImagePaths) == 0:
            print(f"ERROR: No test images found in {BasePath}")
            sys.exit(1)

        # Sort for reproducibility
        TestImagePaths.sort()
        TestData["image_paths"] = TestImagePaths

        print(f"Found {len(TestImagePaths)} test images")

    return ImageSize, TestData


def LoadModel(ModelPath, ModelType, device):
    """
    Load the trained model from checkpoint.

    Args:
        ModelPath: Path to the model checkpoint
        ModelType: "supervised" or "unsupervised"
        device: Device to load model on (cuda/cpu)

    Returns:
        model: Loaded Homographynet
    """
    print(f"\nLoading {ModelType} model from: {ModelPath}")

    if ModelType == "supervised":
        hparams = {"InputSize": 128, "OutputSize": 8}
        model = Homographynet(
            InputSize=hparams["InputSize"], OutputSize=hparams["OutputSize"]
        ).to(device)
    else:  # unsupervised
        model = Homographynet(in_channels=2).to(device)

    # Load checkpoint
    checkpoint = torch.load(ModelPath, map_location=device, weights_only=False)

    # Handle different checkpoint formats
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        if "epoch" in checkpoint:
            print(f"  Loaded from epoch: {checkpoint['epoch']}")
        if "val_loss" in checkpoint:
            print(f"  Validation loss: {checkpoint['val_loss']:.6f}")
    else:
        state_dict = checkpoint

    # Strip the "model." prefix if it exists
    state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

    # Load state dict into model
    model.load_state_dict(state_dict)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded successfully!")
    print(f"Number of parameters: {num_params:,}")

    return model


# ============================================================================
# SYNTHETIC PAIR GENERATION
# ============================================================================
def GenerateSyntheticPair(ImageGray, PatchSize=128, Rho=32):
    """
    Generate synthetic patch pair with known homography for testing.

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

    # Ensure image is large enough
    if H < PatchSize + 2 * Rho or W < PatchSize + 2 * Rho:
        scale = max((PatchSize + 2 * Rho) / H, (PatchSize + 2 * Rho) / W)
        NewH = int(H * scale) + 10
        NewW = int(W * scale) + 10
        ImageGray = cv2.resize(ImageGray, (NewW, NewH))
        H, W = ImageGray.shape

    # Random patch location
    y = np.random.randint(Rho, H - PatchSize - Rho)
    x = np.random.randint(Rho, W - PatchSize - Rho)

    # Extract patch A
    PA = ImageGray[y : y + PatchSize, x : x + PatchSize].copy()

    # Define corners of patch A
    CA = np.array(
        [
            [x, y],  # Top-left
            [x + PatchSize, y],  # Top-right
            [x + PatchSize, y + PatchSize],  # Bottom-right
            [x, y + PatchSize],  # Bottom-left
        ],
        dtype=np.float32,
    )

    # Random perturbation for each corner
    perturbation = np.random.randint(-Rho, Rho + 1, size=(4, 2)).astype(np.float32)
    CB = CA + perturbation

    # Compute H4Pt ground truth
    H4Pt_GT = (CB - CA).reshape(-1)  # Shape: (8,)

    # Compute homography
    H_AB = cv2.getPerspectiveTransform(CA, CB)
    H_BA = np.linalg.inv(H_AB)

    # Warp entire image
    IB = cv2.warpPerspective(ImageGray, H_BA, (W, H))

    # Extract patch B
    PB = IB[y : y + PatchSize, x : x + PatchSize].copy()

    return PA, PB, H4Pt_GT, CA


# ============================================================================
# CORNER COMPUTATION UTILITIES
# ============================================================================
def get_pa_corners(patch_size=128, rho=32):
    """
    Get the corners of Patch A (reference patch).

    Args:
        patch_size: Size of the patch
        rho: Perturbation range

    Returns:
        corners: (4, 2) array of PA corner coordinates
    """
    half = patch_size // 2
    corners = np.array(
        [
            [half - rho, half - rho],  # Top-left
            [half + rho, half - rho],  # Top-right
            [half + rho, half + rho],  # Bottom-right
            [half - rho, half + rho],  # Bottom-left
        ],
        dtype=np.float32,
    )
    return corners


def get_pb_corners_from_h4pt(h4pt, patch_size=128):
    """
    Get PB corners from H4Pt (4-point homography representation).

    Args:
        h4pt: (8,) array of corner offsets
        patch_size: Size of the patch

    Returns:
        corners: (4, 2) array of PB corner coordinates
    """
    center = patch_size // 2
    h4pt_reshaped = h4pt.reshape(4, 2)
    corners = np.array([center, center]) + h4pt_reshaped
    return corners


# ============================================================================
# EVALUATION METRICS
# ============================================================================
def ComputeEPE(H4Pt_pred, H4Pt_GT):
    """
    Compute End-Point Error (EPE) - average L2 distance.

    Args:
        H4Pt_pred: Predicted corner displacements (8,) or tensor
        H4Pt_GT: Ground truth corner displacements (8,) or tensor

    Returns:
        EPE: Average L2 error across 4 corners in pixels
    """
    # Convert to numpy if tensor
    if torch.is_tensor(H4Pt_pred):
        H4Pt_pred = H4Pt_pred.cpu().numpy()
    if torch.is_tensor(H4Pt_GT):
        H4Pt_GT = H4Pt_GT.cpu().numpy()

    # Reshape to (4, 2)
    pred_corners = H4Pt_pred.reshape(-1, 4, 2)
    gt_corners = H4Pt_GT.reshape(-1, 4, 2)

    # Compute L2 distance for each corner
    distances = np.linalg.norm(pred_corners - gt_corners, axis=2)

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
    # Convert to numpy if tensor
    if torch.is_tensor(H4Pt_pred):
        H4Pt_pred = H4Pt_pred.cpu().numpy()
    if torch.is_tensor(H4Pt_GT):
        H4Pt_GT = H4Pt_GT.cpu().numpy()

    pred_corners = H4Pt_pred.reshape(4, 2)
    gt_corners = H4Pt_GT.reshape(4, 2)

    errors = np.linalg.norm(pred_corners - gt_corners, axis=1)

    return errors


# ============================================================================
# VISUALIZATION UTILITIES
# ============================================================================
def draw_bounding_box(ax, corners, color, label, linestyle="-", linewidth=2, alpha=1.0):
    """
    Draw a bounding box connecting the 4 corners.

    Args:
        ax: Matplotlib axis
        corners: Array of shape (4, 2) with corner coordinates
        color: Color for the box
        label: Label for the legend
        linestyle: Line style
        linewidth: Line width
        alpha: Transparency
    """
    # Create polygon
    polygon = Polygon(
        corners,
        fill=False,
        edgecolor=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        label=label,
    )
    ax.add_patch(polygon)

    # Draw corner points
    ax.scatter(corners[:, 0], corners[:, 1], c=color, s=50, zorder=5, alpha=alpha)

    # Number the corners
    for i, (x, y) in enumerate(corners):
        ax.text(
            x + 3,
            y + 3,
            f"{i+1}",
            color=color,
            fontsize=9,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor=color
            ),
        )


def VisualizeExamplesEnhanced(
    examples,
    save_path="TestResults",
    rho=32,
):
    """
    Enhanced visualization with bounding boxes for PA GT, PB GT, and Predicted.

    Args:
        examples: List of tuples (label, stem, error, pa, pb, pred_h4pt, gt_h4pt)
        save_path: Path to save visualizations
        rho: Perturbation range
    """
    os.makedirs(save_path, exist_ok=True)

    print(f"\nVisualizing {len(examples)} examples with bounding boxes...")

    for idx, (label, stem, error, pa, pb, pred_h4pt, gt_h4pt) in enumerate(examples):
        # Get corners
        pa_corners = get_pa_corners(patch_size=128, rho=rho)
        pb_gt_corners = get_pb_corners_from_h4pt(gt_h4pt, patch_size=128)
        pb_pred_corners = get_pb_corners_from_h4pt(pred_h4pt, patch_size=128)

        # Compute per-corner errors
        corner_errors = np.linalg.norm(pb_pred_corners - pb_gt_corners, axis=1)

        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 14))

        # ===== Patch A with GT bounding box =====
        axes[0, 0].imshow(pa, cmap="gray")
        draw_bounding_box(
            axes[0, 0], pa_corners, color="cyan", label="PA Ground Truth", linewidth=2.5
        )
        axes[0, 0].set_title(
            "Patch A - Ground Truth Region", fontsize=13, fontweight="bold"
        )
        axes[0, 0].legend(loc="upper right", fontsize=10)
        axes[0, 0].axis("off")

        # ===== Patch B with GT bounding box =====
        axes[0, 1].imshow(pb, cmap="gray")
        draw_bounding_box(
            axes[0, 1],
            pb_gt_corners,
            color="lime",
            label="PB Ground Truth",
            linewidth=2.5,
        )
        axes[0, 1].set_title(
            "Patch B - Ground Truth Corners", fontsize=13, fontweight="bold"
        )
        axes[0, 1].legend(loc="upper right", fontsize=10)
        axes[0, 1].axis("off")

        # ===== Patch B with Predicted bounding box =====
        axes[1, 0].imshow(pb, cmap="gray")
        draw_bounding_box(
            axes[1, 0], pb_pred_corners, color="red", label="Predicted", linewidth=2.5
        )
        axes[1, 0].set_title(
            f"Patch B - Predicted Corners\nMean Error: {error:.2f}px",
            fontsize=13,
            fontweight="bold",
        )
        axes[1, 0].legend(loc="upper right", fontsize=10)
        axes[1, 0].axis("off")

        # ===== Overlay: GT vs Predicted =====
        axes[1, 1].imshow(pb, cmap="gray")
        draw_bounding_box(
            axes[1, 1],
            pb_gt_corners,
            color="lime",
            label="Ground Truth",
            linewidth=2.5,
            alpha=0.7,
        )
        draw_bounding_box(
            axes[1, 1],
            pb_pred_corners,
            color="red",
            label="Predicted",
            linewidth=2.5,
            linestyle="--",
            alpha=0.8,
        )

        # Draw error vectors
        for i in range(4):
            axes[1, 1].plot(
                [pb_gt_corners[i, 0], pb_pred_corners[i, 0]],
                [pb_gt_corners[i, 1], pb_pred_corners[i, 1]],
                "yellow",
                linewidth=1.5,
                alpha=0.7,
                linestyle=":",
            )
            # Add error text
            mid_x = (pb_gt_corners[i, 0] + pb_pred_corners[i, 0]) / 2
            mid_y = (pb_gt_corners[i, 1] + pb_pred_corners[i, 1]) / 2
            axes[1, 1].text(
                mid_x,
                mid_y,
                f"{corner_errors[i]:.1f}px",
                color="yellow",
                fontsize=8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6),
            )

        axes[1, 1].set_title(
            "Overlay - GT vs Predicted\n(Yellow lines show errors)",
            fontsize=13,
            fontweight="bold",
        )
        axes[1, 1].legend(loc="upper right", fontsize=10)
        axes[1, 1].axis("off")

        # Overall title
        plt.suptitle(
            f"Example {idx+1}: {label.upper()} - {stem}\n"
            f"Mean Error: {error:.2f}px | Corner Errors: "
            f"[{corner_errors[0]:.1f}, {corner_errors[1]:.1f}, "
            f"{corner_errors[2]:.1f}, {corner_errors[3]:.1f}]px",
            fontsize=15,
            fontweight="bold",
            y=0.98,
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(
            os.path.join(save_path, f"enhanced_example_{idx+1}_{label}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        print(f"Saved: enhanced_example_{idx+1}_{label}.png (Error: {error:.2f}px)")


def CreateComparisonGrid(examples, save_path="TestResults", num_samples=9, rho=32):
    """
    Create a grid showing multiple examples side-by-side.

    Args:
        examples: List of tuples (stem, error, pa, pb, pred_h4pt, gt_h4pt)
        save_path: Path to save visualizations
        num_samples: Number of samples to show
        rho: Perturbation range
    """
    os.makedirs(save_path, exist_ok=True)

    # Select diverse samples
    if num_samples >= len(examples):
        selected = examples
    else:
        indices = np.linspace(0, len(examples) - 1, num_samples, dtype=int)
        selected = [examples[i] for i in indices]

    # Create grid
    grid_size = int(np.ceil(np.sqrt(len(selected))))
    fig, axes = plt.subplots(
        grid_size, grid_size, figsize=(4 * grid_size, 4 * grid_size)
    )

    if grid_size == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    print(f"\nCreating comparison grid with {len(selected)} samples...")

    for idx, (stem, error, pa, pb, pred_h4pt, gt_h4pt) in enumerate(selected):
        if idx >= len(axes):
            break

        ax = axes[idx]

        # Get corners
        pb_gt_corners = get_pb_corners_from_h4pt(gt_h4pt, patch_size=128)
        pb_pred_corners = get_pb_corners_from_h4pt(pred_h4pt, patch_size=128)

        # Show patch B with overlay
        ax.imshow(pb, cmap="gray")
        draw_bounding_box(
            ax, pb_gt_corners, color="lime", label="GT", linewidth=1.5, alpha=0.6
        )
        draw_bounding_box(
            ax,
            pb_pred_corners,
            color="red",
            label="Pred",
            linewidth=1.5,
            linestyle="--",
            alpha=0.8,
        )

        ax.set_title(f"Error: {error:.2f}px", fontsize=10, fontweight="bold")
        ax.axis("off")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    # Hide unused subplots
    for idx in range(len(selected), len(axes)):
        axes[idx].axis("off")

    plt.suptitle(
        "Comparison Grid: Ground Truth (Green) vs Predicted (Red)",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_path, "comparison_grid.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()

    print(f"Saved: comparison_grid.png")


def SegregateResults(
    examples, save_path="TestResults", good_threshold=2.0, worst_threshold=5.0, rho=32
):
    """
    Segregate test results into Good, Moderate, and Worst categories based on error thresholds.

    Args:
        examples: List of tuples (stem, error, pa, pb, pred_h4pt, gt_h4pt) sorted by error
        save_path: Base path to save segregated results
        good_threshold: Error threshold for "good" category (default: 2.0 pixels)
        worst_threshold: Error threshold above which is "worst" (default: 5.0 pixels)
        rho: Perturbation range
    """
    # Create category directories
    good_dir = os.path.join(save_path, "Good")
    moderate_dir = os.path.join(save_path, "Moderate")
    worst_dir = os.path.join(save_path, "Worst")

    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(moderate_dir, exist_ok=True)
    os.makedirs(worst_dir, exist_ok=True)

    # Segregate examples
    good_examples = []
    moderate_examples = []
    worst_examples = []

    for example in examples:
        stem, error, pa, pb, pred_h4pt, gt_h4pt = example

        if error <= good_threshold:
            good_examples.append(example)
        elif error <= worst_threshold:
            moderate_examples.append(example)
        else:
            worst_examples.append(example)

    print(f"\nSegregation Summary:")
    print(
        f"  Good (≤{good_threshold}px):        {len(good_examples)} samples ({len(good_examples)/len(examples)*100:.1f}%)"
    )
    print(
        f"  Moderate ({good_threshold}-{worst_threshold}px): {len(moderate_examples)} samples ({len(moderate_examples)/len(examples)*100:.1f}%)"
    )
    print(
        f"  Worst (>{worst_threshold}px):       {len(worst_examples)} samples ({len(worst_examples)/len(examples)*100:.1f}%)"
    )

    # Save visualizations for each category
    def save_category_examples(category_examples, category_dir, category_name):
        """Helper function to save examples for a category"""
        if len(category_examples) == 0:
            print(f"  No {category_name} examples to save")
            return

        print(f"\n  Saving {category_name} examples...")

        # Save individual visualizations for each example
        for idx, (stem, error, pa, pb, pred_h4pt, gt_h4pt) in enumerate(
            category_examples
        ):
            # Get corners
            pa_corners = get_pa_corners(patch_size=128, rho=rho)
            pb_gt_corners = get_pb_corners_from_h4pt(gt_h4pt, patch_size=128)
            pb_pred_corners = get_pb_corners_from_h4pt(pred_h4pt, patch_size=128)
            corner_errors = np.linalg.norm(pb_pred_corners - pb_gt_corners, axis=1)

            # Create 2x2 visualization
            fig, axes = plt.subplots(2, 2, figsize=(12, 12))

            # Patch A
            axes[0, 0].imshow(pa, cmap="gray")
            draw_bounding_box(
                axes[0, 0], pa_corners, color="cyan", label="PA GT", linewidth=2
            )
            axes[0, 0].set_title(
                "Patch A - Ground Truth", fontsize=11, fontweight="bold"
            )
            axes[0, 0].legend(loc="upper right", fontsize=9)
            axes[0, 0].axis("off")

            # Patch B with GT
            axes[0, 1].imshow(pb, cmap="gray")
            draw_bounding_box(
                axes[0, 1], pb_gt_corners, color="lime", label="PB GT", linewidth=2
            )
            axes[0, 1].set_title(
                "Patch B - Ground Truth", fontsize=11, fontweight="bold"
            )
            axes[0, 1].legend(loc="upper right", fontsize=9)
            axes[0, 1].axis("off")

            # Patch B with Prediction
            axes[1, 0].imshow(pb, cmap="gray")
            draw_bounding_box(
                axes[1, 0], pb_pred_corners, color="red", label="Predicted", linewidth=2
            )
            axes[1, 0].set_title(
                f"Predicted\nError: {error:.2f}px", fontsize=11, fontweight="bold"
            )
            axes[1, 0].legend(loc="upper right", fontsize=9)
            axes[1, 0].axis("off")

            # Overlay
            axes[1, 1].imshow(pb, cmap="gray")
            draw_bounding_box(
                axes[1, 1],
                pb_gt_corners,
                color="lime",
                label="GT",
                linewidth=2,
                alpha=0.7,
            )
            draw_bounding_box(
                axes[1, 1],
                pb_pred_corners,
                color="red",
                label="Pred",
                linewidth=2,
                linestyle="--",
                alpha=0.8,
            )

            # Draw error vectors
            for i in range(4):
                axes[1, 1].plot(
                    [pb_gt_corners[i, 0], pb_pred_corners[i, 0]],
                    [pb_gt_corners[i, 1], pb_pred_corners[i, 1]],
                    "yellow",
                    linewidth=1.5,
                    alpha=0.7,
                    linestyle=":",
                )

            axes[1, 1].set_title(
                "Overlay - GT vs Predicted", fontsize=11, fontweight="bold"
            )
            axes[1, 1].legend(loc="upper right", fontsize=9)
            axes[1, 1].axis("off")

            plt.suptitle(
                f"{category_name}: {stem}\nError: {error:.2f}px | "
                f"Corner Errors: [{corner_errors[0]:.1f}, {corner_errors[1]:.1f}, "
                f"{corner_errors[2]:.1f}, {corner_errors[3]:.1f}]px",
                fontsize=13,
                fontweight="bold",
                y=0.98,
            )

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(
                os.path.join(category_dir, f"{idx+1:04d}_{stem}_error{error:.2f}.png"),
                dpi=200,
                bbox_inches="tight",
            )
            plt.close()

            # Save patches as separate images
            cv2.imwrite(os.path.join(category_dir, f"{idx+1:04d}_{stem}_PA.png"), pa)
            cv2.imwrite(os.path.join(category_dir, f"{idx+1:04d}_{stem}_PB.png"), pb)

        # Create category summary grid
        num_grid_samples = min(16, len(category_examples))
        grid_size = int(np.ceil(np.sqrt(num_grid_samples)))
        fig, axes = plt.subplots(
            grid_size, grid_size, figsize=(3 * grid_size, 3 * grid_size)
        )

        if grid_size == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx in range(num_grid_samples):
            stem, error, pa, pb, pred_h4pt, gt_h4pt = category_examples[idx]

            pb_gt_corners = get_pb_corners_from_h4pt(gt_h4pt, patch_size=128)
            pb_pred_corners = get_pb_corners_from_h4pt(pred_h4pt, patch_size=128)

            axes[idx].imshow(pb, cmap="gray")
            draw_bounding_box(
                axes[idx],
                pb_gt_corners,
                color="lime",
                label="GT",
                linewidth=1,
                alpha=0.6,
            )
            draw_bounding_box(
                axes[idx],
                pb_pred_corners,
                color="red",
                label="Pred",
                linewidth=1,
                linestyle="--",
                alpha=0.8,
            )
            axes[idx].set_title(f"{error:.2f}px", fontsize=9, fontweight="bold")
            axes[idx].axis("off")

        # Hide unused subplots
        for idx in range(num_grid_samples, len(axes)):
            axes[idx].axis("off")

        plt.suptitle(f"{category_name} Samples Grid", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            os.path.join(category_dir, f"_summary_grid.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # Save category statistics
        errors = [ex[1] for ex in category_examples]
        with open(os.path.join(category_dir, "_statistics.txt"), "w") as f:
            f.write(f"{'='*50}\n")
            f.write(f"{category_name.upper()} CATEGORY STATISTICS\n")
            f.write(f"{'='*50}\n")
            f.write(f"Number of samples: {len(category_examples)}\n")
            f.write(f"Mean error:        {np.mean(errors):.4f} px\n")
            f.write(f"Median error:      {np.median(errors):.4f} px\n")
            f.write(f"Std error:         {np.std(errors):.4f} px\n")
            f.write(f"Min error:         {np.min(errors):.4f} px\n")
            f.write(f"Max error:         {np.max(errors):.4f} px\n")
            f.write(f"{'='*50}\n")

        print(
            f"    Saved {len(category_examples)} {category_name} examples to {category_dir}"
        )

    # Save each category
    save_category_examples(good_examples, good_dir, "Good")
    save_category_examples(moderate_examples, moderate_dir, "Moderate")
    save_category_examples(worst_examples, worst_dir, "Worst")

    # Create overall segregation summary
    summary_path = os.path.join(save_path, "segregation_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("SEGREGATION SUMMARY\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total samples:     {len(examples)}\n")
        f.write(f"Good threshold:    ≤ {good_threshold} px\n")
        f.write(f"Worst threshold:   > {worst_threshold} px\n")
        f.write("-" * 70 + "\n")
        f.write(
            f"Good samples:      {len(good_examples):4d} ({len(good_examples)/len(examples)*100:5.1f}%)\n"
        )
        f.write(
            f"Moderate samples:  {len(moderate_examples):4d} ({len(moderate_examples)/len(examples)*100:5.1f}%)\n"
        )
        f.write(
            f"Worst samples:     {len(worst_examples):4d} ({len(worst_examples)/len(examples)*100:5.1f}%)\n"
        )
        f.write("=" * 70 + "\n")

    print(f"\nSegregation complete! Summary saved to: {summary_path}")
    print(f"  Good:     {good_dir}")
    print(f"  Moderate: {moderate_dir}")
    print(f"  Worst:    {worst_dir}")


def VisualizeResults(results, save_path="TestResults"):
    """
    Visualize and save comprehensive test results.

    Args:
        results: Dictionary containing test metrics
        save_path: Path to save visualizations
    """
    os.makedirs(save_path, exist_ok=True)
    sns.set_style("whitegrid")

    # Print Summary
    print("\n" + "=" * 70)
    print("TEST RESULTS SUMMARY")
    print("=" * 70)
    print(f"Total Samples:        {results['num_samples']}")
    print(f"Mean Pixel Error:     {results['mean_pixel_error']:.4f} px")
    print(f"Median Pixel Error:   {results['median_pixel_error']:.4f} px")
    print(f"Std Pixel Error:      {results['std_pixel_error']:.4f} px")
    print(f"Max Pixel Error:      {results['max_pixel_error']:.4f} px")
    print(f"Min Pixel Error:      {results['min_pixel_error']:.4f} px")
    if "mean_loss" in results:
        print(f"Mean Loss:            {results['mean_loss']:.6f}")
    print("-" * 70)
    print("Per-Corner Mean Errors:")
    for i, error in enumerate(results["per_corner_mean"]):
        print(f"  Corner {i+1}: {error:.4f} ± {results['per_corner_std'][i]:.4f} px")
    print("-" * 70)
    print(f"Inference Performance:")
    print(f"  Mean Time:    {results['mean_time']:.2f} ± {results['std_time']:.2f} ms")
    print(f"  Throughput:   {1000.0/results['mean_time']:.1f} samples/sec")
    print("=" * 70 + "\n")

    # 1. Error Distribution Histogram
    plt.figure(figsize=(12, 7))
    plt.hist(
        results["all_pixel_errors"],
        bins=50,
        edgecolor="black",
        alpha=0.7,
        color="steelblue",
    )
    plt.axvline(
        results["mean_pixel_error"],
        color="r",
        linestyle="--",
        linewidth=2.5,
        label=f'Mean: {results["mean_pixel_error"]:.2f}px',
    )
    plt.axvline(
        results["median_pixel_error"],
        color="g",
        linestyle="--",
        linewidth=2.5,
        label=f'Median: {results["median_pixel_error"]:.2f}px',
    )
    plt.xlabel("Pixel Error (px)", fontsize=14, fontweight="bold")
    plt.ylabel("Frequency", fontsize=14, fontweight="bold")
    plt.title(
        "Distribution of Corner Prediction Errors", fontsize=16, fontweight="bold"
    )
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "error_distribution.png"), dpi=300)
    plt.close()

    # 2. Per-Corner Error Box Plot
    plt.figure(figsize=(12, 7))
    corner_data = [results["all_corner_errors"][:, i] for i in range(4)]
    bp = plt.boxplot(
        corner_data,
        labels=[
            "Corner 1\n(Top-Left)",
            "Corner 2\n(Top-Right)",
            "Corner 3\n(Bottom-Right)",
            "Corner 4\n(Bottom-Left)",
        ],
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="red", markersize=8),
    )
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    plt.ylabel("Pixel Error (px)", fontsize=14, fontweight="bold")
    plt.xlabel("Corner Position", fontsize=14, fontweight="bold")
    plt.title("Error Distribution per Corner", fontsize=16, fontweight="bold")
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "per_corner_errors.png"), dpi=300)
    plt.close()

    # 3. Cumulative Error Distribution
    plt.figure(figsize=(12, 7))
    sorted_errors = np.sort(results["all_pixel_errors"])
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
    plt.plot(sorted_errors, cumulative, linewidth=2.5, color="darkblue")
    plt.axhline(50, color="red", linestyle="--", linewidth=2, label="50th percentile")
    plt.axhline(
        90, color="orange", linestyle="--", linewidth=2, label="90th percentile"
    )
    plt.axhline(95, color="green", linestyle="--", linewidth=2, label="95th percentile")
    plt.xlabel("Pixel Error (px)", fontsize=14, fontweight="bold")
    plt.ylabel("Cumulative Percentage (%)", fontsize=14, fontweight="bold")
    plt.title("Cumulative Error Distribution", fontsize=16, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "cumulative_error.png"), dpi=300)
    plt.close()

    # 4. Error Heatmap (if we have enough samples)
    if results["num_samples"] >= 100:
        plt.figure(figsize=(10, 8))
        corner_errors_2d = results["all_corner_errors"].T  # Shape: (4, N)
        sns.heatmap(
            corner_errors_2d[:, :100], cmap="YlOrRd", cbar_kws={"label": "Error (px)"}
        )
        plt.ylabel("Corner", fontsize=14, fontweight="bold")
        plt.xlabel("Sample Index", fontsize=14, fontweight="bold")
        plt.title(
            "Per-Corner Error Heatmap (First 100 Samples)",
            fontsize=16,
            fontweight="bold",
        )
        plt.yticks(
            [0.5, 1.5, 2.5, 3.5], ["Corner 1", "Corner 2", "Corner 3", "Corner 4"]
        )
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, "error_heatmap.png"), dpi=300)
        plt.close()

    # Save detailed results to text file
    with open(os.path.join(save_path, "test_results.txt"), "w") as f:
        f.write("=" * 70 + "\n")
        f.write("COMPREHENSIVE TEST RESULTS\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total Samples:        {results['num_samples']}\n")
        f.write(f"Mean Pixel Error:     {results['mean_pixel_error']:.4f} px\n")
        f.write(f"Median Pixel Error:   {results['median_pixel_error']:.4f} px\n")
        f.write(f"Std Pixel Error:      {results['std_pixel_error']:.4f} px\n")
        f.write(f"Max Pixel Error:      {results['max_pixel_error']:.4f} px\n")
        f.write(f"Min Pixel Error:      {results['min_pixel_error']:.4f} px\n")
        if "mean_loss" in results:
            f.write(f"Mean Loss:            {results['mean_loss']:.6f}\n")
        f.write("-" * 70 + "\n")
        f.write("Per-Corner Mean Errors:\n")
        for i, error in enumerate(results["per_corner_mean"]):
            f.write(
                f"  Corner {i+1}: {error:.4f} ± {results['per_corner_std'][i]:.4f} px\n"
            )
        f.write("-" * 70 + "\n")
        f.write("Percentile Analysis:\n")
        f.write(
            f"  25th percentile: {np.percentile(results['all_pixel_errors'], 25):.4f} px\n"
        )
        f.write(
            f"  50th percentile: {np.percentile(results['all_pixel_errors'], 50):.4f} px\n"
        )
        f.write(
            f"  75th percentile: {np.percentile(results['all_pixel_errors'], 75):.4f} px\n"
        )
        f.write(
            f"  90th percentile: {np.percentile(results['all_pixel_errors'], 90):.4f} px\n"
        )
        f.write(
            f"  95th percentile: {np.percentile(results['all_pixel_errors'], 95):.4f} px\n"
        )
        f.write(
            f"  99th percentile: {np.percentile(results['all_pixel_errors'], 99):.4f} px\n"
        )
        f.write("-" * 70 + "\n")
        f.write("Inference Performance:\n")
        f.write(
            f"  Mean Time:    {results['mean_time']:.2f} ± {results['std_time']:.2f} ms\n"
        )
        f.write(f"  Throughput:   {1000.0/results['mean_time']:.1f} samples/sec\n")
        f.write("=" * 70 + "\n")

    print(f"Saved detailed results to: {os.path.join(save_path, 'test_results.txt')}")
    print(f"Saved visualizations to: {save_path}")


# ============================================================================
# TESTING OPERATIONS
# ============================================================================
def TestWithH4Pt(model, stems, coordinates, patch_path, device, batch_size=32):
    """
    Test model on pre-generated patches with H4Pt ground truth.

    Args:
        model: Trained model
        stems: List of file stems
        coordinates: Ground truth H4Pt coordinates
        patch_path: Path to patches
        device: Device to run on
        batch_size: Batch size for testing

    Returns:
        all_examples: List of all test examples with predictions
        results: Dictionary of test metrics
    """
    model.eval()

    all_pixel_errors = []
    all_corner_errors = []
    all_losses = []
    all_times = []
    all_examples = []

    num_samples = len(stems)
    num_batches = (num_samples + batch_size - 1) // batch_size

    print(f"\nTesting on {num_samples} pre-generated samples with H4Pt ground truth...")

    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Testing"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_samples)
            batch_stems = stems[start_idx:end_idx]

            batch_inputs = []
            batch_gts = []

            for stem in batch_stems:
                # Load patches
                path_a = os.path.join(patch_path, f"{stem}_PA.png")
                path_b = os.path.join(patch_path, f"{stem}_PB.png")

                pa = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
                pb = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)

                # Preprocess
                pa_t = torch.from_numpy(pa).float().unsqueeze(0) / 255.0
                pb_t = torch.from_numpy(pb).float().unsqueeze(0) / 255.0
                input_tensor = torch.cat([pa_t, pb_t], dim=0)

                # Load GT
                gt_idx = stems.index(stem)
                gt_tensor = torch.from_numpy(coordinates[gt_idx]).float()

                batch_inputs.append(input_tensor)
                batch_gts.append(gt_tensor)

            # Stack batch
            batch_inputs = torch.stack(batch_inputs).to(device)
            batch_gts = torch.stack(batch_gts).to(device)

            # Get predictions with timing
            start_time = time.time()
            preds = model(batch_inputs)
            inference_time = (time.time() - start_time) / len(batch_stems)
            all_times.extend([inference_time * 1000] * len(batch_stems))

            # Compute loss
            LossFn_supervised = SupervisedLoss(mode="mse")
            loss = LossFn_supervised(preds, batch_gts)
            all_losses.append(loss.item())

            # Compute errors for each sample
            for i, stem in enumerate(batch_stems):
                pred_single = preds[i : i + 1]
                gt_single = batch_gts[i : i + 1]

                error = ComputeEPE(pred_single, gt_single)
                corner_errors = ComputePerCornerError(
                    pred_single.cpu().numpy().squeeze(),
                    gt_single.cpu().numpy().squeeze(),
                )

                all_pixel_errors.append(error)
                all_corner_errors.append(corner_errors)

                # Store example for visualization
                gt_idx = stems.index(stem)
                pa = cv2.imread(
                    os.path.join(patch_path, f"{stem}_PA.png"), cv2.IMREAD_GRAYSCALE
                )
                pb = cv2.imread(
                    os.path.join(patch_path, f"{stem}_PB.png"), cv2.IMREAD_GRAYSCALE
                )

                all_examples.append(
                    (stem, error, pa, pb, preds[i].cpu().numpy(), coordinates[gt_idx])
                )

    # Aggregate results
    all_corner_errors = np.array(all_corner_errors)
    all_pixel_errors = np.array(all_pixel_errors)
    all_times = np.array(all_times)

    results = {
        "num_samples": num_samples,
        "mean_pixel_error": np.mean(all_pixel_errors),
        "median_pixel_error": np.median(all_pixel_errors),
        "std_pixel_error": np.std(all_pixel_errors),
        "max_pixel_error": np.max(all_pixel_errors),
        "min_pixel_error": np.min(all_pixel_errors),
        "mean_loss": np.mean(all_losses),
        "all_pixel_errors": all_pixel_errors,
        "all_corner_errors": all_corner_errors,
        "per_corner_mean": all_corner_errors.mean(axis=0),
        "per_corner_std": all_corner_errors.std(axis=0),
        "mean_time": np.mean(all_times),
        "std_time": np.std(all_times),
    }

    return all_examples, results


def TestImagesOnly(model, image_paths, device, num_tests_per_image=5, rho=32):
    """
    Test model by generating synthetic pairs from images.

    Args:
        model: Trained model
        image_paths: List of image paths
        device: Device to run on
        num_tests_per_image: Number of synthetic pairs per image
        rho: Perturbation range

    Returns:
        all_examples: List of all test examples with predictions
        results: Dictionary of test metrics
    """
    model.eval()

    all_pixel_errors = []
    all_corner_errors = []
    all_times = []
    all_examples = []

    print(f"\nTesting on {len(image_paths)} images...")
    print(f"Generating {num_tests_per_image} synthetic pairs per image")

    with torch.no_grad():
        for img_idx, image_path in enumerate(tqdm(image_paths, desc="Testing Images")):
            image_name = os.path.basename(image_path)

            # Read image
            image = cv2.imread(image_path)
            if image is None:
                print(f"WARNING: Cannot read image {image_path}")
                continue

            image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Generate multiple synthetic pairs per image
            for test_idx in range(num_tests_per_image):
                # Generate synthetic pair with ground truth
                PA, PB, H4Pt_GT, CA = GenerateSyntheticPair(image_gray, 128, rho)

                # Normalize to [0, 1]
                PA_norm = PA.astype(np.float32) / 255.0
                PB_norm = PB.astype(np.float32) / 255.0

                # Create input tensor
                Input = np.stack([PA_norm, PB_norm], axis=0)
                Input = torch.from_numpy(Input).unsqueeze(0).float().to(device)

                # Forward pass with timing
                start_time = time.time()
                H4Pt_pred = model(Input)
                inference_time = time.time() - start_time

                # Convert to numpy
                H4Pt_pred_np = H4Pt_pred.cpu().numpy().squeeze()

                # Compute metrics
                epe = ComputeEPE(H4Pt_pred_np, H4Pt_GT)
                corner_errors = ComputePerCornerError(H4Pt_pred_np, H4Pt_GT)

                all_pixel_errors.append(epe)
                all_corner_errors.append(corner_errors)
                all_times.append(inference_time * 1000)  # Convert to ms

                # Store example for visualization
                stem = f"{image_name}_sample{test_idx}"
                all_examples.append((stem, epe, PA, PB, H4Pt_pred_np, H4Pt_GT))

    # Aggregate results
    all_corner_errors = np.array(all_corner_errors)
    all_pixel_errors = np.array(all_pixel_errors)
    all_times = np.array(all_times)

    results = {
        "num_samples": len(all_pixel_errors),
        "mean_pixel_error": np.mean(all_pixel_errors),
        "median_pixel_error": np.median(all_pixel_errors),
        "std_pixel_error": np.std(all_pixel_errors),
        "max_pixel_error": np.max(all_pixel_errors),
        "min_pixel_error": np.min(all_pixel_errors),
        "all_pixel_errors": all_pixel_errors,
        "all_corner_errors": all_corner_errors,
        "per_corner_mean": all_corner_errors.mean(axis=0),
        "per_corner_std": all_corner_errors.std(axis=0),
        "mean_time": np.mean(all_times),
        "std_time": np.std(all_times),
    }

    return all_examples, results


# ============================================================================
# MAIN
# ============================================================================
def main():
    """
    Main function for comprehensive homography testing.
    """
    Parser = argparse.ArgumentParser(
        description="Unified Enhanced Testing for Homography Estimation"
    )

    # Model configuration
    Parser.add_argument(
        "--ModelType",
        default="supervised",
        choices=["supervised", "unsupervised"],
        help="Model type: supervised or unsupervised (default: supervised)",
    )
    Parser.add_argument(
        "--ModelPath",
        default="Phase2/Checkpoints/best_model.ckpt",
        help="Path to trained model checkpoint",
    )

    # Data configuration
    Parser.add_argument(
        "--BasePath",
        default="../Data/Phase2",
        help="Path to test data directory",
    )
    Parser.add_argument(
        "--Mode",
        default="with_h4pt",
        choices=["with_h4pt", "images_only"],
        help="Testing mode: with_h4pt (uses pre-generated patches) or images_only (generates synthetic pairs)",
    )

    # Testing parameters
    Parser.add_argument(
        "--NumTestsPerImage",
        type=int,
        default=5,
        help="Number of synthetic test pairs per image (for images_only mode)",
    )
    Parser.add_argument(
        "--BatchSize",
        type=int,
        default=32,
        help="Batch size for testing (for with_h4pt mode)",
    )
    Parser.add_argument(
        "--Rho",
        type=int,
        default=32,
        help="Perturbation range in pixels",
    )

    # Visualization parameters
    Parser.add_argument(
        "--NumExamples",
        type=int,
        default=5,
        help="Number of detailed examples to visualize",
    )
    Parser.add_argument(
        "--GridSize",
        type=int,
        default=9,
        help="Number of samples in comparison grid",
    )
    Parser.add_argument(
        "--SavePath",
        default="TestResults",
        help="Path to save results and visualizations",
    )

    # Segregation parameters
    Parser.add_argument(
        "--Segregate",
        action="store_true",
        help="Segregate results into Good/Moderate/Worst folders",
    )
    Parser.add_argument(
        "--GoodThreshold",
        type=float,
        default=2.0,
        help="Error threshold for 'Good' category in pixels (default: 2.0)",
    )
    Parser.add_argument(
        "--WorstThreshold",
        type=float,
        default=5.0,
        help="Error threshold above which is 'Worst' category in pixels (default: 5.0)",
    )

    Args = Parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Print configuration
    print("\n" + "=" * 70)
    print("UNIFIED ENHANCED TESTING CONFIGURATION")
    print("=" * 70)
    print(f"Model Type:           {Args.ModelType}")
    print(f"Model Path:           {Args.ModelPath}")
    print(f"Base Path:            {Args.BasePath}")
    print(f"Testing Mode:         {Args.Mode}")
    print(f"Device:               {device}")
    print(f"Save Path:            {Args.SavePath}")
    if Args.Mode == "images_only":
        print(f"Tests Per Image:      {Args.NumTestsPerImage}")
    else:
        print(f"Batch Size:           {Args.BatchSize}")
    print(f"Rho (Perturbation):   {Args.Rho}")
    print("=" * 70)

    # Convert paths
    ModelPath = Path(Args.ModelPath).expanduser().resolve()
    BasePath = Path(Args.BasePath).expanduser().resolve()
    SavePath = Path(Args.SavePath).expanduser().resolve()

    # Check if model exists
    if not ModelPath.is_file():
        print(f"\nERROR: Model checkpoint does not exist at {ModelPath}")
        sys.exit(1)

    # Load model
    model = LoadModel(str(ModelPath), Args.ModelType, device)

    # Setup test data
    ImageSize, TestData = SetupAll(str(BasePath), Args.Mode)

    # Run testing based on mode
    if Args.Mode == "with_h4pt":
        all_examples, results = TestWithH4Pt(
            model,
            TestData["stems"],
            TestData["coordinates"],
            TestData["patch_path"],
            device,
            Args.BatchSize,
        )
    else:  # images_only
        all_examples, results = TestImagesOnly(
            model,
            TestData["image_paths"],
            device,
            Args.NumTestsPerImage,
            Args.Rho,
        )

    # Visualize comprehensive results
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    VisualizeResults(results, save_path=str(SavePath))

    # Sort examples by error for selection
    all_examples_sorted = sorted(all_examples, key=lambda x: x[1])

    # Select diverse examples: best, worst, median, and random
    selected_examples = []

    # Best
    selected_examples.append(("best", *all_examples_sorted[0]))

    # Median
    if len(all_examples_sorted) > 1:
        median_idx = len(all_examples_sorted) // 2
        selected_examples.append(("median", *all_examples_sorted[median_idx]))

    # Worst
    if len(all_examples_sorted) > 2:
        selected_examples.append(("worst", *all_examples_sorted[-1]))

    # Random samples
    if len(all_examples_sorted) > 3:
        import random

        num_random = min(Args.NumExamples - 3, len(all_examples_sorted) - 3)
        random_samples = random.sample(all_examples_sorted[1:-1], num_random)
        for sample in random_samples:
            selected_examples.append(("random", *sample))

    # Visualize selected examples
    VisualizeExamplesEnhanced(
        selected_examples,
        save_path=str(SavePath),
        rho=Args.Rho,
    )

    # Create comparison grid
    CreateComparisonGrid(
        all_examples_sorted,
        save_path=str(SavePath),
        num_samples=Args.GridSize,
        rho=Args.Rho,
    )

    # Segregate results into quality categories if requested
    if Args.Segregate:
        print("\n" + "=" * 70)
        print("SEGREGATING RESULTS BY QUALITY")
        print("=" * 70)
        SegregateResults(
            all_examples_sorted,
            save_path=str(SavePath),
            good_threshold=Args.GoodThreshold,
            worst_threshold=Args.WorstThreshold,
            rho=Args.Rho,
        )

    # Final summary
    print("\n" + "=" * 70)
    print("TESTING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"Average EPE:          {results['mean_pixel_error']:.4f} pixels")
    print(f"Total Samples:        {results['num_samples']}")
    print(f"Results saved to:     {SavePath}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
