#!/usr/bin/env python3
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2

UNIFIED NETWORK MODULE
Supports both Supervised and Unsupervised Learning

Components:
- HomographyNet architecture
- TensorDLT (differentiable homography computation)
- Photometric loss (unsupervised)
- L1/MSE loss (supervised)
- Spatial transformer (differentiable warping)
- Dataset loading
- Evaluation metrics

Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""

import sys
from pathlib import Path
from typing import Dict, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

sys.dont_write_bytecode = True


# # ============================================================================
# # HOMOGRAPHY NETWORK ARCHITECTURE
# # ============================================================================
# class Homographynet(nn.Module):
#     """
#     HomographyNet: CNN for homography regression.

#     Works for both supervised and unsupervised learning.

#     Input:
#         stacked patches: (B, 2, H, W), channel 0: PA, channel 1: PB

#     Output:
#         H4pt_hat: (B, 8) predicted corner displacements
#                   [dx1, dy1, dx2, dy2, dx3, dy3, dx4, dy4]
#                   representing CB_hat - CA

#     Architecture:
#         - 4 convolutional blocks with max pooling
#         - Adaptive average pooling to fixed size
#         - Fully connected layers for regression
#         - Dropout for regularization
#     """

#     def __init__(self, in_channels: int = 2):
#         """
#         Initialize HomographyNet.

#         Args:
#             in_channels: Number of input channels (2 for stacked PA and PB)
#         """
#         super().__init__()

#         # Feature extraction with 4 conv blocks
#         self.features = nn.Sequential(
#             # Block 1
#             nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2),
#             # Block 2
#             nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2),
#             # Block 3
#             nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2),
#             # Block 4
#             nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#         )

#         # Adaptive pooling to fixed size
#         self.pool = nn.AdaptiveAvgPool2d((4, 4))

#         # Regression head
#         self.regressor = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(128 * 4 * 4, 1024),
#             nn.ReLU(inplace=True),
#             nn.Dropout(p=0.5),
#             nn.Linear(1024, 8),
#         )

#         # # Initialize final layer to output zeros initially
#         # nn.init.zeros_(self.regressor[-1].weight)
#         # nn.init.zeros_(self.regressor[-1].bias)

#     def forward(self, x):
#         """
#         Forward pass.

#         Args:
#             x: (B, 2, H, W) stacked input patches

#         Returns:
#             h4pt: (B, 8) predicted corner displacements
#         """
#         x = self.features(x)
#         x = self.pool(x)
#         h4pt = self.regressor(x)
#         return h4pt


## Test ##


class Homographynet(nn.Module):
    def __init__(self, InputSize, OutputSize):
        """
        Inputs:
        InputSize - Size of the Input
        OutputSize - Size of the Output
        """
        super().__init__()

        #############################
        # Fill your network initialization of choice here!
        #############################

        # Helper for conv blocks
        def conv_block(in_channel, out_channel):
            return nn.Sequential(
                nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_channel),
                nn.ReLU(inplace=True),
            )

        ##########################
        # Convolution layers
        ##########################
        self.conv1 = conv_block(2, 64)
        self.conv2 = conv_block(64, 64)
        self.conv3 = conv_block(64, 64)
        self.conv4 = conv_block(64, 64)
        self.conv5 = conv_block(64, 128)
        self.conv6 = conv_block(128, 128)
        self.conv7 = conv_block(128, 128)
        self.conv8 = conv_block(128, 128)

        ##########################
        # Max-pooling layers
        ##########################
        self.pool_ly1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool_ly2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool_ly3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool_ly4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dropout = nn.Dropout(0.5)

        self.relu = nn.ReLU(inplace=True)

        ##########################
        # Fully-connected layers
        ##########################
        # After three max-pooling the spatial dimension is 1/8th of the Input Size
        self.fc_ly1 = nn.Linear(InputSize // 8 * InputSize // 8 * 128, 1024)
        self.fc_ly2 = nn.Linear(1024, OutputSize)  # 4 corner regression

        #############################
        # You will need to change the input size and output
        # size for your Spatial transformer network layer!
        #############################
        # Spatial transformer localization-network
        self.localization = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
        )

        # Regressor for the 3 * 2 affine matrix
        self.fc_loc = nn.Sequential(
            nn.Linear(10 * 3 * 3, 32), nn.ReLU(True), nn.Linear(32, 3 * 2)
        )

        # Initialize the weights/bias with identity transformation
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )

    #############################
    # You will need to change the input size and output
    # size for your Spatial transformer network layer!
    #############################
    def stn(self, x):
        "Spatial transformer network forward function"
        xs = self.localization(x)
        xs = xs.view(-1, 10 * 3 * 3)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        grid = F.affine_grid(theta, x.size())
        x = F.grid_sample(x, grid)

        return x

    # def forward(self, xa, xb):
    def forward(self, x):
        """
        Input:
        xa is a MiniBatch of the image a
        xb is a MiniBatch of the image b
        Outputs:
        out - output of the network
        """
        #############################
        # Fill your network structure of choice here!
        #############################

        # Input: 128x128x2
        # x = torch.cat((xa, xb), dim=1)

        # Block 1
        # 128x128x64 -> 128x128x64 -> 64x64x64
        x = self.pool_ly1(self.conv2(self.conv1(x)))

        # Block 2
        # 64x64x64 -> 64x64x64 -> 32x32x128
        x = self.pool_ly2(self.conv4(self.conv3(x)))

        # Block 3
        # 32x32x128 -> 32x32x128 -> 16x16x128
        x = self.pool_ly3(self.conv6(self.conv5(x)))

        # Block 4
        # 16x16x128 -> 16x16x128 -> 16x16x128
        x = self.conv8(self.conv7(x))

        # Flattening: 32,768
        x = x.view(x.size(0), -1)

        # 16x16x128,
        x = F.relu(self.fc_ly1(self.dropout(x)))
        out = self.fc_ly2(x)

        return out


## Test ##


# ============================================================================
# TENSOR DLT (Differentiable Homography Computation)
# ============================================================================
def build_homography(
    src: torch.Tensor, dst: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build linear system Ah = b for DLT homography estimation.

    Args:
        src: (B, 4, 2) source corners
        dst: (B, 4, 2) destination corners

    Returns:
        A: (B, 8, 8) coefficient matrix
        b: (B, 8, 1) right-hand side
    """
    B = src.shape[0]
    x = src[:, :, 0]
    y = src[:, :, 1]
    u = dst[:, :, 0]
    v = dst[:, :, 1]

    ones = torch.ones_like(x)
    zeros = torch.zeros_like(x)

    # Build rows for u equation
    Au = torch.stack(
        [x, y, ones, zeros, zeros, zeros, -u * x, -u * y], dim=-1
    )  # (B, 4, 8)
    # Build rows for v equation
    Av = torch.stack(
        [zeros, zeros, zeros, x, y, ones, -v * x, -v * y], dim=-1
    )  # (B, 4, 8)

    # Interleave rows
    A = torch.cat([Au, Av], dim=1)  # (B, 8, 8)
    b = torch.cat([u, v], dim=1).unsqueeze(-1)  # (B, 8, 1)

    return A, b


def tensor_dlt(CA: torch.Tensor, h4pt: torch.Tensor) -> torch.Tensor:
    """
    TensorDLT: Convert H4pt to Homography matrix H (3x3).

    Args:
        CA:      (B, 4, 2)  patch corners in PATCH coordinates (x,y)
        h4pt:    (B, 8)     predicted offset (CB - CA)

    Returns:
        H:       (B, 3, 3)  homography mapping CA -> CB_hat
    """
    if CA.ndim != 3 or CA.shape[1:] != (4, 2):
        raise ValueError(f"CA must be (B,4,2). Got {CA.shape}")
    if h4pt.ndim != 2 or h4pt.shape[1] != 8:
        raise ValueError(f"h4pt must be (B,8). Got {h4pt.shape}")

    B = CA.shape[0]
    delta = h4pt.view(B, 4, 2)
    CB = CA + delta

    A, b = build_homography(CA, CB)
    h = torch.linalg.lstsq(A, b).solution.squeeze(-1)

    h11, h12, h13 = h[:, 0], h[:, 1], h[:, 2]
    h21, h22, h23 = h[:, 3], h[:, 4], h[:, 5]
    h31, h32 = h[:, 6], h[:, 7]
    one = torch.ones_like(h11)

    H = torch.stack(
        [
            torch.stack([h11, h12, h13], dim=-1),
            torch.stack([h21, h22, h23], dim=-1),
            torch.stack([h31, h32, one], dim=-1),
        ],
        dim=1,
    )

    return H


# Alias for compatibility
apply_tensordlt = tensor_dlt


# ============================================================================
# DIFFERENTIABLE WARP (Spatial Transformer)
# ============================================================================
def homogeneous_pixel_grid(B: int, H: int, W: int, device, dtype) -> torch.Tensor:
    """Create homogeneous pixel coordinate grid."""
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    xs = xs.reshape(-1)
    ys = ys.reshape(-1)

    ones = torch.ones_like(xs)
    grid = torch.stack([xs, ys, ones], dim=0)  # (3, H*W)
    grid = grid.unsqueeze(0).repeat(B, 1, 1)  # (B, 3, H*W)
    return grid


def normalize_grid(
    xy: torch.Tensor, H: int, W: int, align_corners: bool
) -> torch.Tensor:
    """Normalize pixel coordinates to [-1, 1] range for grid_sample."""
    x = xy[..., 0]
    y = xy[..., 1]

    if align_corners:
        x_norm = 2.0 * (x / (W - 1)) - 1.0
        y_norm = 2.0 * (y / (H - 1)) - 1.0
    else:
        x_norm = 2.0 * ((x + 0.5) / W) - 1.0
        y_norm = 2.0 * ((y + 0.5) / H) - 1.0

    grid = torch.stack([x_norm, y_norm], dim=-1)
    return grid


def apply_warp(
    PA: torch.Tensor,
    H_mat: torch.Tensor,
    out_hw: Tuple[int, int] = None,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Differentiable homography warp using Spatial Transformer Network.

    Args:
        PA: (B, 1, H, W) source patch
        H_mat: (B, 3, 3) homography mapping CA -> CB
        out_hw: Optional output (height, width)
        mode: Interpolation mode
        padding_mode: Padding mode
        align_corners: Whether to align corners

    Returns:
        PA_warp: (B, 1, outH, outW) warped patch
    """
    if PA.ndim != 4 or PA.shape[1] != 1:
        raise ValueError(f"PA must be (B,1,H,W). Got {PA.shape}")
    if H_mat.ndim != 3 or H_mat.shape[1:] != (3, 3):
        raise ValueError(f"H_mat must be (B,3,3). Got {H_mat.shape}")

    B, _, H, W = PA.shape
    if out_hw is None:
        outH, outW = H, W
    else:
        outH, outW = out_hw

    device = PA.device
    dtype = PA.dtype

    tgt_grid = homogeneous_pixel_grid(B, outH, outW, device=device, dtype=dtype)
    H_inv = torch.linalg.inv(H_mat)
    src = H_inv @ tgt_grid
    xs = src[:, 0, :] / (src[:, 2, :] + 1e-8)
    ys = src[:, 1, :] / (src[:, 2, :] + 1e-8)

    src_xy = torch.stack([xs, ys], dim=-1)
    grid_norm = normalize_grid(src_xy, H, W, align_corners=align_corners)
    grid_norm = grid_norm.view(B, outH, outW, 2)

    PA_warp = F.grid_sample(
        PA,
        grid_norm,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

    return PA_warp


def apply_warp_with_mask(
    PA: torch.Tensor,
    H_mat: torch.Tensor,
    out_hw: Tuple[int, int] = None,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Same as apply_warp(), but also returns binary valid_mask.

    Returns:
        PA_warp: (B, 1, outH, outW) warped image
        valid_mask: (B, 1, outH, outW) binary mask of valid pixels
    """
    if PA.ndim != 4 or PA.shape[1] != 1:
        raise ValueError(f"PA must be (B,1,H,W). Got {PA.shape}")
    if H_mat.ndim != 3 or H_mat.shape[1:] != (3, 3):
        raise ValueError(f"H_mat must be (B,3,3). Got {H_mat.shape}")

    B, _, H, W = PA.shape
    if out_hw is None:
        outH, outW = H, W
    else:
        outH, outW = out_hw

    device = PA.device
    dtype = PA.dtype

    tgt_grid = homogeneous_pixel_grid(B, outH, outW, device=device, dtype=dtype)

    H_inv = torch.linalg.inv(H_mat)
    src = H_inv @ tgt_grid
    xs = src[:, 0, :] / (src[:, 2, :] + 1e-8)
    ys = src[:, 1, :] / (src[:, 2, :] + 1e-8)

    # Compute valid mask
    valid = (xs >= 0) & (xs <= (W - 1)) & (ys >= 0) & (ys <= (H - 1))
    valid_mask = valid.view(B, 1, outH, outW).float()

    src_xy = torch.stack([xs, ys], dim=-1)
    grid_norm = normalize_grid(src_xy, H, W, align_corners=align_corners)
    grid_norm = grid_norm.view(B, outH, outW, 2)

    PA_warp = F.grid_sample(
        PA,
        grid_norm,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

    return PA_warp, valid_mask


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================
class PhotometricLoss(nn.Module):
    """
    Unsupervised Photometric Loss.

    Supports L1 and Charbonnier (robust) loss.
    Masked to only consider valid pixels.
    """

    def __init__(
        self,
        eps: float = 1e-6,
        mode: str = "charbonnier",
        charbonnier_alpha: float = 0.5,
    ):
        super().__init__()
        self.eps = eps
        self.mode = mode
        self.alpha = charbonnier_alpha

    def forward(
        self, PA_warp: torch.Tensor, PB: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        if PA_warp.shape != PB.shape:
            raise ValueError(f"Shape mismatch: PA_warp={PA_warp.shape}, PB={PB.shape}")
        if valid_mask.shape != PA_warp.shape:
            raise ValueError(f"Mask shape mismatch")

        diff = PA_warp - PB

        if self.mode == "l1":
            per_pix = torch.abs(diff)
        elif self.mode == "charbonnier":
            per_pix = (diff * diff + (self.eps * self.eps)).pow(self.alpha)
        else:
            raise ValueError("mode must be 'l1' or 'charbonnier'")

        per_pix = per_pix * valid_mask
        denom = valid_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        loss_per_sample = per_pix.sum(dim=(1, 2, 3)) / denom

        return loss_per_sample.mean()


class WingedLoss(nn.Module):
    def __init__(self, width=3.0, curvature=0.5, reduction="mean"):
        super().__init__()
        self.width = width
        self.curvature = curvature
        self.reduction = reduction

    def forward(self, pred, target):
        eps = 1e-8
        diff_abs = (target - pred).abs()
        C = (1 + self.width) ** 2 / (4 * self.width)

        # Winged region (large errors)
        winged_part = (
            C
            * (1 + self.width * diff_abs - torch.log(1 + diff_abs / self.curvature))
            / (self.width + 1)
        )

        # Quadratic region (small errors)
        quadratic_part = 0.5 * diff_abs**2

        loss = torch.where(diff_abs < self.width, quadratic_part, winged_part)
        return loss.mean() if self.reduction == "mean" else loss.sum()


class SupervisedLoss(nn.Module):
    """Supervised Loss for H4pt regression."""

    def __init__(self, mode: str = "smooth_l1"):  # Default to best option
        super().__init__()
        self.mode = mode

        if mode == "l1":
            self.loss_fn = nn.L1Loss()
        elif mode == "mse":
            self.loss_fn = nn.MSELoss()
        elif mode == "smooth_l1":
            self.loss_fn = nn.SmoothL1Loss(beta=1.0)
        elif mode == "winged":
            self.loss_fn = WingedLoss(width=3.0, curvature=0.5)
            # self.loss_fn = WingedLoss(width=1.5, curvature=0.5) ## Epoch 020/020 | train_loss: 4.857892 | val_loss: 6.025942 | pixel_error: 17.0979px
        else:
            raise ValueError(
                f"mode must be one of: 'l1', 'mse', 'smooth_l1', 'winged'. Got: {mode}"
            )

    def forward(self, h4pt_pred: torch.Tensor, h4pt_gt: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(h4pt_pred, h4pt_gt)


# ============================================================================
# DATASET
# ============================================================================
class HomographyDataset(Dataset):
    """
    Dataset for both supervised and unsupervised homography learning.

    Loads patch pairs (PA, PB) and optionally ground truth H4pt labels.
    """

    def __init__(
        self, patch_dir: str, patch_hw=(128, 128), return_h4pt_gt: bool = False
    ):
        self.patch_dir = Path(patch_dir).expanduser().resolve()
        self.patch_h, self.patch_w = patch_hw
        self.return_h4pt_gt = return_h4pt_gt

        if not self.patch_dir.exists():
            raise FileNotFoundError(f"patch_dir not found: {self.patch_dir}")

        self.pb_files: List[Path] = sorted(self.patch_dir.glob("*_PB.png"))
        if len(self.pb_files) == 0:
            raise FileNotFoundError(f"No *_PB.png found in: {self.patch_dir}")

        # Patch corners in patch coordinates
        self.CA = torch.tensor(
            [
                [0, 0],
                [self.patch_w - 1, 0],
                [self.patch_w - 1, self.patch_h - 1],
                [0, self.patch_h - 1],
            ],
            dtype=torch.float32,
        )

    def __len__(self):
        return len(self.pb_files)

    @staticmethod
    def read_gray_img(path: Path) -> np.ndarray:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        return img.astype(np.float32) / 255.0

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        pb_path = self.pb_files[index]
        stem = pb_path.name.replace("_PB.png", "")
        pa_path = self.patch_dir / f"{stem}_PA.png"

        PA = self.read_gray_img(pa_path)
        PB = self.read_gray_img(pb_path)

        if PA.shape != (self.patch_h, self.patch_w) or PB.shape != (
            self.patch_h,
            self.patch_w,
        ):
            raise ValueError(f"Patch size mismatch for {stem}")

        PA_tensor = torch.from_numpy(PA).unsqueeze(0).float()
        PB_tensor = torch.from_numpy(PB).unsqueeze(0).float()
        stacked = torch.cat([PA_tensor, PB_tensor], dim=0).float()

        sample = {
            "stacked": stacked,
            "PA": PA_tensor,
            "PB": PB_tensor,
            "CA": self.CA.clone(),
            "stem": stem,
        }

        if self.return_h4pt_gt:
            h4pt_path = self.patch_dir / f"{stem}_H4Pt.npy"
            if h4pt_path.exists():
                h4 = np.load(str(h4pt_path)).astype(np.float32)
                sample["H4Pt_gt"] = torch.from_numpy(h4).float()

        return sample


# ============================================================================
# EVALUATION METRICS
# ============================================================================
def corner_l2_errors_px(
    CA: torch.Tensor, h4_pred: torch.Tensor, h4_gt: torch.Tensor
) -> torch.Tensor:
    """
    Compute per-corner L2 error in pixels.

    Returns:
        err: (B, 4) per-corner L2 error
    """
    pred = h4_pred.view(-1, 4, 2)
    gt = h4_gt.view(-1, 4, 2)

    if CA.ndim != 3 or CA.shape[1:] != (4, 2):
        raise ValueError(f"CA must be (B, 4, 2), got {CA.shape}")

    corners_pred = CA + pred
    corners_gt = CA + gt

    err = torch.linalg.norm(corners_pred - corners_gt, dim=-1)
    return err


def EvaluatePixelError(pred_corners, gt_corners, scale):
    """
    Compute mean corner error in pixels (SUPERVISED MODE ONLY).

    Args:
        pred_corners: Predicted offsets [B, 8] (scaled by rho)
        gt_corners: Ground truth offsets [B, 8] (scaled by rho)
        rho: Scale factor

    Returns:
        mean_error: Mean pixel error in actual pixels
    """
    # Unscale to get actual pixel values
    pred = pred_corners.reshape(-1, 4, 2) * scale
    gt = gt_corners.reshape(-1, 4, 2) * scale

    # Compute Euclidean distance for each corner
    corner_errors = torch.sqrt(((pred - gt) ** 2).sum(dim=2))  # [B, 4]

    return corner_errors.mean().item()


# ============================================================================
# COMPATIBILITY ALIASES
# ============================================================================
# For backward compatibility with existing code
UnsupervisedDataset = HomographyDataset
Net = Homographynet
