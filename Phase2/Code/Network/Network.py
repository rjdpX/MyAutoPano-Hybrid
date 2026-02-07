"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code

Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute

Integrated with Unsupervised Learning Components:
- Dataset loading
- HomographyNet architecture
- TensorDLT (differentiable homography computation)
- Differentiable warping with Spatial Transformer
- Photometric loss function
- Evaluation metrics
"""

import sys
from pathlib import Path
from typing import Dict, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import pytorch_lightning as pl

sys.dont_write_bytecode = True


# ============================================================================
# DATASET
# ============================================================================
class UnsupervisedDataset(Dataset):
    """
    Unsupervised Learning Dataset - Step 1
    
    Loading the dataset 
    
    Input:
        Data/patch_train:
            i_PA.png
            i_PB.png
        Data/patch_val:
            i_PA.png
            i_PB.png
    
    Output:
        stacked : (2,H,W) -> input for Homographynet 
        PA : (1,H,W)
        PB : (1,H,W)
        CA:  (4,2) corners in PATCH coordinates (x,y): [[0,0],[W-1,0],[W-1,H-1],[0,H-1]]
    """
    
    def __init__(self, patch_dir: str, patch_hw=(128, 128), return_h4pt_gt: bool = False):
        """
        Initialize dataset.
        
        Args:
            patch_dir: Path to directory containing patch images
            patch_hw: Tuple of (height, width) for patches
            return_h4pt_gt: Whether to return ground truth H4Pt labels
        """
        # Get the absolute path
        self.patch_dir = Path(patch_dir).expanduser().resolve()
        # Define patch height and width
        self.patch_h, self.patch_w = patch_hw
        self.return_h4pt_gt = return_h4pt_gt

        # Check if path exists
        if not self.patch_dir.exists():
            raise FileNotFoundError(f"patch_dir not found: {self.patch_dir}")

        self.pb_files: List[Path] = sorted(self.patch_dir.glob("*_PB.png"))
        if len(self.pb_files) == 0:
            raise FileNotFoundError(f"No *_PB.png found in: {self.patch_dir}")
        
        # Patch corners in patch coordinates
        # Corner order: [TL, TR, BR, BL]
        self.CA = torch.tensor([
            [0, 0],
            [self.patch_w - 1, 0],
            [self.patch_w - 1, self.patch_h - 1],
            [0, self.patch_h - 1]
        ], dtype=torch.float32)

    def __len__(self):
        return len(self.pb_files)
    
    @staticmethod
    def read_gray_img(path: Path) -> np.ndarray:
        """Read grayscale image and normalize to [0,1]."""
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found or unable to read: {path}")
        
        return img.astype(np.float32) / 255.0  # Normalize to [0,1]
    
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """
        Get dataset item.
        
        Returns:
            Dictionary containing:
                - stacked: (2,H,W) concatenated PA and PB
                - PA: (1,H,W) source patch
                - PB: (1,H,W) target patch
                - CA: (4,2) patch corners
                - stem: filename stem
                - H4Pt_gt: (8,) ground truth (if return_h4pt_gt=True)
        """
        pb_path = self.pb_files[index]
        stem = pb_path.name.replace("_PB.png", "")
        pa_path = self.patch_dir / f"{stem}_PA.png"

        PA = self.read_gray_img(pa_path)
        PB = self.read_gray_img(pb_path)
    
        # Check if there is a size mismatch so that training does not break
        if PA.shape != (self.patch_h, self.patch_w) or PB.shape != (self.patch_h, self.patch_w):
            raise ValueError(
                f"Patch size mismatch for {stem}: "
                f"PA={PA.shape}, PB={PB.shape}, expected={(self.patch_h, self.patch_w)}"
            )
        
        # Convert to tensors
        PA_tensor = torch.from_numpy(PA).unsqueeze(0).float()  # (1,H,W)
        PB_tensor = torch.from_numpy(PB).unsqueeze(0).float()  # (1,H,W)
        stacked = torch.cat([PA_tensor, PB_tensor], dim=0).float()  # (2,H,W)

        sample = {
            "stacked": stacked,
            "PA": PA_tensor,
            "PB": PB_tensor,
            "CA": self.CA.clone(),  # (4,2)
            "stem": stem,   
        }

        # Load H4pt which is ground truth homography 
        if self.return_h4pt_gt:
            h4pt_path = self.patch_dir / f"{stem}_H4Pt.npy"
            if h4pt_path.exists():
                h4 = np.load(str(h4pt_path)).astype(np.float32)  # (8,)
                sample["H4Pt_gt"] = torch.from_numpy(h4).float()

        return sample


# ============================================================================
# TENSOR DLT (Differentiable Homography Computation)
# ============================================================================
def build_homography(src: torch.Tensor, dst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unsupervised Learning - Step 3 (Helper)
    
    Build linear system Ah = b for DLT homography estimation.
    
    Args:
        src: (B, 4, 2) source corners
        dst: (B, 4, 2) destination corners
    
    Returns:
        A: (B, 8, 8) coefficient matrix
        b: (B, 8, 1) right-hand side
    
    The homography h maps src -> dst where:
        (u,v) = H * (x,y)
        u = (h11*x + h12*y + h13) / (h31*x + h32*y + 1)
        v = (h21*x + h22*y + h23) / (h31*x + h32*y + 1)
    
    This gives us two equations per point:
        [x y 1 0 0 0 -u*x -u*y] h = u
        [0 0 0 x y 1 -v*x -v*y] h = v
    """
    B = src.shape[0]
    x = src[:, :, 0] 
    y = src[:, :, 1]
    u = dst[:, :, 0]
    v = dst[:, :, 1]

    ones = torch.ones_like(x)
    zeros = torch.zeros_like(x)
    
    # Build rows for u equation
    Au = torch.stack([x, y, ones, zeros, zeros, zeros, -u * x, -u * y], dim=-1)  # (B, 4, 8)
    # Build rows for v equation
    Av = torch.stack([zeros, zeros, zeros, x, y, ones, -v * x, -v * y], dim=-1)  # (B, 4, 8)
    
    # Interleave rows: [u1, v1, u2, v2, u3, v3, u4, v4]
    A = torch.cat([Au, Av], dim=1)  # (B, 8, 8)
    b = torch.cat([u, v], dim=1).unsqueeze(-1)  # (B, 8, 1)
    
    return A, b


def tensor_dlt(CA: torch.Tensor, h4pt: torch.Tensor) -> torch.Tensor:
    """
    Unsupervised Learning - Step 3
    TensorDLT: Convert H4pt to Homography matrix H (3x3)
    
    Args:
        CA:      (B, 4, 2)  patch corners in PATCH coordinates (x,y)
                            Corner order: [TL, TR, BR, BL]
        h4pt:    (B, 8)     predicted offset (CB - CA) in PATCH coordinates:
                            [dx1,dy1, dx2,dy2, dx3,dy3, dx4,dy4]
    
    Returns:
        H:       (B, 3, 3)  homography mapping CA -> CB_hat (patch-to-patch)
    
    The homography is computed using Direct Linear Transform (DLT) by:
        1. Computing predicted corners: CB = CA + h4pt
        2. Setting up linear system Ah = b from point correspondences
        3. Solving for h using least squares
        4. Reshaping h into 3x3 matrix with h33 = 1
    """
    # Check input dimensions
    if CA.ndim != 3 or CA.shape[1:] != (4, 2):
        raise ValueError(f"CA must be (B,4,2). Got {CA.shape}")
    if h4pt.ndim != 2 or h4pt.shape[1] != 8:
        raise ValueError(f"h4pt must be (B,8). Got {h4pt.shape}")
    
    B = CA.shape[0]
    
    # Compute predicted corners
    delta = h4pt.view(B, 4, 2)
    CB = CA + delta
    
    # Build and solve linear system
    A, b = build_homography(CA, CB)
    h = torch.linalg.lstsq(A, b).solution.squeeze(-1)  # (B, 8)
    
    # Unpack solution
    h11, h12, h13 = h[:, 0], h[:, 1], h[:, 2]
    h21, h22, h23 = h[:, 3], h[:, 4], h[:, 5]
    h31, h32      = h[:, 6], h[:, 7]
    one = torch.ones_like(h11)
    
    # Reshape into 3x3 matrix with h33 = 1
    H = torch.stack([
        torch.stack([h11, h12, h13], dim=-1),
        torch.stack([h21, h22, h23], dim=-1),
        torch.stack([h31, h32, one], dim=-1),
    ], dim=1)  # (B, 3, 3)
    
    return H


# ============================================================================
# DIFFERENTIABLE WARP (Spatial Transformer)
# ============================================================================
def homogeneous_pixel_grid(B: int, H: int, W: int, device, dtype) -> torch.Tensor:
    """
    Create homogeneous pixel coordinate grid.
    
    Args:
        B: Batch size
        H: Height
        W: Width
        device: torch device
        dtype: torch dtype
    
    Returns:
        grid: (B, 3, H*W) homogeneous coordinates [x, y, 1]
    """
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    xs = xs.reshape(-1)
    ys = ys.reshape(-1)

    ones = torch.ones_like(xs)
    grid = torch.stack([xs, ys, ones], dim=0)  # (3, H*W)
    grid = grid.unsqueeze(0).repeat(B, 1, 1)   # (B, 3, H*W)
    return grid


def normalize_grid(xy: torch.Tensor, H: int, W: int, align_corners: bool) -> torch.Tensor:
    """
    Normalize pixel coordinates to [-1, 1] range for grid_sample.
    
    Args:
        xy: (B, N, 2) pixel coordinates
        H: Image height
        W: Image width
        align_corners: Whether to align corners
    
    Returns:
        grid: (B, N, 2) normalized coordinates in [-1, 1]
    """
    x = xy[..., 0]
    y = xy[..., 1]

    if align_corners:
        x_norm = 2.0 * (x / (W - 1)) - 1.0
        y_norm = 2.0 * (y / (H - 1)) - 1.0
    else:
        x_norm = 2.0 * ((x + 0.5) / W) - 1.0
        y_norm = 2.0 * ((y + 0.5) / H) - 1.0

    grid = torch.stack([x_norm, y_norm], dim=-1)  # (B, N, 2)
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
    Unsupervised Learning - Step 4
    Differentiable homography warp using Spatial Transformer Network.
    
    Args:
        PA: (B, 1, H, W) source patch
        H_mat: (B, 3, 3) homography mapping CA -> CB (source -> target)
        out_hw: Optional output (height, width), defaults to input size
        mode: Interpolation mode ('bilinear' or 'nearest')
        padding_mode: Padding mode ('zeros', 'border', 'reflection')
        align_corners: Whether to align corners in grid_sample
    
    Returns:
        PA_warp: (B, 1, outH, outW) warped patch that aligns with PB
    
    The warp is performed by:
        1. Creating a grid of target pixel coordinates
        2. Applying inverse homography to map target -> source
        3. Sampling source image at mapped locations using bilinear interpolation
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

    # Create target grid
    tgt_grid = homogeneous_pixel_grid(B, outH, outW, device=device, dtype=dtype)  # (B, 3, outH*outW)

    # Inverse homography: target -> source
    H_inv = torch.linalg.inv(H_mat)  # (B, 3, 3)

    # Map target pixels back to source pixels
    src = H_inv @ tgt_grid  # (B, 3, N)
    xs = src[:, 0, :] / (src[:, 2, :] + 1e-8)
    ys = src[:, 1, :] / (src[:, 2, :] + 1e-8)

    # Stack into (B, N, 2)
    src_xy = torch.stack([xs, ys], dim=-1)

    # Normalize to [-1,1] for grid_sample and reshape to (B, outH, outW, 2)
    grid_norm = normalize_grid(src_xy, H, W, align_corners=align_corners)
    grid_norm = grid_norm.view(B, outH, outW, 2)

    # Sample using bilinear interpolation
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
    Same as apply_warp(), but ALSO returns a binary valid_mask (B, 1, outH, outW)
    that is 1 where the sampling location lies inside the source image bounds.
    
    This avoids the expensive "warp ones" trick and is much faster.
    
    Args:
        Same as apply_warp()
    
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

    tgt_grid = homogeneous_pixel_grid(B, outH, outW, device=device, dtype=dtype)  # (B, 3, N)

    H_inv = torch.linalg.inv(H_mat)
    src = H_inv @ tgt_grid
    xs = src[:, 0, :] / (src[:, 2, :] + 1e-8)
    ys = src[:, 1, :] / (src[:, 2, :] + 1e-8)

    # Compute valid mask (inside source bounds)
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
# LOSS FUNCTION
# ============================================================================
class PhotometricLoss(nn.Module):
    """
    Unsupervised Learning - Step 5
    Masked Photometric Loss (Robust)
    
    Supports:
        - L1 loss
        - Charbonnier loss (recommended): sqrt(x^2 + eps^2)^alpha
    
    The loss is masked to only consider valid pixels (those that map
    within the source image bounds after warping).
    """
    
    def __init__(self, eps: float = 1e-6, mode: str = "charbonnier", charbonnier_alpha: float = 0.5):
        """
        Args:
            eps: Small constant for numerical stability
            mode: Loss type - "l1" or "charbonnier"
            charbonnier_alpha: Alpha parameter for Charbonnier loss
                             (0.5 gives standard Charbonnier)
        """
        super().__init__()
        self.eps = eps
        self.mode = mode
        self.alpha = charbonnier_alpha
    
    def forward(
        self,
        PA_warp: torch.Tensor,    # (B, 1, H, W)
        PB: torch.Tensor,         # (B, 1, H, W)
        valid_mask: torch.Tensor  # (B, 1, H, W), values in {0, 1}
    ) -> torch.Tensor:
        """
        Compute masked photometric loss.
        
        Args:
            PA_warp: Warped source patch
            PB: Target patch
            valid_mask: Binary mask of valid pixels
        
        Returns:
            loss: Scalar loss value
        """
        if PA_warp.shape != PB.shape:
            raise ValueError(f"Shape mismatch: PA_warp={PA_warp.shape}, PB={PB.shape}")
        if valid_mask.shape != PA_warp.shape:
            raise ValueError(f"Mask shape mismatch: mask={valid_mask.shape}, PA_warp={PA_warp.shape}")
        
        diff = PA_warp - PB
        
        if self.mode == "l1":
            per_pix = torch.abs(diff)
        elif self.mode == "charbonnier":
            # Robust: (diff^2 + eps^2)^(alpha)
            per_pix = (diff * diff + (self.eps * self.eps)).pow(self.alpha)
        else:
            raise ValueError("PhotometricLoss mode must be one of: l1, charbonnier")
        
        # Apply mask
        per_pix = per_pix * valid_mask
        
        # Per-sample normalization by valid pixels to prevent cheating
        # (B, 1, H, W) -> (B,)
        denom = valid_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        loss_per_sample = per_pix.sum(dim=(1, 2, 3)) / denom
        
        # Mean over batch
        return loss_per_sample.mean()


def LossFn(delta, img_a, patch_b, corners):
    """
    Wrapper for photometric loss compatible with starter code interface.
    
    Args:
        delta: (B, 8) predicted H4pt
        img_a: (B, 1, H, W) source patch
        patch_b: (B, 1, H, W) target patch
        corners: (B, 4, 2) patch corners CA
    
    Returns:
        loss: Photometric loss value
    """
    # Convert H4pt to homography matrix
    H_mat = tensor_dlt(corners, delta)
    
    # Warp source patch
    img_a_warp, valid_mask = apply_warp_with_mask(img_a, H_mat, align_corners=True)
    
    # Compute photometric loss
    loss_fn = PhotometricLoss(mode="charbonnier", eps=1e-6, charbonnier_alpha=0.5)
    loss = loss_fn(img_a_warp, patch_b, valid_mask)
    
    return loss


# ============================================================================
# EVALUATION METRICS
# ============================================================================
def reshape_h4pt(h4pt: torch.Tensor) -> torch.Tensor:
    """
    Reshape h4pt from (B, 8) or (8,) to (B, 4, 2) or (4, 2).
    
    Args:
        h4pt: (B, 8) or (8,) corner displacements
    
    Returns:
        reshaped: (B, 4, 2) or (4, 2)
    """
    if h4pt.ndim == 1:
        if h4pt.numel() != 8:
            raise ValueError("Expected (8,) for single sample")
        return h4pt.view(4, 2)
    
    if h4pt.ndim == 2:
        if h4pt.shape[1] != 8:
            raise ValueError("Expected (B, 8)")
        return h4pt.view(-1, 4, 2)
    
    raise ValueError("h4pt must be 1D or 2D")


def corner_l2_errors_px(CA: torch.Tensor, h4_pred: torch.Tensor, h4_gt: torch.Tensor) -> torch.Tensor:
    """
    Compute per-corner L2 error in pixels.
    
    Args:
        CA:      (B, 4, 2) patch corners
        h4_pred: (B, 8) predicted corner displacements
        h4_gt:   (B, 8) ground truth corner displacements
    
    Returns:
        err: (B, 4) per-corner L2 error in pixels
    """
    pred = reshape_h4pt(h4_pred)  # (B, 4, 2)
    gt = reshape_h4pt(h4_gt)      # (B, 4, 2)
    
    if CA.ndim != 3 or CA.shape[1:] != (4, 2):
        raise ValueError(f"CA must be (B, 4, 2), got {CA.shape}")
    
    corners_pred = CA + pred
    corners_gt = CA + gt
    
    err = torch.linalg.norm(corners_pred - corners_gt, dim=-1)  # (B, 4)
    return err


def summarize_errors(err_per_corner: torch.Tensor) -> dict:
    """
    Compute error statistics.
    
    Args:
        err_per_corner: (N, 4) or (N,) per-corner errors
    
    Returns:
        dict: Statistics including mean, RMSE, median, p90, p95
    """
    e = err_per_corner.reshape(-1)  # Flatten all corners
    
    mean = e.mean()
    rmse = torch.sqrt((e ** 2).mean())
    median = e.median()
    p90 = torch.quantile(e, 0.90)
    p95 = torch.quantile(e, 0.95)
    
    return {
        "mean_px": float(mean.item()),
        "rmse_px": float(rmse.item()),
        "median_px": float(median.item()),
        "p90_px": float(p90.item()),
        "p95_px": float(p95.item()),
        "count_corners": int(e.numel()),
    }


# ============================================================================
# NETWORK ARCHITECTURE
# ============================================================================
class Homographynet(nn.Module):
    """
    Unsupervised Learning - Step 2
    HomographyNet: CNN for homography regression
    
    Input:
        stacked patches: (B, 2, H, W), channel 0: PA, channel 1: PB
    
    Output:
        H4pt_hat: (B, 8) predicted corner displacements
                  [dx1, dy1, dx2, dy2, dx3, dy3, dx4, dy4]
                  representing CB_hat - CA
    
    Architecture:
        - 4 convolutional blocks with max pooling
        - Adaptive average pooling to fixed size
        - Fully connected layers for regression
        - Dropout for regularization
    """
    
    def __init__(self, in_channels: int = 2):
        """
        Initialize HomographyNet.
        
        Args:
            in_channels: Number of input channels (2 for stacked PA and PB)
        """
        super().__init__()
        
        # Feature extraction with 4 conv blocks
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Adaptive pooling to fixed size
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Regression head
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 8),
        )
        
        # Initialize final layer to output zeros initially
        nn.init.zeros_(self.regressor[-1].weight)
        nn.init.zeros_(self.regressor[-1].bias)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (B, 2, H, W) stacked input patches
        
        Returns:
            h4pt: (B, 8) predicted corner displacements
        """
        x = self.features(x)
        x = self.pool(x)
        h4pt = self.regressor(x)
        return h4pt


class Net(nn.Module):
    """
    Network wrapper compatible with starter code interface.
    """
    
    def __init__(self, InputSize=None, OutputSize=None):
        """
        Initialize network.
        
        Args:
            InputSize: Not used (for compatibility)
            OutputSize: Not used (for compatibility)
        """
        super().__init__()
        
        # Main homography estimation network
        self.homography_net = Homographynet(in_channels=2)
    
    def forward(self, xa, xb):
        """
        Forward pass.
        
        Args:
            xa: (B, 1, H, W) source patch
            xb: (B, 1, H, W) target patch
        
        Returns:
            out: (B, 8) predicted H4pt corner displacements
        """
        # Stack patches along channel dimension
        stacked = torch.cat([xa, xb], dim=1)  # (B, 2, H, W)
        
        # Predict H4pt
        out = self.homography_net(stacked)
        
        return out


# ============================================================================
# PYTORCH LIGHTNING MODULE
# ============================================================================
class HomographyModel(pl.LightningModule):
    """
    PyTorch Lightning wrapper for unsupervised homography training.
    """
    
    def __init__(self, hparams):
        """
        Initialize model.
        
        Args:
            hparams: Hyperparameters (should include learning_rate, etc.)
        """
        super(HomographyModel, self).__init__()
        self.save_hyperparameters(hparams)
        
        # Network
        self.model = Homographynet(in_channels=2)
        
        # Loss function
        self.loss_fn = PhotometricLoss(mode="charbonnier", eps=1e-6, charbonnier_alpha=0.5)
    
    def forward(self, a, b):
        """
        Forward pass.
        
        Args:
            a: (B, 1, H, W) source patch
            b: (B, 1, H, W) target patch
        
        Returns:
            delta: (B, 8) predicted H4pt
        """
        stacked = torch.cat([a, b], dim=1)
        delta = self.model(stacked)
        return delta
    
    def training_step(self, batch, batch_idx):
        """
        Training step.
        
        Args:
            batch: Dictionary with keys 'stacked', 'PA', 'PB', 'CA'
            batch_idx: Batch index
        
        Returns:
            Dictionary with loss and logs
        """
        # Unpack batch
        stacked = batch["stacked"]  # (B, 2, H, W)
        PA = batch["PA"]            # (B, 1, H, W)
        PB = batch["PB"]            # (B, 1, H, W)
        CA = batch["CA"]            # (B, 4, 2)
        
        # Forward pass
        delta = self.model(stacked)
        
        # Convert to homography and warp
        H_mat = tensor_dlt(CA, delta)
        PA_warp, valid_mask = apply_warp_with_mask(PA, H_mat, align_corners=True)
        
        # Compute loss
        loss = self.loss_fn(PA_warp, PB, valid_mask)
        
        # Logging
        self.log("train_loss", loss, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """
        Validation step.
        
        Args:
            batch: Dictionary with keys 'stacked', 'PA', 'PB', 'CA', optionally 'H4Pt_gt'
            batch_idx: Batch index
        
        Returns:
            Dictionary with validation loss
        """
        # Unpack batch
        stacked = batch["stacked"]
        PA = batch["PA"]
        PB = batch["PB"]
        CA = batch["CA"]
        
        # Forward pass
        delta = self.model(stacked)
        
        # Convert to homography and warp
        H_mat = tensor_dlt(CA, delta)
        PA_warp, valid_mask = apply_warp_with_mask(PA, H_mat, align_corners=True)
        
        # Compute photometric loss
        loss = self.loss_fn(PA_warp, PB, valid_mask)
        
        # Compute corner error if ground truth available
        if "H4Pt_gt" in batch:
            H4Pt_gt = batch["H4Pt_gt"]
            corner_errors = corner_l2_errors_px(CA, delta, H4Pt_gt)
            mean_corner_error = corner_errors.mean()
            self.log("val_corner_error", mean_corner_error, prog_bar=True)
        
        # Logging
        self.log("val_loss", loss, prog_bar=True)
        
        return {"val_loss": loss}
    
    def configure_optimizers(self):
        """
        Configure optimizer.
        
        Returns:
            Optimizer
        """
        lr = self.hparams.get("learning_rate", 1e-4)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        return optimizer


# ============================================================================
# HELPER FUNCTIONS FOR EVALUATION
# ============================================================================
def evaluate_model(model, dataset, device, batch_size=32):
    """
    Evaluate model on dataset without DataLoader.
    
    Args:
        model: Trained model
        dataset: UnsupervisedDataset instance
        device: torch device
        batch_size: Batch size for evaluation
    
    Returns:
        avg_photo_loss: Average photometric loss
        avg_corner_error: Average corner error (if H4Pt_gt available)
    """
    model.eval()
    loss_fn = PhotometricLoss(mode="charbonnier", eps=1e-6, charbonnier_alpha=0.5)
    
    total_photo_loss = 0.0
    total_corner_error = 0.0
    num_batches = 0
    num_samples_with_gt = 0
    
    num_samples = len(dataset)
    
    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            
            # Manually create batch
            batch_samples = [dataset[i] for i in range(start_idx, end_idx)]
            
            # Stack into batches
            stacked = torch.stack([s["stacked"] for s in batch_samples]).to(device)
            PA = torch.stack([s["PA"] for s in batch_samples]).to(device)
            PB = torch.stack([s["PB"] for s in batch_samples]).to(device)
            CA = torch.stack([s["CA"] for s in batch_samples]).to(device)
            
            # Forward pass
            h4pt_hat = model(stacked)
            
            # Warp and compute loss
            H_hat = tensor_dlt(CA, h4pt_hat)
            PA_warp, valid_mask = apply_warp_with_mask(PA, H_hat, align_corners=True)
            
            photo_loss = loss_fn(PA_warp, PB, valid_mask)
            total_photo_loss += float(photo_loss.item())
            num_batches += 1
            
            # Compute corner error if ground truth available
            if "H4Pt_gt" in batch_samples[0]:
                H4Pt_gt = torch.stack([s["H4Pt_gt"] for s in batch_samples]).to(device)
                corner_errors = corner_l2_errors_px(CA, h4pt_hat, H4Pt_gt)
                total_corner_error += float(corner_errors.mean().item())
                num_samples_with_gt += 1
    
    avg_photo_loss = total_photo_loss / max(num_batches, 1)
    avg_corner_error = total_corner_error / max(num_samples_with_gt, 1) if num_samples_with_gt > 0 else -1
    
    return avg_photo_loss, avg_corner_error