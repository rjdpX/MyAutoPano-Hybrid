#!/usr/bin/env python3
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code

Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute

Integrated Unsupervised Training Script
- Uses Network.py module with all components
- Pre-loads samples into memory for speed
- Manual batching (no DataLoader)
- Photometric loss with differentiable warping
- TensorBoard logging
"""

import os
import sys
import glob
import time
import random
import argparse
from pathlib import Path

import numpy as np
import cv2
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Import from Network module
from Network import (
    Homographynet,
    tensor_dlt,
    apply_warp,
    apply_warp_with_mask,
    PhotometricLoss,
)

# Don't generate pyc codes
sys.dont_write_bytecode = True


# ============================================================================
# PATH CONFIGURATION
# ============================================================================
def get_default_paths():
    """
    Get default paths for data, checkpoints, and logs.
    Assumes structure: Phase2/Code/Train.py
    
    Returns:
        Tuple of (data_dir, train_dir, val_dir, ckpt_dir, logs_dir)
    """
    this = Path(__file__).resolve()
    
    # Navigate to Phase2 directory
    # If running from Code folder: Phase2/Code/Train.py
    if "Code" in [p.name for p in this.parents]:
        phase2 = this.parent.parent
    else:
        phase2 = this.parent
    
    data_dir = phase2 / "Data"
    
    train_dir = data_dir / "patch_train"
    val_dir = data_dir / "patch_val"
    if not val_dir.exists():
        val_dir = data_dir / "patch_test"
    
    ckpt_dir = phase2 / "Checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    logs_dir = phase2 / "Logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    return data_dir, train_dir, val_dir, ckpt_dir, logs_dir


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def read_gray01_png(path: str) -> np.ndarray:
    """
    Read PNG as grayscale float32 in [0,1], shape (H,W).
    
    Args:
        path: Path to PNG file
    
    Returns:
        Image as numpy array in [0,1]
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.astype(np.float32) / 255.0


def extract_CA_from_meta(meta_path: str, patch_hw=(128, 128)) -> np.ndarray:
    """
    Extract CA corners from meta.npz file or create default corners.
    
    Args:
        meta_path: Path to meta.npz file
        patch_hw: (height, width) of patch for default corners
    
    Returns:
        CA: (4, 2) corner coordinates [TL, TR, BR, BL]
    """
    if not os.path.exists(meta_path):
        # Create default corners if meta doesn't exist
        H, W = patch_hw
        CA = np.array([
            [0, 0],
            [W - 1, 0],
            [W - 1, H - 1],
            [0, H - 1]
        ], dtype=np.float32)
        return CA
    
    try:
        meta = np.load(meta_path, allow_pickle=True)
        keys = list(meta.keys())
        
        # Try common key names
        candidate_keys = [
            "CA", "Ca", "cA",
            "cornersA", "CornersA", "cornerA",
            "PA_corners", "patchA_corners",
            "ptsA", "pts_a",
            "corners", "src_pts",
        ]
        
        for k in candidate_keys:
            if k in meta:
                CA = np.array(meta[k], dtype=np.float32).reshape(4, 2)
                return CA
        
        # Heuristic: any array that can reshape to (4,2)
        for k in keys:
            arr = np.array(meta[k])
            if arr.size == 8:
                try:
                    return arr.astype(np.float32).reshape(4, 2)
                except Exception:
                    pass
    except Exception as e:
        print(f"Warning: Error reading {meta_path}: {e}")
    
    # If still not found, create default corners
    H, W = patch_hw
    CA = np.array([
        [0, 0],
        [W - 1, 0],
        [W - 1, H - 1],
        [0, H - 1]
    ], dtype=np.float32)
    return CA


def to_torch_chw(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Convert numpy image to torch float tensor CHW format.
    
    Args:
        x: Numpy array (H,W) or (H,W,C)
        device: Target device
    
    Returns:
        Torch tensor (C,H,W)
    """
    x = x.astype(np.float32)
    if x.ndim == 2:
        x = x[None, :, :]  # Add channel dimension
    elif x.ndim == 3:
        x = np.transpose(x, (2, 0, 1))
    else:
        raise ValueError(f"Unexpected image shape: {x.shape}")
    return torch.from_numpy(x).to(device)


def bound_h4pt(h4pt_hat: torch.Tensor, rho: float, mode: str) -> torch.Tensor:
    """
    Bound h4pt predictions to prevent extreme values.
    
    Args:
        h4pt_hat: (B, 8) predicted corner displacements
        rho: Maximum perturbation (e.g., 32 pixels)
        mode: Bounding strategy ('none', 'clamp', or 'tanh')
    
    Returns:
        Bounded h4pt predictions
    """
    if mode == "none":
        return h4pt_hat
    if mode == "clamp":
        return torch.clamp(h4pt_hat, -rho, rho)
    if mode == "tanh":
        return rho * torch.tanh(h4pt_hat)
    raise ValueError("bound_mode must be one of: none, clamp, tanh")


# ============================================================================
# SAMPLE DISCOVERY AND CACHING
# ============================================================================
def list_samples(patch_dir: Path):
    """
    Collect all valid samples from a folder.
    
    Args:
        patch_dir: Directory containing patch files
    
    Returns:
        List of dictionaries with file paths for each sample
    """
    patch_dir = str(patch_dir)
    pa_files = sorted(glob.glob(os.path.join(patch_dir, "*_PA.png")))
    
    samples = []
    for pa in pa_files:
        base = pa[:-7]  # Remove "_PA.png"
        pb = base + "_PB.png"
        meta = base + "_meta.npz"
        
        # Meta file is optional (we can create default corners)
        if os.path.exists(pb):
            samples.append({
                "PA_png": pa,
                "PB_png": pb,
                "meta_npz": meta if os.path.exists(meta) else None
            })
    
    return samples


def preload_samples(samples, device, max_cache=10000):
    """
    Pre-load samples into GPU memory to avoid repeated disk I/O.
    This significantly speeds up training.
    
    Args:
        samples: List of sample dictionaries from list_samples()
        device: torch device
        max_cache: Maximum number of samples to cache
    
    Returns:
        List of cached samples as torch tensors on device
    """
    print(f"[INFO] Pre-loading up to {max_cache} samples into memory...")
    cached_samples = []
    
    for i, s in enumerate(samples[:max_cache]):
        if (i + 1) % 1000 == 0:
            print(f"  Loaded {i+1}/{min(len(samples), max_cache)}...")
        
        try:
            PA = read_gray01_png(s["PA_png"])
            PB = read_gray01_png(s["PB_png"])
            
            # Extract or create CA corners
            if s["meta_npz"] is not None:
                CA = extract_CA_from_meta(s["meta_npz"], patch_hw=PA.shape)
            else:
                H, W = PA.shape
                CA = np.array([
                    [0, 0],
                    [W - 1, 0],
                    [W - 1, H - 1],
                    [0, H - 1]
                ], dtype=np.float32)
            
            # Pre-convert to tensors and move to device
            PA_t = to_torch_chw(PA, device)
            PB_t = to_torch_chw(PB, device)
            stacked_t = torch.cat([PA_t, PB_t], dim=0)
            CA_t = torch.from_numpy(CA.astype(np.float32)).to(device)
            
            cached_samples.append({
                "stacked": stacked_t,
                "PA": PA_t,
                "PB": PB_t,
                "CA": CA_t,
            })
        except Exception as e:
            print(f"  Warning: Failed to load {s['PA_png']}: {e}")
            continue
    
    print(f"[INFO] Successfully loaded {len(cached_samples)} samples into memory")
    return cached_samples


# ============================================================================
# BATCH GENERATION
# ============================================================================
def GenerateBatch(cached_samples, MiniBatchSize):
    """
    Generate batch from pre-loaded cached samples.
    Uses random sampling with replacement.
    
    Args:
        cached_samples: List of cached sample dictionaries
        MiniBatchSize: Number of samples in batch
    
    Returns:
        Tuple of (stacked, PA, PB, CA) batches
    """
    batch_samples = random.choices(cached_samples, k=MiniBatchSize)
    
    stacked_list = [s["stacked"] for s in batch_samples]
    pa_list = [s["PA"] for s in batch_samples]
    pb_list = [s["PB"] for s in batch_samples]
    ca_list = [s["CA"] for s in batch_samples]
    
    stacked_batch = torch.stack(stacked_list, dim=0)
    PA_batch = torch.stack(pa_list, dim=0)
    PB_batch = torch.stack(pb_list, dim=0)
    CA_batch = torch.stack(ca_list, dim=0)
    
    return stacked_batch, PA_batch, PB_batch, CA_batch


# ============================================================================
# VALIDATION
# ============================================================================
@torch.no_grad()
def RunValidation(model, cached_samples, MiniBatchSize, NumIterations, loss_fn,
                  rho, bound_mode, mask_thresh, align_corners):
    """
    Run validation loop.
    
    Args:
        model: Trained model
        cached_samples: Cached validation samples
        MiniBatchSize: Batch size
        NumIterations: Number of validation batches
        loss_fn: Loss function
        rho: Perturbation bound
        bound_mode: Bounding mode
        mask_thresh: Valid mask threshold
        align_corners: Grid sample alignment
    
    Returns:
        Average validation loss
    """
    model.eval()
    total = 0.0
    num_batches = 0
    
    for _ in range(NumIterations):
        stacked, PA, PB, CA = GenerateBatch(cached_samples, MiniBatchSize)
        
        h4pt_hat = model(stacked)
        h4pt_hat = bound_h4pt(h4pt_hat, rho, bound_mode)
        
        H_hat = tensor_dlt(CA, h4pt_hat)
        PA_warp, valid_mask = apply_warp_with_mask(PA, H_hat, align_corners=align_corners)
        
        loss = loss_fn(PA_warp, PB, valid_mask)
        total += float(loss.item())
        num_batches += 1
    
    return total / max(num_batches, 1)


# ============================================================================
# CHECKPOINT MANAGEMENT
# ============================================================================
def FindLatestModel(CheckPointPath):
    """
    Find the latest checkpoint file.
    
    Args:
        CheckPointPath: Directory containing checkpoints
    
    Returns:
        Filename of latest checkpoint or None
    """
    ckpts = sorted(glob.glob(os.path.join(CheckPointPath, "*model.ckpt")))
    if len(ckpts) > 0:
        return os.path.basename(ckpts[-1])
    
    pts = sorted(glob.glob(os.path.join(CheckPointPath, "*.pt")))
    if len(pts) > 0:
        return os.path.basename(pts[-1])
    
    return None


# ============================================================================
# PRETTY PRINTING
# ============================================================================
def PrettyPrint(NumEpochs, MiniBatchSize, NumTrainSamples, NumValSamples, LatestFile):
    """
    Print training configuration.
    """
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print(f"Number of Epochs: {NumEpochs}")
    print(f"Mini Batch Size: {MiniBatchSize}")
    print(f"Number of Training Samples: {NumTrainSamples}")
    print(f"Number of Validation Samples: {NumValSamples}")
    if LatestFile is not None:
        print(f"Loading checkpoint: {LatestFile}")
    else:
        print("Starting fresh training (no checkpoint)")
    print("="*60 + "\n")


# ============================================================================
# TRAINING LOOP
# ============================================================================
def TrainOperation(
    TrainCachedSamples,
    ValCachedSamples,
    NumEpochs,
    MiniBatchSize,
    CheckPointPath,
    LogsPath,
    LatestFile,
    Device,
    LR,
    Rho,
    BoundMode,
    MaskThresh,
    AlignCorners
):
    """
    Main training operation.
    
    Args:
        TrainCachedSamples: Cached training samples
        ValCachedSamples: Cached validation samples
        NumEpochs: Number of epochs to train
        MiniBatchSize: Batch size
        CheckPointPath: Path to save checkpoints
        LogsPath: Path to save TensorBoard logs
        LatestFile: Latest checkpoint to resume from
        Device: torch device
        LR: Learning rate
        Rho: Perturbation bound
        BoundMode: Bounding mode for predictions
        MaskThresh: Threshold for valid mask
        AlignCorners: Grid sample alignment
    """
    # Initialize model and optimizer
    model = Homographynet(in_channels=2).to(Device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = PhotometricLoss(mode="charbonnier", eps=1e-6, charbonnier_alpha=0.5)
    
    # TensorBoard writer
    writer = SummaryWriter(LogsPath)
    
    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    
    # Load checkpoint if provided
    if LatestFile is not None:
        ckpt_path = os.path.join(CheckPointPath, LatestFile)
        print(f"Loading checkpoint from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=Device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if "best_val" in ckpt:
            best_val = ckpt["best_val"]
        print(f"Resuming from epoch {start_epoch}")
    
    # Calculate iterations
    train_iters_per_epoch = max(len(TrainCachedSamples) // MiniBatchSize, 1)
    val_iters = max(len(ValCachedSamples) // MiniBatchSize, 1) if len(ValCachedSamples) > 0 else 0
    
    print(f"\nTraining Details:")
    print(f"  Iterations per epoch: {train_iters_per_epoch}")
    print(f"  Validation iterations: {val_iters}")
    print(f"  Device: {Device}")
    print(f"  Learning rate: {LR}")
    print(f"  Bound mode: {BoundMode}")
    print(f"  Mask threshold: {MaskThresh}")
    print(f"  Align corners: {AlignCorners}\n")
    
    # Training loop
    for epoch in range(start_epoch, NumEpochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        
        # Training iterations with progress bar
        pbar = tqdm(range(train_iters_per_epoch), desc=f"Epoch {epoch+1}/{NumEpochs}")
        for it in pbar:
            # Generate batch
            stacked, PA, PB, CA = GenerateBatch(TrainCachedSamples, MiniBatchSize)
            
            # Zero gradients
            optimizer.zero_grad(set_to_none=True)
            
            # Forward pass
            h4pt_hat = model(stacked)
            h4pt_hat = bound_h4pt(h4pt_hat, Rho, BoundMode)
            
            # Convert to homography and warp
            H_hat = tensor_dlt(CA, h4pt_hat)
            PA_warp, valid_mask = apply_warp_with_mask(PA, H_hat, align_corners=AlignCorners)
            
            # Compute loss
            loss = loss_fn(PA_warp, PB, valid_mask)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Track loss
            running_loss += float(loss.item())
            global_step += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
            
            # Log to TensorBoard
            writer.add_scalar("LossEveryIter/train", float(loss.item()), global_step)
        
        # Calculate epoch losses
        train_loss = running_loss / max(train_iters_per_epoch, 1)
        
        # Validation
        if val_iters > 0:
            val_loss = RunValidation(
                model, ValCachedSamples, MiniBatchSize, val_iters, loss_fn,
                Rho, BoundMode, MaskThresh, AlignCorners
            )
        else:
            val_loss = float("inf")
        
        # Log epoch losses
        writer.add_scalar("LossEveryEpoch/train", train_loss, epoch)
        if val_iters > 0:
            writer.add_scalar("LossEveryEpoch/val", val_loss, epoch)
        writer.flush()
        
        dt = time.time() - t0
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1:03d}/{NumEpochs:03d} | "
              f"train_loss: {train_loss:.6f} | "
              f"val_loss: {val_loss:.6f} | "
              f"time: {dt:.1f}s")
        
        # Save checkpoint every epoch
        save_name = os.path.join(CheckPointPath, f"{epoch}model.ckpt")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": train_loss,
                "val_loss": val_loss,
                "best_val": best_val,
            },
            save_name
        )
        
        # Save best model
        if val_loss < best_val:
            best_val = val_loss
            best_name = os.path.join(CheckPointPath, "best.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": train_loss,
                    "val_loss": val_loss,
                    "best_val": best_val,
                },
                best_name
            )
            print(f"  ✓ Saved best.pt (val_loss: {val_loss:.6f})")
        
        print("-" * 60)
    
    writer.close()
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print(f"Best validation loss: {best_val:.6f}")
    print("="*60)


# ============================================================================
# MAIN
# ============================================================================
def main():
    """
    Main function - parses arguments and starts training.
    """
    # Get default paths
    data_dir, train_dir, val_dir, ckpt_dir, logs_dir = get_default_paths()
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Train unsupervised homography estimation network"
    )
    
    # Paths
    parser.add_argument(
        "--BasePath",
        default=str(train_dir),
        help="Path to training data directory"
    )
    parser.add_argument(
        "--CheckPointPath",
        default=str(ckpt_dir),
        help="Path to save checkpoints"
    )
    parser.add_argument(
        "--LogsPath",
        default=str(logs_dir),
        help="Path to save TensorBoard logs"
    )
    
    # Training parameters
    parser.add_argument(
        "--NumEpochs",
        type=int,
        default=50,
        help="Number of epochs to train (default: 50)"
    )
    parser.add_argument(
        "--MiniBatchSize",
        type=int,
        default=64,
        help="Batch size (default: 64)"
    )
    parser.add_argument(
        "--LoadCheckPoint",
        type=int,
        default=0,
        help="Load latest checkpoint? 1=yes, 0=no (default: 0)"
    )
    
    # Optimizer parameters
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    
    # Homography parameters
    parser.add_argument(
        "--rho",
        type=float,
        default=32.0,
        help="Maximum perturbation in pixels (default: 32.0)"
    )
    parser.add_argument(
        "--bound_mode",
        default="none",
        choices=["none", "clamp", "tanh"],
        help="Bounding mode for predictions (default: none)"
    )
    
    # Warping parameters
    parser.add_argument(
        "--mask_thresh",
        type=float,
        default=0.9,
        help="Valid mask threshold (default: 0.9)"
    )
    parser.add_argument(
        "--align_corners",
        action="store_true",
        help="Use align_corners=True in grid_sample"
    )
    
    # Cache parameters
    parser.add_argument(
        "--max_cache",
        type=int,
        default=10000,
        help="Max samples to cache in memory (default: 10000)"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    train_dir = Path(args.BasePath).expanduser().resolve()
    val_dir_path = train_dir.parent / "patch_val"
    if not val_dir_path.exists():
        val_dir_path = train_dir.parent / "patch_test"
    
    # Create directories
    os.makedirs(args.CheckPointPath, exist_ok=True)
    os.makedirs(args.LogsPath, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Discover samples
    print("[INFO] Discovering samples...")
    train_samples = list_samples(train_dir)
    val_samples = list_samples(val_dir_path) if val_dir_path.exists() else []
    
    if len(train_samples) == 0:
        raise RuntimeError(f"No training samples found in: {train_dir}")
    
    print(f"Found {len(train_samples)} training samples")
    print(f"Found {len(val_samples)} validation samples")
    
    # Find latest checkpoint if requested
    latest = FindLatestModel(args.CheckPointPath) if args.LoadCheckPoint == 1 else None
    
    # Pretty print configuration
    PrettyPrint(args.NumEpochs, args.MiniBatchSize, len(train_samples), len(val_samples), latest)
    
    # Pre-load samples into memory
    print("\n[INFO] Loading samples into GPU memory...")
    train_cached = preload_samples(train_samples, device, max_cache=args.max_cache)
    val_cached = preload_samples(
        val_samples, device, max_cache=min(2000, len(val_samples))
    ) if val_samples else []
    
    print(f"\n[INFO] Cached {len(train_cached)} training samples")
    print(f"[INFO] Cached {len(val_cached)} validation samples")
    
    # Start training
    TrainOperation(
        TrainCachedSamples=train_cached,
        ValCachedSamples=val_cached,
        NumEpochs=args.NumEpochs,
        MiniBatchSize=args.MiniBatchSize,
        CheckPointPath=args.CheckPointPath,
        LogsPath=args.LogsPath,
        LatestFile=latest,
        Device=device,
        LR=args.lr,
        Rho=args.rho,
        BoundMode=args.bound_mode,
        MaskThresh=args.mask_thresh,
        AlignCorners=args.align_corners,
    )


if __name__ == "__main__":
    main()