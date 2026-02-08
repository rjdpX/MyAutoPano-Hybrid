#!/usr/bin/env python3
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2

UNIFIED TRAINING SCRIPT
Supports both Supervised and Unsupervised Learning

Usage:
    # Unsupervised training (photometric loss)
    python Train.py --mode unsupervised --NumEpochs 50

    # Supervised training (L1 loss on H4pt labels)
    python Train.py --mode supervised --NumEpochs 100

Author(s):
Lening Li (lli4@wpi.edu)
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
from Network.Network import (
    Homographynet,
    tensor_dlt,
    apply_warp_with_mask,
    EvaluatePixelError,
    PhotometricLoss,
    SupervisedLoss,
)

from Misc.MiscUtils import save_training_metadata

sys.dont_write_bytecode = True


def get_default_paths(mode="unsupervised"):
    """Get default paths for data, checkpoints, and logs."""
    this = Path(__file__).resolve()

    if "Code" in [p.name for p in this.parents]:
        phase2 = this.parent.parent
    else:
        phase2 = this.parent

    data_dir = phase2 / "Data"
    train_dir = data_dir / "patch_train"
    val_dir = data_dir / "patch_val"
    if not val_dir.exists():
        val_dir = data_dir / "patch_test"

    # Separate checkpoints and logs by mode
    ckpt_dir = phase2 / "Checkpoints" / mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logs_dir = phase2 / "Logs" / mode
    logs_dir.mkdir(parents=True, exist_ok=True)

    return data_dir, train_dir, val_dir, ckpt_dir, logs_dir


def read_gray01_png(path: str) -> np.ndarray:
    """Read PNG as grayscale float32 in [0,1]."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.astype(np.float32) / 255.0


def extract_CA_from_meta(meta_path: str, patch_hw=(128, 128)) -> np.ndarray:
    """Extract CA corners from meta.npz file or create defaults."""
    if not os.path.exists(meta_path):
        H, W = patch_hw
        CA = np.array(
            [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32
        )
        return CA

    try:
        meta = np.load(meta_path, allow_pickle=True)
        keys = list(meta.keys())

        candidate_keys = [
            "CA",
            "Ca",
            "cA",
            "cornersA",
            "CornersA",
            "cornerA",
            "PA_corners",
            "patchA_corners",
            "ptsA",
            "pts_a",
            "corners",
            "src_pts",
        ]

        for k in candidate_keys:
            if k in meta:
                CA = np.array(meta[k], dtype=np.float32).reshape(4, 2)
                return CA

        for k in keys:
            arr = np.array(meta[k])
            if arr.size == 8:
                try:
                    return arr.astype(np.float32).reshape(4, 2)
                except Exception:
                    pass
    except Exception as e:
        print(f"Warning: Error reading {meta_path}: {e}")

    H, W = patch_hw
    CA = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    return CA


def to_torch_chw(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert numpy image to torch float tensor CHW format."""
    x = x.astype(np.float32)
    if x.ndim == 2:
        x = x[None, :, :]
    elif x.ndim == 3:
        x = np.transpose(x, (2, 0, 1))
    else:
        raise ValueError(f"Unexpected image shape: {x.shape}")
    return torch.from_numpy(x).to(device)


def bound_h4pt(h4pt_hat: torch.Tensor, rho: float, mode: str) -> torch.Tensor:
    """Bound h4pt predictions."""
    if mode == "none":
        return h4pt_hat
    if mode == "clamp":
        return torch.clamp(h4pt_hat, -rho, rho)
    if mode == "tanh":
        # return rho * torch.tanh(h4pt_hat)
        return 1.5 * torch.tanh(h4pt_hat / 2.0)
    raise ValueError("bound_mode must be one of: none, clamp, tanh")


def list_samples(patch_dir: Path, require_h4pt_gt=False):
    """Collect all valid samples from a folder."""
    patch_dir = str(patch_dir)
    pa_files = sorted(glob.glob(os.path.join(patch_dir, "*_PA.png")))

    samples = []
    for pa in pa_files:
        base = pa[:-7]  # Remove "_PA.png"
        pb = base + "_PB.png"
        meta = base + "_meta.npz"
        h4pt = base + "_H4Pt.npy"

        # For supervised: require H4Pt ground truth
        if require_h4pt_gt and not os.path.exists(h4pt):
            continue

        if os.path.exists(pb):
            samples.append(
                {
                    "PA_png": pa,
                    "PB_png": pb,
                    "meta_npz": meta if os.path.exists(meta) else None,
                    "H4Pt_npy": h4pt if os.path.exists(h4pt) else None,
                }
            )

    return samples


def preload_samples(samples, device, mode="unsupervised", max_cache=10000):
    """Pre-load samples into GPU memory."""
    print(f"[INFO] Pre-loading up to {max_cache} samples into memory...")
    cached_samples = []

    for i, s in enumerate(samples[:max_cache]):
        if (i + 1) % 1000 == 0:
            print(f"  Loaded {i+1}/{min(len(samples), max_cache)}...")

        try:
            PA = read_gray01_png(s["PA_png"])
            PB = read_gray01_png(s["PB_png"])

            if s["meta_npz"] is not None:
                CA = extract_CA_from_meta(s["meta_npz"], patch_hw=PA.shape)
            else:
                H, W = PA.shape
                CA = np.array(
                    [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32
                )

            # Pre-convert to tensors
            PA_t = to_torch_chw(PA, device)
            PB_t = to_torch_chw(PB, device)
            stacked_t = torch.cat([PA_t, PB_t], dim=0)
            CA_t = torch.from_numpy(CA.astype(np.float32)).to(device)

            cached = {
                "stacked": stacked_t,
                "PA": PA_t,
                "PB": PB_t,
                "CA": CA_t,
            }

            # Load H4Pt ground truth for supervised mode
            if mode == "supervised" and s["H4Pt_npy"] is not None:
                H4Pt_gt = np.load(s["H4Pt_npy"]).astype(np.float32)
                cached["H4Pt_gt"] = torch.from_numpy(H4Pt_gt).to(device)

            cached_samples.append(cached)
        except Exception as e:
            print(f"  Warning: Failed to load {s['PA_png']}: {e}")
            continue

    print(f"[INFO] Successfully loaded {len(cached_samples)} samples")
    return cached_samples


def GenerateBatch(
    cached_samples,
    MiniBatchSize,
    mode="train",
    training_mode="unsupervised",
    rho=32.0,
    max_translation=20.0,
):
    """
    Generate batch from pre-loaded cached samples.

    Args:
        mode: "train" or "val" - controls whether augmentation is applied
        training_mode: "supervised" or "unsupervised" - controls augmentation strategy
    """
    label_scale = rho + max_translation

    batch_samples = random.choices(cached_samples, k=MiniBatchSize)
    stacked_list = [s["stacked"] for s in batch_samples]
    pa_list = [s["PA"] for s in batch_samples]
    pb_list = [s["PB"] for s in batch_samples]
    ca_list = [s["CA"] for s in batch_samples]

    # ============================================================================
    # DATA AUGMENTATION (SUPERVISED MODE ONLY, TRAINING ONLY)
    # ============================================================================
    if mode == "train" and training_mode == "supervised":
        augmented_pa_list = []
        augmented_pb_list = []
        augmented_stacked_list = []

        for pa_tensor, pb_tensor in zip(pa_list, pb_list):
            # Convert to numpy for augmentation
            PA = pa_tensor.squeeze(0).cpu().numpy()  # [H, W], already in [0, 1]
            PB = pb_tensor.squeeze(0).cpu().numpy()

            random_brightness_prob = 0.8  # 20% (was >0.5 = 50%)
            random_noise_prob = 0.85  # 15% (was >0.6 = 40%)
            gaussian_blur_prob = 0.8  # 20% (was >0.5 = 50%)
            random_contrast_prob = 0.85  # 15% (was >0.6 = 40%)
            random_erasing_prob = 0.9  # 10% (was >0.5 = 50%) ← CRITICAL

            # Brightness (BOTH patches - maintains correspondence)
            if random.random() > random_brightness_prob:
                bf = random.uniform(0.85, 1.15)  # Milder: ±15% vs ±30%
                PA = np.clip(PA * bf, 0, 1).astype(np.float32)
                PB = np.clip(PB * bf, 0, 1).astype(np.float32)

            # Noise (independent - tests robustness)
            if random.random() > random_noise_prob:
                noise_std = (
                    random.randint(1, 4) / 255.0
                )  # Milder: 1-4 vs 1-8 (Scale to [0, 1] range)
                noise_a = np.random.normal(0, noise_std, PA.shape)
                noise_b = np.random.normal(0, noise_std, PB.shape)
                # PA = np.clip(PA.astype(np.int16) + noise_a, 0, 1).astype(np.float32)
                # PB = np.clip(PB.astype(np.int16) + noise_b, 0, 1).astype(np.float32)
                PA = np.clip(PA + noise_a, 0, 1).astype(np.float32)
                PB = np.clip(PB + noise_b, 0, 1).astype(np.float32)

            # Gaussian Blur (BOTH - same degradation)
            if random.random() > gaussian_blur_prob:
                kernel_size = 3  # Fixed mild blur (vs random 3/5)
                PA = cv2.GaussianBlur(PA, (kernel_size, kernel_size), 0)
                PB = cv2.GaussianBlur(PB, (kernel_size, kernel_size), 0)

            # Contrast (BOTH - maintains relative intensities)
            if random.random() > random_contrast_prob:
                alpha = random.uniform(0.9, 1.1)  # Milder: ±10% vs ±20%
                PA = np.clip(alpha * PA, 0, 1).astype(np.float32)
                PB = np.clip(alpha * PB, 0, 1).astype(np.float32)

            # Erasing (PB only - hardest augmentation)
            if random.random() > random_erasing_prob:
                erase_size = random.randint(15, 25)  # Smaller: 15-25 vs 20-40
                H, W = PB.shape
                if H > erase_size and W > erase_size:  # Safety check
                    y = random.randint(0, H - erase_size)
                    x = random.randint(0, W - erase_size)
                    PB[y : y + erase_size, x : x + erase_size] = random.random()

            # Convert back to tensors
            PA_aug = torch.from_numpy(PA).unsqueeze(0).to(pa_tensor.device)
            PB_aug = torch.from_numpy(PB).unsqueeze(0).to(pb_tensor.device)
            stacked_aug = torch.cat([PA_aug, PB_aug], dim=0)

            augmented_pa_list.append(PA_aug)
            augmented_pb_list.append(PB_aug)
            augmented_stacked_list.append(stacked_aug)

        # Replace with augmented versions
        stacked_list = augmented_stacked_list
        pa_list = augmented_pa_list
        pb_list = augmented_pb_list

    stacked_batch = torch.stack(stacked_list, dim=0)
    PA_batch = torch.stack(pa_list, dim=0)
    PB_batch = torch.stack(pb_list, dim=0)
    CA_batch = torch.stack(ca_list, dim=0)

    # For supervised mode - scale labels by rho
    if "H4Pt_gt" in batch_samples[0]:
        if training_mode == "supervised":
            # Scale by rho for supervised training
            h4pt_gt_list = [s["H4Pt_gt"] / label_scale for s in batch_samples]
            # h4pt_gt_list = [s["H4Pt_gt"] / rho for s in batch_samples]
            # h4pt_gt_list = [s["H4Pt_gt"] for s in batch_samples]
        else:
            # No scaling for unsupervised (shouldn't happen, but safe default)
            h4pt_gt_list = [s["H4Pt_gt"] for s in batch_samples]

        H4Pt_gt_batch = torch.stack(h4pt_gt_list, dim=0)
        return stacked_batch, PA_batch, PB_batch, CA_batch, H4Pt_gt_batch

    return stacked_batch, PA_batch, PB_batch, CA_batch


# ============================================================================
# VALIDATION
# ============================================================================
@torch.no_grad()
def RunValidation(
    model,
    cached_samples,
    MiniBatchSize,
    NumIterations,
    loss_fn,
    mode,
    rho,
    bound_mode,
    mask_thresh,
    max_translation,
    align_corners,
):
    """Run validation loop - returns different metrics based on mode."""
    model.eval()
    total_loss = 0.0
    pixel_errors = []  # Only used for supervised mode
    num_batches = 0
    # label_scale = rho + max_translation

    for _ in range(NumIterations):
        batch_data = GenerateBatch(
            cached_samples,
            MiniBatchSize,
            mode="val",  # No augmentation
            training_mode=mode,  # Pass supervised/unsupervised
            rho=rho,
            max_translation=max_translation,
        )

        if mode == "supervised":
            stacked, PA, PB, CA, H4Pt_gt = batch_data
            h4pt_hat = model(stacked)
            # h4pt_hat = bound_h4pt(h4pt_hat, 1.0, bound_mode)
            # h4pt_hat = bound_h4pt(h4pt_hat, rho, bound_mode)
            loss = loss_fn(h4pt_hat, H4Pt_gt)

            # Compute pixel error for supervised mode
            pixel_err = EvaluatePixelError(h4pt_hat, H4Pt_gt, rho + max_translation)
            pixel_errors.append(pixel_err)

        else:  # unsupervised
            stacked, PA, PB, CA = batch_data
            h4pt_hat = model(stacked)
            h4pt_hat = bound_h4pt(h4pt_hat, rho, bound_mode)

            H_hat = tensor_dlt(CA, h4pt_hat)
            PA_warp, valid_mask = apply_warp_with_mask(
                PA, H_hat, align_corners=align_corners
            )
            loss = loss_fn(PA_warp, PB, valid_mask)

        total_loss += float(loss.item())
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_pixel_error = np.mean(pixel_errors) if pixel_errors else None

    return avg_loss, avg_pixel_error


def FindLatestModel(CheckPointPath):
    """Find the latest checkpoint file."""
    ckpts = sorted(glob.glob(os.path.join(CheckPointPath, "*model.ckpt")))
    if len(ckpts) > 0:
        return os.path.basename(ckpts[-1])

    pts = sorted(glob.glob(os.path.join(CheckPointPath, "*.pt")))
    if len(pts) > 0:
        return os.path.basename(pts[-1])

    return None


def PrettyPrint(
    mode, NumEpochs, MiniBatchSize, NumTrainSamples, NumValSamples, LatestFile
):
    """Print training configuration."""
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Mode: {mode.upper()}")
    print(f"Number of Epochs: {NumEpochs}")
    print(f"Mini Batch Size: {MiniBatchSize}")
    print(f"Number of Training Samples: {NumTrainSamples}")
    print(f"Number of Validation Samples: {NumValSamples}")
    if LatestFile is not None:
        print(f"Loading checkpoint: {LatestFile}")
    else:
        print("Starting fresh training")
    print("=" * 60 + "\n")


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
    MaxTranslation,
    AlignCorners,
    Mode,
):
    """Main training operation - supports both supervised and unsupervised."""

    # model = Homographynet(in_channels=2).to(Device)
    model = Homographynet(InputSize=128, OutputSize=8).to(Device)

    # ============================================================================
    # OPTIMIZER & SCHEDULER (MODE-DEPENDENT)
    # ============================================================================
    if Mode == "supervised":

        # Supervised: Use AdamW with weight decay + OneCycleLR
        # optimizer = torch.optim.AdamW(
        #     model.parameters(), lr=LR, weight_decay=1e-4, eps=1e-8
        # )

        optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4, eps=1e-8)

        # OneCycleLR for dynamic learning rate
        NumStepsPerEpoch = max(len(TrainCachedSamples) // MiniBatchSize, 1)
        total_steps = NumEpochs * NumStepsPerEpoch

        ## Experiments -----------------------------------
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer,
        #     max_lr=LR,
        #     total_steps=total_steps,
        #     pct_start=0.3,
        #     anneal_strategy="cos",
        #     div_factor=25,
        #     final_div_factor=1e4,
        # )

        # scheduler = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer,
        #     max_lr=3e-4,  # 1e-3
        #     total_steps=total_steps,
        #     pct_start=0.3,
        #     anneal_strategy="cos",
        #     div_factor=10,  # Initial LR will be 1e-4
        #     final_div_factor=100,  # Final LR will be 1e-5
        # )

        # scheduler = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer,
        #     max_lr=1e-3,
        #     total_steps=total_steps,
        #     pct_start=0.2,  # Peak earlier (20% instead of 30%)
        #     anneal_strategy="cos",
        #     div_factor=25,  # Start at 4e-5
        #     final_div_factor=1e4,  # End at 1e-7 (allows fine-tuning)
        # )

        # scheduler = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer,
        #     max_lr=8e-4,
        #     total_steps=total_steps,
        #     pct_start=0.25,
        #     anneal_strategy="cos",
        #     div_factor=20,  # start ~4e-5
        #     final_div_factor=5e3,  # end ~1.6e-7
        # )

        ##########################################
        ### Dynamic Learning Rate (OneCycleLR) ###
        ##########################################

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=1e-3,  # ↓ From 5e-3 (too high for homography)
            total_steps=total_steps,
            pct_start=0.3,  # ↑ Slightly longer warmup
            anneal_strategy="cos",
            div_factor=25,  # Smoother decay
            final_div_factor=1e4,
        )

        # # Using OneCycleLR for dynamic learning rate
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(
        #     Optimizer,
        #     max_lr=5e-3,
        #     total_steps=total_steps,
        #     pct_start=0.25,
        #     anneal_strategy="cos",
        #     div_factor=20,
        #     final_div_factor=1e4,
        # )

        ##########################################

        use_scheduler = True
        print("Using AdamW optimizer with OneCycleLR scheduler")

    else:
        # Unsupervised: Use standard Adam (as before)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        scheduler = None
        use_scheduler = False
        print("Using Adam optimizer (no scheduler)")
    # ============================================================================

    # Choose loss function based on mode
    if Mode == "supervised":
        # loss_fn = SupervisedLoss(mode="winged")
        loss_fn = SupervisedLoss(mode="mse")
        print("Using MSE loss on H4pt")
    else:
        loss_fn = PhotometricLoss(mode="charbonnier", eps=1e-6, charbonnier_alpha=0.5)
        print("Using Unsupervised Photometric Loss")

    writer = SummaryWriter(LogsPath)

    # 2. Create a dummy input (BatchSize, Channels, Height, Width)
    # For HomographyNet, this is (Batch, 2, 128, 128)
    dummy_input = torch.randn(1, 2, 128, 128).to(Device)

    # 3. Add the graph to TensorBoard
    writer.add_graph(model, dummy_input)
    writer.flush()

    start_epoch = 0
    global_step = 0
    best_val = float("inf")

    if LatestFile is None:  # Only save on fresh training
        save_training_metadata(
            CheckPointPath=CheckPointPath,
            Mode=Mode,
            NumEpochs=NumEpochs,
            MiniBatchSize=MiniBatchSize,
            LR=LR,
            Rho=Rho,
            BoundMode=BoundMode,
            model=model,
            NumTrainSamples=len(TrainCachedSamples),
            NumValSamples=len(ValCachedSamples),
            MaskThresh=MaskThresh,
            MaxTranslation=MaxTranslation,
            AlignCorners=AlignCorners,
        )

    # Load checkpoint if provided
    else:
        ckpt_path = os.path.join(CheckPointPath, LatestFile)
        print(f"Loading checkpoint from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=Device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        # Load scheduler only if it exists and we're using one
        if use_scheduler and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if "best_val" in ckpt:
            best_val = ckpt["best_val"]
        print(f"Resuming from epoch {start_epoch}")

    # Calculate iterations
    train_iters_per_epoch = max(len(TrainCachedSamples) // MiniBatchSize, 1)
    val_iters = (
        max(len(ValCachedSamples) // MiniBatchSize, 1)
        if len(ValCachedSamples) > 0
        else 0
    )

    print(f"\nTraining Details:")
    print(f"  Mode: {Mode}")
    print(f"  Iterations per epoch: {train_iters_per_epoch}")
    print(f"  Validation iterations: {val_iters}")
    print(f"  Device: {Device}")
    print(f"  Learning rate: {LR}")
    print(f"  Scheduler: {'OneCycleLR' if use_scheduler else 'None'}")
    print(f"  Bound mode: {BoundMode}")
    if Mode == "unsupervised":
        print(f"  Mask threshold: {MaskThresh}")
        print(f"  Align corners: {AlignCorners}")
    print()
    # Training loop
    for epoch in range(start_epoch, NumEpochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        # Training iterations with progress bar
        pbar = tqdm(range(train_iters_per_epoch), desc=f"Epoch {epoch+1}/{NumEpochs}")
        for it in pbar:
            # Generate batch with mode-aware augmentation
            batch_data = GenerateBatch(
                TrainCachedSamples,
                MiniBatchSize,
                mode="train",
                training_mode=Mode,  # Pass supervised/unsupervised
                rho=Rho,
                max_translation=MaxTranslation,
            )

            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            if Mode == "supervised":
                stacked, PA, PB, CA, H4Pt_gt = batch_data
                h4pt_hat = model(stacked)
                # h4pt_hat = bound_h4pt(h4pt_hat, Rho, BoundMode)
                loss = loss_fn(h4pt_hat, H4Pt_gt)
                # print(f"Loss: {loss}")

            else:  # unsupervised
                stacked, PA, PB, CA = batch_data
                h4pt_hat = model(stacked)
                h4pt_hat = bound_h4pt(h4pt_hat, Rho, BoundMode)

                H_hat = tensor_dlt(CA, h4pt_hat)
                PA_warp, valid_mask = apply_warp_with_mask(
                    PA, H_hat, align_corners=AlignCorners
                )
                loss = loss_fn(PA_warp, PB, valid_mask)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Step scheduler only if using one
            if use_scheduler:
                scheduler.step()

            running_loss += float(loss.item())
            global_step += 1

            pbar.set_postfix({"loss": f"{loss.item():.6f}"})
            writer.add_scalar("LossEveryIter/train", float(loss.item()), global_step)

        print("Pred mean/std:", h4pt_hat.mean().item(), h4pt_hat.std().item())

        # Calculate epoch losses
        train_loss = running_loss / max(train_iters_per_epoch, 1)

        # Validation
        if val_iters > 0:
            val_loss, val_pixel_error = RunValidation(
                model,
                ValCachedSamples,
                MiniBatchSize,
                val_iters,
                loss_fn,
                Mode,
                Rho,
                BoundMode,
                MaskThresh,
                MaxTranslation,
                AlignCorners,
            )
        else:
            val_loss = float("inf")
            val_pixel_error = None

        # Log epoch losses
        writer.add_scalar("LossEveryEpoch/train", train_loss, epoch)
        if val_iters > 0:
            writer.add_scalar("LossEveryEpoch/val", val_loss, epoch)

            # Log pixel error only for supervised mode
            if Mode == "supervised" and val_pixel_error is not None:
                writer.add_scalar("Metrics/Mean_Pixel_Error", val_pixel_error, epoch)

        # Log learning rate only if using scheduler
        if use_scheduler:
            writer.add_scalar("LearningRate", scheduler.get_last_lr()[0], epoch)

        writer.flush()

        dt = time.time() - t0

        # Print epoch summary (conditional pixel error)
        if Mode == "supervised" and val_pixel_error is not None:
            lr_str = f" | lr: {scheduler.get_last_lr()[0]:.2e}" if use_scheduler else ""
            print(
                f"\nEpoch {epoch+1:03d}/{NumEpochs:03d} | "
                f"train_loss: {train_loss:.6f} | "
                f"val_loss: {val_loss:.6f} | "
                f"pixel_error: {val_pixel_error:.4f}px{lr_str} | "
                f"time: {dt:.1f}s"
            )
        else:
            print(
                f"\nEpoch {epoch+1:03d}/{NumEpochs:03d} | "
                f"train_loss: {train_loss:.6f} | "
                f"val_loss: {val_loss:.6f} | "
                f"time: {dt:.1f}s"
            )

        # Save checkpoint every epoch
        save_name = os.path.join(CheckPointPath, f"{epoch}model.ckpt")

        save_dict = {
            "epoch": epoch,
            "mode": Mode,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": train_loss,
            "val_loss": val_loss,
            "best_val": best_val,
            "rho": Rho,
        }

        # Add scheduler state only if using one
        if use_scheduler:
            save_dict["scheduler_state_dict"] = scheduler.state_dict()

        # Add pixel error only for supervised mode
        if Mode == "supervised" and val_pixel_error is not None:
            save_dict["pixel_error"] = val_pixel_error

        torch.save(save_dict, save_name)

        # Save best model
        if val_loss < best_val:
            best_val = val_loss
            best_name = os.path.join(CheckPointPath, "best.pt")
            torch.save(save_dict, best_name)

            if Mode == "supervised" and val_pixel_error is not None:
                print(
                    f"Saved best.pt (val_loss: {val_loss:.6f}, pixel_error: {val_pixel_error:.4f}px)"
                )
            else:
                print(f"Saved best.pt (val_loss: {val_loss:.6f})")

        print("-" * 60)

    writer.close()
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print(f"Best validation loss: {best_val:.6f}")
    print("=" * 60)


# ============================================================================
# MAIN
# ============================================================================
def main():
    """Main function - parses arguments and starts training."""
    parser = argparse.ArgumentParser(
        description="Train homography estimation network (supervised or unsupervised)"
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        default="unsupervised",
        choices=["supervised", "unsupervised"],
        help="Training mode: supervised (L1 on H4pt) or unsupervised (photometric)",
    )

    # Paths
    parser.add_argument("--BasePath", default=None, help="Path to training data")
    parser.add_argument(
        "--CheckPointPath", default=None, help="Path to save checkpoints"
    )
    parser.add_argument(
        "--LogsPath", default=None, help="Path to save TensorBoard logs"
    )

    # Training parameters
    parser.add_argument("--NumEpochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--MiniBatchSize", type=int, default=64, help="Batch size")
    parser.add_argument(
        "--LoadCheckPoint", type=int, default=0, help="Load latest checkpoint? 1=yes"
    )

    # Optimizer parameters
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")

    # Homography parameters
    parser.add_argument("--rho", type=float, default=32.0, help="Max perturbation")
    parser.add_argument(
        "--bound_mode", default="none", choices=["none", "clamp", "tanh"]
    )
    parser.add_argument("--max_translation", type=float, default=16.0)

    # Warping parameters (unsupervised only)
    parser.add_argument("--mask_thresh", type=float, default=0.9)
    parser.add_argument("--align_corners", action="store_true")

    # Cache parameters
    parser.add_argument("--max_cache", type=int, default=10000)

    args = parser.parse_args()

    # Get default paths based on mode
    data_dir, train_dir, val_dir, ckpt_dir, logs_dir = get_default_paths(args.mode)

    # Override with user-provided paths
    if args.BasePath:
        train_dir = Path(args.BasePath).expanduser().resolve()
    if args.CheckPointPath:
        ckpt_dir = Path(args.CheckPointPath).expanduser().resolve()
    if args.LogsPath:
        logs_dir = Path(args.LogsPath).expanduser().resolve()

    # Create directories
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Discover samples
    print(f"[INFO] Discovering samples for {args.mode} mode...")
    require_h4pt = args.mode == "supervised"
    train_samples = list_samples(train_dir, require_h4pt_gt=require_h4pt)

    val_dir_path = train_dir.parent / "patch_val"
    if not val_dir_path.exists():
        val_dir_path = train_dir.parent / "patch_test"

    val_samples = (
        list_samples(val_dir_path, require_h4pt_gt=require_h4pt)
        if val_dir_path.exists()
        else []
    )

    if len(train_samples) == 0:
        raise RuntimeError(f"No training samples found in: {train_dir}")

    print(f"Found {len(train_samples)} training samples")
    print(f"Found {len(val_samples)} validation samples")

    # Find latest checkpoint
    latest = FindLatestModel(str(ckpt_dir)) if args.LoadCheckPoint == 1 else None

    # Pretty print
    PrettyPrint(
        args.mode,
        args.NumEpochs,
        args.MiniBatchSize,
        len(train_samples),
        len(val_samples),
        latest,
    )

    # Pre-load samples
    print("\n[INFO] Loading samples into GPU memory...")
    train_cached = preload_samples(
        train_samples, device, mode=args.mode, max_cache=args.max_cache
    )
    val_cached = (
        preload_samples(
            val_samples, device, mode=args.mode, max_cache=min(2000, len(val_samples))
        )
        if val_samples
        else []
    )

    print(f"\n[INFO] Cached {len(train_cached)} training samples")
    print(f"[INFO] Cached {len(val_cached)} validation samples")

    # Start training
    TrainOperation(
        TrainCachedSamples=train_cached,
        ValCachedSamples=val_cached,
        NumEpochs=args.NumEpochs,
        MiniBatchSize=args.MiniBatchSize,
        CheckPointPath=str(ckpt_dir),
        LogsPath=str(logs_dir),
        LatestFile=latest,
        Device=device,
        LR=args.lr,
        Rho=args.rho,
        BoundMode=args.bound_mode,
        MaskThresh=args.mask_thresh,
        MaxTranslation=args.max_translation,
        AlignCorners=args.align_corners,
        Mode=args.mode,
    )


if __name__ == "__main__":
    main()


# python Train.py \
#     --mode supervised \
#     --NumEpochs 50 \
#     --MiniBatchSize 128 \
#     --lr 1e-4 \
#     --rho 32.0 \
#     --bound_mode none \
#     --max_cache 10000

# python Train.py \
#     --mode supervised \
#     --NumEpochs 50 \
#     --MiniBatchSize 128 \
#     --rho 32.0 \
#     --bound_mode none \
#     --max_cache 10000
