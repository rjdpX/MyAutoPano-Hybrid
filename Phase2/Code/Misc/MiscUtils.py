"""
CMSC733 Spring 2019: Classical and Deep Learning Approaches for
Geometric Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code


Author(s):
Nitin J. Sanket (nitinsan@terpmail.umd.edu)
PhD Candidate in Computer Science,
University of Maryland, College Park
"""

import time
import glob
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch

# Don't generate pyc codes
sys.dont_write_bytecode = True
import time
import glob
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import json
from datetime import datetime
import platform

# Don't generate pyc codes
sys.dont_write_bytecode = True


def tic():
    StartTime = time.time()
    return StartTime


def toc(StartTime):
    return time.time() - StartTime


def remap(x, oMin, oMax, iMin, iMax):
    # Taken from https://stackoverflow.com/questions/929103/convert-a-number-range-to-another-range-maintaining-ratios
    # range check
    if oMin == oMax:
        print("Warning: Zero input range")
        return None

    if iMin == iMax:
        print("Warning: Zero output range")
        return None

    # portion = (x-oldMin)*(newMax-newMin)/(oldMax-oldMin)
    result = np.add(np.divide(np.multiply(x - iMin, oMax - oMin), iMax - iMin), oMin)

    return result


def FindLatestModel(CheckPointPath):
    FileList = glob.glob(
        CheckPointPath + "*.ckpt.index"
    )  # * means all if need specific format then *.csv
    LatestFile = max(FileList, key=os.path.getctime)
    # Strip everything else except needed information
    LatestFile = LatestFile.replace(CheckPointPath, "")
    LatestFile = LatestFile.replace(".ckpt.index", "")
    return LatestFile


def convertToOneHot(vector, n_labels):
    return np.equal.outer(vector, np.arange(n_labels)).astype(np.float)


def save_training_metadata(
    CheckPointPath,
    Mode,
    NumEpochs,
    MiniBatchSize,
    LR,
    Rho,
    BoundMode,
    model,
    NumTrainSamples,
    NumValSamples,
    MaskThresh=None,
    MaxTranslation=16.0,
    AlignCorners=None,
):
    """Save complete training configuration and model architecture."""

    metadata = {
        # Training Configuration
        "training_config": {
            "mode": Mode,
            "num_epochs": NumEpochs,
            "batch_size": MiniBatchSize,
            "learning_rate": LR,
            "rho": Rho,
            "max_translation": MaxTranslation,
            "bound_mode": BoundMode,
            "num_train_samples": NumTrainSamples,
            "num_val_samples": NumValSamples,
        },
        # Model Architecture
        "model_architecture": {
            "model_type": type(model).__name__,
            "input_channels": 2,
            "output_size": 8,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
        },
        # Optimizer Configuration
        "optimizer_config": {
            "type": "AdamW" if Mode == "supervised" else "Adam",
            "weight_decay": 1e-4 if Mode == "supervised" else 0,
            "eps": 1e-8 if Mode == "supervised" else 1e-8,
            "scheduler": "OneCycleLR" if Mode == "supervised" else "None",
        },
        # Loss Function
        "loss_config": {
            "type": (
                "SupervisedL1" if Mode == "supervised" else "PhotometricCharbonnier"
            ),
        },
        # # Data Augmentation (Supervised Only)
        # "augmentation_config": {
        #     "enabled": Mode == "supervised",
        #     "brightness_prob": 0.8 if Mode == "supervised" else 0.0,
        #     "noise_prob": 0.15 if Mode == "supervised" else 0.0,
        #     "blur_prob": 0.2 if Mode == "supervised" else 0.0,
        #     "contrast_prob": 0.15 if Mode == "supervised" else 0.0,
        #     "erasing_prob": 0.1 if Mode == "supervised" else 0.0,
        # },
        # System Information
        "system_info": {
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
            "device": (
                str(torch.cuda.get_device_name(0))
                if torch.cuda.is_available()
                else "CPU"
            ),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }

    # Add unsupervised-specific params
    if Mode == "unsupervised":
        metadata["training_config"]["mask_thresh"] = MaskThresh
        metadata["training_config"]["align_corners"] = AlignCorners

    # Save as JSON
    config_path = os.path.join(CheckPointPath, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(metadata, f, indent=4)

    # Save model architecture as text
    arch_path = os.path.join(CheckPointPath, "model_architecture.txt")
    with open(arch_path, "w") as f:
        f.write(f"Model Architecture - {Mode.upper()} Mode\n")
        f.write("=" * 80 + "\n\n")
        f.write(str(model))
        f.write("\n\n" + "=" * 80 + "\n")
        f.write(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}\n")
        f.write(
            f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n"
        )

    print(f"\n[INFO] Saved training metadata to: {config_path}")
    print(f"[INFO] Saved model architecture to: {arch_path}")
