#!/usr/bin/env python3
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Wrapper

Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""

import argparse
import glob
import re
import gc
import time
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt

# Import from Network module
from Network.Network import Homographynet, tensor_dlt

# 1. IMAGE LOADING

def read_images(image_path: str, max_dimension: Optional[int] = None) -> List[np.ndarray]:
    """
    Read all images from the given path with optional downsampling.
    
    Args:
        image_path: Path to folder containing images or pattern
        max_dimension: If set, resize images so max(width, height) <= this value
    
    Returns:
        List of images in BGR format
    """
    if Path(image_path).is_dir():
        pattern = str(Path(image_path) / "*.jpg")
        img_files = glob.glob(pattern)
        if len(img_files) == 0:
            pattern = str(Path(image_path) / "*.png")
            img_files = glob.glob(pattern)
    else:
        img_files = glob.glob(image_path)
    
    if len(img_files) == 0:
        raise FileNotFoundError(f"No images found in: {image_path}")
    
    # Natural (numeric) sorting
    def natural_sort_key(s):
        """Extract numbers from filename for proper numeric sorting"""
        return [int(text) if text.isdigit() else text.lower() 
                for text in re.split('([0-9]+)', s)]
    
    img_files = sorted(img_files, key=natural_sort_key)
    
    images = []
    print(f"\nLoading {len(img_files)} images...")
    
    for i, img_file in enumerate(img_files):
        img = cv2.imread(img_file)
        if img is None:
            print(f"Warning: Could not read {img_file}")
            continue
    
        if max_dimension is not None:
            h, w = img.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                print(f"  [{i+1:2d}] {Path(img_file).name}: {(h,w)} → {img.shape} (downsampled)")
            else:
                print(f"  [{i+1:2d}] {Path(img_file).name}: {img.shape}")
        else:
            print(f"  [{i+1:2d}] {Path(img_file).name}: {img.shape}")
        
        images.append(img)
    
    return images

# 2. SHI-TOMASI CORNER DETECTION 

def detect_shi_tomasi_corners(image: np.ndarray, max_corners: int = 1000, 
                               quality_level: float = 0.01, min_distance: int = 10) -> np.ndarray:
    """Detect Shi-Tomasi corners using cv2.goodFeaturesToTrack."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        blockSize=7
    )
    
    if corners is None:
        return np.array([])
    
    # Reshape from (N, 1, 2) to (N, 2)
    corners = corners.reshape(-1, 2)
    return corners

# 3. FEATURE DESCRIPTORS 

def compute_descriptors(image: np.ndarray, keypoints: np.ndarray, 
                        patch_size: int = 40, output_size: int = 8) -> Tuple[List, np.ndarray]:
    """
    Compute custom patch-based descriptors around detected keypoints.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    half_patch = patch_size // 2
    
    # Add padding to handle features near boundaries
    padded = cv2.copyMakeBorder(
        gray, 
        half_patch, half_patch, half_patch, half_patch, 
        cv2.BORDER_REFLECT
    )
    
    descriptors = []
    valid_keypoints = []
    
    for pt in keypoints:
        x, y = int(pt[0]), int(pt[1])
        
        # Offset coordinates for padding
        x_pad, y_pad = x + half_patch, y + half_patch
        
        patch = padded[
            y_pad - half_patch : y_pad + half_patch + 1,
            x_pad - half_patch : x_pad + half_patch + 1
        ]
        
        # Apply Gaussian blur 
        blurred_patch = cv2.GaussianBlur(patch, (5, 5), 0)
        
        subsampled = cv2.resize(
            blurred_patch, 
            (output_size, output_size), 
            interpolation=cv2.INTER_LINEAR
        )
        
        feature_vec = subsampled.reshape(-1)
        
        mean = np.mean(feature_vec)
        std = np.std(feature_vec)
        feature_vec = (feature_vec - mean) / (std + 1e-7)
        
        descriptors.append(feature_vec)
        valid_keypoints.append(pt)
    
    descriptors = np.array(descriptors, dtype=np.float32)
    
    cv_keypoints = [
        cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=20) 
        for pt in valid_keypoints
    ]
    
    return cv_keypoints, descriptors

# 4. FEATURE MATCHING

def match_features(desc1: np.ndarray, desc2: np.ndarray, 
                   ratio_thresh: float = 0.75) -> List[Tuple[int, int, float]]:
    """
    Match features using custom SSD-based matching with Lowe's ratio test.
    
    PRESERVED: Original custom SSD matching implementation
    """
    # Flatten descriptors to ensure they are 2D arrays
    desc1 = desc1.reshape(desc1.shape[0], -1).astype(np.float32)
    desc2 = desc2.reshape(desc2.shape[0], -1).astype(np.float32)
    
    matches = []
    
    # For each descriptor in image 1, find best and second-best match in image 2
    for i in range(len(desc1)):
        # Compute Sum of Squared Differences (SSD) to all descriptors in desc2
        diff = desc1[i] - desc2
        ssd = np.sum(diff**2, axis=1)
        
        # Find two best matches (lowest SSD)
        sorted_indices = np.argsort(ssd)
        
        if len(sorted_indices) < 2:
            continue
        
        best_idx = sorted_indices[0]
        second_best_idx = sorted_indices[1]
        
        best_ssd = ssd[best_idx]
        second_best_ssd = ssd[second_best_idx]
        
        # Apply Lowe's ratio test
        # Accept match only if best SSD is significantly lower than second best
        # Rejects ambiguous matches in repetitive patterns
        if best_ssd < ratio_thresh * second_best_ssd:
            matches.append((i, best_idx, float(best_ssd)))
    
    return matches


def get_matched_points(kp1: List, kp2: List, matches: List[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract matched point coordinates from keypoints and matches."""
    pts1 = np.float32([kp1[m[0]].pt for m in matches])
    pts2 = np.float32([kp2[m[1]].pt for m in matches])
    return pts1, pts2

# 5. DEEP LEARNING HOMOGRAPHY ESTIMATION 

class HomographyEstimator:
    """
    Homography estimator using deep learning model.
    """
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """
        Initialize the estimator.
        
        Args:
            model_path: Path to best.pt checkpoint
            device: "cuda" or "cpu"
        """
        #self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        if device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        #self.model = Homographynet(in_channels=2).to(self.device)
        self.model = Homographynet(InputSize=128, OutputSize=8).to(self.device)

        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # if "model_state_dict" in checkpoint:
        #     self.model.load_state_dict(checkpoint["model_state_dict"])
        # else:
        #     self.model.load_state_dict(checkpoint)
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        state = checkpoint["model_state_dict"] if (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint) else checkpoint

        # strip "model." prefix if present
        state = {k.replace("model.", ""): v for k, v in state.items()}

        # drop STN keys if your current forward ignores them / shapes differ
        drop_prefixes = ("localization.", "fc_loc.")
        state = {k: v for k, v in state.items() if not k.startswith(drop_prefixes)}

        missing, unexpected = self.model.load_state_dict(state, strict=False)
        print(f"[INFO] Loaded weights strict=False | missing={len(missing)} unexpected={len(unexpected)}")

        self.model.eval()
        
        print(f"Loaded model from {model_path}")
        print(f"Using device: {self.device}")
    
    def estimate_homography(self, img1: np.ndarray, img2: np.ndarray, 
                           pts1: np.ndarray, pts2: np.ndarray,
                           patch_size: int = 128, num_samples: int = 10) -> np.ndarray:
        """
        Estimate homography using the deep learning model.
        Uses multiple patch pairs and averages the predictions.
        Args:
            img1: First image (BGR)
            img2: Second image (BGR)
            pts1: Matched points in image 1 (Nx2)
            pts2: Matched points in image 2 (Nx2)
            patch_size: Size of patches to extract
            num_samples: Number of matches to sample for averaging
        
        Returns:
            H: 3x3 homography matrix (maps img2 -> img1)
        """
        # Sample multiple matches and average their homography predictions
        num_samples = min(num_samples, len(pts1))
        
        # Randomly sample match indices
        if len(pts1) > num_samples:
            indices = np.random.choice(len(pts1), size=num_samples, replace=False)
        else:
            indices = np.arange(len(pts1))
        
        valid_homographies = []
        
        for idx in indices:
            pt1 = pts1[idx]
            pt2 = pts2[idx]
            
            # Extract patches around the matched points
            PA = self._extract_patch(img1, pt1, patch_size)
            PB = self._extract_patch(img2, pt2, patch_size)
            
            if PA is None or PB is None:
                continue
            
            # Predict homography
            H = self._predict_homography_from_patches(PA, PB, pt1, pt2, patch_size)
            
            if H is not None:
                valid_homographies.append(H)
        
        if len(valid_homographies) == 0:
            print("  Warning: Could not estimate homography, using identity")
            return np.eye(3, dtype=np.float32)
        
        # Average the homographies (simple element-wise mean)
        H_avg = np.mean(valid_homographies, axis=0)
        
        # Normalize so that H[2,2] = 1
        H_avg = H_avg / H_avg[2, 2]
        
        print(f"  Homography estimated from {len(valid_homographies)}/{num_samples} valid patches")
        return H_avg.astype(np.float32)
    
    def _extract_patch(self, img: np.ndarray, center: np.ndarray, size: int) -> Optional[np.ndarray]:
        """Extract a patch centered at the given point."""
        x, y = int(center[0]), int(center[1])
        half_size = size // 2
        
        x1 = x - half_size
        y1 = y - half_size
        x2 = x1 + size
        y2 = y1 + size
        
        # Check bounds
        if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
            return None
        
        patch = img[y1:y2, x1:x2]
        
        # Convert to grayscale
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        
        return patch
    
    def _predict_homography_from_patches(self, PA: np.ndarray, PB: np.ndarray,
                                         pt1: np.ndarray, pt2: np.ndarray,
                                         patch_size: int) -> Optional[np.ndarray]:
        """Predict homography from patch pair using deep learning model."""
        with torch.no_grad():
            # Normalize patches
            PA_norm = PA.astype(np.float32) / 255.0
            PB_norm = PB.astype(np.float32) / 255.0
            
            # Stack patches
            stacked = np.stack([PA_norm, PB_norm], axis=0)  # (2, H, W)
            stacked_t = torch.from_numpy(stacked).unsqueeze(0).to(self.device)  # (1, 2, H, W)
            
            # Predict H4pt
            h4pt = self.model(stacked_t)  # (1, 8)
            
            # Define corner coordinates in patch coordinate system
            CA = torch.tensor([
                [0, 0],
                [patch_size - 1, 0],
                [patch_size - 1, patch_size - 1],
                [0, patch_size - 1]
            ], dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, 4, 2)
            
            # Compute homography using TensorDLT
            H_patch = tensor_dlt(CA, h4pt)  # (1, 3, 3)
            H_patch = H_patch[0].cpu().numpy()  # (3, 3)
            
            half_size = patch_size // 2
            
            # Translation matrices
            T1 = np.array([
                [1, 0, pt1[0] - half_size],
                [0, 1, pt1[1] - half_size],
                [0, 0, 1]
            ], dtype=np.float32)
            
            T2_inv = np.array([
                [1, 0, -(pt2[0] - half_size)],
                [0, 1, -(pt2[1] - half_size)],
                [0, 0, 1]
            ], dtype=np.float32)
            
            # H_image = T2_inv @ H_patch @ T1
            H_image = T2_inv @ H_patch @ T1
            
            return H_image

# 6. FEATURE PRECOMPUTATION 

def precompute_all_features(images: List[np.ndarray], matcher_params: Dict) -> Tuple[List, List, List]:
    """
    Precompute corners, keypoints, and descriptors for all images.
    Args:
        images: List of input images
        matcher_params: Dictionary with 'max_corners' parameter
    
    Returns:
        corners_list: List of corner arrays for each image
        keypoints_list: List of keypoint lists for each image  
        descriptors_list: List of descriptor arrays for each image
    """
    print("\n" + "="*80)
    print("Precomputing features for all images (major optimization)...")
    print("="*80)
    
    corners_list = []
    keypoints_list = []
    descriptors_list = []
    
    start_time = time.time()
    
    for i, img in enumerate(images):
        corners = detect_shi_tomasi_corners(img, max_corners=matcher_params['max_corners'])
        kp, desc = compute_descriptors(img, corners)
        
        corners_list.append(corners)
        keypoints_list.append(kp)
        descriptors_list.append(desc)
        
        print(f"  Image {i:2d}: {len(corners):4d} corners, {len(kp):4d} keypoints")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Feature computation took {elapsed:.1f}s ({elapsed/len(images):.2f}s per image)")
    print("="*80)
    
    return corners_list, keypoints_list, descriptors_list

# 7. ORDER ESTIMATION 

def estimate_panorama_order(images: List[np.ndarray], 
                           keypoints_list: List, 
                           descriptors_list: List,
                           matcher_params: Dict) -> List[int]:
    """
    Estimate optimal stitching order via all-pairs matching.
    Args:
        images: List of input images
        keypoints_list: Precomputed keypoints for each image
        descriptors_list: Precomputed descriptors for each image
        matcher_params: Dictionary with 'ratio_thresh' parameter
    
    Returns:
        order: List of image indices in stitching order
    """
    n = len(images)
    match_counts = np.zeros((n, n), dtype=int)
    
    print("\n" + "="*80)
    print("Computing pairwise matches for order estimation...")
    print("="*80)
    
    start_time = time.time()
    total_pairs = n * (n - 1) // 2
    processed = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            desc_i = descriptors_list[i]
            desc_j = descriptors_list[j]
            
            # Match (SSD-based matching - original implementation)
            matches = match_features(desc_i, desc_j, ratio_thresh=matcher_params['ratio_thresh'])
            
            match_counts[i, j] = len(matches)
            match_counts[j, i] = len(matches)
            
            processed += 1
            if processed % 10 == 0 or processed == total_pairs:
                elapsed = time.time() - start_time
                avg_time = elapsed / processed
                remaining = (total_pairs - processed) * avg_time
                print(f"  [{processed:3d}/{total_pairs}] Image {i:2d} ↔ Image {j:2d}: {len(matches):4d} matches "
                      f"(est. {remaining:.1f}s remaining)")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Pairwise matching took {elapsed:.1f}s")
    
    # Find stitching order - start with image that has most total matches
    total_matches = match_counts.sum(axis=1)
    current = np.argmax(total_matches)
    order = [current]
    used = {current}
    
    print(f"\nDetermining stitching order...")
    print(f"  Starting with image {current} (most total matches: {total_matches[current]})")
    
    while len(order) < n:
        # Find the unused image with most matches to current
        best_next = -1
        best_count = 0
        
        for i in range(n):
            if i not in used and match_counts[current, i] > best_count:
                best_count = match_counts[current, i]
                best_next = i
        
        if best_next == -1:
            # No more connected images, add remaining arbitrarily
            for i in range(n):
                if i not in used:
                    order.append(i)
                    used.add(i)
                    print(f"  Image {i} added (no strong matches, arbitrary placement)")
            break
        
        order.append(best_next)
        used.add(best_next)
        print(f"  Image {best_next} → {best_count} matches to previous")
        current = best_next
    
    print(f"\n✓ Final stitching order: {order}")
    print("="*80)
    
    return order

# 8. STITCHING WITH FEATHERED BLENDING 

def stitch_image_pair(img1: np.ndarray, img2: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Stitch two images using feathered blending.
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Find the corners of img2 in img1's coordinate system
    corners_img2 = np.array([
        [0, 0, 1],
        [w2, 0, 1],
        [w2, h2, 1],
        [0, h2, 1]
    ], dtype=np.float32).T
    
    corners_transformed = H @ corners_img2
    corners_transformed = corners_transformed / corners_transformed[2, :]
    corners_transformed = corners_transformed[:2, :].T
    
    # Find bounding box
    all_corners = np.vstack([
        [[0, 0], [w1, 0], [w1, h1], [0, h1]],
        corners_transformed
    ])
    
    min_x, min_y = np.min(all_corners, axis=0).astype(int)
    max_x, max_y = np.max(all_corners, axis=0).astype(int)
    
    # Adjust for negative coordinates
    translation = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Warp img2
    H_adjusted = translation @ H
    out_w = max_x - min_x
    out_h = max_y - min_y
    
    img2_warped = cv2.warpPerspective(img2, H_adjusted, (out_w, out_h))
    
    # Calculate where img1 goes
    x_offset = -min_x
    y_offset = -min_y
    
    # Create masks
    gray2 = cv2.cvtColor(img2_warped, cv2.COLOR_BGR2GRAY)
    mask2 = (gray2 > 10).astype(np.float32)
    
    mask1 = np.zeros((out_h, out_w), dtype=np.float32)
    mask1[y_offset:y_offset + h1, x_offset:x_offset + w1] = 1.0
    
    # Find overlap
    overlap = (mask1 > 0) & (mask2 > 0)
    
    if overlap.sum() > 100:
        feather_width = 30
        
        dist1 = cv2.distanceTransform((mask1 * 255).astype(np.uint8), cv2.DIST_L2, 5)
        dist1 = np.clip(dist1 / feather_width, 0, 1)
        
        # Create weight mask
        weight1 = dist1.copy()
        weight2 = 1.0 - weight1
        
        # Apply weights only in overlap region
        weight1 = weight1 * overlap
        weight2 = weight2 * overlap
        
        # Normalize weights in overlap
        total_weight = weight1 + weight2
        total_weight[total_weight == 0] = 1
        weight1 = weight1 / total_weight
        weight2 = weight2 / total_weight
        
        panorama = img2_warped.copy()
        
        # Place img1 in non-overlap regions
        non_overlap_img1 = (mask1 > 0) & ~overlap
        img1_canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        img1_canvas[y_offset:y_offset + h1, x_offset:x_offset + w1] = img1
        panorama[non_overlap_img1] = img1_canvas[non_overlap_img1]
        
        # Blend in overlap region
        for c in range(3):
            panorama[overlap, c] = (
                img1_canvas[overlap, c] * weight1[overlap] +
                img2_warped[overlap, c] * weight2[overlap]
            ).astype(np.uint8)
        
        print(f"  Feathered blend: {overlap.sum():,} overlap pixels")
    else:
        # No overlap - simple placement
        panorama = img2_warped.copy()
        panorama[y_offset:y_offset + h1, x_offset:x_offset + w1] = img1
        print("  No overlap - direct placement")
    
    return panorama

# 9. PANORAMA CREATION 

def create_panorama(images: List[np.ndarray], 
                   corners_list: List,
                   keypoints_list: List,
                   descriptors_list: List,
                   estimator: HomographyEstimator,
                   matcher_params: Dict) -> np.ndarray:
    """
    Create panorama by stitching images in estimated order.
    
    Args:
        images: List of input images
        corners_list: Precomputed corners for each image
        keypoints_list: Precomputed keypoints for each image
        descriptors_list: Precomputed descriptors for each image
        estimator: HomographyEstimator instance
        matcher_params: Dictionary with matching parameters
    
    Returns:
        panorama: Final stitched panorama image
    """
    if len(images) == 0:
        raise ValueError("No images provided")
    
    if len(images) == 1:
        return images[0]
    
    # PRESERVED: Original order estimation
    order = estimate_panorama_order(images, keypoints_list, descriptors_list, matcher_params)
    ordered_images = [images[i] for i in order]
    
    print("\n" + "="*80)
    print("Stitching panorama...")
    print("="*80)
    
    # Start with first image
    panorama = ordered_images[0].copy()

    pano_order_idx = order[0]
    pano_kp = keypoints_list[pano_order_idx]
    pano_desc = descriptors_list[pano_order_idx]
    
    stitch_start = time.time()
    
    # Stitch remaining images
    for i in range(1, len(ordered_images)):
        iter_start = time.time()
        
        print(f"\n[Image {i}/{len(ordered_images)-1}] Stitching image {order[i]}...")
        print("-" * 80)
        
        img_next = ordered_images[i]
        next_order_idx = order[i]
        
        kp_next = keypoints_list[next_order_idx]
        desc_next = descriptors_list[next_order_idx]
        
        print(f"  Panorama keypoints: {len(pano_kp):4d}")
        print(f"  Next image keypoints: {len(kp_next):4d}")
        
        matches = match_features(pano_desc, desc_next, ratio_thresh=matcher_params['ratio_thresh'])
        
        print(f"  Matches found: {len(matches):4d}")
        
        if len(matches) < 4:
            print(f"  ⚠ WARNING: Only {len(matches)} matches found, skipping image {order[i]}")
            continue
        
        # Get matched points
        pts_pano, pts_next = get_matched_points(pano_kp, kp_next, matches)
        
        H = estimator.estimate_homography(panorama, img_next, pts_pano, pts_next)
        
        old_shape = panorama.shape
        panorama = stitch_image_pair(panorama, img_next, H)
        print(f"  Panorama: {old_shape[:2]} → {panorama.shape[:2]}")
        
        # This is necessary because panorama has changed
        print(f"  Recomputing panorama features for next iteration...")
        corners_pano = detect_shi_tomasi_corners(panorama, max_corners=matcher_params['max_corners'])
        pano_kp, pano_desc = compute_descriptors(panorama, corners_pano)
        print(f"  New panorama keypoints: {len(pano_kp):4d}")
        
        iter_time = time.time() - iter_start
        remaining_iters = len(ordered_images) - i - 1
        est_remaining = remaining_iters * iter_time
        print(f"  ⏱ Time: {iter_time:.1f}s (est. {est_remaining/60:.1f}m remaining)")
        
        gc.collect()
    
    total_time = time.time() - stitch_start
    print("\n" + "="*80)
    print(f"✓ Stitching complete in {total_time/60:.1f} minutes ({total_time:.1f}s)")
    print("="*80)
    
    return panorama

# MAIN
def main():
    # Command line arguments
    parser = argparse.ArgumentParser(
        description='MyAutoPano: Phase 2 - Deep Learning Panorama Stitching (OPTIMIZED)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLE USAGE:
  Standard usage:
    python Wrapper.py --ImagePath ./images/ --ModelPath best.pt
  
  For large datasets (40+ images) - use downsampling:
    python Wrapper.py --ImagePath ./images/ --ModelPath best.pt --MaxDimension 1024
  
  Fewer features for speed:
    python Wrapper.py --ImagePath ./images/ --ModelPath best.pt --NumFeatures 500
        """
    )
    
    parser.add_argument('--ImagePath', type=str, required=True,
                       help='Path to images folder or pattern (e.g., "images/*.jpg")')
    parser.add_argument('--ModelPath', type=str, required=True,
                       help='Path to best.pt checkpoint')
    parser.add_argument('--NumFeatures', type=int, default=1000,
                       help='Maximum number of corners to detect (default: 1000)')
    parser.add_argument('--RatioThresh', type=float, default=0.75,
                       help='Lowe\'s ratio test threshold (default: 0.75)')
    parser.add_argument('--OutputPath', type=str, default='mypano.png',
                       help='Output panorama path (default: mypano.png)')
    parser.add_argument('--Device', type=str, default='cuda', choices=['cuda', 'cpu'],
                       help='Device for model inference (default: cuda)')
    parser.add_argument('--MaxDimension', type=int, default=None,
                       help='Optional: Downsample images to this max dimension (e.g., 1024 for speed)')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print(" " * 15 + "MyAutoPano: Phase 2 - Deep Learning Panorama Stitching")
    print(" " * 25 + "(OPTIMIZED VERSION)")
    print("=" * 80)
    
    # Read images
    print("\n[STEP 1/6] Reading images...")
    print("-" * 80)
    images = read_images(args.ImagePath, max_dimension=args.MaxDimension)
    print(f"\n✓ Loaded {len(images)} images")
    
    # Provide optimization hints for large datasets
    if len(images) > 30 and args.MaxDimension is None:
        print("\n⚠ LARGE DATASET DETECTED!")
        print(f"  You have {len(images)} images. Consider using --MaxDimension 1024 for faster processing.")
    
    # Initialize homography estimator
    print("\n[STEP 2/6] Loading deep learning model...")
    print("-" * 80)
    estimator = HomographyEstimator(args.ModelPath, device=args.Device)
    
    # Matcher parameters
    matcher_params = {
        'max_corners': args.NumFeatures,
        'ratio_thresh': args.RatioThresh,
    }
    
    print(f"\n[STEP 3/6] Configuration:")
    print("-" * 80)
    print(f"  Corner detection: Shi-Tomasi (max {matcher_params['max_corners']} corners)")
    print(f"  Descriptor: Custom patch-based (40×40 → 8×8)")
    print(f"  Matching: Custom SSD with Lowe's ratio test (threshold={matcher_params['ratio_thresh']})")
    print(f"  Homography: Deep learning (Network.py)")
    print(f"  Blending: Feathered (distance transform)")
    if args.MaxDimension:
        print(f"  Image downsampling: max dimension = {args.MaxDimension}px")
    
    # OPTIMIZATION: Precompute all features
    print("\n[STEP 4/6] Feature extraction (optimized with precomputation)...")
    print("-" * 80)
    corners_list, keypoints_list, descriptors_list = precompute_all_features(images, matcher_params)
    
    # Create panorama
    print("\n[STEP 5/6] Creating panorama...")
    print("-" * 80)
    panorama = create_panorama(images, corners_list, keypoints_list, descriptors_list, 
                               estimator, matcher_params)
    
    # Save result
    print("\n[STEP 6/6] Saving results...")
    print("-" * 80)
    cv2.imwrite(args.OutputPath, panorama)
    print(f"✓ Saved panorama: {args.OutputPath}")
    print(f"✓ Final panorama size: {panorama.shape}")
    
    # Create preview (only for small sets to avoid memory issues)
    if len(images) <= 15:
        try:
            plt.figure(figsize=(20, 10))
            plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
            plt.title(f'Panorama Result ({len(images)} images, Deep Learning + Custom Matching)')
            plt.axis('off')
            plt.tight_layout()
            preview_path = args.OutputPath.replace('.png', '_preview.png')
            plt.savefig(preview_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved preview: {preview_path}")
        except Exception as e:
            print(f"Could not create preview: {e}")
    else:
        print(f"Skipping preview generation (too many images: {len(images)})")
    
    print("\n" + "=" * 80)
    print(" " * 35 + "✓ ALL DONE!")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()