#!/usr/bin/evn python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""

# Code starts here:

import numpy as np
import cv2
from pathlib import Path


def setup_output_directory(base_dir="OutputImages"):
    """
    Creates output directory structure for saving intermediate results
    """
    output_path = Path(base_dir)
    subdirs = ["corners", "anms", "descriptors", "matching", "panoramas"]

    output_path.mkdir(exist_ok=True)

    for subdir in subdirs:
        (output_path / subdir).mkdir(exist_ok=True)

    return output_path


def save_output_image(img, filename, subdir, output_base):
    """Writes an image to a specific subdirectory within the output structure.

    Args:
        img (numpy.ndarray): The image array to save.
        filename (str): Name of the file including extension.
        subdir (str): The specific category folder (e.g., 'corners', 'matching').
        output_base (Path): The root Path object returned by setup_output_directory.
    """
    output_path = output_base / subdir / filename
    cv2.imwrite(str(output_path), img)
    print(f"Saved: {output_path}")


def cylindrical_warp(img, f):
    """Projects a planar image onto a cylindrical surface to reduce radial distortion in panoramas.

    Args:
        img (numpy.ndarray): Input BGR or Grayscale image.
        f (float): Focal length in pixels. Recommended: img.shape[1] * 0.8.

    Returns:
        tuple: (warped_image, mask)
            warped_image (numpy.ndarray): The transformed image.
            mask (numpy.ndarray): Binary mask indicating valid pixels in the warped space.
    """
    h, w = img.shape[:2]
    ti, tj = np.meshgrid(np.arange(w), np.arange(h))

    theta = (ti - w / 2) / f
    h_cap = (tj - h / 2) / f

    X = np.sin(theta)
    Y = h_cap
    Z = np.cos(theta)

    u = f * (X / Z) + w / 2
    v = f * (Y / Z) + h / 2

    warped = cv2.remap(
        img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR
    )

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[(u >= 0) & (u < w) & (v >= 0) & (v < h)] = 255

    return warped, mask


def distance_blend(panorama, warped, mask_pano, mask_warped):
    """Blends a new warped image into an existing panorama using distance transform feathering.

    This method calculates weights based on the distance from the nearest edge to minimize
    visible seams in the overlap region.

    Args:
        panorama (numpy.ndarray): The accumulating canvas.
        warped (numpy.ndarray): The new image to be added.
        mask_pano (numpy.ndarray): Binary mask of the current panorama content.
        mask_warped (numpy.ndarray): Binary mask of the warped image content.

    Returns:
        tuple: (updated_panorama, updated_mask)
    """
    mask_overlap = (mask_pano > 0) & (mask_warped > 0)

    mask_new_only = (mask_warped > 0) & (mask_pano == 0)
    panorama[mask_new_only] = warped[mask_new_only]

    if np.any(mask_overlap):
        dist_pano = cv2.distanceTransform(mask_pano, cv2.DIST_L2, 3)
        dist_warped = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 3)

        sum_dist = dist_pano + dist_warped + 1e-7
        weight_pano = dist_pano / sum_dist
        weight_warped = dist_warped / sum_dist

        weight_pano = weight_pano[:, :, np.newaxis]
        weight_warped = weight_warped[:, :, np.newaxis]

        blended = weight_pano * panorama.astype(
            np.float32
        ) + weight_warped * warped.astype(np.float32)

        panorama[mask_overlap] = blended[mask_overlap].astype(np.uint8)

    mask_pano[mask_warped > 0] = 255
    return panorama, mask_pano


def read_imgs(DIR_PATH):
    """Loads all JPEG images from a directory and converts them to grayscale for processing.

    Args:
        DIR_PATH (str): Path to the folder containing image files.

    Returns:
        tuple: (color_images, gray_images_32f)
            color_images (list): List of original BGR numpy arrays.
            gray_images_32f (list): List of grayscale images in float32 format.
    """
    img_files_gray = []
    img_files = []
    dir_path = Path(DIR_PATH)

    file_paths = []
    for ext in ["*.jpg", "*.jpeg"]:
        file_paths.extend(list(dir_path.rglob(ext)))

    file_paths = sorted(file_paths, key=lambda p: p.as_posix())

    for file_path in file_paths:
        try:
            img = cv2.imread(str(file_path))
            if img is None:
                print(f"Error reading {file_path}: cv2.imread returned None")
                continue
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_gray32 = np.float32(img_gray)
            img_files_gray.append(img_gray32)
            img_files.append(img)
            print(f"Read image: {file_path.name}")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    return img_files, img_files_gray


def get_corners_using_shi_tomasi(img, return_visualization=False):
    """Identifies robust corner features using the Shi-Tomasi (Good Features to Track) method.

    Args:
        img (numpy.ndarray): Input BGR image.
        return_visualization (bool): If True, returns an image with corners drawn.

    Returns:
        tuple: (candidates, visualization_img)
            candidates (numpy.ndarray): Nx2 array of (x, y) coordinates.
            visualization_img (numpy.ndarray): Image for debugging/output.
    """
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    num_corners = 150
    quality_val = 0.01
    min_dist_between_corners = 10

    _, binary_mask = cv2.threshold(gray_img, 1, 255, cv2.THRESH_BINARY)
    binary_mask = cv2.erode(binary_mask, np.ones((15, 15), np.uint8))

    candidates = cv2.goodFeaturesToTrack(
        gray_img, num_corners, quality_val, min_dist_between_corners, mask=binary_mask
    )

    if candidates is None:
        if return_visualization:
            return np.array([]).reshape(0, 2), img.copy()
        return np.array([]).reshape(0, 2), img

    candidates = candidates.reshape(-1, 2)

    corner_img = img.copy()
    corner_img_int = np.int64(candidates)

    for corners in corner_img_int:
        x, y = corners.ravel()
        cv2.circle(corner_img, (x, y), 3, [0, 0, 255], -1)

    if return_visualization:
        return candidates, corner_img

    return candidates, img


def apply_ANMS(candidates, strength_score, n_corners, c=1.1):
    """Performs Adaptive Non-Maximal Suppression to ensure an even spatial distribution of features.

    Args:
        candidates (numpy.ndarray): Nx2 array of corner coordinates.
        strength_score (numpy.ndarray): Corner response/eigenvalues for each candidate.
        n_corners (int): The target number of features to retain.
        c (float): Suppression constant (standard is 1.1).

    Returns:
        tuple: (selected_coordinates, selected_scores)
    """
    candidates = np.asanyarray(candidates, dtype=np.float32)
    strength_score = np.asanyarray(strength_score).reshape(-1)

    n_total = candidates.shape[0]
    r = np.full((n_total,), np.inf, dtype=np.float32)

    for i in range(0, n_total):
        r_i = np.inf
        xi, yi = candidates[i]

        for j in range(0, n_total):
            if j == i:
                continue

            if strength_score[j] > c * strength_score[i]:
                xj, yj = candidates[j]
                dx = xj - xi
                dy = yj - yi
                ED = dx * dx + dy * dy
                if ED < r_i:
                    r_i = ED

        r[i] = r_i

    order = np.argsort(r)[::-1]
    keep = order[: min(n_total, n_corners)]
    return candidates[keep], strength_score[keep]


def visualize_anms(img, anms_points):
    vis_img = img.copy()

    for pt in anms_points:
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(vis_img, (x, y), 4, [0, 255, 0], -1)
        cv2.circle(vis_img, (x, y), 6, [255, 0, 0], 1)

    return vis_img


def get_feature_descriptors(gray_img, feature_pts, patch_size, output_shape):
    """Extracts normalized 8x8 patches (blurred and subsampled) from feature locations.

    Args:
        gray_img (numpy.ndarray): Grayscale source image.
        feature_pts (numpy.ndarray): Coordinates of features.
        patch_size (int): Size of the square neighborhood to sample (e.g., 40).
        output_shape (int): The final dimension of the square descriptor (e.g., 8).

    Returns:
        numpy.ndarray: Array of flattened, zero-mean, unit-variance vectors.
    """
    half_patch = patch_size // 2

    padding = cv2.copyMakeBorder(
        gray_img, half_patch, half_patch, half_patch, half_patch, cv2.BORDER_REFLECT
    )
    descriptors = []

    for pt in feature_pts:
        x, y = int(pt[0]), int(pt[1])

        x_pad, y_pad = x + half_patch, y + half_patch

        patch = padding[
            y_pad - half_patch : y_pad + half_patch + 1,
            x_pad - half_patch : x_pad + half_patch + 1,
        ]

        blurred_patch = cv2.GaussianBlur(patch, (5, 5), 0)
        subsample = cv2.resize(
            blurred_patch, (output_shape, output_shape), interpolation=cv2.INTER_LINEAR
        )

        feature_vec = subsample.reshape(-1)
        mean, std = np.mean(feature_vec), np.std(feature_vec)
        feature_vec = (feature_vec - mean) / (std + 1e-7)

        descriptors.append(feature_vec)

    return np.array(descriptors)


def visualize_descriptors_2d(desc):
    """Converts feature descriptors into a normalized 2D grayscale image for visualization.

    Args:
        desc (numpy.ndarray): Feature descriptors array.

    Returns:
        numpy.ndarray: A uint8 grayscale image representing the descriptors,
            normalized to the 0-255 range.
    """
    if desc is None or len(desc) == 0:
        return np.zeros((64, 64), dtype=np.uint8)

    D = desc.astype(np.float32)
    dmin = float(np.min(D))
    dmax = float(np.max(D))
    Dn = (D - dmin) / (dmax - dmin + 1e-12)
    img2d = (Dn * 255.0).clip(0, 255).astype(np.uint8)
    return img2d


def get_feature_matching(
    desc_1, desc_2, pts_1, pts_2, img_1, img_2, ratio_threshold=0.7
):
    """Matches features between two sets using Sum of Squared Differences (SSD) and Ratio Test.

    Args:
        desc_1, desc_2 (numpy.ndarray): Descriptor vectors for images 1 and 2.
        pts_1, pts_2 (numpy.ndarray): Spatial coordinates for the descriptors.
        img_1, img_2 (numpy.ndarray): Original images for visualization.
        ratio_threshold (float): Lowe's ratio test threshold (typically 0.7 - 0.8).

    Returns:
        tuple: (cv2.DMatch_list, matched_pts_1, matched_pts_2, visualization_img)
    """
    desc_1_reshaped = desc_1.reshape(desc_1.shape[0], -1)
    desc_2_reshaped = desc_2.reshape(desc_2.shape[0], -1)

    matched_pairs = []

    for i in range(len(desc_1_reshaped)):
        diff = desc_1_reshaped[i] - desc_2_reshaped
        ssd = np.sum(diff**2, axis=1)

        sorted_indices = np.argsort(ssd)
        if sorted_indices.shape[0] < 2:
            continue
        best_idx = sorted_indices[0]
        second_best_idx = sorted_indices[1]

        best_ssd = ssd[best_idx]
        second_best_ssd = ssd[second_best_idx]

        if best_ssd < ratio_threshold * second_best_ssd:
            matched_pairs.append(
                cv2.DMatch(_queryIdx=i, _trainIdx=best_idx, _distance=best_ssd)
            )

    kp_1 = [cv2.KeyPoint(float(p[0]), float(p[1]), 1) for p in pts_1]
    kp_2 = [cv2.KeyPoint(float(p[0]), float(p[1]), 1) for p in pts_2]

    matched_img = cv2.drawMatches(
        img1=img_1,
        keypoints1=kp_1,
        img2=img_2,
        keypoints2=kp_2,
        matches1to2=matched_pairs,
        outImg=None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    matched_pts_1 = np.array(
        [pts_1[m.queryIdx] for m in matched_pairs], dtype=np.float32
    )
    matched_pts_2 = np.array(
        [pts_2[m.trainIdx] for m in matched_pairs], dtype=np.float32
    )

    return matched_pairs, matched_pts_1, matched_pts_2, matched_img


def normalize_points(pts):
    """Translates and scales 2D points so their centroid is at the origin and average distance is sqrt(2).

    This normalization is crucial for the stability of the Direct Linear Transform (DLT)
    when computing homographies.

    Args:
        pts (numpy.ndarray): Nx2 array of points to be normalized.

    Returns:
        tuple: (normalized_pts, T)
            normalized_pts (numpy.ndarray): The transformed Nx2 points.
            T (numpy.ndarray): The 3x3 normalization transformation matrix.
    """
    pts = np.asarray(pts, dtype=np.float64)
    mean = np.mean(pts, axis=0)
    pts_centered = pts - mean
    dists = np.sqrt(np.sum(pts_centered**2, axis=1))
    mean_dist = np.mean(dists) + 1e-12
    s = np.sqrt(2.0) / mean_dist
    T = np.array(
        [[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]], dtype=np.float64
    )
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    pts_n = (T @ pts_h.T).T
    return pts_n[:, :2], T


def compute_homography(pts1, pts2):
    """Calculates the Homography matrix H using Normalized Direct Linear Transform (DLT).

    Args:
        pts1 (numpy.ndarray): Source points (Nx2).
        pts2 (numpy.ndarray): Destination points (Nx2).

    Returns:
        numpy.ndarray: 3x3 Homography matrix.
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)

    pts1_n, T1 = normalize_points(pts1)
    pts2_n, T2 = normalize_points(pts2)

    N = pts1_n.shape[0]
    A = np.zeros((2 * N, 9), dtype=np.float64)

    for i in range(N):
        x, y = pts1_n[i, 0], pts1_n[i, 1]
        xp, yp = pts2_n[i, 0], pts2_n[i, 1]

        A[2 * i] = [-x, -y, -1, 0, 0, 0, x * xp, y * xp, xp]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, x * yp, y * yp, yp]

    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1, :]
    Hn = h.reshape(3, 3)

    H = np.linalg.inv(T2) @ Hn @ T1
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def apply_homography(H, pts):
    """Maps a set of 2D points to a new projective space using a Homography matrix.

    This function performs the transformation of points from a source image plane
    to a destination image plane. It converts 2D Euclidean coordinates to
    homogeneous coordinates, applies the 3x3 transformation matrix, and
    projects the result back into 2D space by normalizing with the scale factor.

    The mathematical operation is:
    1.  Append 1 to each point: [x, y] -> [x, y, 1]
    2.  Projective transform: [x', y', w'] = H * [x, y, 1]^T
    3.  Normalized coordinates: [x_final, y_final] = [x'/w', y'/w']

    Args:
        H (numpy.ndarray): A 3x3 homography matrix (float64).
        pts (numpy.ndarray): An Nx2 array of points (x, y) to be transformed.

    Returns:
        numpy.ndarray: An Nx2 array containing the projected (x, y) coordinates
            in the destination plane.

    Note:
        A small epsilon (1e-12) is added to the denominator during normalization
        to prevent ZeroDivisionError if a point projects to infinity.
    """
    pts = np.asarray(pts, dtype=np.float64)
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    proj = (H @ pts_h.T).T
    proj = proj / (proj[:, 2:3] + 1e-12)
    return proj[:, :2]


def ransac_homography(
    matched_pts_1, matched_pts_2, tau=5.0, Nmax=2000, inlier_goal=0.9
):
    """Estimates a robust Homography matrix using the RANSAC algorithm to filter outliers.

    Args:
        matched_pts_1 (numpy.ndarray): Points from image 1.
        matched_pts_2 (numpy.ndarray): Points from image 2.
        tau (float): Distance threshold (in pixels) to consider a point an inlier.
        Nmax (int): Maximum number of iterations.
        inlier_goal (float): Termination condition based on inlier ratio.

    Returns:
        tuple: (best_H, inlier_mask) or (None, None) if matching fails.
    """
    matched_pts_1 = np.asarray(matched_pts_1, dtype=np.float64)
    matched_pts_2 = np.asarray(matched_pts_2, dtype=np.float64)

    n = matched_pts_1.shape[0]
    if n < 4:
        return None, None

    best_inliers = None
    best_count = 0
    tau2 = float(tau) * float(tau)

    rng = np.random.default_rng()

    for _ in range(Nmax):
        idx = rng.choice(n, size=4, replace=False)
        pts1_s = matched_pts_1[idx]
        pts2_s = matched_pts_2[idx]

        try:
            H = compute_homography(pts1_s, pts2_s)
        except Exception:
            continue

        proj = apply_homography(H, matched_pts_1)
        err = np.sum((proj - matched_pts_2) ** 2, axis=1)
        inliers = err < tau2
        count = int(np.sum(inliers))

        if count > best_count:
            best_count = count
            best_inliers = inliers
            if best_count / n >= inlier_goal:
                break

    if best_inliers is None or best_count < 4:
        return None, None

    H_best = compute_homography(
        matched_pts_1[best_inliers], matched_pts_2[best_inliers]
    )
    return H_best, best_inliers


def crop_black_borders(img):
    """Removes empty (black) padding from the edges of a stitched panorama.

    Uses contour detection to find the largest non-zero bounding box and crops
    the image to that region with a small 2-pixel inward buffer.

    Args:
        img (numpy.ndarray): The input image (typically a panorama with black borders).

    Returns:
        numpy.ndarray: The cropped image.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return img[y + 2 : y + h - 2, x + 2 : x + w - 2]


def create_panorama_reference_frame(images, homographies, reference_idx):
    """Stitches multiple images into a single global canvas relative to a reference frame.

    Args:
        images (list): List of color images.
        homographies (list): List of 3x3 matrices mapping each image to the reference.
        reference_idx (int): The index of the image whose coordinate system is used.

    Returns:
        numpy.ndarray: The final cropped panorama.
    """
    all_corners = []
    for i, img in enumerate(images):
        if homographies[i] is None:
            continue
        h, w = img.shape[:2]
        corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(corners, homographies[i]))

    all_corners = np.concatenate(all_corners, axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    translation = np.array(
        [[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64
    )
    out_w, out_h = x_max - x_min, y_max - y_min

    panorama = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    pano_mask = np.zeros((out_h, out_w), dtype=np.uint8)

    ref_warped = cv2.warpPerspective(
        images[reference_idx], translation @ homographies[reference_idx], (out_w, out_h)
    )

    gray_ref = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
    _, ref_mask = cv2.threshold(gray_ref, 1, 255, cv2.THRESH_BINARY)

    panorama[ref_mask > 0] = ref_warped[ref_mask > 0]
    pano_mask[ref_mask > 0] = 255

    for i in range(len(images)):
        if i == reference_idx or homographies[i] is None:
            continue

        warped = cv2.warpPerspective(
            images[i], translation @ homographies[i], (out_w, out_h)
        )
        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        _, binary_mask = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)

        panorama, pano_mask = distance_blend(panorama, warped, pano_mask, binary_mask)

    return crop_black_borders(panorama)


def process_dataset(root_dir, output_dir, dataset_name="Train"):
    """Orchestrates the full panorama stitching pipeline for a collection of image sets.

    The pipeline follows these stages:
    1.  Image loading and Cylindrical Warping.
    2.  Feature detection (Shi-Tomasi) and Suppression (ANMS).
    3.  Feature description and matching (SSD + Ratio Test).
    4.  Robust Homography estimation (RANSAC).
    5.  Global alignment relative to a reference frame.
    6.  Distance-based blending and final cropping.

    Args:
        root_dir (str): Path to the dataset directory containing set folders.
        output_dir (str): Destination path for saving intermediate and final results.
        dataset_name (str): Label used for naming output files (e.g., 'Train', 'Test').

    Returns:
        None: Results are saved directly to the disk.
    """
    PATCH_SIZE = 41
    OUTPUT_SIZE = 8
    BLOCK_SIZE = 3
    APERTURE_SIZE = 3
    N_CORNERS = 100

    output_base = setup_output_directory(output_dir)

    root = Path(root_dir)
    set_folders = sorted(
        [p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name
    )

    for set_dir in set_folders:
        print(f"\n{'='*70}\n[{dataset_name}] Processing {set_dir.name}\n{'='*70}")
        img_files, img_files_gray = read_imgs(str(set_dir))

        if len(img_files) == 0:
            continue

        focal_length = img_files[0].shape[1] * 1.1

        cyl_images, cyl_images_gray = [], []
        for i in range(len(img_files)):
            warped_color, _ = cylindrical_warp(img_files[i], focal_length)
            warped_gray, _ = cylindrical_warp(img_files_gray[i], focal_length)
            cyl_images.append(warped_color)
            cyl_images_gray.append(warped_gray)

        if len(img_files) < 2:
            continue

        ALL_DESCRIPTORS, ALL_ANMS_POINTS = [], []

        for i in range(len(cyl_images)):
            candidates, corner_vis = get_corners_using_shi_tomasi(
                img=cyl_images[i].copy(), return_visualization=True
            )
            save_output_image(
                corner_vis,
                f"{dataset_name}_{set_dir.name}_corners_img{i}.png",
                "corners",
                output_base,
            )

            if len(candidates) == 0:
                ALL_DESCRIPTORS.append(None)
                ALL_ANMS_POINTS.append(None)
                continue

            candidates_int = np.int32(candidates).reshape(-1, 2)
            eigen_vals = cv2.cornerMinEigenVal(
                cyl_images_gray[i], blockSize=BLOCK_SIZE, ksize=APERTURE_SIZE
            )
            strength = eigen_vals[candidates_int[:, 1], candidates_int[:, 0]]
            anms_pts, _ = apply_ANMS(
                candidates_int.astype(np.float32), strength, N_CORNERS
            )

            anms_vis = visualize_anms(cyl_images[i].copy(), anms_pts)
            save_output_image(
                anms_vis,
                f"{dataset_name}_{set_dir.name}_anms_img{i}.png",
                "anms",
                output_base,
            )

            desc = get_feature_descriptors(
                cyl_images_gray[i], anms_pts, PATCH_SIZE, OUTPUT_SIZE
            )
            ALL_DESCRIPTORS.append(desc)
            ALL_ANMS_POINTS.append(anms_pts)

            fd_vis = visualize_descriptors_2d(desc)
            save_output_image(
                fd_vis,
                f"{dataset_name}_{set_dir.name}_FD_img{i}.png",
                "descriptors",
                output_base,
            )

        n = len(cyl_images)
        reference_idx = n // 2
        pairwise_H = {}

        for i in range(n - 1):
            if ALL_DESCRIPTORS[i] is None or ALL_DESCRIPTORS[i + 1] is None:
                continue
            if ALL_ANMS_POINTS[i] is None or ALL_ANMS_POINTS[i + 1] is None:
                continue

            matches, pts_i, pts_next, matched_img = get_feature_matching(
                ALL_DESCRIPTORS[i],
                ALL_DESCRIPTORS[i + 1],
                ALL_ANMS_POINTS[i],
                ALL_ANMS_POINTS[i + 1],
                cyl_images[i],
                cyl_images[i + 1],
                ratio_threshold=0.7,
            )

            save_output_image(
                matched_img,
                f"{dataset_name}_{set_dir.name}_matching_{i}_{i+1}.png",
                "matching",
                output_base,
            )

            H_local, inliers = ransac_homography(pts_i, pts_next)
            if inliers is not None and np.sum(inliers) > 10:
                pairwise_H[(i, i + 1)] = H_local

                inlier_matches = [m for k, m in enumerate(matches) if inliers[k]]
                kp_1 = [
                    cv2.KeyPoint(float(p[0]), float(p[1]), 1)
                    for p in ALL_ANMS_POINTS[i]
                ]
                kp_2 = [
                    cv2.KeyPoint(float(p[0]), float(p[1]), 1)
                    for p in ALL_ANMS_POINTS[i + 1]
                ]

                ransac_img = cv2.drawMatches(
                    img1=cyl_images[i],
                    keypoints1=kp_1,
                    img2=cyl_images[i + 1],
                    keypoints2=kp_2,
                    matches1to2=inlier_matches,
                    outImg=None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                )

                save_output_image(
                    ransac_img,
                    f"{dataset_name}_{set_dir.name}_matching_ransac_{i}_{i+1}.png",
                    "matching",
                    output_base,
                )

        homographies = [None] * n
        homographies[reference_idx] = np.eye(3)

        for i in range(reference_idx + 1, n):
            if homographies[i - 1] is not None and (i - 1, i) in pairwise_H:
                H_curr_to_prev = np.linalg.inv(pairwise_H[(i - 1, i)])
                homographies[i] = homographies[i - 1] @ H_curr_to_prev

        for i in range(reference_idx - 1, -1, -1):
            if homographies[i + 1] is not None and (i, i + 1) in pairwise_H:
                H_curr_to_next = pairwise_H[(i, i + 1)]
                homographies[i] = homographies[i + 1] @ H_curr_to_next

        valid_count = sum(1 for h in homographies if h is not None)
        if valid_count >= 2:
            panorama = create_panorama_reference_frame(
                cyl_images, homographies, reference_idx
            )
            save_output_image(
                panorama,
                f"{dataset_name}_mypano_{set_dir.name}.png",
                "panoramas",
                output_base,
            )


def run_on_train():
    # Your screenshot shows: PHASE1/Data/Train
    process_dataset(
        root_dir="Data/Train",
        output_dir="OutputImages",
        dataset_name="Train",
    )


def run_on_test():
    # Your screenshot shows: PHASE1/P1Ph1TestSet/Phase1/TestSet1..4
    process_dataset(
        root_dir="P1Ph1TestSet/Phase1",
        output_dir="OutputImages",
        dataset_name="Test",
    )


if __name__ == "__main__":
    # Uncomment the one you want
    run_on_train()
    run_on_test()
