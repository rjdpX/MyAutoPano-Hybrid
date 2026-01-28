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
from PIL import Image
from pathlib import Path
from scipy.optimize import least_squares


def bundle_adjustment_homographies(homographies, all_matches_data, ref_idx):
    # Pack parameters but EXCLUDE the reference index
    # def pack_params(H_list):
    #     params = []
    #     for i, H in enumerate(H_list):
    #         if i == ref_idx:
    #             continue  # Keep reference fixed
    #         if H is not None:
    #             params.append(H.flatten())
    #     return np.concatenate(params)

    def pack_params(H_list):
        params = []
        for i, H in enumerate(H_list):
            if i == ref_idx or H is None:
                continue
            # Only pack the Affine components (top two rows)
            # This prevents the perspective "bowing"
            params.append(H[0:2, :].flatten())
        return np.concatenate(params)

    # def unpack_params(params, original_H_list):
    #     new_H_list = [None] * len(original_H_list)
    #     param_idx = 0
    #     for i, H in enumerate(original_H_list):
    #         if i == ref_idx:
    #             new_H_list[i] = np.eye(3)
    #             continue
    #         if H is not None:
    #             new_H_list[i] = params[param_idx : param_idx + 9].reshape(3, 3)
    #             param_idx += 9
    #     return new_H_list

    def unpack_params(params, original_H_list):
        new_H_list = [None] * len(original_H_list)
        param_idx = 0
        for i, H in enumerate(original_H_list):
            if i == ref_idx:
                new_H_list[i] = np.eye(3)
                continue
            if H is not None:
                # Reconstruct as a 3x3 but keep the bottom row as [0, 0, 1]
                h_affine = params[param_idx : param_idx + 6].reshape(2, 3)
                H_new = np.eye(3)
                H_new[0:2, :] = h_affine
                new_H_list[i] = H_new
                param_idx += 6
        return new_H_list

    def residuals(params):
        current_Hs = unpack_params(params, homographies)
        errors = []

        for idx1, idx2, pts1, pts2 in all_matches_data:
            H1 = current_Hs[idx1]  # Maps Img1 -> Canvas
            H2 = current_Hs[idx2]  # Maps Img2 -> Canvas

            if H1 is None or H2 is None:
                continue

            # To compare pts1 to pts2:
            # Project pts1 to Canvas (H1), then Canvas to Img2 (inv(H2))
            H_1_to_2 = np.linalg.inv(H2) @ H1

            pts1_h = np.hstack([pts1, np.ones((pts1.shape[0], 1))])
            proj_pts2_h = (H_1_to_2 @ pts1_h.T).T

            # Avoid division by zero
            z = proj_pts2_h[:, 2:3]
            z[np.abs(z) < 1e-9] = 1e-9

            proj_pts2 = proj_pts2_h[:, :2] / z
            errors.append((proj_pts2 - pts2).flatten())

        return np.concatenate(errors)

    initial_params = pack_params(homographies)
    res = least_squares(residuals, initial_params, method="lm")
    return unpack_params(res.x, homographies)


def cylindrical_warp(img, f):
    """
    f: Focal length in pixels. Start with img.shape[1] * 0.8
    """
    h, w = img.shape[:2]
    # Create the meshgrid for coordinates
    ti, tj = np.meshgrid(np.arange(w), np.arange(h))

    # Map back to sphere/cylinder
    theta = (ti - w / 2) / f
    h_cap = (tj - h / 2) / f

    X = np.sin(theta)
    Y = h_cap
    Z = np.cos(theta)

    # Project to image plane
    u = f * (X / Z) + w / 2
    v = f * (Y / Z) + h / 2

    # Remap with linear interpolation
    warped = cv2.remap(
        img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR
    )

    # Create mask of valid pixels
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[(u >= 0) & (u < w) & (v >= 0) & (v < h)] = 255

    return warped, mask


def distance_blend(panorama, warped, mask_pano, mask_warped):
    """
    Blends warped image into panorama using distance transform feathering.
    """
    # Identify overlapping region
    mask_overlap = (mask_pano > 0) & (mask_warped > 0)

    # 1. Handle non-overlapping new regions (simple copy)
    mask_new_only = (mask_warped > 0) & (mask_pano == 0)
    panorama[mask_new_only] = warped[mask_new_only]

    # 2. Handle overlapping regions with feathering
    if np.any(mask_overlap):
        # Calculate distance from black borders for both masks
        dist_pano = cv2.distanceTransform(mask_pano, cv2.DIST_L2, 3)
        dist_warped = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 3)

        # Calculate weights based on distance
        # The center of an image gets weight 1.0, the edge gets 0.0
        sum_dist = dist_pano + dist_warped + 1e-7
        weight_pano = dist_pano / sum_dist
        weight_warped = dist_warped / sum_dist

        # Expand dimensions for BGR multiplication
        weight_pano = weight_pano[:, :, np.newaxis]
        weight_warped = weight_warped[:, :, np.newaxis]

        # Linear blend
        blended = weight_pano * panorama.astype(
            np.float32
        ) + weight_warped * warped.astype(np.float32)

        # Apply only to the overlap
        panorama[mask_overlap] = blended[mask_overlap].astype(np.uint8)

    # Update global mask
    mask_pano[mask_warped > 0] = 255
    return panorama, mask_pano


def multi_band_blend(img1, img2, mask):
    levels = 5
    # Normalize to 0-1 range to prevent numerical overflow/clipping
    img1 = img1.astype(np.float32) / 255.0
    img2 = img2.astype(np.float32) / 255.0

    # Ensure mask is normalized and 3-channel for element-wise math
    mask_f = mask.astype(np.float32) / 255.0
    if len(mask_f.shape) == 2:
        mask_f = cv2.merge([mask_f, mask_f, mask_f])

    # 1. Gaussian pyramids
    gp1, gp2, gm = [img1], [img2], [mask_f]
    for i in range(levels):
        gp1.append(cv2.pyrDown(gp1[-1]))
        gp2.append(cv2.pyrDown(gp2[-1]))
        gm.append(cv2.pyrDown(gm[-1]))

    # 2. Laplacian pyramids
    lp1 = [gp1[levels]]
    lp2 = [gp2[levels]]
    for i in range(levels, 0, -1):
        size = (gp1[i - 1].shape[1], gp1[i - 1].shape[0])
        lp1.append(gp1[i - 1] - cv2.pyrUp(gp1[i], dstsize=size))
        lp2.append(gp2[i - 1] - cv2.pyrUp(gp2[i], dstsize=size))

    # 3. Blend pyramids
    LS = []
    for l1, l2, m in zip(lp1, lp2, gm[::-1]):
        ls = l1 * (1.0 - m) + l2 * m
        LS.append(ls)

    # 4. Reconstruct and return to 0-255 range
    res = LS[0]
    for i in range(1, levels + 1):
        size = (LS[i].shape[1], LS[i].shape[0])
        res = cv2.pyrUp(res, dstsize=size) + LS[i]

    return np.clip(res * 255, 0, 255).astype(np.uint8)


def poisson_blend(panorama, warped_img, mask_warped):
    """
    Blends warped_img into the current panorama using Poisson Blending.
    """
    # 1. Find the bounding box of the warped image to identify the center
    coords = cv2.findNonZero(mask_warped)
    if coords is None:
        return panorama
    x, y, w, h = cv2.boundingRect(coords)
    center = (x + w // 2, y + h // 2)

    # 2. Perform the clone (NORMAL_CLONE or MIXED_CLONE)
    try:
        # Note: panorama must be already populated with previous images
        # panorama = cv2.seamlessClone(
        #     warped_img, panorama, mask_warped, center, cv2.NORMAL_CLONE
        # )

        panorama = cv2.seamlessClone(
            warped_img, panorama, mask_warped, center, cv2.MIXED_CLONE
        )

    except Exception as e:
        print(f"Blending failed: {e}")

    return panorama


# Add any python libraries here
def read_imgs(DIR_PATH):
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


def get_corners_from_harris(img, gray, show_visualization=False):

    gray_f32 = np.float32(gray)

    block_size = 3
    ksize = 3
    k = 0.04

    dst_before = cv2.cornerHarris(gray_f32, block_size, ksize, k)

    dst_after = cv2.dilate(dst_before, None)

    dst_diff = dst_after - dst_before

    img_before = img.copy()
    img_after = img.copy()

    thresh_ratio = 0.01
    img_before[dst_before > thresh_ratio * dst_before.max()] = [0, 0, 255]
    img_after[dst_after > thresh_ratio * dst_after.max()] = [0, 0, 255]

    if show_visualization:
        cv2.imshow("Harris response BEFORE dilation", dst_before)
        cv2.imshow("Harris response AFTER dilation", dst_after)
        cv2.imshow("Harris response DIFF (after - before)", dst_diff)

        cv2.imshow("Corners BEFORE dilation", img_before)
        cv2.imshow("Corners AFTER dilation", img_after)

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    ys, xs = np.where(dst_before > thresh_ratio * dst_before.max())
    candidates = np.stack([xs, ys], axis=1).astype(np.float32)

    return candidates, img_after


def get_corners_using_shi_tomasi(img):

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    num_corners = 150
    quality_val = 0.01
    min_dist_between_corners = 10

    # Create mask to ignore black borders
    _, binary_mask = cv2.threshold(gray_img, 1, 255, cv2.THRESH_BINARY)
    binary_mask = cv2.erode(binary_mask, np.ones((15, 15), np.uint8))

    candidates = cv2.goodFeaturesToTrack(
        gray_img, num_corners, quality_val, min_dist_between_corners, mask=binary_mask
    )

    if candidates is None:
        return np.array([]).reshape(0, 2), img

    candidates = candidates.reshape(-1, 2)

    corner_img = np.int64(candidates)

    for corners in corner_img:
        x, y = corners.ravel()

        cv2.circle(img, (x, y), 3, [0, 0, 255], -1)

    return candidates, img


def view_img(img):
    cv2.imshow("Image window", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_img(img, img_name, set_dir):
    cv2.imwrite(img_name, img)
    print(f"{set_dir.name}_{img_name} saved successfully!")


def strength_score(points):
    return


def apply_ANMS(
    candidates,
    strength_score,
    n_corners,
    c=1.1,
):

    candidates = np.asanyarray(candidates, dtype=np.float32)
    strength_score = np.asanyarray(strength_score).reshape(-1)

    n_total = candidates.shape[0]
    n_corners_min = min(n_corners, n_total)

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


def get_feature_descriptors(gray_img, feature_pts, patch_size, output_shape):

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


def get_feature_matching(
    desc_1,
    desc_2,
    pts_1,
    pts_2,
    img_1,
    img_2,
    set_dir,
    pair_name="",
    ratio_threshold=0.7,
):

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

    print(f"\n{'='*50}")
    print(f"Feature Matching: {pair_name}")
    print(f"{'='*50}")
    print(f"Total features in image 1: {len(desc_1)}")
    print(f"Total features in image 2: {len(desc_2)}")
    print(f"Good matches found: {len(matched_pairs)}")
    if len(desc_1) > 0:
        print(f"Match ratio: {len(matched_pairs) / len(desc_1) * 100:.2f}%")
    else:
        print("Match ratio: 0.00%")

    save_img(matched_img, f"matching_{set_dir.name}_{pair_name}.png", set_dir=set_dir)

    matched_pts_1 = np.array(
        [pts_1[m.queryIdx] for m in matched_pairs], dtype=np.float32
    )
    matched_pts_2 = np.array(
        [pts_2[m.trainIdx] for m in matched_pairs], dtype=np.float32
    )

    return matched_pairs, matched_pts_1, matched_pts_2


def normalize_points(pts):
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
    pts = np.asarray(pts, dtype=np.float64)
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    proj = (H @ pts_h.T).T
    proj = proj / (proj[:, 2:3] + 1e-12)
    return proj[:, :2]


def ransac_homography(
    matched_pts_1, matched_pts_2, tau=5.0, Nmax=2000, inlier_goal=0.9
):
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
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    # Find the largest contour which represents the stitched area
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    # Crop with a small 2-pixel inward margin to ensure total removal of black pixels
    return img[y + 2 : y + h - 2, x + 2 : x + w - 2]
    # return img[y : y + h, x : x + w]


def create_panorama_reference_frame(images, homographies, reference_idx):
    ref_img = images[reference_idx]
    h_ref, w_ref = ref_img.shape[:2]

    # Calculate global canvas size (same as your current logic)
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

    # Initialize the panorama with the reference image
    panorama = cv2.warpPerspective(
        ref_img, translation @ homographies[reference_idx], (out_w, out_h)
    )

    ####################
    ## Distance blend ##
    ####################

    # Initialize Panorama and a "Global Mask" to track filled areas
    panorama = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    pano_mask = np.zeros((out_h, out_w), dtype=np.uint8)

    # Place the reference image first
    ref_warped = cv2.warpPerspective(
        images[reference_idx], translation @ homographies[reference_idx], (out_w, out_h)
    )

    # Create mask for reference image
    gray_ref = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
    _, ref_mask = cv2.threshold(gray_ref, 1, 255, cv2.THRESH_BINARY)

    # Set base
    panorama[ref_mask > 0] = ref_warped[ref_mask > 0]
    pano_mask[ref_mask > 0] = 255

    ####################
    ## Distance blend ##
    ####################

    # Iterate through images and blend them one by one
    for i in range(len(images)):
        if i == reference_idx or homographies[i] is None:
            continue

        warped = cv2.warpPerspective(
            images[i], translation @ homographies[i], (out_w, out_h)
        )

        # --- NEW SOFT MASKING LOGIC ---
        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        _, binary_mask = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)

        # # Use the soft mask for blending
        panorama = multi_band_blend(panorama, warped, binary_mask)
        # panorama = poisson_blend(panorama, warped, binary_mask)

        # Use distance blending instead of Poisson
        # panorama, pano_mask = distance_blend(panorama, warped, pano_mask, binary_mask)

    return crop_black_borders(panorama)


def save_anms_output(img, anms_candidates):
    corner_img = np.int64(anms_candidates)

    for corners in corner_img:
        x, y = corners.ravel()

        cv2.circle(img, (x, y), 3, [0, 0, 255], -1)

    return img


def main():
    PATCH_SIZE = 41
    OUTPUT_SIZE = 8
    BLOCK_SIZE = 3
    APERTURE_SIZE = 3
    N_CORNERS = 100

    train_root = Path("Data/Train")
    set_folders = sorted(
        [p for p in train_root.iterdir() if p.is_dir()], key=lambda p: p.name
    )

    for set_dir in set_folders:
        print(f"\n{'='*70}\nProcessing {set_dir.name}\n{'='*70}")
        img_files, img_files_gray = read_imgs(str(set_dir))

        if len(img_files) == 0:
            continue

        # focal_length = img_files[0].shape[1] * 0.8
        # focal_length = img_files[0].shape[1] * 1.1
        # focal_length = img_files[0].shape[1] * 1.2

        # Step 0: Pre-warp to cylinder
        cyl_images = []
        cyl_images_gray = []
        focal_length = img_files[0].shape[1] * 1.1

        for i in range(len(img_files)):
            warped_color, _ = cylindrical_warp(img_files[i], focal_length)
            warped_gray, _ = cylindrical_warp(img_files_gray[i], focal_length)
            cyl_images.append(warped_color)
            cyl_images_gray.append(warped_gray)

        if len(img_files) < 2:
            continue

        ALL_DESCRIPTORS = []
        ALL_ANMS_POINTS = []

        # --- STEP 1: FEATURE EXTRACTION ---
        for i in range(len(cyl_images)):
            # Use cylindrical images for corner detection
            candidates, _ = get_corners_using_shi_tomasi(img=cyl_images[i].copy())

            if len(candidates) == 0:
                print(f"No corners in image {i}")
                # Append empty placeholders to keep indices aligned
                ALL_DESCRIPTORS.append(None)
                ALL_ANMS_POINTS.append(None)
                continue

            # ANMS
            candidates_int = np.int32(candidates).reshape(-1, 2)
            eigen_vals = cv2.cornerMinEigenVal(
                cyl_images_gray[i], blockSize=BLOCK_SIZE, ksize=APERTURE_SIZE
            )

            strength = eigen_vals[candidates_int[:, 1], candidates_int[:, 0]]
            anms_pts, _ = apply_ANMS(
                candidates_int.astype(np.float32), strength, N_CORNERS
            )

            # Descriptors
            desc = get_feature_descriptors(
                cyl_images_gray[i], anms_pts, PATCH_SIZE, OUTPUT_SIZE
            )
            ALL_DESCRIPTORS.append(desc)
            ALL_ANMS_POINTS.append(anms_pts)

        # --- STEP 2: SEQUENTIAL MATCHING (Chaining) ---
        n = len(cyl_images)
        reference_idx = n // 2
        pairwise_H = {}
        all_matches_for_ba = []

        for i in range(n - 1):
            matches, pts_i, pts_next = get_feature_matching(
                ALL_DESCRIPTORS[i],
                ALL_DESCRIPTORS[i + 1],
                ALL_ANMS_POINTS[i],
                ALL_ANMS_POINTS[i + 1],
                cyl_images[i],
                cyl_images[i + 1],
                set_dir,
                pair_name=f"Cyl_Seq_{i}_{i+1}",
                ratio_threshold=0.7,
            )

            H_local, inliers = ransac_homography(pts_i, pts_next)
            if inliers is not None and np.sum(inliers) > 10:
                pairwise_H[(i, i + 1)] = H_local
                all_matches_for_ba.append((i, i + 1, pts_i[inliers], pts_next[inliers]))

        # --- STEP 3: INITIAL HOMOGRAPHY PROPAGATION ---
        homographies = [None] * n
        homographies[reference_idx] = np.eye(3)

        # Propagate Right (images index > reference_idx)
        for i in range(reference_idx + 1, n):
            if homographies[i - 1] is not None and (i - 1, i) in pairwise_H:
                # We need H that maps Image(i) -> Image(i-1)
                # You calculated pairwise_H[(i-1, i)] which is (i-1 -> i)
                H_curr_to_prev = np.linalg.inv(pairwise_H[(i - 1, i)])
                homographies[i] = homographies[i - 1] @ H_curr_to_prev

        # Propagate Left (images index < reference_idx)
        for i in range(reference_idx - 1, -1, -1):
            if homographies[i + 1] is not None and (i, i + 1) in pairwise_H:
                # We need H that maps Image(i) -> Image(i+1)
                # Your pairwise_H[(i, i+1)] is already (i -> i+1)
                H_curr_to_next = pairwise_H[(i, i + 1)]
                homographies[i] = homographies[i + 1] @ H_curr_to_next

        # --- STEP 4: BUNDLE ADJUSTMENT ---
        if len(all_matches_for_ba) > 0:
            print("\n--- Running Global Bundle Adjustment ---")
            try:
                # Refine all non-None homographies based on all matches
                homographies = bundle_adjustment_homographies(
                    homographies, all_matches_for_ba, reference_idx
                )
            except Exception as e:
                print(f"BA Failed: {e}")

        # --- STEP 5: FINAL PANORAMA ---
        valid_count = sum(1 for h in homographies if h is not None)
        if valid_count >= 2:
            panorama = create_panorama_reference_frame(
                cyl_images, homographies, reference_idx
            )
            save_img(panorama, f"mypano_{set_dir.name}.png", set_dir=set_dir)


# def main():
#     # Add any Command Line arguments here
#     # Parser = argparse.ArgumentParser()
#     # Parser.add_argument('--NumFeatures', default=100, help='Number of best features to extract from each image, Default:100')

#     # Args = Parser.parse_args()
#     # NumFeatures = Args.NumFeatures

#     DIR_PATH = "Data/Train/Set1"
#     PATCH_SIZE = 41
#     OUTPUT_SIZE = 8

#     ALL_DESCRIPTORS = []
#     ALL_ANMS_POINTS = []
#     BLOCK_SIZE = 3
#     APERTURE_SIZE = 3
#     N_CORNERS = 100  # 2000

#     ALL_SETS_FEATURES = {}

#     train_root = Path("Data/Train")
#     set_folders = sorted(
#         [p for p in train_root.iterdir() if p.is_dir()], key=lambda p: p.name
#     )

#     for set_dir in set_folders:
#         print(f"\n{'='*70}")
#         print(f"Processing {set_dir.name}")
#         print(f"{'='*70}\n")

#         DIR_PATH = str(set_dir)

#         ALL_DESCRIPTORS = []
#         ALL_ANMS_POINTS = []

#         """
#         Read a set of images for Panorama stitching
#         """
#         all_matches_for_ba = []
#         img_files, img_files_gray = read_imgs(DIR_PATH)

#         if len(img_files) < 2:
#             print("Not enough images found to perform matching/stitching.")
#             continue

#         print(f"Found {len(img_files)} images in {set_dir.name}")

#         for i in range(len(img_files)):
#             print(f"\n--- Processing Image {i+1}/{len(img_files)} ---")

#             """
#             Corner Detection
#             Save Corner detection output as corners.png
#             """
#             candidates, img = get_corners_using_shi_tomasi(img=img_files[i].copy())

#             if len(candidates) == 0:
#                 print(f"No corners found in image {i+1}")
#                 continue

#             save_img(img, img_name=f"{set_dir.name}_corner_img{i+1}.png")

#             """
#             Perform ANMS: Adaptive Non-Maximal Suppression
#             Save ANMS output as anms.png
#             """
#             candidates_int = np.int32(candidates).reshape(-1, 2)
#             eigen_vals = cv2.cornerMinEigenVal(
#                 np.float32(img_files_gray[i]), blockSize=BLOCK_SIZE, ksize=APERTURE_SIZE
#             )

#             h, w = eigen_vals.shape
#             mask = (candidates_int[:, 0] < w) & (candidates_int[:, 1] < h)
#             candidates_int = candidates_int[mask]

#             if len(candidates_int) == 0:
#                 print(f"No valid corners for image {i+1}")
#                 continue

#             strength_score = eigen_vals[candidates_int[:, 1], candidates_int[:, 0]]

#             anms_pts, anms_score = apply_ANMS(
#                 candidates=candidates_int.astype(np.float32),
#                 strength_score=strength_score.astype(np.float32),
#                 n_corners=N_CORNERS,
#                 c=1.1,
#             )

#             print(f"ANMS selected {len(anms_pts)} features")

#             anms_img = save_anms_output(img_files[i].copy(), anms_pts)
#             save_img(img=anms_img, img_name=f"{set_dir.name}_anms_img{i+1}.png")

#             """
#             Feature Descriptors
#             Save Feature Descriptor output as FD.png
#             """

#             desc = get_feature_descriptors(
#                 img_files_gray[i],
#                 feature_pts=anms_pts,
#                 patch_size=PATCH_SIZE,
#                 output_shape=OUTPUT_SIZE,
#             )

#             ALL_DESCRIPTORS.append(desc)
#             ALL_ANMS_POINTS.append(anms_pts)

#             fd_img = save_anms_output(img_files[i].copy(), anms_pts)
#             cv2.imwrite(f"{set_dir.name}_FD_img{i+1}.png", fd_img)

#         if len(ALL_DESCRIPTORS) < 2:
#             print(f"Not enough feature sets for {set_dir.name}")
#             continue

#         print(f"\n{'='*70}")
#         print(f"Starting Panorama Stitching for {set_dir.name}")
#         print(f"{'='*70}\n")

#         """
#         Feature Matching
#         Save Feature Matching output as matching.png
#         """

#         reference_idx = len(img_files) // 2
#         print(f"Using image {reference_idx + 1} as reference (middle image)")

#         homographies = [None] * len(img_files)
#         homographies[reference_idx] = np.eye(3)

#         for i in range(len(img_files)):
#             if i == reference_idx:
#                 continue

#             print(
#                 f"\n--- Matching Image {i+1} with reference Image {reference_idx+1} ---"
#             )

#             n = len(img_files)
#             reference_idx = n // 2
#             pairwise_H = {}  # To store local i -> i+1 matrices
#             all_matches_for_ba = []
#             pairwise_H = {}

#             for i in range(len(img_files) - 1):
#                 matches, pts_i, pts_next = get_feature_matching(
#                     ALL_DESCRIPTORS[i],
#                     ALL_DESCRIPTORS[i + 1],
#                     ALL_ANMS_POINTS[i],
#                     ALL_ANMS_POINTS[i + 1],
#                     img_files[i],
#                     img_files[i + 1],
#                     pair_name=f"Sequential_{i}_{i+1}",
#                 )
#             # # Filter matches using RANSAC inliers only
#             H_local, inliers = ransac_homography(pts_i, pts_next)

#             if inliers is not None and np.sum(inliers) > 10:
#                 pairwise_H[(i, i + 1)] = H_local
#                 # Store inliers for Bundle Adjustment later
#                 all_matches_for_ba.append((i, i + 1, pts_i[inliers], pts_next[inliers]))
#             else:
#                 print(f"Warning: Weak link between image {i} and {i+1}")

#             # matches, matched_pts_ref, matched_pts_i = get_feature_matching(
#             #     ALL_DESCRIPTORS[reference_idx],
#             #     ALL_DESCRIPTORS[i],
#             #     ALL_ANMS_POINTS[reference_idx],
#             #     ALL_ANMS_POINTS[i],
#             #     img_files[reference_idx],
#             #     img_files[i],
#             #     pair_name=f"{set_dir.name}_ref{reference_idx+1}_to_Img{i+1}",
#             #     ratio_threshold=0.5,
#             # )

#             # 2. PROPAGATE HOMOGRAPHIES TO REFERENCE FRAME
#             homographies = [None] * n
#             homographies[reference_idx] = np.eye(3)

#             # Propagate Right
#             for i in range(reference_idx + 1, n):
#                 if homographies[i - 1] is not None and (i - 1, i) in pairwise_H:
#                     # To move Img(i) to Ref: H(i->ref) = H(i-1->ref) @ H(i->i-1)
#                     # Since pairwise_H[(i-1, i)] is (i-1 -> i), we invert it
#                     homographies[i] = homographies[i - 1] @ np.linalg.inv(
#                         pairwise_H[(i - 1, i)]
#                     )

#             # Propagate Left
#             for i in range(reference_idx - 1, -1, -1):
#                 if homographies[i + 1] is not None and (i, i + 1) in pairwise_H:
#                     # H(i->ref) = H(i+1->ref) @ H(i->i+1)
#                     homographies[i] = homographies[i + 1] @ pairwise_H[(i, i + 1)]

#             if len(matches) < 10:
#                 print(f"Not enough matches for image {i+1}, skipping...")
#                 continue

#             """
#             Refine: RANSAC, Estimate Homography
#             """
#             homographies = bundle_adjustment_homographies(
#                 homographies, all_matches_for_ba
#             )
#             # H, inliers = ransac_homography(
#             #     matched_pts_ref, matched_pts_i, tau=5.0, Nmax=3000, inlier_goal=0.85
#             # )

#             # 3. GLOBAL BUNDLE ADJUSTMENT
#             if len(all_matches_for_ba) > 0:
#                 print("\n--- Running Global Bundle Adjustment ---")
#                 try:
#                     homographies = bundle_adjustment_homographies(
#                         homographies, all_matches_for_ba
#                     )
#                     print("Bundle Adjustment successfully refined homographies.")
#                 except Exception as e:
#                     print(f"Bundle Adjustment failed: {e}. Using initial guesses.")

#             # 4. FINAL PANORAMA CREATION
#             valid_count = sum(1 for h in homographies if h is not None)
#             if valid_count >= 2:
#                 print(f"\nCreating panorama with {valid_count} images...")
#                 panorama = create_panorama_reference_frame(
#                     img_files, homographies, reference_idx
#                 )
#                 save_img(panorama, f"mypano_{set_dir.name}.png")
#             else:
#                 print("Error: Not enough valid connections to stitch.")

#         #     if H is None or inliers is None:
#         #         print(f"RANSAC failed for Img{i+1}")
#         #         continue

#         #     inlier_count = int(np.sum(inliers))
#         #     print(f"RANSAC inliers: {inlier_count}/{len(matches)}")

#         #     if inlier_count < 10:
#         #         print(f"RANSAC inliers too low for Img{i+1}: {inlier_count}")
#         #         continue

#         #     homographies[i] = np.linalg.inv(H)
#         #     # homographies[i] = H

#         #     inlier_matches = [m for k, m in enumerate(matches) if inliers[k]]

#         #     kp_ref = [
#         #         cv2.KeyPoint(float(p[0]), float(p[1]), 1)
#         #         for p in ALL_ANMS_POINTS[reference_idx]
#         #     ]
#         #     kp_i = [
#         #         cv2.KeyPoint(float(p[0]), float(p[1]), 1) for p in ALL_ANMS_POINTS[i]
#         #     ]

#         #     inlier_img = cv2.drawMatches(
#         #         img1=img_files[reference_idx],
#         #         keypoints1=kp_ref,
#         #         img2=img_files[i],
#         #         keypoints2=kp_i,
#         #         matches1to2=inlier_matches,
#         #         outImg=None,
#         #         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
#         #     )

#         #     save_img(
#         #         inlier_img,
#         #         f"{set_dir.name}_ransac_inliers_ref{reference_idx+1}_to_Img{i+1}.png",
#         #     )

#         # """
#         # Image Warping + Blending
#         # Save Panorama output as mypano.png
#         # """
#         # valid_homographies = sum(1 for h in homographies if h is not None)
#         # print(f"\nValid homographies computed: {valid_homographies}/{len(img_files)}")

#         # if valid_homographies < 2:
#         #     print("Not enough valid homographies for panorama creation")
#         #     continue

#         # print("\nCreating final panorama...")
#         # panorama = create_panorama_reference_frame(
#         #     img_files, homographies, reference_idx
#         # )

#         # save_img(panorama, f"mypano_{set_dir.name}.png")
#         # print(f"\nFinal panorama saved: mypano_{set_dir.name}.png")
#         # print(f"Final panorama size: {panorama.shape[1]}x{panorama.shape[0]}")

#         # ALL_SETS_FEATURES[set_dir.name] = {
#         #     "descriptors": ALL_DESCRIPTORS,
#         #     "anms_points": ALL_ANMS_POINTS,
#         # }


if __name__ == "__main__":
    main()
