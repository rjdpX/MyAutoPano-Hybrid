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
    num_corners = 1000
    quality_val = 0.01
    min_dist_between_corners = 10

    candidates = cv2.goodFeaturesToTrack(
        gray_img, num_corners, quality_val, min_dist_between_corners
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


def save_img(img, img_name):
    cv2.imwrite(img_name, img)
    print(f"{img_name} saved successfully!")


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

    for i in range(0, n_corners_min):
        r_i = np.inf
        xi, yi = candidates[i]

        for j in range(0, n_corners_min):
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

    order = np.argsort(r[:n_corners_min])[::-1]
    keep = order[: min(n_corners_min, n_corners)]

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
    desc_1, desc_2, pts_1, pts_2, img_1, img_2, ratio_threshold=0.7, pair_name=""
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

    save_img(matched_img, f"matching_{pair_name}.png")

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


def crop_black_borders(img, threshold=5):
    
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    coords = cv2.findNonZero(thresh)
    
    if coords is None:
        return img
    
    x, y, w, h = cv2.boundingRect(coords)
    
    margin = 5
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(img.shape[1] - x, w + 2*margin)
    h = min(img.shape[0] - y, h + 2*margin)
    
    cropped = img[y:y+h, x:x+w]
    
    return cropped


def create_panorama_reference_frame(images, homographies, reference_idx):
    
    ref_img = images[reference_idx]
    h_ref, w_ref = ref_img.shape[:2]
    
    all_corners = []
    
    ref_corners = np.float32([[0, 0], [0, h_ref], [w_ref, h_ref], [w_ref, 0]]).reshape(-1, 1, 2)
    all_corners.append(ref_corners)
    
    for i, img in enumerate(images):
        if i == reference_idx:
            continue
            
        h, w = img.shape[:2]
        corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
        
        if homographies[i] is not None:
            transformed_corners = cv2.perspectiveTransform(corners, homographies[i])
            all_corners.append(transformed_corners)
    
    all_corners = np.concatenate(all_corners, axis=0)
    
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    
    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    
    output_width = x_max - x_min
    output_height = y_max - y_min
    
    panorama = np.zeros((output_height, output_width, 3), dtype=np.uint8)
    
    ref_warped = cv2.warpPerspective(ref_img, translation, (output_width, output_height))
    mask_ref = (ref_warped.sum(axis=2) > 0).astype(np.uint8)
    panorama = ref_warped.copy()
    
    for i, img in enumerate(images):
        if i == reference_idx:
            continue
            
        if homographies[i] is None:
            continue
        
        H_combined = translation @ homographies[i]
        
        warped = cv2.warpPerspective(img, H_combined, (output_width, output_height))
        
        mask_warped = (warped.sum(axis=2) > 0).astype(np.uint8)
        mask_overlap = mask_ref & mask_warped
        
        mask_ref_only = mask_ref & (~mask_warped)
        mask_warped_only = mask_warped & (~mask_ref)
        
        panorama[mask_warped_only > 0] = warped[mask_warped_only > 0]
        
        if np.any(mask_overlap):
            mask_ref_dist = cv2.distanceTransform((mask_ref * 255).astype(np.uint8), cv2.DIST_L2, 5)
            mask_warped_dist = cv2.distanceTransform((mask_warped * 255).astype(np.uint8), cv2.DIST_L2, 5)
            
            total_dist = mask_ref_dist + mask_warped_dist + 1e-7
            weight_ref = (mask_ref_dist / total_dist)[:, :, np.newaxis]
            weight_warped = (mask_warped_dist / total_dist)[:, :, np.newaxis]
            
            blended = (weight_ref * panorama.astype(np.float32) + 
                      weight_warped * warped.astype(np.float32))
            
            panorama[mask_overlap > 0] = blended[mask_overlap > 0].astype(np.uint8)
        
        mask_ref = mask_ref | mask_warped
    
    panorama = crop_black_borders(panorama, threshold=5)
    
    return panorama


def save_anms_output(img, anms_candidates):
    corner_img = np.int64(anms_candidates)

    for corners in corner_img:
        x, y = corners.ravel()

        cv2.circle(img, (x, y), 3, [0, 0, 255], -1)

    return img


def main():
    # Add any Command Line arguments here
    # Parser = argparse.ArgumentParser()
    # Parser.add_argument('--NumFeatures', default=100, help='Number of best features to extract from each image, Default:100')

    # Args = Parser.parse_args()
    # NumFeatures = Args.NumFeatures

    DIR_PATH = "Data/Train/Set1"
    PATCH_SIZE = 41
    OUTPUT_SIZE = 8

    ALL_DESCRIPTORS = []
    ALL_ANMS_POINTS = []
    BLOCK_SIZE = 3
    APERTURE_SIZE = 3
    N_CORNERS = 100 #2000

    ALL_SETS_FEATURES = {}

    train_root = Path("Data/Train")
    set_folders = sorted(
        [p for p in train_root.iterdir() if p.is_dir()], key=lambda p: p.name
    )

    for set_dir in set_folders:
        print(f"\n{'='*70}")
        print(f"Processing {set_dir.name}")
        print(f"{'='*70}\n")

        DIR_PATH = str(set_dir)

        ALL_DESCRIPTORS = []
        ALL_ANMS_POINTS = []

        """
        Read a set of images for Panorama stitching
        """
        img_files, img_files_gray = read_imgs(DIR_PATH)

        if len(img_files) < 2:
            print("Not enough images found to perform matching/stitching.")
            continue

        print(f"Found {len(img_files)} images in {set_dir.name}")

        for i in range(len(img_files)):
            print(f"\n--- Processing Image {i+1}/{len(img_files)} ---")

            """
            Corner Detection
            Save Corner detection output as corners.png
            """
            candidates, img = get_corners_using_shi_tomasi(img=img_files[i].copy())

            if len(candidates) == 0:
                print(f"No corners found in image {i+1}")
                continue

            save_img(img, img_name=f"{set_dir.name}_corner_img{i+1}.png")

            """
            Perform ANMS: Adaptive Non-Maximal Suppression
            Save ANMS output as anms.png
            """
            candidates_int = np.int32(candidates).reshape(-1, 2)
            eigen_vals = cv2.cornerMinEigenVal(
                np.float32(img_files_gray[i]), blockSize=BLOCK_SIZE, ksize=APERTURE_SIZE
            )

            h, w = eigen_vals.shape
            mask = (candidates_int[:, 0] < w) & (candidates_int[:, 1] < h)
            candidates_int = candidates_int[mask]

            if len(candidates_int) == 0:
                print(f"No valid corners for image {i+1}")
                continue

            strength_score = eigen_vals[candidates_int[:, 1], candidates_int[:, 0]]

            anms_pts, anms_score = apply_ANMS(
                candidates=candidates_int.astype(np.float32),
                strength_score=strength_score.astype(np.float32),
                n_corners=N_CORNERS,
                c=1.1,
            )

            print(f"ANMS selected {len(anms_pts)} features")

            anms_img = save_anms_output(img_files[i].copy(), anms_pts)
            save_img(img=anms_img, img_name=f"{set_dir.name}_anms_img{i+1}.png")

            """
            Feature Descriptors
            Save Feature Descriptor output as FD.png
            """

            desc = get_feature_descriptors(
                img_files_gray[i],
                feature_pts=anms_pts,
                patch_size=PATCH_SIZE,
                output_shape=OUTPUT_SIZE,
            )

            ALL_DESCRIPTORS.append(desc)
            ALL_ANMS_POINTS.append(anms_pts)

            fd_img = save_anms_output(img_files[i].copy(), anms_pts)
            cv2.imwrite(f"{set_dir.name}_FD_img{i+1}.png", fd_img)

        if len(ALL_DESCRIPTORS) < 2:
            print(f"Not enough feature sets for {set_dir.name}")
            continue

        print(f"\n{'='*70}")
        print(f"Starting Panorama Stitching for {set_dir.name}")
        print(f"{'='*70}\n")

        """
        Feature Matching
        Save Feature Matching output as matching.png
        """
        
        reference_idx = len(img_files) // 2
        print(f"Using image {reference_idx + 1} as reference (middle image)")
        
        homographies = [None] * len(img_files)
        homographies[reference_idx] = np.eye(3)
        
        for i in range(len(img_files)):
            if i == reference_idx:
                continue
                
            print(f"\n--- Matching Image {i+1} with reference Image {reference_idx+1} ---")
            
            matches, matched_pts_ref, matched_pts_i = get_feature_matching(
                ALL_DESCRIPTORS[reference_idx],
                ALL_DESCRIPTORS[i],
                ALL_ANMS_POINTS[reference_idx],
                ALL_ANMS_POINTS[i],
                img_files[reference_idx],
                img_files[i],
                pair_name=f"{set_dir.name}_ref{reference_idx+1}_to_Img{i+1}",
                ratio_threshold=0.75,
            )
            
            if len(matches) < 10:
                print(f"Not enough matches for image {i+1}, skipping...")
                continue

            """
            Refine: RANSAC, Estimate Homography
            """
            H, inliers = ransac_homography(
                matched_pts_ref, matched_pts_i, tau=5.0, Nmax=3000, inlier_goal=0.85
            )

            if H is None or inliers is None:
                print(f"RANSAC failed for Img{i+1}")
                continue

            inlier_count = int(np.sum(inliers))
            print(f"RANSAC inliers: {inlier_count}/{len(matches)}")

            if inlier_count < 10:
                print(f"RANSAC inliers too low for Img{i+1}: {inlier_count}")
                continue
            
            homographies[i] = np.linalg.inv(H)
            
            inlier_matches = [m for k, m in enumerate(matches) if inliers[k]]

            kp_ref = [cv2.KeyPoint(float(p[0]), float(p[1]), 1) for p in ALL_ANMS_POINTS[reference_idx]]
            kp_i = [
                cv2.KeyPoint(float(p[0]), float(p[1]), 1)
                for p in ALL_ANMS_POINTS[i]
            ]

            inlier_img = cv2.drawMatches(
                img1=img_files[reference_idx],
                keypoints1=kp_ref,
                img2=img_files[i],
                keypoints2=kp_i,
                matches1to2=inlier_matches,
                outImg=None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )

            save_img(
                inlier_img, f"{set_dir.name}_ransac_inliers_ref{reference_idx+1}_to_Img{i+1}.png"
            )

        """
        Image Warping + Blending
        Save Panorama output as mypano.png
        """
        valid_homographies = sum(1 for h in homographies if h is not None)
        print(f"\nValid homographies computed: {valid_homographies}/{len(img_files)}")
        
        if valid_homographies < 2:
            print("Not enough valid homographies for panorama creation")
            continue
        
        print("\nCreating final panorama...")
        panorama = create_panorama_reference_frame(img_files, homographies, reference_idx)

        save_img(panorama, f"mypano_{set_dir.name}.png")
        print(f"\nFinal panorama saved: mypano_{set_dir.name}.png")
        print(f"Final panorama size: {panorama.shape[1]}x{panorama.shape[0]}")

        ALL_SETS_FEATURES[set_dir.name] = {
            "descriptors": ALL_DESCRIPTORS,
            "anms_points": ALL_ANMS_POINTS,
        }


if __name__ == "__main__":
    main()