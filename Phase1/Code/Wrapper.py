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
    for ext in ["*.jpg", "*.jpeg"]:
        for file_path in Path(DIR_PATH).rglob(ext):
            try:
                # Open the image file. Image.open works directly with Path objects.
                img = cv2.imread(file_path)
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img_gray32 = np.float32(img_gray)
                img_files_gray.append(img_gray32)
                img_files.append(img)
                print(f"Read image: {file_path.name}")
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

    return img_files, img_files_gray


def get_corners_from_harris(img, gray):

    # Harris expects float32
    gray_f32 = np.float32(gray)

    block_size = 3
    ksize = 3
    k = 0.04

    # Before dilation: raw Harris response
    dst_before = cv2.cornerHarris(gray_f32, block_size, ksize, k)

    # After dilation: make an explicit copy to keep "before"
    dst_after = cv2.dilate(dst_before, None)

    # Difference (change caused by dilation)
    dst_diff = dst_after - dst_before

    # Visualize corners on the RGB image for both cases
    img_before = img.copy()
    img_after = img.copy()

    thresh_ratio = 0.01
    img_before[dst_before > thresh_ratio * dst_before.max()] = [0, 0, 255]
    img_after[dst_after > thresh_ratio * dst_after.max()] = [0, 0, 255]

    # Show response maps (grayscale) and overlaid corners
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
    num_corners = 5
    quality_val = 0.01  # minimum quality of corners
    min_dist_between_corners = 0.01

    # num_corners = 10000
    # quality_val = 0.01  # minimum quality of corners
    # min_dist_between_corners = 0.01

    candidates = cv2.goodFeaturesToTrack(
        gray_img, num_corners, quality_val, min_dist_between_corners
    )

    corner_img = np.int64(candidates)

    # Plot the points
    for corners in corner_img:
        x, y = corners.ravel()  # Ravel does multi-dimension array to 1D

        # Circlling the corners in green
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


# def apply_ANMS(
#     candidates,
#     strength_score,
#     n_corners,
#     c=1.1,
# ):

#     candidates = np.asanyarray(candidates, dtype=np.float32)
#     strength_score = np.asanyarray(strength_score).reshape(-1)

#     n_total = candidates.shape[0]
#     n_corners_min = min(n_corners, n_total)

#     r = np.full((n_total,), np.inf, dtype=np.float32)

#     iter_ = 0

#     for i in range(0, n_corners_min):
#         xi, yi = candidates[i]
#         # iter_ += 1
#         for j in range(0, n_corners_min):
#             if j == i:
#                 continue
#             print(strength_score[j], strength_score[i])

#             if strength_score[j] > strength_score[i]:
#                 xj, yj = candidates[j]
#                 dx = xj - xi
#                 dy = yj - yi
#                 ED = dx**2 + dy**2

#                 if ED < r_init:
#                     r_init = ED
#             else:
#                 continue

#         r_i[i] = r_init

#     # for r_iter in r:

#     # inf_range = range(0, np.inf)

#     # for i in range(1, n_corners):
#     #     for j in range(1, n_corners):
#     #         if candidates[j, j] > candidates[i, i]:
#     #             ED = ()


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

            # print(strength_score[j], strength_score[i])

            if strength_score[j] > strength_score[i]:
                xj, yj = candidates[j]
                dx = xj - xi
                dy = yj - yi
                ED = dx * dx + dy * dy
                if ED < r_i:
                    r_i = ED
            else:
                continue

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

        # Shift coordinates due to padding
        x_pad, y_pad = x + half_patch, y + half_patch

        patch = padding[
            y_pad - half_patch : y_pad + half_patch,
            x_pad - half_patch : x_pad + half_patch,
        ]

        blurred_patch = cv2.GaussianBlur(patch, (5, 5), 0)
        subsample = cv2.resize(
            blurred_patch, (output_shape, output_shape), interpolation=cv2.INTER_LINEAR
        )

        feature_vec = subsample.reshape(64, 1)
        mean, std = np.mean(feature_vec), np.std(feature_vec)
        feature_vec = (feature_vec - mean) / (std + 1e-7)  # Avoid division by zero

        descriptors.append(feature_vec)

    return np.array(descriptors)


def get_feature_matching(
    desc_1, desc_2, pts_1, pts_2, img_1, img_2, ratio_threshold=0.7
):
    """
    desc1: Descriptors from Image 1 (N x 64)
    desc2: Descriptors from Image 2 (M x 64)
    pts1: ANMS coordinates for Image 1
    pts2: ANMS coordinates for Image 2
    """

    matched_pairs = []  # To store (index_in_desc1, index_in_desc2)

    # Compute SSD between point i in Image 1 and ALL points in Image 2
    desc_1_reshaped = desc_1.reshape(desc_1.shape[0], -1)
    desc_2_reshaped = desc_2.reshape(desc_2.shape[0], -1)

    for i in range(len(desc_1)):
        diff = desc_1[i] - desc_2
        ssd = np.sum(diff**2, axis=1)

    sorted_ssds = np.argsort(ssd)
    best_idx = sorted_ssds[0]
    second_best_idx = sorted_ssds[1]

    if ssd[best_idx] < ratio_threshold * ssd[second_best_idx]:
        matched_pairs.append(
            cv2.DMatch(_queryIdx=i, _trainIdx=best_idx, _distance=ssd[best_idx])
        )

    # Convert the pts to cv2.KeyPoint objects for drawMatches to read
    kp_1 = (cv2.KeyPoint(p[0], p[1], 1) for p in pts_1)
    kp_2 = (cv2.KeyPoint(p[0], p[1], 1) for p in pts_2)

    matched_img = cv2.drawMatches(
        img1=img_1,
        keypoints1=kp_1,
        img2=img_2,
        keypoints2=kp_2,
        matches1to2=matched_pairs,
        outImg=None,
        flags=2,
    )

    cv2.imshow("Matches", matched_img)
    cv2.waitKey(0)

    return matched_pairs


def save_anms_output(img, anms_candidates):
    corner_img = np.int64(anms_candidates)

    # Plot the points
    for corners in corner_img:
        x, y = corners.ravel()  # Ravel does multi-dimension array to 1D

        # Circlling the corners in green
        cv2.circle(img, (x, y), 3, [0, 0, 255], -1)

    return img


def main():
    # Add any Command Line arguments here
    # Parser = argparse.ArgumentParser()
    # Parser.add_argument('--NumFeatures', default=100, help='Number of best features to extract from each image, Default:100')

    # Args = Parser.parse_args()
    # NumFeatures = Args.NumFeatures

    # All the variables are declared here
    DIR_PATH = "Data/Train/Set1"
    PATCH_SIZE = 41
    OUTPUT_SIZE = 8

    # To store descriptors and points for matching
    ALL_DESCRIPTORS = []
    ALL_ANMS_POINTS = []
    BLOCK_SIZE = 3
    APERTURE_SIZE = 3
    N_CORNERS = 1000

    img_files, img_files_gray = read_imgs(DIR_PATH)

    if len(img_files) < 2:
        print("Not enough images found to perform matching/stitching.")
        return

    # Processing Images
    for i in range(len(img_files)):
        print(f"--- Processing Image {i+1} ---")

        """
        Read a set of images for Panorama stitching
        """
        read_imgs(DIR_PATH="Data/Train/Set1")

        """
        Corner Detection
        Save Corner detection output as corners.png
        """
        # candidates, img = get_corners_using_shi_tomasi(img=img_files[1])
        candidates, img = get_corners_from_harris(
            img=img_files[i].copy(), gray=img_files_gray[i]
        )
        view_img(img)
        save_img(img, img_name="corner.jpg")

        """
        Perform ANMS: Adaptive Non-Maximal Suppression
        Save ANMS output as anms.png
        """
        # Prepare for ANMS
        candidates_int = np.int32(candidates).reshape(-1, 2)
        eigen_vals = cv2.cornerMinEigenVal(
            np.float32(img_files_gray[i]), blockSize=BLOCK_SIZE, ksize=APERTURE_SIZE
        )

        h, w = eigen_vals.shape
        mask = (candidates_int[:, 0] < w) & (candidates_int[:, 1] < h)
        candidates_int = candidates_int[mask]

        strength_score = eigen_vals[candidates_int[:, 1], candidates_int[:, 0]]

        # c is supression constant
        anms_pts, anms_score = apply_ANMS(
            candidates=candidates_int.astype(np.float32),
            strength_score=strength_score.astype(np.float32),
            n_corners=N_CORNERS,  # Reduced for speed/clarity
            c=1.1,
        )

        anms_img = save_anms_output(img_files[1], anms_pts)
        save_img(img=anms_img, img_name="anms_img.jpg")
        # apply_ANMS(img_files[1], candidates, n_corners, block_size, k_size)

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

        anms_vis = save_anms_output(img_files[i].copy(), anms_pts)
        cv2.imwrite(f"anms_img_{i+1}.jpg", anms_vis)

        """
        Feature Matching
        Save Feature Matching output as matching.png
        """
        # 3. Feature Matching (Run on pairs: 1-2, 2-3)
    for i in range(len(img_files) - 1):
        print(f"--- Matching Image {i+1} and Image {i+2} ---")

        # This calls your placeholder function
        # You will need to implement the actual matching logic inside get_feature_matching
        get_feature_matching(
            ALL_DESCRIPTORS[i],
            ALL_DESCRIPTORS[i + 1],
            ALL_ANMS_POINTS[i],
            ALL_ANMS_POINTS[i + 1],
            img_files[i],
            img_files[i + 1],
        )

        """
        Refine: RANSAC, Estimate Homography
        """

        """
        Image Warping + Blending
        Save Panorama output as mypano.png
        """


if __name__ == "__main__":
    main()
