#!/usr/bin/env python3
"""
Phase 2 Wrapper (PURE DL ORDERING + PURE DL HOMOGRAPHY)
------------------------------------------------------
- No classical features/corners/descriptors/matching.
- Uses only HomographyNet predictions to:
  (1) compute pairwise overlap score between every image pair
  (2) estimate pairwise homography i->j
  (3) build an image order (like the classical all-pairs matching count)
  (4) stitch along that order

Requires:
  pip install kornia

Run:
  python3 wrapper_dl_only_allpairs.py \
    --ImagePath /path/to/images \
    --ModelPath /path/to/best.pt \
    --OutputPath pano.png \
    --ResizeScale 0.25 \
    --Device cuda
"""

import argparse
import glob
import os
import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import cv2
import torch
import kornia as K
import kornia.geometry.transform as KT

from Network.Network import Homographynet  # uses only the network


# =========================
# Utilities
# =========================

PATCH = 128
HALF = PATCH // 2
BIG = 1e6

def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"([0-9]+)", s)]

def read_images(image_path: str) -> List[np.ndarray]:
    if Path(image_path).is_dir():
        files = []
        for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]:
            files.extend(glob.glob(str(Path(image_path) / ext)))
    else:
        files = glob.glob(image_path)
    if not files:
        raise FileNotFoundError(f"No images found in: {image_path}")
    files = sorted(files, key=natural_sort_key)

    imgs = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"[WARN] Could not read {f}")
            continue
        imgs.append(img)
        print(f"Loaded: {Path(f).name} - Shape: {img.shape}")
    if len(imgs) < 2:
        raise RuntimeError("Need at least 2 images.")
    return imgs

def to_gray_u8(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 3:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr

def safe_patch(gray: np.ndarray, x0: int, y0: int, size: int) -> Optional[np.ndarray]:
    """Extract patch by top-left (x0,y0) of size x size; return None if OOB."""
    h, w = gray.shape[:2]
    if x0 < 0 or y0 < 0 or (x0 + size) > w or (y0 + size) > h:
        return None
    return gray[y0:y0+size, x0:x0+size]

def is_valid_H(H: Optional[np.ndarray]) -> bool:
    if H is None:
        return False
    if H.shape != (3, 3):
        return False
    if not np.isfinite(H).all():
        return False
    if abs(float(H[2, 2])) < 1e-9:
        return False
    return True


# =========================
# Pure DL Pairwise Estimator
# =========================

class PureDLHomography:
    """
    Given two images A and B, estimate:
      - score(A,B): lower is better overlap/alignment
      - H(A->B)
    Using ONLY HomographyNet + RANSAC on patch-corner correspondences + photometric score.
    """
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model = Homographynet(in_channels=2).to(self.device)

        ckpt = torch.load(model_path, map_location=self.device)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

        base = np.array([[0, 0],
                         [PATCH - 1, 0],
                         [PATCH - 1, PATCH - 1],
                         [0, PATCH - 1]], dtype=np.float32)
        self.base = torch.from_numpy(base).to(self.device).unsqueeze(0)  # (1,4,2)

        print(f"[INFO] Model loaded: {model_path}")
        print(f"[INFO] Using device: {self.device}")

    @torch.no_grad()
    def _predict_h4pt_batch(self, PA_u8: np.ndarray, PB_u8_batch: np.ndarray) -> torch.Tensor:
        """
        PA_u8: (128,128) uint8
        PB_u8_batch: (N,128,128) uint8
        returns: (N,8) torch
        """
        pA = torch.from_numpy(PA_u8.astype(np.float32) / 255.0).view(1, 1, PATCH, PATCH).to(self.device)
        pB = torch.from_numpy(PB_u8_batch.astype(np.float32) / 255.0).view(-1, 1, PATCH, PATCH).to(self.device)
        pA_rep = pA.expand(pB.shape[0], -1, -1, -1)
        stacked = torch.cat([pA_rep, pB], dim=1)  # (N,2,128,128)
        out = self.model(stacked)  # (N,8)
        out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
        return out

    @torch.no_grad()
    def _photometric_err_gpu(self, PA_u8: np.ndarray, PB_u8_batch: np.ndarray, h4pt: torch.Tensor) -> torch.Tensor:
        """
        Compute mean absolute photometric error after warping PA -> PB using predicted homography.
        Returns err per candidate (N,)
        """
        N = PB_u8_batch.shape[0]
        PA = torch.from_numpy(PA_u8.astype(np.float32) / 255.0).to(self.device).view(1, 1, PATCH, PATCH)
        PB = torch.from_numpy(PB_u8_batch.astype(np.float32) / 255.0).to(self.device).view(N, 1, PATCH, PATCH)

        h4 = h4pt.view(N, 4, 2)
        src = self.base.expand(N, -1, -1)
        dst = src + h4
        H = K.geometry.homography.find_homography_dlt(src, dst)  # (N,3,3)

        PA_rep = PA.expand(N, -1, -1, -1)
        warped = KT.warp_perspective(PA_rep, H, dsize=(PATCH, PATCH), align_corners=True)

        ones = torch.ones_like(PA_rep)
        ones_w = KT.warp_perspective(ones, H, dsize=(PATCH, PATCH), align_corners=True)
        mask = (ones_w > 0.9).float()

        denom = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        err = torch.abs((warped - PB) * mask).sum(dim=(1, 2, 3)) / denom
        err = torch.where(torch.isfinite(err), err, torch.full_like(err, float(BIG)))
        return err

    def estimate_pair(
        self,
        imgA: np.ndarray,
        imgB: np.ndarray,
        *,
        grid_n: int = 6,
        jitter: int = 6,
        search_radius: int = 70,
        search_step: int = 14,
        candidates_cap: int = 140,
        min_patch_mean: float = 5.0,
        keep_top_k: int = 120,
        ransac_reproj: float = 3.0,
        batch_size: int = 64,
    ) -> Tuple[float, np.ndarray]:
        """
        Returns:
          score (lower=better), H(A->B)
        """
        gA = to_gray_u8(imgA)
        gB = to_gray_u8(imgB)
        h, w = gA.shape[:2]

        xs = np.linspace(HALF + 10, w - HALF - 10, grid_n).astype(int).tolist()
        ys = np.linspace(HALF + 10, h - HALF - 10, grid_n).astype(int).tolist()

        dxs = list(range(-search_radius, search_radius + 1, search_step))
        dys = list(range(-search_radius, search_radius + 1, search_step))
        offsets = [(dx, dy) for dy in dys for dx in dxs]
        if len(offsets) > candidates_cap:
            pick = np.random.choice(len(offsets), size=candidates_cap, replace=False)
            offsets = [offsets[i] for i in pick]

        base_np = np.array([[0, 0],
                            [PATCH - 1, 0],
                            [PATCH - 1, PATCH - 1],
                            [0, PATCH - 1]], dtype=np.float32)

        scored = []  # list of (best_err, src4, dst4)
        # We do: for each anchor patch in A, search candidate patches in B around it
        for cy in ys:
            for cx in xs:
                # jitter anchor center
                cxj = cx + int(np.random.randint(-jitter, jitter + 1))
                cyj = cy + int(np.random.randint(-jitter, jitter + 1))
                xA = cxj - HALF
                yA = cyj - HALF

                PA = safe_patch(gA, xA, yA, PATCH)
                if PA is None or float(PA.mean()) < min_patch_mean:
                    continue

                # build candidate patches in B
                PB_list = []
                meta = []
                for dx, dy in offsets:
                    xB = xA + dx
                    yB = yA + dy
                    PB = safe_patch(gB, xB, yB, PATCH)
                    if PB is None or float(PB.mean()) < min_patch_mean:
                        continue
                    PB_list.append(PB)
                    meta.append((xB, yB))

                if len(PB_list) < 8:
                    continue

                PB_stack = np.stack(PB_list, axis=0).astype(np.uint8)

                # run in batches on GPU
                best_err = float(BIG)
                best_src4 = None
                best_dst4 = None

                for s in range(0, PB_stack.shape[0], batch_size):
                    PB_b = PB_stack[s:s+batch_size]
                    h4pt = self._predict_h4pt_batch(PA, PB_b)
                    err = self._photometric_err_gpu(PA, PB_b, h4pt)

                    bi = int(torch.argmin(err).item())
                    e = float(err[bi].item())
                    if np.isfinite(e) and e < best_err:
                        best_err = e
                        h4 = h4pt[bi].view(4, 2).detach().cpu().numpy().astype(np.float32)
                        xB, yB = meta[s + bi]

                        src4 = base_np + np.array([xA, yA], dtype=np.float32)
                        dst4 = base_np + np.array([xB, yB], dtype=np.float32) + h4

                        if np.isfinite(src4).all() and np.isfinite(dst4).all():
                            best_src4 = src4
                            best_dst4 = dst4

                if best_src4 is not None and np.isfinite(best_err):
                    scored.append((best_err, best_src4, best_dst4))

        if len(scored) < 4:
            return float(BIG), np.eye(3, dtype=np.float32)

        scored.sort(key=lambda t: t[0])
        scored = scored[:min(keep_top_k, len(scored))]

        src_all = np.vstack([t[1] for t in scored]).astype(np.float32)
        dst_all = np.vstack([t[2] for t in scored]).astype(np.float32)

        if not np.isfinite(src_all).all() or not np.isfinite(dst_all).all():
            return float(BIG), np.eye(3, dtype=np.float32)

        H, _ = cv2.findHomography(src_all, dst_all, cv2.RANSAC, ransac_reproj)
        if not is_valid_H(H):
            return float(BIG), np.eye(3, dtype=np.float32)

        H = H.astype(np.float32)
        H = H / (H[2, 2] + 1e-12)

        score = float(np.median([t[0] for t in scored]))  # robust score
        if not np.isfinite(score):
            score = float(BIG)
        return score, H


# =========================
# Deep-only ordering (all pairs)
# =========================

def estimate_order_allpairs_dl(
    estimator: PureDLHomography,
    images: List[np.ndarray],
    *,
    order_resize: float = 0.20,
    params: Dict,
) -> Tuple[List[int], np.ndarray]:
    """
    Like your classical code: compute something for every i<->j.
    Here: compute deep-only overlap score for each directed pair i->j.
    Returns:
      order list, score matrix (n,n)
    """
    n = len(images)

    small = []
    for im in images:
        if order_resize != 1.0:
            sm = cv2.resize(im, None, fx=order_resize, fy=order_resize, interpolation=cv2.INTER_AREA)
        else:
            sm = im
        small.append(sm)

    scores = np.full((n, n), float(BIG), dtype=np.float32)

    print("\n[ORDER] Deep-only all-pairs scoring...")
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            s, _ = estimator.estimate_pair(small[i], small[j], **params)
            if not np.isfinite(s):
                s = float(BIG)
            scores[i, j] = s
            print(f"  score {i}->{j}: {s:.4f}")

    # Start node = best "hub": lowest sum of best few outgoing scores
    Kbest = min(3, n - 1)
    hub = None
    hub_val = float(BIG)
    for i in range(n):
        row = scores[i].copy()
        row[i] = float(BIG)
        best = np.sort(row)[:Kbest]
        v = float(np.sum(best))
        if v < hub_val:
            hub_val = v
            hub = i

    order = [hub]
    used = {hub}
    print(f"\n[ORDER] Start(hub) = {hub}  (hub_score={hub_val:.4f})")

    # Greedy like your classical order builder
    while len(order) < n:
        cur = order[-1]
        best_j = None
        best_s = float(BIG)
        for j in range(n):
            if j in used:
                continue
            s = float(scores[cur, j])
            if s < best_s:
                best_s = s
                best_j = j

        if best_j is None:
            for j in range(n):
                if j not in used:
                    order.append(j)
                    used.add(j)
            break

        order.append(best_j)
        used.add(best_j)
        print(f"[ORDER] + {best_j}  (score={best_s:.4f})")

    print(f"\n[ORDER] Final order: {order}")
    return order, scores


# =========================
# Stitching (no classical matching)
# =========================

def stitch_pair(img_base: np.ndarray, img_next: np.ndarray, H_next_to_base: np.ndarray) -> np.ndarray:
    """
    Warp img_next into img_base coords using H_next_to_base and feather blend.
    (Same style as your previous stitcher, simplified)
    """
    h1, w1 = img_base.shape[:2]
    h2, w2 = img_next.shape[:2]

    corners2 = np.array([[0, 0, 1],
                         [w2, 0, 1],
                         [w2, h2, 1],
                         [0, h2, 1]], dtype=np.float32).T
    c2w = H_next_to_base @ corners2
    c2w = c2w / (c2w[2:3, :] + 1e-12)
    c2w = c2w[:2, :].T

    all_corners = np.vstack([[[0, 0], [w1, 0], [w1, h1], [0, h1]], c2w])
    min_x, min_y = np.floor(all_corners.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(all_corners.max(axis=0)).astype(int)

    T = np.array([[1, 0, -min_x],
                  [0, 1, -min_y],
                  [0, 0, 1]], dtype=np.float32)

    out_w = int(max_x - min_x)
    out_h = int(max_y - min_y)
    if out_w <= 0 or out_h <= 0:
        return img_base

    base_warp = cv2.warpPerspective(img_base, T, (out_w, out_h))
    next_warp = cv2.warpPerspective(img_next, T @ H_next_to_base, (out_w, out_h))

    # feather overlay using distance transform of next mask
    m_next = (next_warp.sum(axis=2) > 0).astype(np.uint8)
    if m_next.sum() == 0:
        return base_warp

    dist = cv2.distanceTransform(m_next, cv2.DIST_L2, 3)
    dmax = float(dist.max())
    wmap = dist / (dmax + 1e-12) if dmax > 1e-6 else dist

    # prefer pixels where next has higher weight
    m_base = (base_warp.sum(axis=2) > 0).astype(np.uint8)
    best_w = np.zeros_like(wmap, dtype=np.float32)
    pano = base_warp.copy()
    best_w[m_base > 0] = 0.1  # tiny baseline for existing

    upd = (wmap > best_w) & (m_next > 0)
    pano[upd] = next_warp[upd]
    best_w[upd] = wmap[upd]

    return pano


def create_panorama_dl_only(images: List[np.ndarray], order: List[int], estimator: PureDLHomography, params_final: Dict) -> np.ndarray:
    ordered = [images[i] for i in order]
    pano = ordered[0].copy()

    # Chain in pano coordinate system:
    # Estimate H(pano <- img_next) by estimating H(pano -> img_next) and inverting, or directly estimate img_next -> pano.
    # Here we estimate H(pano -> next) and invert to warp next into pano.
    for k in range(1, len(ordered)):
        print(f"\n[STITCH] {k+1}/{len(ordered)}")
        img_next = ordered[k]

        score, H_pano_to_next = estimator.estimate_pair(pano, img_next, **params_final)
        if (not is_valid_H(H_pano_to_next)) or (not np.isfinite(score)) or (score >= BIG):
            print("  [WARN] Bad H. Skipping.")
            continue

        try:
            H_next_to_pano = np.linalg.inv(H_pano_to_next).astype(np.float32)
        except np.linalg.LinAlgError:
            print("  [WARN] H not invertible. Skipping.")
            continue

        print(f"  [OK] pair score={score:.4f}")
        pano = stitch_pair(pano, img_next, H_next_to_pano)
        print(f"  pano shape: {pano.shape}")

    return pano


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ImagePath", required=True)
    parser.add_argument("--ModelPath", required=True)
    parser.add_argument("--OutputPath", default="mypano_dl_only.png")
    parser.add_argument("--Device", default="cuda", choices=["cuda", "cpu"])

    parser.add_argument("--ResizeScale", type=float, default=0.25)
    parser.add_argument("--OrderResize", type=float, default=0.20)

    # speed/robustness knobs
    parser.add_argument("--grid_n", type=int, default=6)
    parser.add_argument("--search_radius", type=int, default=70)
    parser.add_argument("--search_step", type=int, default=14)
    parser.add_argument("--candidates_cap", type=int, default=140)
    parser.add_argument("--keep_top_k", type=int, default=120)
    parser.add_argument("--ransac_reproj", type=float, default=3.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--min_patch_mean", type=float, default=5.0)
    parser.add_argument("--jitter", type=int, default=6)

    args = parser.parse_args()

    images = read_images(args.ImagePath)

    # resize for compute
    if args.ResizeScale != 1.0:
        images = [cv2.resize(im, None, fx=args.ResizeScale, fy=args.ResizeScale, interpolation=cv2.INTER_AREA)
                  for im in images]
    print(f"[INFO] Using ResizeScale={args.ResizeScale}, N={len(images)}")

    est = PureDLHomography(args.ModelPath, device=args.Device)

    # params for ordering (cheaper)
    params_order = dict(
        grid_n=max(4, args.grid_n - 1),
        jitter=max(3, args.jitter - 2),
        search_radius=max(50, args.search_radius - 10),
        search_step=min(18, args.search_step + 2),
        candidates_cap=max(80, args.candidates_cap - 40),
        min_patch_mean=args.min_patch_mean,
        keep_top_k=max(60, args.keep_top_k // 2),
        ransac_reproj=args.ransac_reproj,
        batch_size=args.batch_size,
    )

    # params for final stitching (more accurate)
    params_final = dict(
        grid_n=args.grid_n,
        jitter=args.jitter,
        search_radius=args.search_radius,
        search_step=args.search_step,
        candidates_cap=args.candidates_cap,
        min_patch_mean=args.min_patch_mean,
        keep_top_k=args.keep_top_k,
        ransac_reproj=args.ransac_reproj,
        batch_size=args.batch_size,
    )

    order, _ = estimate_order_allpairs_dl(est, images, order_resize=args.OrderResize, params=params_order)

    pano = create_panorama_dl_only(images, order, est, params_final)

    cv2.imwrite(args.OutputPath, pano)
    print(f"\n[OK] Saved: {args.OutputPath}  shape={pano.shape}")


if __name__ == "__main__":
    main()
