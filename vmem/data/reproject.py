"""Camera-to-camera reprojection with depth (numpy + OpenCV; no model, no torch).

Conventions: OpenCV camera axes (x right, y down, z forward), 4 x 4 camera-to-world poses ("c2w", as the case media's
``input_c2w.npy`` / ``target_c2w.npy``), intrinsics K in pixels, pixel centres at integer + 0.5.

One matrix per (source, target) pair: ``T = inv(c2w_target) @ c2w_source`` takes a point from the source camera's
coordinates to the target camera's. It is the same transform as going through the world (source camera -> world with
c2w_source, world -> target camera with w2c_target = inv(c2w_target)); composing it once keeps the numbers in the
cameras' own, small coordinates instead of possibly large world ones.

A pixel p with inverse depth rho (1 / z in the source camera) maps to

    x_t = R (K_s^-1 [p, 1]) / rho + t           (T = [R | t])
    p_t = K_t x_t / z_t,   valid if z_t > 0

The rotation part does not depend on rho (a pure turn moves every pixel by the homography K_t R K_s^-1); the
translation part is scaled by rho (parallax).

``warp`` renders the target view of one source image: for each target pixel it finds the source pixel that lands on
it, by fixed-point iteration from several starting depths (infinitely far, and a few of the image's own depths), and
keeps the NEAREST surface that settles, so a near object occludes what is behind it. Pixels it cannot fill are
unknown: outside the source frame, behind the camera, or where no start settles (the target sees what the source
never did, e.g. a region a nearer object used to hide).
"""
from __future__ import annotations

import cv2
import numpy as np


def c2c(c2w_source: np.ndarray, c2w_target: np.ndarray) -> np.ndarray:
    """(4, 4): source-camera coordinates -> target-camera coordinates."""
    return np.linalg.inv(np.asarray(c2w_target, float)) @ np.asarray(c2w_source, float)


def project(px: np.ndarray, py: np.ndarray, rho: np.ndarray, K_s: np.ndarray, K_t: np.ndarray, T: np.ndarray):
    """Where source pixels (px, py) (pixel-centre coordinates, any shape) with inverse depth rho land in the target
    camera: (qx, qy, z_t), with z_t the target-camera depth over the source depth (> 0 means in front)."""
    Ki = np.linalg.inv(K_s)
    rx = Ki[0, 0] * px + Ki[0, 1] * py + Ki[0, 2]
    ry = Ki[1, 1] * py + Ki[1, 2]
    R, t = T[:3, :3], T[:3, 3]
    # x_t * rho = R [rx, ry, 1] + rho t   (scaling by rho keeps points at infinity finite)
    X = R[0, 0] * rx + R[0, 1] * ry + R[0, 2] + rho * t[0]
    Y = R[1, 0] * rx + R[1, 1] * ry + R[1, 2] + rho * t[1]
    Z = R[2, 0] * rx + R[2, 1] * ry + R[2, 2] + rho * t[2]
    Zs = np.where(np.abs(Z) < 1e-9, 1e-9, Z)
    return K_t[0, 0] * X / Zs + K_t[0, 1] * Y / Zs + K_t[0, 2], K_t[1, 1] * Y / Zs + K_t[1, 2], Z


def warp(img: np.ndarray, rho: np.ndarray, K_s: np.ndarray, K_t: np.ndarray, T: np.ndarray, size=None,
         iters: int = 10, tol: float = 0.75, starts=(0.0, 0.5, 0.9, 1.0)):
    """The target camera's view of one source image. ``img`` (H, W[, C]) and ``rho`` (H, W, float, inverse depth of
    every source pixel). ``starts``: quantiles of rho to start the search from (plus infinity, always). Returns
    (image, known): unknown pixels are left 0 and known False."""
    Hs, Ws = rho.shape
    Wt, Ht = size if size is not None else (Ws, Hs)
    qy, qx = np.mgrid[0:Ht, 0:Wt].astype(np.float64) + 0.5
    rho32 = rho.astype(np.float32)
    R, t = T[:3, :3], T[:3, 3]

    def sample_rho(x, y):
        return cv2.remap(rho32, (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float64)

    best_x = np.zeros_like(qx)
    best_y = np.zeros_like(qy)
    best_depth = np.full(qx.shape, np.inf)                 # target-camera depth of the surface kept so far
    hyps = [0.0] + [float(np.quantile(rho, s)) for s in starts]
    for h in sorted(set(hyps)):
        # start where a fronto-parallel plane at inverse depth h would put it:
        # s = H_h^-1 q, with H_h = K_t (R + h t e3^T) K_s^-1
        Hh = K_t @ (R + h * np.outer(t, [0.0, 0.0, 1.0])) @ np.linalg.inv(K_s)
        hp = np.stack([qx, qy, np.ones_like(qx)], -1) @ np.linalg.inv(Hh).T
        sx, sy = hp[..., 0] / hp[..., 2], hp[..., 1] / hp[..., 2]
        for _ in range(iters):
            lx, ly, _ = project(sx, sy, sample_rho(sx, sy), K_s, K_t, T)
            sx, sy = sx + (qx - lx), sy + (qy - ly)
        r = sample_rho(sx, sy)
        lx, ly, z = project(sx, sy, r, K_s, K_t, T)
        ok = (np.hypot(lx - qx, ly - qy) < tol) & (z > 1e-6) & (sx >= 0) & (sx <= Ws) & (sy >= 0) & (sy <= Hs)
        depth = np.where(ok, z / np.maximum(r, 1e-12), np.inf)                         # x_t,z = Z / rho
        nearer = depth < best_depth * (1 - 1e-6)
        best_x, best_y = np.where(nearer, sx, best_x), np.where(nearer, sy, best_y)
        best_depth = np.minimum(best_depth, depth)
    known = np.isfinite(best_depth)
    out = cv2.remap(img, (best_x - 0.5).astype(np.float32), (best_y - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    out[~known] = 0
    return out, known
