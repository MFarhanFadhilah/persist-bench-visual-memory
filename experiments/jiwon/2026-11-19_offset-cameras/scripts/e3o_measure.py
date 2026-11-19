"""E3O measurement (prereg/E3O.md): how far does ReCamMaster move points at different depths when its camera is shifted?

    python e3o_measure.py depth --media ~/e3m_media --out <npz dir>                 # SfM points, no clips needed
    python e3o_measure.py run --media ~/e3m_media --results ~/e3m_results --depth <npz dir> --out <json>

Depth (structure from motion with the known cameras; OpenCV only): in each measurement frame k (video frames 20, 24,
28, 32 = latent 5-8, after the offset's ramp) corners of the input video (the model's own 832x480 frames,
vmem.data.inputs.load_source_video) are tracked (pyramidal Lucas-Kanade) to the frame +-12 with the larger camera
baseline, and triangulated with the case's poses and the intrinsics after ReCamMaster's resize-and-crop. Kept: in front
of both cameras, reprojection error < 1.5 px, forward-backward tracking error < 1 px. Each point: its world position
X, depth Z in camera k, inverse depth rho = 1/Z, and the parallax angle of its two rays (rays under 0.5 deg give a
depth too uncertain to rank, and are kept only as "far": rho set to 0 for ranking).

Displacement: dense optical flow (Farneback) from the no-offset clip's frame k to the shifted clip's frame k, read at
each point after mapping it from the input onto the no-offset clip (flow input -> no-offset clip). The physically
right displacement u_true is the change in the point's projection when the camera centre moves by the offset (the
world shift R_0 [x, y, z], at full size by frame 20). Per point: the implied scale s = (u_meas . u_true) / |u_true|^2
(1 = the shift a correct renderer would draw); the implied inverse depth rho * s.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from camera_follow_check import crop_intrinsic  # noqa: E402

SCENES = {"near": "Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001",
          "middle": "Travel_Events_R_rM_y5P9KY_0000001_obj_0025",
          "far": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
FRAMES = [20, 24, 28, 32]
PARTNER = 12
W, H = 832, 480


def gray_frames(video: Path) -> np.ndarray:
    import torch  # noqa: F401  (load_source_video needs it)

    from vmem.data.inputs import load_source_video
    from vmem.data.tokens import TokenGrid

    v = load_source_video(str(video), TokenGrid())                       # (C, T, H, W) in [-1, 1]
    rgb = ((v.permute(1, 2, 3, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb])


def video_gray(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    out = np.stack([cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY) for f in r])
    r.close()
    return out


def model_K(case_dir: Path) -> np.ndarray:
    K = np.asarray(json.loads((case_dir / "case.json").read_text())["intrinsic"], float)
    return crop_intrinsic(K, (int(round(2 * K[0, 2])), int(round(2 * K[1, 2]))), (W, H))


def projection(K, c2w):
    R, C = c2w[:3, :3], c2w[:3, 3]
    return K @ np.hstack([R.T, (-R.T @ C)[:, None]])


def project(K, c2w, X):
    p = (K @ (c2w[:3, :3].T @ (X - c2w[:3, 3]).T)).T
    return p[:, :2] / p[:, 2:3]


def ray_angle(c2w_a, c2w_b, X):
    a, b = X - c2w_a[:3, 3], X - c2w_b[:3, 3]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def sfm_points(gray: np.ndarray, poses: np.ndarray, K: np.ndarray, k: int) -> dict:
    p0 = cv2.goodFeaturesToTrack(gray[k], maxCorners=600, qualityLevel=0.01, minDistance=8)
    p0 = p0.reshape(-1, 2).astype(np.float32)
    best = None
    for j in (k - PARTNER, k + PARTNER):
        if not 0 <= j < len(gray):
            continue
        base = np.linalg.norm(poses[j][:3, 3] - poses[k][:3, 3])
        if best is None or base > best[1]:
            best = (j, base)
    j = best[0]
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gray[k], gray[j], p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[k], p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pb - p0, axis=1) < 1.0)
    p0, p1 = p0[ok], p1[ok]
    Xh = cv2.triangulatePoints(projection(K, poses[k]), projection(K, poses[j]), p0.T.astype(float), p1.T.astype(float))
    X = (Xh[:3] / Xh[3]).T
    zk = (poses[k][:3, :3].T @ (X - poses[k][:3, 3]).T).T[:, 2]
    zj = (poses[j][:3, :3].T @ (X - poses[j][:3, 3]).T).T[:, 2]
    err = np.maximum(np.linalg.norm(project(K, poses[k], X) - p0, axis=1),
                     np.linalg.norm(project(K, poses[j], X) - p1, axis=1))
    keep = (zk > 0) & (zj > 0) & (err < 1.5)
    par = ray_angle(poses[k], poses[j], X[keep])
    rho = np.where(par >= 0.5, 1.0 / zk[keep], 0.0)
    return {"pts": p0[keep], "X": X[keep], "Z": zk[keep], "rho": rho, "parallax": par, "partner": j,
            "baseline": float(best[1])}


def plane_sweep(gray: np.ndarray, poses: np.ndarray, K: np.ndarray, k: int, rho_max: float, n: int = 160,
                win: int = 9) -> dict:
    """Dense inverse depth of frame k by plane-sweep stereo with the known cameras (no learned model): for each
    inverse depth rho in [0, rho_max] the frames k-12 and k+12 are warped onto frame k through the fronto-parallel
    plane at depth 1/rho (H = K [R_j^T R_k + rho R_j^T (C_k - C_j) e3^T] K^-1); the matching cost is 1 - zero-mean
    normalised cross-correlation over a win x win window, summed over the two neighbours; each pixel takes the rho of
    lowest cost. Valid: textured (window std >= 4 grey levels) and matched (best mean ZNCC >= 0.6)."""
    Kinv = np.linalg.inv(K)
    ref = gray[k].astype(np.float32)
    box = (win, win)
    mu_r = cv2.blur(ref, box)
    sd_r = np.sqrt(np.maximum(cv2.blur(ref * ref, box) - mu_r ** 2, 1e-6))
    nbrs = [j for j in (k - PARTNER, k + PARTNER) if 0 <= j < len(gray)]
    rhos = np.linspace(0.0, rho_max, n)
    best, best_rho = np.full(ref.shape, -np.inf, np.float32), np.zeros(ref.shape, np.float32)
    Rk, Ck = poses[k][:3, :3], poses[k][:3, 3]
    for rho in rhos:
        score = np.zeros(ref.shape, np.float32)
        for j in nbrs:
            Rj, Cj = poses[j][:3, :3], poses[j][:3, 3]
            Hm = K @ (Rj.T @ Rk + rho * np.outer(Rj.T @ (Ck - Cj), [0, 0, 1])) @ Kinv
            size, flags = (ref.shape[1], ref.shape[0]), cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            wj = cv2.warpPerspective(gray[j].astype(np.float32), Hm, size, flags=flags, borderValue=0)
            inside = cv2.warpPerspective(np.ones_like(ref), Hm, size, flags=flags, borderValue=0)
            inside = cv2.blur(inside, box) > 0.999            # the whole window falls inside frame j
            mu_w = cv2.blur(wj, box)
            sd_w = np.sqrt(np.maximum(cv2.blur(wj * wj, box) - mu_w ** 2, 1e-6))
            zncc = (cv2.blur(ref * wj, box) - mu_r * mu_w) / (sd_r * sd_w)
            score += np.where(inside, zncc, -1.0)
        score /= len(nbrs)
        upd = score > best
        best[upd], best_rho[upd] = score[upd], rho
    valid = (sd_r >= 4.0) & (best >= 0.6)
    return {"rho": best_rho, "valid": valid, "zncc": best}


def depth(media: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for role, uid in SCENES.items():
        d = media / "static" / uid
        gray = gray_frames(d / "reference.mp4")
        poses, K = np.load(d / "target_c2w.npy"), model_K(d)
        res = {k: sfm_points(gray, poses, K, k) for k in FRAMES}
        np.savez(out / f"{role}.npz", **{f"{name}_{k}": v[name] for k, v in res.items()
                                           for name in ("pts", "X", "Z", "rho", "parallax")})
        allz = np.concatenate([v["Z"][v["parallax"] >= 0.5] for v in res.values()])
        nfar = sum(int((v["parallax"] < 0.5).sum()) for v in res.values())
        print(f"{role:<6} {uid}: points {sum(len(v['Z']) for v in res.values())} over frames {FRAMES} "
              f"(baseline {np.mean([v['baseline'] for v in res.values()]):.2f}); depth (parallax >= 0.5 deg) "
              f"10/50/90th pct {np.percentile(allz, [10, 50, 90]).round(1).tolist() if len(allz) else '-'}; "
              f"too far to range {nfar}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["depth", "run"])
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--depth", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.mode == "depth":
        depth(a.media, a.out)
        return 0
    raise SystemExit("run: written once the clips exist (prereg/E3O.md fixes what it computes)")


if __name__ == "__main__":
    raise SystemExit(main())
