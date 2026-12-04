"""E3O measurement (prereg/E3O.md): does ReCamMaster move points by their depth when its camera is shifted, and in
which blocks is depth represented and used?

    python e3o_measure.py depth --media ~/e3m_media --out <npz dir>          # SfM points (the stereo check), no clips
    python e3o_measure.py stereo --media ~/e3m_media --depth <npz dir> --out <dir>      # dense true depth, no clips
    python e3o_measure.py run --media ~/e3m_media --results ~/e3m_results --depth <npz dir> --out <dir>

Frames: the model's own 832x480 frames (vmem.data.inputs.load_source_video), intrinsics after ReCamMaster's
resize-and-crop. Measured at video frames 20, 24, 28, 32 (latent 5-8, after the offset's ramp).

True depth (``stereo``, no learned model): plane-sweep stereo of frame k against k +- 12 with the known cameras
(``plane_sweep``); inverse depths 0..2 / (the 10th-percentile SfM depth of the scene), 160 steps. Checked against
structure from motion (``depth``: corners tracked by Lucas-Kanade to the frame +-12 with the larger baseline,
triangulated; kept in front of both cameras, reprojection < 1.5 px, forward-backward < 1 px). A token's inverse depth:
the median valid inverse depth of its 16 x 16 pixels (needs >= 30 % valid).

The requested camera of a shifted clip (vmem.data.cameras.relative_poses): C'_k = C_k + R_0 d, R'_k = R_k, with d the
offset in the first pose's camera axes (full size from latent 5). A point at pixel p and inverse depth rho of camera
k then appears at p'(rho) = pi(K (K^-1 [p, 1] - rho R_k^T R_0 d)): its displacement moves along one line (the
epipolar line) as rho grows, so a 1-D least-squares fit over rho in [0, 2] gives the inverse depth a measured
displacement implies (forward shifts: the line is radial, so this reads the radial displacement).

``run`` (prereg measurements 0-3):
  0. identity: no-shift clip vs input, PSNR over frames 0-32 and median SIFT displacement at frames 20-32;
  1. output: SIFT (ratio 0.75, mutual) no-shift <-> shifted clip; implied vs true inverse depth per match;
     absolute (far / near median implied depth at side1) and relative (Spearman per scene at side1) readings;
  2. correspondence: per block, the shift of each generated token's attention-weighted position in the same moment of
     the input video, no-shift -> shifted, against the shift its true depth predicts; fit shift = a + b predicted;
  3. probes: per block, ridge regression (numpy; penalty by leave-one-out inside the training folds) from the input
     tokens' states to log true depth, leave-one-frame-out R^2, against the token's position alone.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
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


CONDITIONS = {"side0p5": (0.5, 0.0, 0.0), "side1": (1.0, 0.0, 0.0), "side4": (4.0, 0.0, 0.0),
              "fwd1": (0.0, 0.0, 1.0), "fwd4": (0.0, 0.0, 4.0)}
CORR_CONDITIONS = ["side1", "side4"]
TOKEN = 16
GRID_H, GRID_W = H // TOKEN, W // TOKEN
RHO_GRID = np.concatenate([[0.0], np.geomspace(1e-5, 2.0, 3000)])


# ------------------------------------------------------------------ true depth
def rho_max_of(depth_dir: Path, role: str) -> float:
    """The stereo search range: inverse depths up to 2 / (the scene's 10th-percentile SfM depth)."""
    sfm = np.load(depth_dir / f"{role}.npz")
    z = np.concatenate([sfm[f"Z_{k}"][sfm[f"parallax_{k}"] >= 0.5] for k in FRAMES])
    return float(2.0 / np.percentile(z, 10))


def stereo(media: Path, depth_dir: Path, out: Path) -> dict:
    """Dense inverse depth per scene and measurement frame, cached as <out>/stereo_<role>.npz."""
    out.mkdir(parents=True, exist_ok=True)
    maps = {}
    for role, uid in SCENES.items():
        f = out / f"stereo_{role}.npz"
        if not f.exists():
            d = media / "static" / uid
            gray, poses, K = gray_frames(d / "reference.mp4"), np.load(d / "target_c2w.npy"), model_K(d)
            rmax = rho_max_of(depth_dir, role)
            res = {k: plane_sweep(gray, poses, K, k, rmax) for k in FRAMES}
            np.savez(f, rho_max=rmax, **{f"{n}_{k}": res[k][n] for k in FRAMES for n in ("rho", "valid", "zncc")})
        z = np.load(f)
        maps[role] = {"rho_max": float(z["rho_max"]),
                      **{k: {"rho": z[f"rho_{k}"], "valid": z[f"valid_{k}"]} for k in FRAMES}}
        v = np.concatenate([z[f"rho_{k}"][z[f"valid_{k}"]] for k in FRAMES])
        print(f"stereo {role:<6}: valid {np.mean([z[f'valid_{k}'].mean() for k in FRAMES]):.0%}, depth 10/50/90 pct "
              f"{np.percentile(1 / np.maximum(v, 1e-9), [10, 50, 90]).round(1).tolist()}")
    return maps


def token_rho(rho: np.ndarray, valid: np.ndarray, rho_floor: float) -> np.ndarray:
    """(30, 52) median valid inverse depth of each token's 16 x 16 pixels; NaN under 30 % valid."""
    r = np.where(valid, np.maximum(rho, rho_floor), np.nan).reshape(GRID_H, TOKEN, GRID_W, TOKEN)
    r = r.transpose(0, 2, 1, 3).reshape(GRID_H, GRID_W, -1)
    frac = np.isfinite(r).mean(-1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(r, -1)
    return np.where(frac >= 0.3, med, np.nan)


# ------------------------------------------------------------------ geometry
def shift_in_camera(poses: np.ndarray, k: int, d) -> np.ndarray:
    """The requested camera's centre shift, in camera k's axes: R_k^T R_0 d."""
    return poses[k][:3, :3].T @ poses[0][:3, :3] @ np.asarray(d, float)


def displaced(p: np.ndarray, rho: np.ndarray, t: np.ndarray, K: np.ndarray):
    """p'(rho) - p for pixels p (N, 2) and inverse depths rho (N,) or (N, G); and whether the point stays in front."""
    ray = np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T                    # (N, 3), z = 1
    rho = np.asarray(rho, float)
    extra = (slice(None),) + (None,) * (rho.ndim - 1)
    xs = ray[:, 0][extra] - rho * t[0]
    ys = ray[:, 1][extra] - rho * t[1]
    zs = 1.0 - rho * t[2]
    front = zs > 0.05
    zs = np.where(front, zs, np.nan)
    u = K[0, 0] * xs / zs + K[0, 2] - p[:, 0][extra]
    v = K[1, 1] * ys / zs + K[1, 2] - p[:, 1][extra]
    return np.stack([u, v], -1), front


def implied_rho(p: np.ndarray, disp: np.ndarray, t: np.ndarray, K: np.ndarray):
    """The inverse depth in [0, 2] whose exactly projected displacement best fits the measured one (grid of 3,001
    values, geometric from 1e-5); and the residual (px) of that fit."""
    pred, front = displaced(p, np.broadcast_to(RHO_GRID, (len(p), len(RHO_GRID))), t, K)
    err = np.linalg.norm(pred - disp[:, None, :], axis=-1)
    err = np.where(front, err, np.inf)
    i = np.argmin(err, 1)
    return RHO_GRID[i], err[np.arange(len(p)), i]


# ------------------------------------------------------------------ matching
_SIFT = None


def sift(gray: np.ndarray):
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=4000)
    kps, desc = _SIFT.detectAndCompute(gray, None)
    return np.array([k.pt for k in kps], np.float64).reshape(-1, 2), desc


def mutual_matches(da, db, ratio: float = 0.75) -> np.ndarray:
    """(M, 2) index pairs a <-> b passing Lowe's ratio test both ways and each other's best match."""
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def one_way(x, y):
        best = {}
        for m in bf.knnMatch(x, y, k=2):
            if len(m) == 2 and m[0].distance < ratio * m[1].distance:
                best[m[0].queryIdx] = m[0].trainIdx
        return best

    ab, ba = one_way(da, db), one_way(db, da)
    return np.array([(i, j) for i, j in ab.items() if ba.get(j) == i], int).reshape(-1, 2)


def clip_frames(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    out = np.stack([np.asarray(f) for f in r])
    r.close()
    return out


def input_rgb(video: Path) -> np.ndarray:
    import torch  # noqa: F401

    from vmem.data.inputs import load_source_video
    from vmem.data.tokens import TokenGrid

    v = load_source_video(str(video), TokenGrid())
    return ((v.permute(1, 2, 3, 0).numpy() + 1) * 127.5).clip(0, 255).round().astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-12)))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic) if len(a) >= 5 else float("nan")


def gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ------------------------------------------------------------------ ridge probe
ALPHAS = np.geomspace(1e-1, 1e6, 15)


def ridge_fit_predict(Xtr, ytr, Xte):
    """Ridge with standardised features and an intercept; the penalty minimises the closed-form leave-one-out error on
    the training rows (no test row is seen)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ (ytr - ym)
    U2 = U ** 2
    best = (np.inf, None)
    n = len(ytr)
    for a in ALPHAS:
        f = s ** 2 / (s ** 2 + a)
        res = (ytr - ym) - U @ (f * Uy)
        h = U2 @ f + 1.0 / n                                   # leverage, the intercept included
        loo = np.mean((res / np.maximum(1 - h, 1e-6)) ** 2)
        if loo < best[0]:
            best = (loo, a)
    a = best[1]
    w = Vt.T @ ((s / (s ** 2 + a)) * Uy)
    return B @ w + ym, float(a)


def probe_r2(X: np.ndarray, y: np.ndarray, fold: np.ndarray) -> float:
    pred = np.empty_like(y)
    for f in np.unique(fold):
        te = fold == f
        pred[te], _ = ridge_fit_predict(X[~te], y[~te], X[te])
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


# ------------------------------------------------------------------ run
def clip_dir(results: Path, cond: str, uid: str) -> Path:
    return results / "outputs" / "E3O" / cond / f"{uid}_s0"


def measure_output(media, results, maps) -> dict:
    """Measurements 0 and 1."""
    out = {"identity": {}, "matches": {}}
    per_match = {}
    for role, uid in SCENES.items():
        d = media / "static" / uid
        poses, K = np.load(d / "target_c2w.npy"), model_K(d)
        inp = input_rgb(d / "reference.mp4")
        off = clip_frames(clip_dir(results, "off0", uid) / "video.mp4")
        feats_off = {k: sift(gray(off[k])) for k in FRAMES}
        feats_in = {k: sift(gray(inp[k])) for k in FRAMES}
        to_input, disp_id = {}, []
        for k in FRAMES:
            m = mutual_matches(feats_off[k][1], feats_in[k][1])
            to_input[k] = {i: feats_in[k][0][j] for i, j in m}
            disp_id.append(np.linalg.norm(feats_off[k][0][m[:, 0]] - feats_in[k][0][m[:, 1]], axis=1))
        disp_id = np.concatenate(disp_id)
        med_id = float(np.median(disp_id)) if len(disp_id) else float("nan")
        through_input = not med_id <= 4.0
        out["identity"][role] = {"psnr_0_32": psnr(off[:33], inp[:33]), "psnr_20_32": psnr(off[20:33], inp[20:33]),
                                 "sift_matches": int(len(disp_id)), "median_displacement_px": med_id,
                                 "true_depth_through_input_match": through_input}
        for cond, dvec in CONDITIONS.items():
            cd = clip_dir(results, cond, uid)
            if not (cd / "video.mp4").exists():
                continue
            sh = clip_frames(cd / "video.mp4")
            rows = []
            for k in FRAMES:
                pk, dk = feats_off[k]
                qk, ek = sift(gray(sh[k]))
                m = mutual_matches(dk, ek)
                if not len(m):
                    continue
                p, q = pk[m[:, 0]], qk[m[:, 1]]
                if through_input:
                    keep = np.array([i in to_input[k] for i in m[:, 0]], bool)
                    src = np.array([to_input[k][i] for i in m[keep, 0]]).reshape(-1, 2)
                    p, q = p[keep], q[keep]
                else:
                    src = p
                ij = np.round(src).astype(int)
                inb = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
                p, q, ij = p[inb], q[inb], ij[inb]
                sm = maps[role][k]
                ok = sm["valid"][ij[:, 1], ij[:, 0]]
                p, q, ij = p[ok], q[ok], ij[ok]
                rho_true = np.maximum(sm["rho"][ij[:, 1], ij[:, 0]], maps[role]["rho_max"] / 159)
                t = shift_in_camera(poses, k, dvec)
                rho_hat, resid = implied_rho(p, q - p, t, K)
                pred_true, _ = displaced(p, rho_true, t, K)
                rows.append(np.c_[np.full(len(p), k), p, q, rho_true, rho_hat, resid, pred_true])
            if not rows:
                continue
            a = np.concatenate(rows)
            per_match[f"{role}_{cond}"] = a
            rt, rh = a[:, 5], a[:, 6]
            meas = np.linalg.norm(a[:, 3:5] - a[:, 1:3], axis=1)
            out["matches"][f"{role}/{cond}"] = {
                "n": int(len(a)), "median_true_depth": float(1 / np.median(rt)),
                "median_implied_depth": float(1 / np.median(rh)) if np.median(rh) > 0 else float("inf"),
                "median_scale": float(np.median(rh / rt)),
                "spearman_implied_true": spearman(rh, rt),
                "median_measured_px": float(np.median(meas)),
                "median_true_px": float(np.median(np.linalg.norm(a[:, 8:10], axis=1))),
                "median_fit_residual_px": float(np.median(a[:, 7])),
                "share_at_rho_0": float(np.mean(rh == 0)), "share_at_rho_2": float(np.mean(rh >= 2.0))}
    return out, per_match


def readings(m: dict) -> dict:
    get = m["matches"].get
    r = {}
    near, far = get("near/side1"), get("far/side1")
    if near and far:
        ratio = far["median_implied_depth"] / near["median_implied_depth"]
        r["absolute"] = {"far_over_near_implied": ratio,
                         "far_over_near_true": far["median_true_depth"] / near["median_true_depth"],
                         "reading": "fixed scale" if ratio < 3 else "depth-aware" if ratio > 15 else "partial"}
    rhos = [get(f"{s}/side1", {}).get("spearman_implied_true", np.nan) for s in SCENES]
    used, flat = sum(x >= 0.5 for x in rhos), sum(x <= 0.2 for x in rhos)
    r["relative"] = {"spearman_side1": dict(zip(SCENES, rhos)),
                     "reading": "used" if used >= 2 else "flat" if flat >= 2 else "in between"}
    r["stability"] = {s: {c: get(f"{s}/{c}", {}).get("median_implied_depth") for c in CONDITIONS} for s in SCENES}
    return r


def fit_ab(meas: np.ndarray, pred: np.ndarray):
    """meas, pred (N, 2): least squares meas = a + b pred, a a 2-vector, b one number."""
    n = len(meas)
    if n < 10:
        return np.full(2, np.nan), np.nan, 0
    X = np.zeros((2 * n, 3))
    X[0::2, 0], X[1::2, 1] = 1, 1
    X[0::2, 2], X[1::2, 2] = pred[:, 0], pred[:, 1]
    coef, *_ = np.linalg.lstsq(X, meas.reshape(-1), rcond=None)
    return coef[:2], float(coef[2]), n


def pooled_fit(scenes, si: int, bi: int, head: int | None = None) -> dict:
    """fit_ab over the tokens of every scene at one step and block: one head, or the head average (the position under
    the head-averaged attention among the same moment's input tokens, and the head-averaged mass); and per scene."""
    M, P, per_scene = [], [], {}
    for role, pred, b0, b1 in scenes:
        if head is None:
            m0, m1 = b0[si, bi, :, :, 0], b1[si, bi, :, :, 0]
            pos0 = (m0[..., None] * b0[si, bi, :, :, 1:]).sum(0) / np.maximum(m0.sum(0), 1e-12)[:, None]
            pos1 = (m1[..., None] * b1[si, bi, :, :, 1:]).sum(0) / np.maximum(m1.sum(0), 1e-12)[:, None]
            ok = (m0.mean(0) >= 0.05) & (m1.mean(0) >= 0.05)
        else:
            pos0, pos1 = b0[si, bi, head, :, 1:], b1[si, bi, head, :, 1:]
            ok = (b0[si, bi, head, :, 0] >= 0.05) & (b1[si, bi, head, :, 0] >= 0.05)
        meas = (pos1 - pos0)[ok]
        M.append(meas)
        P.append(pred[ok])
        a, b, n = fit_ab(meas, pred[ok])
        per_scene[role] = {"a": a.tolist(), "b": b, "n": n,
                           "median_meas_x": float(np.median(meas[:, 0])) if n else None,
                           "median_pred_x": float(np.median(pred[ok][:, 0])) if n else None}
    a, b, n = fit_ab(np.concatenate(M), np.concatenate(P))
    return {"a": a.tolist(), "b": b, "n": n, "per_scene": per_scene}


def pooled_fit_attended(scenes, si: int, bi: int, head: int | None = None) -> dict:
    """Amendment 2: like pooled_fit, but each token's predicted shift comes from the true depth of the input token it
    attends to in the no-shift clip (its attention-weighted position at this step, block and head, rounded), and the
    source-in-frame check starts from that position."""
    M, P, per_scene = [], [], {}
    for role, table, table_ok, frame_of, b0, b1 in scenes:
        if head is None:
            m0, m1 = b0[si, bi, :, :, 0], b1[si, bi, :, :, 0]
            pos0 = (m0[..., None] * b0[si, bi, :, :, 1:]).sum(0) / np.maximum(m0.sum(0), 1e-12)[:, None]
            pos1 = (m1[..., None] * b1[si, bi, :, :, 1:]).sum(0) / np.maximum(m1.sum(0), 1e-12)[:, None]
            ok = (m0.mean(0) >= 0.05) & (m1.mean(0) >= 0.05)
        else:
            pos0, pos1 = b0[si, bi, head, :, 1:], b1[si, bi, head, :, 1:]
            ok = (b0[si, bi, head, :, 0] >= 0.05) & (b1[si, bi, head, :, 0] >= 0.05)
        cx = np.clip(np.rint(pos0[:, 0]), 0, GRID_W - 1).astype(int)
        cy = np.clip(np.rint(pos0[:, 1]), 0, GRID_H - 1).astype(int)
        j = cy * GRID_W + cx
        pred = table[frame_of, j]
        ok &= table_ok[frame_of, j]
        src = pos0 + pred
        ok &= (src[:, 0] >= 0) & (src[:, 0] <= GRID_W - 1) & (src[:, 1] >= 0) & (src[:, 1] <= GRID_H - 1)
        meas = (pos1 - pos0)[ok]
        M.append(meas)
        P.append(pred[ok])
        a, b, n = fit_ab(meas, pred[ok])
        per_scene[role] = {"a": a.tolist(), "b": b, "n": n,
                           "median_meas_x": float(np.median(meas[:, 0])) if n else None,
                           "median_pred_x": float(np.median(pred[ok][:, 0])) if n else None}
    a, b, n = fit_ab(np.concatenate(M), np.concatenate(P))
    return {"a": a.tolist(), "b": b, "n": n, "per_scene": per_scene}


def measure_correspondence_attended(media, results, maps) -> dict:
    """Amendment 2 (prereg/E3O.md): the correspondence fit with the predicted shift taken at the attended input token."""
    ys, xs = np.divmod(np.arange(GRID_H * GRID_W), GRID_W)
    centres = np.c_[xs * TOKEN + (TOKEN - 1) / 2, ys * TOKEN + (TOKEN - 1) / 2]
    data = {c: [] for c in CORR_CONDITIONS}
    steps = blocks = None
    for role, uid in SCENES.items():
        d = media / "static" / uid
        poses, K = np.load(d / "target_c2w.npy"), model_K(d)
        z0 = np.load(clip_dir(results, "off0", uid) / "logs.npz")
        base, frames = z0["corr"].astype(np.float32), z0["corr_frames"].tolist()
        steps, blocks = z0["corr_steps"].tolist(), z0["corr_blocks"].tolist()
        frame_of = np.repeat(np.arange(len(frames)), GRID_H * GRID_W)
        for cond in CORR_CONDITIONS:
            f = clip_dir(results, cond, uid) / "logs.npz"
            if not f.exists():
                continue
            shifted = np.load(f)["corr"].astype(np.float32)
            table, table_ok = [], []
            for lf in frames:
                k = 4 * lf
                tr = token_rho(maps[role][k]["rho"], maps[role][k]["valid"], maps[role]["rho_max"] / 159).ravel()
                u, front = displaced(centres, np.nan_to_num(tr), shift_in_camera(poses, k, CONDITIONS[cond]), K)
                pred = -u / TOKEN
                table.append(np.nan_to_num(pred))
                table_ok.append(np.isfinite(tr) & front & np.all(np.isfinite(pred), 1))
            data[cond].append((role, np.stack(table), np.stack(table_ok), frame_of, base, shifted))
    res = {"steps": steps, "blocks": blocks}
    for cond in CORR_CONDITIONS:
        if not data[cond]:
            continue
        out = {}
        for si, step in enumerate(steps):
            rows = []
            for bi, blk in enumerate(blocks):
                heads = data[cond][0][4].shape[2]
                ph = [pooled_fit_attended(data[cond], si, bi, h) for h in range(heads)]
                rows.append({"block": blk, "avg": pooled_fit_attended(data[cond], si, bi),
                             "per_head_b": [h["b"] for h in ph], "per_head_n": [h["n"] for h in ph],
                             "per_head_a": [h["a"] for h in ph]})
            bs = np.array([r["avg"]["b"] for r in rows], float)
            onset = None
            if np.isfinite(bs).any() and np.nanmax(bs) > 0:
                onset = int(blocks[int(np.argmax(np.nan_to_num(bs, nan=-np.inf) >= 0.5 * np.nanmax(bs)))])
            out[f"step{step}"] = {"blocks": rows, "use_onset": onset,
                                  "max_b": float(np.nanmax(bs)) if np.isfinite(bs).any() else None}
        res[cond] = out
    return res


def implied_all_matches(media, results) -> dict:
    """Exploratory (amendment 2): the implied depth over every no-shift <-> shifted SIFT match at frames 20-32 (no true
    depth needed): what single depth the model's response to the shift corresponds to, per scene and shift."""
    out = {}
    for role, uid in SCENES.items():
        d = media / "static" / uid
        poses, K = np.load(d / "target_c2w.npy"), model_K(d)
        off = clip_frames(clip_dir(results, "off0", uid) / "video.mp4")
        feats = {k: sift(gray(off[k])) for k in FRAMES}
        for cond, dvec in CONDITIONS.items():
            sh = clip_frames(clip_dir(results, cond, uid) / "video.mp4")
            rh, meas = [], []
            for k in FRAMES:
                pk, dk = feats[k]
                qk, ek = sift(gray(sh[k]))
                m = mutual_matches(dk, ek)
                if not len(m):
                    continue
                p, q = pk[m[:, 0]], qk[m[:, 1]]
                r, _ = implied_rho(p, q - p, shift_in_camera(poses, k, dvec), K)
                rh.append(r)
                meas.append(np.linalg.norm(q - p, axis=1))
            rh = np.concatenate(rh) if rh else np.zeros(0)
            meas = np.concatenate(meas) if meas else np.zeros(0)
            med = float(np.median(rh)) if len(rh) else float("nan")
            q25, q75 = (np.percentile(rh, [25, 75]).tolist() if len(rh) else [float("nan")] * 2)
            out[f"{role}/{cond}"] = {"n": int(len(rh)), "median_implied_depth": 1 / med if med > 0 else float("inf"),
                                     "implied_depth_iqr": [1 / q75 if q75 > 0 else float("inf"),
                                                           1 / q25 if q25 > 0 else float("inf")],
                                     "median_measured_px": float(np.median(meas)) if len(meas) else float("nan"),
                                     "share_at_rho_0": float(np.mean(rh == 0)) if len(rh) else float("nan")}
    return out


def amended(media: Path, results: Path, depth_dir: Path, out: Path) -> None:
    maps = stereo(media, depth_dir, out)
    res = {"correspondence_attended": measure_correspondence_attended(media, results, maps),
           "exploratory_implied_all_matches": implied_all_matches(media, results)}
    (out / "e3o_amended.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {out / 'e3o_amended.json'}")


def measure_correspondence(media, results, maps) -> dict:
    """Measurement 2. A generated token at q of the shifted clip shows the point the input shows at q - u(q), u the
    displacement the shift gives a point at q's true depth; so a correct renderer moves q's attention position by
    -u(q) / 16 tokens (predicted). b = 1 for a depth-correct renderer, b = 0 and a = the common shift for one that
    moves every point alike. Tokens: valid true depth, predicted source inside the frame, same-moment mass >= 0.05 in
    both clips (per head; for the head average, the head-averaged mass)."""
    ys, xs = np.divmod(np.arange(GRID_H * GRID_W), GRID_W)
    centres = np.c_[xs * TOKEN + (TOKEN - 1) / 2, ys * TOKEN + (TOKEN - 1) / 2]
    data = {c: [] for c in CORR_CONDITIONS}       # per scene: (pred tokens, base corr, shifted corr)
    steps = blocks = None
    for role, uid in SCENES.items():
        d = media / "static" / uid
        poses, K = np.load(d / "target_c2w.npy"), model_K(d)
        z0 = np.load(clip_dir(results, "off0", uid) / "logs.npz")
        base, frames = z0["corr"].astype(np.float32), z0["corr_frames"].tolist()
        steps, blocks = z0["corr_steps"].tolist(), z0["corr_blocks"].tolist()
        for cond in CORR_CONDITIONS:
            f = clip_dir(results, cond, uid) / "logs.npz"
            if not f.exists():
                continue
            z = np.load(f)
            assert z["corr_frames"].tolist() == frames and z["corr_steps"].tolist() == steps
            shifted = z["corr"].astype(np.float32)
            preds, sel = [], []
            for i, lf in enumerate(frames):
                k = 4 * lf
                tr = token_rho(maps[role][k]["rho"], maps[role][k]["valid"], maps[role]["rho_max"] / 159).ravel()
                ok = np.isfinite(tr)
                u, front = displaced(centres, np.nan_to_num(tr), shift_in_camera(poses, k, CONDITIONS[cond]), K)
                pred = -u / TOKEN
                src = np.c_[xs, ys] + pred
                ok &= front & np.all(np.isfinite(pred), 1)
                ok &= (src[:, 0] >= 0) & (src[:, 0] <= GRID_W - 1) & (src[:, 1] >= 0) & (src[:, 1] <= GRID_H - 1)
                preds.append(pred)
                sel.append(i * GRID_H * GRID_W + np.flatnonzero(ok))
            pred = np.concatenate(preds)
            idx = np.concatenate(sel)
            data[cond].append((role, pred[idx], base[..., idx, :], shifted[..., idx, :]))
    res = {"steps": steps, "blocks": blocks}
    for cond in CORR_CONDITIONS:
        if not data[cond]:
            continue
        out = {}
        for si, step in enumerate(steps):
            rows = []
            for bi, blk in enumerate(blocks):
                heads = data[cond][0][2].shape[2]
                ph = [pooled_fit(data[cond], si, bi, h) for h in range(heads)]
                rows.append({"block": blk, "avg": pooled_fit(data[cond], si, bi),
                             "per_head_b": [h["b"] for h in ph], "per_head_n": [h["n"] for h in ph],
                             "per_head_a": [h["a"] for h in ph]})
            bs = np.array([r["avg"]["b"] for r in rows])
            onset = None
            if np.isfinite(bs).any() and np.nanmax(bs) > 0:
                onset = int(blocks[int(np.argmax(bs >= 0.5 * np.nanmax(bs)))])
            out[f"step{step}"] = {"blocks": rows, "use_onset": onset, "max_b": float(np.nanmax(bs))}
        res[cond] = out
    return res


def measure_probes(media, results, maps) -> dict:
    """Measurement 3: per block and scene, leave-one-frame-out ridge R^2 of log true depth from the input tokens'
    states, and from their position alone (one-hot row and column)."""
    res = {"scenes": {}}
    blocks = None
    for role, uid in SCENES.items():
        z = np.load(clip_dir(results, "off0", uid) / "logs.npz")
        frames = z["token_states_frames"].tolist()
        blocks = z["token_states_blocks"].tolist()
        ys, xs = np.divmod(np.arange(GRID_H * GRID_W), GRID_W)
        y, fold, keep = [], [], []
        for i, lf in enumerate(frames):
            k = 4 * lf
            tr = token_rho(maps[role][k]["rho"], maps[role][k]["valid"], maps[role]["rho_max"] / 159).ravel()
            ok = np.isfinite(tr)
            keep.append(i * GRID_H * GRID_W + np.flatnonzero(ok))
            y.append(-np.log(tr[ok]))
            fold.append(np.full(ok.sum(), lf))
        keep, y, fold = np.concatenate(keep), np.concatenate(y), np.concatenate(fold)
        pos = np.zeros((len(keep), GRID_H + GRID_W))
        within = keep % (GRID_H * GRID_W)
        pos[np.arange(len(keep)), ys[within]] = 1
        pos[np.arange(len(keep)), GRID_H + xs[within]] = 1
        base = probe_r2(pos, y, fold)
        states = z["token_states"]
        r2 = []
        for bi in range(len(blocks)):
            r2.append(probe_r2(states[bi, keep].astype(np.float64), y, fold))
            print(f"  probe {role} block {blocks[bi]:>2}: R2 {r2[-1]:.3f} (position {base:.3f})", flush=True)
        del states
        res["scenes"][role] = {"n_tokens": int(len(y)), "position_r2": base, "state_r2": r2}
    gain = np.mean([np.array(v["state_r2"]) - v["position_r2"] for v in res["scenes"].values()], 0)
    res["blocks"] = blocks
    res["mean_gain_over_position"] = gain.tolist()
    hit = np.flatnonzero(gain >= 0.1)
    res["represented_from_block"] = int(blocks[hit[0]]) if len(hit) else None
    return res


def run(media: Path, results: Path, depth_dir: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    maps = stereo(media, depth_dir, out)
    m, per_match = measure_output(media, results, maps)
    np.savez(out / "e3o_matches.npz", **per_match)
    m["readings"] = readings(m)
    print(json.dumps({"identity": m["identity"], "readings": m["readings"]}, indent=1, default=float))
    for key, v in m["matches"].items():
        print(f"{key:<14} n {v['n']:>4}  implied {v['median_implied_depth']:8.1f}  true {v['median_true_depth']:8.1f}"
              f"  scale {v['median_scale']:6.3f}  rho_s {v['spearman_implied_true']:+.2f}  "
              f"px meas {v['median_measured_px']:6.1f} true {v['median_true_px']:6.1f}")
    m["correspondence"] = measure_correspondence(media, results, maps)
    for cond in CORR_CONDITIONS:
        for step, v in m["correspondence"].get(cond, {}).items():
            print(f"corr {cond} {step}: use onset {v['use_onset']}, max b {v['max_b']:.3f}; b by block "
                  + " ".join(f"{r['avg']['b']:.2f}" for r in v["blocks"]))
    m["probes"] = measure_probes(media, results, maps)
    print(f"probes: represented from block {m['probes']['represented_from_block']}; gain by block "
          + " ".join(f"{g:.2f}" for g in m["probes"]["mean_gain_over_position"]))
    (out / "e3o_results.json").write_text(json.dumps(m, indent=1, default=float))
    print(f"wrote {out / 'e3o_results.json'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["depth", "stereo", "run", "amended"])
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--depth", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.mode == "depth":
        depth(a.media, a.out)
    elif a.mode == "stereo":
        stereo(a.media, a.depth, a.out)
    elif a.mode == "amended":
        amended(a.media, a.results, a.depth, a.out)
    else:
        run(a.media, a.results, a.depth, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
