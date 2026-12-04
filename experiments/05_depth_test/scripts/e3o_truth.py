"""E3O ground truth next to each clip: what a correct renderer would show.

    python e3o_truth.py depth <scene>     # plane-sweep inverse depth for all 81 frames (cached)
    python e3o_truth.py frames            # the truth at video frames 20-32 (E3O's stereo frames): sheet + PSNR
    python e3o_truth.py render            # truth videos for every condition (needs depth for all frames)

No shift: the truth is the input footage itself (exact). A shifted camera (sideways x or forward z, in the first
pose's axes, ramped in over video frames 0-20 as the config's latent ramp 0-5) has no footage, so its truth is
approximate: each output pixel p takes the input pixel s whose point the shifted camera sees at p (s + u(s) = p,
solved by fixed-point iteration, u = the shift's displacement at s's inverse depth). Inverse depth: plane-sweep stereo
with the known cameras (e3o_measure.plane_sweep), smoothed from its valid pixels (normalised Gaussian, sigma 40 px),
since per-pixel stereo noise shatters a warp. Where s falls outside the input frame or the iteration does not settle
(behind a nearer object), the truth is unknown: grey, and left out of every comparison.

Writes $E3M_RESULTS/analysis/e3o/stereo_all_<scene>.npz, $E3M_RESULTS/analysis/e3o/truth/<scene>_<cond>.mp4 and
_known.npz, $E3M_RESULTS/figures/e3o_truth_<scene>.jpg and analysis/e3o/e3o_truth.json (PSNR of each clip against
its truth, on known pixels).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))
import e3o_measure as m  # noqa: E402

RESULTS = Path(os.environ.get("E3M_RESULTS", str(Path.home() / "e3m_results"))).expanduser()   # rule 7
MEDIA = Path(os.environ.get("E3M_MEDIA", str(RESULTS / "media"))).expanduser()
OUT = RESULTS / "analysis" / "e3o"
GREY = np.array([128, 128, 128], np.uint8)


def depth_all(role: str) -> None:
    uid = m.SCENES[role]
    d = MEDIA / "static" / uid
    gray, poses, K = m.gray_frames(d / "reference.mp4"), np.load(d / "target_c2w.npy"), m.model_K(d)
    rmax = m.rho_max_of(RESULTS / "analysis" / "e3o_depth", role)
    rho, valid = [], []
    for k in range(len(gray)):
        r = m.plane_sweep(gray, poses, K, k, rmax)
        rho.append(r["rho"].astype(np.float16))
        valid.append(r["valid"])
        print(f"{role} frame {k}: valid {r['valid'].mean():.0%}", flush=True)
    np.savez_compressed(OUT / f"stereo_all_{role}.npz", rho=np.stack(rho), valid=np.stack(valid), rho_max=rmax)


def dense(rho: np.ndarray, valid: np.ndarray, floor: float, sigma: float = 40.0) -> np.ndarray:
    """A smooth inverse depth for every pixel from the valid stereo pixels (normalised Gaussian; where too few are
    near, a second, wider pass)."""
    w = valid.astype(np.float32)
    r = np.where(valid, np.maximum(rho.astype(np.float32), floor), 0)
    out = None
    for s in (sigma, 4 * sigma):
        num, den = cv2.GaussianBlur(r, (0, 0), s), cv2.GaussianBlur(w, (0, 0), s)
        est = num / np.maximum(den, 1e-6)
        out = np.where(den > 0.05, est, np.nan) if out is None else np.where(np.isnan(out) & (den > 1e-4), est, out)
    med = float(np.median(r[valid])) if valid.any() else floor
    return np.where(np.isnan(out), med, out).astype(np.float32)


def displacement(sx, sy, rho, K, t_cam):
    """Where a point at pixel (sx, sy) with inverse depth rho lands after the camera centre moves by t_cam."""
    Kinv = np.linalg.inv(K)
    rx, ry = Kinv[0, 0] * sx + Kinv[0, 2], Kinv[1, 1] * sy + Kinv[1, 2]
    zx, zy, zz = rx - rho * t_cam[0], ry - rho * t_cam[1], 1.0 - rho * t_cam[2]
    ok = zz > 0.05
    zz = np.where(ok, zz, 1.0)
    return K[0, 0] * zx / zz + K[0, 2], K[1, 1] * zy / zz + K[1, 2], ok


def warp(img: np.ndarray, rho: np.ndarray, K: np.ndarray, t_cam: np.ndarray, iters: int = 8):
    """The view from a camera whose centre moved by t_cam (this camera's axes, same rotation): (image, known)."""
    H, W = rho.shape
    py, px = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    sx, sy = px.copy(), py.copy()
    for _ in range(iters):                                  # s <- s + (p - landing(s))
        r = cv2.remap(rho, sx - 0.5, sy - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lx, ly, ok = displacement(sx, sy, r, K, t_cam)
        sx, sy = (sx + (px - lx)).astype(np.float32), (sy + (py - ly)).astype(np.float32)
    r = cv2.remap(rho, sx - 0.5, sy - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lx, ly, ok = displacement(sx, sy, r, K, t_cam)
    settled = ok & (np.hypot(lx - px, ly - py) < 1.0)
    inside = (sx >= 0) & (sx <= W) & (sy >= 0) & (sy <= H)
    known = settled & inside
    out = cv2.remap(img, sx - 0.5, sy - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[~known] = GREY
    return out, known


def render() -> None:
    (OUT / "truth").mkdir(parents=True, exist_ok=True)
    report, conds = {}, ["off0", *m.CONDITIONS]
    for role, uid in m.SCENES.items():
        d = MEDIA / "static" / uid
        inp = m.input_rgb(d / "reference.mp4")
        poses, K = np.load(d / "target_c2w.npy"), m.model_K(d)
        z = np.load(OUT / f"stereo_all_{role}.npz")
        floor = float(z["rho_max"]) / 159
        rho = [dense(z["rho"][k], z["valid"][k], floor) for k in range(len(inp))]
        sheet_gen, sheet_truth = [], []
        for cond in conds:
            if cond == "off0":
                truth, known = inp, np.ones(inp.shape[:3], bool)
            else:
                dvec = np.asarray(m.CONDITIONS[cond], float)
                frames, ks = [], []
                for k in range(len(inp)):
                    w = min(k / 20.0, 1.0)                                  # the latent ramp 0-5 = video frames 0-20
                    t_cam = poses[k][:3, :3].T @ poses[0][:3, :3] @ (w * dvec)
                    f, kn = warp(inp[k], rho[k], K, t_cam)
                    frames.append(f)
                    ks.append(kn)
                truth, known = np.stack(frames), np.stack(ks)
            imageio.mimwrite(OUT / "truth" / f"{role}_{cond}.mp4", list(truth), fps=30, quality=7)
            np.savez_compressed(OUT / "truth" / f"{role}_{cond}_known.npz", known=np.packbits(known))
            gen = m.clip_frames(m.clip_dir(RESULTS, cond, uid) / "video.mp4")
            ps = []
            for k in (20, 24, 28, 32, 40, 60, 80):
                kn = known[k]
                mse = np.mean((gen[k][kn].astype(float) - truth[k][kn].astype(float)) ** 2) if kn.any() else np.nan
                ps.append(float(10 * np.log10(255 ** 2 / max(mse, 1e-9))))
            report[f"{role}/{cond}"] = {"psnrKnown": float(np.nanmean(ps)), "knownShare": float(known[20:].mean())}
            print(f"{role:<6} {cond:<8} PSNR vs truth (known pixels, frames 20-80) {np.nanmean(ps):5.1f} dB; "
                  f"truth known for {known[20:].mean():.0%} of pixels", flush=True)
            sheet_gen.append(gen[28])
            sheet_truth.append(truth[28])
        tile = lambda f: cv2.resize(f, (320, 185))  # noqa: E731
        gap = np.full((185, 4, 3), 255, np.uint8)
        rows = [np.concatenate(sum(([tile(f), gap] for f in r), [])[:-1], 1) for r in (sheet_gen, sheet_truth)]
        cv2.imwrite(str(RESULTS / "figures" / f"e3o_truth_{role}.jpg"),
                    cv2.cvtColor(np.concatenate([rows[0], np.full((6, rows[0].shape[1], 3), 255, np.uint8), rows[1]], 0),
                                 cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
    (OUT / "e3o_truth.json").write_text(json.dumps(report, indent=1))


def render_frames() -> None:
    """The truth at video frames 20, 24, 28 and 32 only, from the stereo depth E3O already has there
    (analysis/e3o/stereo_<scene>.npz): the frame-28 sheet per scene (clips over truths) and PSNR on known pixels."""
    report, conds, frames = {}, ["off0", *m.CONDITIONS], m.FRAMES
    for role, uid in m.SCENES.items():
        d = MEDIA / "static" / uid
        inp = m.input_rgb(d / "reference.mp4")
        poses, K = np.load(d / "target_c2w.npy"), m.model_K(d)
        z = np.load(OUT / f"stereo_{role}.npz")
        floor = float(z["rho_max"]) / 159
        rho = {k: dense(z[f"rho_{k}"], z[f"valid_{k}"], floor) for k in frames}
        sheet_gen, sheet_truth = [], []
        for cond in conds:
            gen = m.clip_frames(m.clip_dir(RESULTS, cond, uid) / "video.mp4")
            ps, kshare, t28 = [], [], None
            for k in frames:
                if cond == "off0":
                    tr, kn = inp[k], np.ones(inp.shape[1:3], bool)
                else:
                    t_cam = poses[k][:3, :3].T @ poses[0][:3, :3] @ np.asarray(m.CONDITIONS[cond], float)
                    tr, kn = warp(inp[k], rho[k], K, t_cam)
                mse = np.mean((gen[k][kn].astype(float) - tr[kn].astype(float)) ** 2) if kn.any() else np.nan
                ps.append(float(10 * np.log10(255 ** 2 / max(mse, 1e-9))) if kn.any() else np.nan)
                kshare.append(float(kn.mean()))
                if k == 28:
                    t28 = tr
            report[f"{role}/{cond}"] = {"psnrKnown": float(np.nanmean(ps)) if np.isfinite(ps).any() else None,
                                        "knownShare": float(np.mean(kshare)), "frames": frames}
            print(f"{role:<6} {cond:<8} PSNR vs truth (known pixels, frames 20-32) "
                  f"{report[f'{role}/{cond}']['psnrKnown'] or float('nan'):5.1f} dB; truth known for {np.mean(kshare):.0%}",
                  flush=True)
            sheet_gen.append(gen[28])
            sheet_truth.append(t28)
        tile = lambda f: cv2.resize(f, (320, 185))  # noqa: E731
        gap = np.full((185, 4, 3), 255, np.uint8)
        rows = [np.concatenate(sum(([tile(f), gap] for f in r), [])[:-1], 1) for r in (sheet_gen, sheet_truth)]
        (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(RESULTS / "figures" / f"e3o_truth_{role}.jpg"),
                    cv2.cvtColor(np.concatenate([rows[0], np.full((6, rows[0].shape[1], 3), 255, np.uint8), rows[1]], 0),
                                 cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
    (OUT / "e3o_truth.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "depth":
        depth_all(sys.argv[2])
    elif sys.argv[1] == "frames":
        render_frames()
    else:
        render()
