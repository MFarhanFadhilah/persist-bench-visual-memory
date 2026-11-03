"""Does a generated clip follow the TARGET camera, or copy the INPUT camera's turn? (CPU, no GPU,
no judge, no network; needs opencv-python: pip install opencv-python-headless). Owner: Hans (H1).

Why this separates the two explanations for a "lost" object: in a PersistBench case the input
camera turns far away from the object (55-62 deg in the two E3M cases) while the target camera
barely turns (3-6 deg) and keeps the object in view. If the model ignores or misreads the target
camera and copies the input video's turn, the object leaves the generated view: that looks like
forgetting but is a camera failure. So: measure how far the generated camera turns.

    python scripts/camera_follow_check.py --case-dir ~/pb_prepared/static/<uid> \
        --generated <video.mp4> --out ~/camera_look/<uid>_follow

It estimates each video's camera rotation from the pixels (ORB features between consecutive
frames, essential matrix with the case's intrinsics, rotations chained from frame 0; homography if
a pair has too little parallax) for three videos:
  * reference.mp4 and source.mp4 from the case folder, whose true rotations are known
    (target_c2w.npy, input_c2w.npy): this measures the estimator's own error, so the generated
    number can be trusted only as far as these two agree with the truth;
  * the generated clip, 832x480: intrinsics adjusted for ReCamMaster's resize-to-cover and centre
    crop of the 1024x768 frames.
Writes <out>.csv (per-frame yaw, pitch and total angle from frame 0) and <out>.png (yaw curves),
and prints a summary. Yaw: + = turning right, OpenCV camera axes (x right, y down, z forward).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

GEN_W, GEN_H = 832, 480


def read_gray(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not out:
        raise SystemExit(f"{path}: no frames")
    return out


def crop_intrinsic(k: np.ndarray, src_wh: tuple[int, int], dst_wh=(GEN_W, GEN_H)) -> np.ndarray:
    """K after resize-to-cover then centre crop (what ReCamMaster's script does to its input)."""
    (w, h), (W, H) = src_wh, dst_wh
    s = max(W / w, H / h)
    nw, nh = round(w * s), round(h * s)
    left, top = (nw - W) // 2, (nh - H) // 2
    k2 = k.astype(float).copy()
    k2[0, 0] *= s
    k2[1, 1] *= s
    k2[0, 2] = k[0, 2] * s - left
    k2[1, 2] = k[1, 2] * s - top
    return k2


def scale_intrinsic(k: np.ndarray, src_wh, dst_wh) -> np.ndarray:
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    k2 = k.astype(float).copy()
    k2[0, 0] *= sx
    k2[0, 2] *= sx
    k2[1, 1] *= sy
    k2[1, 2] *= sy
    return k2


def pair_rotation(a: np.ndarray, b: np.ndarray, k: np.ndarray, orb) -> tuple[np.ndarray, str]:
    """Rotation of camera b in camera a's frame (c2w convention), and how it was found."""
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 15 or len(kb) < 15:
        return np.eye(3), "no features"
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 15:
        return np.eye(3), "few matches"
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    e, mask = cv2.findEssentialMat(pa, pb, k, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if e is not None and e.shape == (3, 3):
        n, r, _, _ = cv2.recoverPose(e, pa, pb, k, mask=mask)
        if n >= 30:
            return r.T, "essential"
    h, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)   # little parallax: treat as a pure rotation
    if h is None:
        return np.eye(3), "failed"
    r = np.linalg.inv(k) @ h @ k
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = -r
    return r.T, "homography"


def angles(r: np.ndarray) -> tuple[float, float, float]:
    fwd = r[:, 2]
    yaw = float(np.degrees(np.arctan2(fwd[0], fwd[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(-fwd[1], -1, 1))))
    total = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    return yaw, pitch, total


def estimate(frames: list[np.ndarray], k: np.ndarray) -> tuple[pd.DataFrame, dict]:
    orb = cv2.ORB_create(3000)
    r = np.eye(3)
    rows, how = [dict(zip(("yaw", "pitch", "total"), angles(r)))], {}
    for i in range(1, len(frames)):
        dr, m = pair_rotation(frames[i - 1], frames[i], k, orb)
        how[m] = how.get(m, 0) + 1
        r = r @ dr
        rows.append(dict(zip(("yaw", "pitch", "total"), angles(r))))
    return pd.DataFrame(rows), how


def truth(c2w: np.ndarray) -> pd.DataFrame:
    r0 = c2w[0][:3, :3]
    return pd.DataFrame([dict(zip(("yaw", "pitch", "total"), angles(r0.T @ p[:3, :3]))) for p in c2w])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True, type=Path, help="pb_prepared/<subset>/<uid>")
    ap.add_argument("--generated", type=Path, help="the generated video.mp4 (omit to only validate)")
    ap.add_argument("--out", required=True, type=Path, help="output prefix")
    a = ap.parse_args()
    d = a.case_dir.expanduser()
    info = json.loads((d / "case.json").read_text())
    k_src = np.asarray(info["intrinsic"], dtype=float)

    series, how = {}, {}
    for name, video, poses in (("reference", "reference.mp4", "target_c2w.npy"),
                               ("source", "source.mp4", "input_c2w.npy")):
        frames = read_gray(d / video)
        h, w = frames[0].shape
        # case.json's intrinsic is for the archive's frames; prepare keeps their size
        k = k_src if (w, h) == (round(2 * k_src[0, 2]), round(2 * k_src[1, 2])) else \
            scale_intrinsic(k_src, (round(2 * k_src[0, 2]), round(2 * k_src[1, 2])), (w, h))
        series[f"{name}_est"], how[name] = estimate(frames, k)
        series[f"{name}_true"] = truth(np.load(d / poses))
        src_wh = (w, h)
    if a.generated:
        frames = read_gray(a.generated)
        h, w = frames[0].shape
        k = crop_intrinsic(k_src if src_wh == (round(2 * k_src[0, 2]), round(2 * k_src[1, 2])) else
                           scale_intrinsic(k_src, (round(2 * k_src[0, 2]), round(2 * k_src[1, 2])), src_wh),
                           src_wh, (w, h))
        series["generated_est"], how["generated"] = estimate(frames, k)

    n = min(len(s) for s in series.values())
    table = pd.concat({k: v.iloc[:n] for k, v in series.items()}, axis=1)
    table.columns = [f"{a_}_{b}" for a_, b in table.columns]
    table.index.name = "frame"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(f"{a.out}.csv")

    last = table.iloc[-1]
    print(f"frames compared: {n}; pair methods: {how}")
    print("\nestimator check (estimated vs true, degrees):")
    for v in ("reference", "source"):
        err = (table[f"{v}_est_yaw"] - table[f"{v}_true_yaw"]).abs().max()
        print(f"  {v:9s} final yaw est {last[f'{v}_est_yaw']:+7.1f}  true {last[f'{v}_true_yaw']:+7.1f}   "
              f"max |yaw error| over frames {err:5.1f}")
    if a.generated:
        g = last["generated_est_yaw"]
        dt, di = abs(g - last["reference_true_yaw"]), abs(g - last["source_true_yaw"])
        print(f"\ngenerated final yaw {g:+.1f} deg (total angle {last['generated_est_total']:.1f});"
              f" target camera {last['reference_true_yaw']:+.1f}, input camera {last['source_true_yaw']:+.1f}")
        print(f"  distance to target {dt:.1f} deg, to input {di:.1f} deg -> closer to the "
              f"{'TARGET (follows the camera)' if dt < di else 'INPUT (copies the input turn)'}")
        print("  Trust this only if the estimator errors above are small compared with the gap "
              "between the target and input curves.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        for col, style in (("reference_true_yaw", "-"), ("source_true_yaw", "-"), ("reference_est_yaw", ":"),
                           ("source_est_yaw", ":"), ("generated_est_yaw", "-")):
            if col in table:
                width = 2 if "generated" in col else 1
                ax.plot(table.index, table[col], style, label=col.replace("_yaw", ""), lw=width)
        hidden = info.get("hidden_frames")
        ax.set_xlabel("frame")
        ax.set_ylabel("yaw from frame 0 (deg, + = right)")
        ax.set_title(f"{d.name}  (n = 1 clip, {d.parent.name}, hidden frames {hidden or 'see dev.csv'})", fontsize=8)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out}.png", dpi=120)
    except ImportError:
        pass
    print(f"\nwrote {a.out}.csv and {a.out}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
