"""Where the object is in a generated clip, and how much of its movement the camera explains (hans_e1).

An earlier write-up reads the lost case as a camera-following failure (its tower leaves the requested position),
while prereg/E0C.md (2026-11-03) measures only ~10 deg of camera drift, too little to push the tower out of view.
Both can hold if the object moves *by itself*. This module measures that, for any generated clip:

1. Track the object with SAM2, prompted by the input's object mask at frame 0 (the output's frame 0 copies the
   input's), one video frame per latent frame.
2. Per tracked frame: the object's size, its overlap with where the requested view has it (reference_mask; used to
   *evaluate* only, never to change what is generated, AGENTS.md rule 12) and its horizontal direction in degrees,
   with the camera model of scripts/camera_follow_check.py (case.json intrinsics, resize-to-cover, centre crop).
3. Given camera_follow_check's CSV for the same video: how far the object moved beyond what the generated camera's
   turn explains (pure-rotation approximation). Near 0: the camera moved it. Large: it moved in the scene.

    python notebooks/hans_e1/tower.py --case-dir <data>/static/<uid> --video <clip>/video.mp4 --hidden 60-80 \\
        --checkpoint sam2.1_hiera_small.pt --camera-csv <camera_check>.csv --out <dir>/<name>
    python notebooks/hans_e1/tower.py --summarize <dir>          # one row per checked video

Writes <out>.csv (per tracked frame), <out>.json (summary) and <out>_masks.npz. Needs SAM2 (extern/sam2) and a GPU
for speed (CPU works, slowly). The pure functions below are what notebooks/hans_e1/test_tower.py covers
(run it with: pytest notebooks/hans_e1). Kept inside notebooks/ so this pilot touches nothing else in the repo.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

GEN_W, GEN_H = 832, 480
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"   # E3K's tracker: SAM2.1 hiera small
EXPLAINED_DEG = 5.0      # the camera estimator's own error on these cases is up to 5.3 deg (prereg/E0C.md)
MOVED_DEG = 10.0         # twice that: beyond it, the object moved by itself
PRESENT_FRACTION = 0.25  # "present" = tracked area at least this share of the requested-view area
MIN_PIXELS = 200         # below this a tracked mask is noise: no direction is computed
STARTED_DEG = 3.0        # "has started to move" = this far from its frame-0 direction (raw, in the picture)


# ------------------------------------------------------------------ camera model (as camera_follow_check.py)
def scale_intrinsic(k: np.ndarray, src_wh, dst_wh) -> np.ndarray:
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    k2 = np.asarray(k, float).copy()
    k2[0, 0] *= sx
    k2[0, 2] *= sx
    k2[1, 1] *= sy
    k2[1, 2] *= sy
    return k2


def crop_intrinsic(k: np.ndarray, src_wh, dst_wh=(GEN_W, GEN_H)) -> np.ndarray:
    """K after resize-to-cover then centre crop (what ReCamMaster's script does to its input)."""
    (w, h), (W, H) = src_wh, dst_wh
    s = max(W / w, H / h)
    nw, nh = round(w * s), round(h * s)
    left, top = (nw - W) // 2, (nh - H) // 2
    k2 = np.asarray(k, float).copy()
    k2[0, 0] *= s
    k2[1, 1] *= s
    k2[0, 2] = k[0, 2] * s - left
    k2[1, 2] = k[1, 2] * s - top
    return k2


def generated_intrinsic(k_case: np.ndarray, src_wh, dst_wh=(GEN_W, GEN_H)) -> np.ndarray:
    """Intrinsics of a generated frame. case.json's matrix is for the archive's frames (size 2*cx x 2*cy); the case
    videos may have been resized from those (src_wh), then ReCamMaster covers-and-crops to 832x480."""
    k_case = np.asarray(k_case, float)
    archive_wh = (round(2 * k_case[0, 2]), round(2 * k_case[1, 2]))
    k = k_case if tuple(src_wh) == archive_wh else scale_intrinsic(k_case, archive_wh, src_wh)
    return crop_intrinsic(k, src_wh, dst_wh)


def direction_deg(x: float, k: np.ndarray) -> float:
    """Horizontal direction of pixel column x from the optical axis, degrees (+ = right)."""
    return float(np.degrees(np.arctan((x - k[0, 2]) / k[0, 0])))


def centroid_x(mask: np.ndarray) -> float:
    xs = np.nonzero(mask)[1]
    return float(xs.mean()) if len(xs) >= MIN_PIXELS else math.nan


def unexplained_deg(direction: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Movement of the object beyond what the camera's turn explains, from the first frame on (degrees).

    Yaw + = the camera turns right, so a still object drifts left by the same angle: expected direction
    d0 - (yaw - yaw0). Returns direction - expected = (d - d0) + (yaw - yaw0); NaN where the object is not tracked.
    """
    direction, yaw = np.asarray(direction, float), np.asarray(yaw, float)
    return (direction - direction[0]) + (yaw - yaw[0])


def parse_hidden(spec: str | None) -> set[int]:
    """'60-80' -> {60, ..., 80} (video frames); empty or None -> empty set."""
    if not spec:
        return set()
    a, _, b = str(spec).partition("-")
    return set(range(int(a), int(b or a) + 1))


# ------------------------------------------------------------------ per-frame table and summary
def frame_table(tracked: dict[int, np.ndarray], requested: np.ndarray, k: np.ndarray,
                yaw: pd.Series | None = None, source: np.ndarray | None = None) -> pd.DataFrame:
    """One row per tracked video frame. ``requested``: (T, H, W) requested-view masks at model resolution;
    ``source``: the input video's object masks, same size (the input video is cropped the same way, so the same
    intrinsics give the input tower's direction: does the output tower move before the input tower does?)."""
    rows = []
    for v in sorted(tracked):
        m = tracked[v]
        r = requested[min(v, len(requested) - 1)]
        inter, union = int((m & r).sum()), int((m | r).sum())
        cx, rx = centroid_x(m), centroid_x(r)
        sx = centroid_x(source[min(v, len(source) - 1)]) if source is not None else math.nan
        rows.append({
            "video_frame": v, "latent_frame": v // 4, "area": int(m.sum()), "requested_area": int(r.sum()),
            "iou": inter / union if union else math.nan,
            "direction_deg": direction_deg(cx, k) if not math.isnan(cx) else math.nan,
            "requested_direction_deg": direction_deg(rx, k) if not math.isnan(rx) else math.nan,
            "input_direction_deg": direction_deg(sx, k) if not math.isnan(sx) else math.nan,
            "camera_yaw_deg": float(yaw.get(v, math.nan)) if yaw is not None else math.nan,
        })
    t = pd.DataFrame(rows)
    t["unexplained_deg"] = unexplained_deg(t["direction_deg"], t["camera_yaw_deg"]) if yaw is not None else math.nan
    return t


def summarize_frames(t: pd.DataFrame, hidden: set[int]) -> dict:
    """The few numbers a screen is judged by (see notebooks/hans_e1/PREREG.md)."""
    present = t["area"] >= PRESENT_FRACTION * t["requested_area"].clip(lower=1)
    is_hidden = t["video_frame"].isin(hidden)
    away = t[(t["iou"] < 0.1) & (t["latent_frame"] > 0)]
    moved = t["unexplained_deg"].abs()
    out = {
        "frames_tracked": int(len(t)),
        "present_visible": float(present[~is_hidden].mean()) if (~is_hidden).any() else math.nan,
        "present_hidden": float(present[is_hidden].mean()) if is_hidden.any() else math.nan,
        "iou_visible": float(t.loc[~is_hidden, "iou"].mean()) if (~is_hidden).any() else math.nan,
        "iou_hidden": float(t.loc[is_hidden, "iou"].mean()) if is_hidden.any() else math.nan,
        "area_hidden": int(t.loc[is_hidden, "area"].sum()),     # compare with the baseline's: do-no-harm >= 90%
        "first_latent_off_position": int(away["latent_frame"].min()) if len(away) else None,
        "camera_final_yaw_deg": float(t["camera_yaw_deg"].dropna().iloc[-1]) if t["camera_yaw_deg"].notna().any()
        else math.nan,
        "max_unexplained_deg": float(moved.max()) if moved.notna().any() else math.nan,
    }
    out["first_latent_output_moved"] = first_moved(t, "direction_deg")
    out["first_latent_input_moved"] = first_moved(t, "input_direction_deg")
    m = out["max_unexplained_deg"]
    if math.isnan(m):
        out["reading"] = "no camera check given (or object never tracked): position only"
    elif m <= EXPLAINED_DEG:
        out["reading"] = "the camera's turn explains the object's movement"
    elif m >= MOVED_DEG:
        out["reading"] = "the object moved by itself, beyond the camera's turn"
    else:
        out["reading"] = "unclear: within twice the camera estimator's error"
    return out


def first_moved(t: pd.DataFrame, column: str) -> int | None:
    """First latent frame whose direction is STARTED_DEG or more from frame 0's (None if never, or no data)."""
    if column not in t or t[column].isna().all() or math.isnan(t[column].iloc[0]):
        return None
    off = t[(t[column] - t[column].iloc[0]).abs() >= STARTED_DEG]
    return int(off["latent_frame"].min()) if len(off) else None


# ------------------------------------------------------------------ SAM2 (GPU part)
def track(frames: list[np.ndarray], prompt: np.ndarray, checkpoint: str, device: str) -> list[np.ndarray]:
    """SAM2 masks for ``frames`` (a list of HxWx3 uint8), prompted with ``prompt`` (HxW bool) on the first."""
    import imageio.v2 as imageio
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(SAM2_CONFIG, checkpoint, device=device)
    masks = [np.zeros(frames[0].shape[:2], bool) for _ in frames]
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        for i, f in enumerate(frames):
            imageio.imwrite(f"{tmp}/{i:05d}.jpg", f, quality=95)
        state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=device == "cpu")
        predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt)
        for idx, _, logits in predictor.propagate_in_video(state):
            masks[idx] = (logits[0, 0] > 0).cpu().numpy()
    return masks


def check_video(case_dir: Path, video: Path, checkpoint: str, out: Path, hidden: set[int],
                camera_csv: Path | None = None, device: str = "cuda") -> dict:
    import imageio.v2 as imageio

    from vmem.data.inputs import load_mask
    from vmem.data.tokens import TokenGrid

    grid = TokenGrid()
    reader = imageio.get_reader(str(video))
    every = [np.asarray(f) for f in reader]
    reader.close()
    assert every[0].shape[:2] == (grid.height, grid.width), f"{video}: {every[0].shape}, expected 480x832"
    picked = list(range(0, len(every), grid.temporal_stride))            # one video frame per latent frame
    source = load_mask(str(case_dir / "source_mask.npz"), grid)          # input object, every frame
    prompt = source[0]                                                   # SAM2 is prompted with frame 0
    requested = load_mask(str(case_dir / "reference_mask.npz"), grid)    # where the requested view has it
    ref = imageio.get_reader(str(case_dir / "reference.mp4"))
    src_h, src_w = np.asarray(ref.get_data(0)).shape[:2]
    ref.close()
    k = generated_intrinsic(json.loads((case_dir / "case.json").read_text())["intrinsic"], (src_w, src_h))

    masks = track([every[i] for i in picked], prompt, checkpoint, device)
    yaw = pd.read_csv(camera_csv, index_col=0)["generated_est_yaw"] if camera_csv else None
    table = frame_table(dict(zip(picked, masks)), requested, k, yaw, source)
    summary = {"video": str(video), "case": case_dir.name, **summarize_frames(table, hidden)}

    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(f"{out}.csv", index=False)
    Path(f"{out}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(f"{out}_masks.npz", masks=np.packbits(np.stack(masks), axis=None),
                        shape=np.array((len(masks), *masks[0].shape)), video_frames=np.array(picked))
    return summary


def summarize_dir(folder: Path) -> pd.DataFrame:
    rows = [{"name": p.stem, **json.loads(p.read_text())} for p in sorted(Path(folder).glob("*.json"))]
    cols = ["name", "present_visible", "present_hidden", "iou_visible", "iou_hidden", "area_hidden",
            "first_latent_off_position", "first_latent_output_moved", "first_latent_input_moved",
            "camera_final_yaw_deg", "max_unexplained_deg", "reading"]
    return pd.DataFrame(rows, columns=cols)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case-dir", type=Path, help="<data_root>/<subset>/<uid> (source_mask.npz, reference_mask.npz,"
                    " reference.mp4, case.json)")
    ap.add_argument("--video", type=Path, help="a generated video.mp4 (or tweedie_sNN.mp4), 832x480")
    ap.add_argument("--hidden", default="", help="hidden video frames, as in the case table, e.g. 60-80")
    ap.add_argument("--checkpoint", help="SAM2.1 hiera small checkpoint")
    ap.add_argument("--camera-csv", type=Path, help="camera_follow_check.py's <out>.csv for the same video")
    ap.add_argument("--out", type=Path, help="output prefix")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--summarize", type=Path, help="print one row per <name>.json in this folder and stop")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    if a.summarize:
        print(summarize_dir(a.summarize).round(2).to_string(index=False))
        return 0
    missing = [n for n in ("case_dir", "video", "checkpoint", "out") if getattr(a, n) is None]
    if missing:
        ap.error("missing: " + ", ".join("--" + n.replace("_", "-") for n in missing))
    s = check_video(a.case_dir.expanduser(), a.video, a.checkpoint, a.out, parse_hidden(a.hidden), a.camera_csv,
                    a.device)
    t = pd.read_csv(f"{a.out}.csv")
    print(t.round(2).to_string(index=False))
    print("\n" + "\n".join(f"{k}: {round(v, 3) if isinstance(v, float) else v}" for k, v in s.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
