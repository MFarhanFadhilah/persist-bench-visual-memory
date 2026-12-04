"""hans_e1 E2 diagnostic (exploratory, not pre-registered): is each failure a lost object or one never placed?

For every E2 clip, combines tower.py's per-frame table (already written by the E2 notebook) with the camera check
(scripts/camera_follow_check.py, run on the same clip) into one row:
  - camera: "follows" (the generated camera ends nearer the requested camera's yaw than the input's), "input"
    (nearer the input's), or "unclear" (the estimator's own error on the reference / source videos is at least half
    the gap between the requested and input yaw, so its verdict cannot be trusted);
  - placement: "kept" (in place in the hidden frames, as e2_read.py), "lost after view" (at the requested position
    while visible, iou_visible >= 0.15, but not in place once hidden), or "never placed" (iou_visible < 0.15: off
    position even while the object is in view, so the failure is not one of memory);
  - drift_visible_deg: the object's largest movement, over the visible frames, beyond what the generated camera's
    turn explains (tower.unexplained_deg with the camera check's yaw), without rerunning SAM2.
``sheet`` draws, for one clip, the input with its mask, the generated clip with SAM2's track and the requested
position, and the requested view, so a tracking failure can be told from a placement failure by eye.

    python experiments/_shared/e2_diag.py --checks <drive>/hans_e1_e2_checks --hidden-json hidden.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"hans_e1_{name}", _here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tower, step4, e2_read = _load("tower"), _load("step4"), _load("e2_read")
IOU = e2_read.IOU
UNCLEAR_SHARE = 0.5


def camera_name(setting: str, uid: str, seed: int) -> str:
    return f"camera_{setting}_{uid}_s{seed}"


def camera_call(cam: dict) -> str:
    gap = abs(cam["target_final_yaw"] - cam["input_final_yaw"])
    err = max(cam["reference_err_max"], cam["source_err_max"])
    if not gap or err >= UNCLEAR_SHARE * gap:
        return "unclear"
    return "follows" if cam["camera_verdict"] == "TARGET" else "input"


def placement(summary: dict) -> str:
    in_place = (summary.get("present_hidden") or 0) >= e2_read.PRESENT and (summary.get("iou_hidden") or 0) >= IOU
    if in_place:
        return "kept"
    return "lost after view" if (summary.get("iou_visible") or 0) >= IOU else "never placed"


def drift_visible(tower_csv: Path, camera_csv: Path, hidden: set[int]) -> float:
    t = pd.read_csv(tower_csv)
    yaw = pd.read_csv(camera_csv, index_col=0)["generated_est_yaw"]
    t = t[~t["video_frame"].isin(hidden)].reset_index(drop=True)
    d = tower.unexplained_deg(t["direction_deg"], t["video_frame"].map(yaw).astype(float))
    d = np.abs(d[~np.isnan(d)])
    return float(d.max()) if len(d) else math.nan


def row(checks: Path, setting: str, uid: str, seed: int, hidden: set[int]) -> dict | None:
    name = e2_read.check_name(setting, uid, seed)
    tj, tc = checks / f"{name}.json", checks / f"{name}.csv"
    cc = checks / f"{camera_name(setting, uid, seed)}.csv"
    if not tj.exists():
        return None
    s = json.loads(tj.read_text())
    out = {"setting": setting, "uid": uid, "seed": seed, "placement": placement(s),
           "iou_visible": s.get("iou_visible"), "iou_hidden": s.get("iou_hidden"),
           "first_latent_off_position": s.get("first_latent_off_position")}
    if cc.exists():
        cam = step4.camera_summary(cc)
        out.update(camera=camera_call(cam), generated_final_yaw=cam["generated_final_yaw"],
                   target_final_yaw=cam["target_final_yaw"], input_final_yaw=cam["input_final_yaw"],
                   estimator_err_max=max(cam["reference_err_max"], cam["source_err_max"]),
                   drift_visible_deg=drift_visible(tc, cc, hidden))
    else:
        out["camera"] = "not checked"
    return out


def table(checks: Path, hidden: dict[str, str], settings=("x1.0", "x0.1794")) -> pd.DataFrame:
    rows = [row(Path(checks), s, u, k, tower.parse_hidden(hidden[u]))
            for s in settings for u in e2_read.CLIPS for k in e2_read.SEEDS]
    return pd.DataFrame([r for r in rows if r])


def counts(t: pd.DataFrame) -> pd.DataFrame:
    """Per setting and clip: how many seeds fall in each placement x camera cell."""
    t = t.assign(kind=t["placement"] + " / camera " + t["camera"])
    return t.pivot_table(index=["setting", "uid"], columns="kind", values="seed", aggfunc="count", fill_value=0)


# ------------------------------------------------------------------ the picture
def _tint(frame: np.ndarray, mask: np.ndarray, rgb, alpha=0.45) -> np.ndarray:
    out = frame.astype(float).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.asarray(rgb, float)
    return out.astype(np.uint8)


def _outline(frame: np.ndarray, mask: np.ndarray, rgb, width=2) -> np.ndarray:
    m = mask.astype(bool)
    inner = m.copy()
    for axis in (0, 1):
        for shift in range(1, width + 1):
            inner &= np.roll(m, shift, axis) & np.roll(m, -shift, axis)
    out = frame.copy()
    out[m & ~inner] = rgb
    return out


def grid(rows: list[list[np.ndarray]], gap=4) -> np.ndarray:
    h, w = rows[0][0].shape[:2]
    canvas = np.full((len(rows) * (h + gap) - gap, len(rows[0]) * (w + gap) - gap, 3), 255, np.uint8)
    for r, frames in enumerate(rows):
        for c, f in enumerate(frames):
            canvas[r * (h + gap): r * (h + gap) + h, c * (w + gap): c * (w + gap) + w] = f
    return canvas


def unpack_masks(npz: Path) -> tuple[np.ndarray, list[int]]:
    z = np.load(npz)
    shape = tuple(int(x) for x in z["shape"])
    m = np.unpackbits(z["masks"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, [int(v) for v in z["video_frames"]]


def sheet(case_dir: Path, video: Path, masks_npz: Path, hidden: set[int], out: Path,
          frames=(0, 16, 32, 48, 64, 80), scale=0.5) -> Path:
    """Rows: input + its mask (cyan: SAM2's prompt at frame 0); generated + SAM2 track (green) + requested
    position (red outline); requested view + its mask (red). Hidden frames are labelled in red."""
    from PIL import Image

    from vmem.data.inputs import load_mask
    from vmem.data.tokens import TokenGrid

    sbs = _load("side_by_side")
    g = TokenGrid()
    gen = sbs.read(video)
    src = sbs.cover_crop(sbs.read(case_dir / "source.mp4"), g.height, g.width)
    ref = sbs.cover_crop(sbs.read(case_dir / "reference.mp4"), g.height, g.width)
    src_m = load_mask(str(case_dir / "source_mask.npz"), g)
    ref_m = load_mask(str(case_dir / "reference_mask.npz"), g)
    track, tracked_frames = unpack_masks(masks_npz)
    rows = [[], [], []]
    for v in frames:
        hid = v in hidden
        tm = track[tracked_frames.index(v)] if v in tracked_frames else np.zeros(gen.shape[1:3], bool)
        rows[0].append(sbs.label(_tint(src[v], src_m[v], (0, 220, 255)), f"input f{v}", hid))
        rows[1].append(sbs.label(_outline(_tint(gen[v], tm, (0, 230, 0)), ref_m[v], (255, 0, 0)),
                                 f"generated f{v} (green: SAM2)", hid))
        rows[2].append(sbs.label(_tint(ref[v], ref_m[v], (255, 0, 0)), f"requested f{v}", hid))
    img = Image.fromarray(grid(rows))
    img = img.resize((round(img.width * scale), round(img.height * scale)))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--hidden-json", type=Path, required=True, help='{"<uid>": "60-80", ...}')
    a = ap.parse_args(argv)
    t = table(a.checks, json.loads(a.hidden_json.read_text()))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.round(2).to_string(index=False))
        print()
        print(counts(t).to_string())
    t.to_csv(a.checks / "e2_diag.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
