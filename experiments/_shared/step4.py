"""hans_e1 step 4 (6qYUT): where each clip lives, copying it there from the runner, and one screen row per clip.

The runner (vmem.experiments.run, configs in step4.yaml) writes <persist_root>/outputs/hans_e1_step4/<condition>/
<uid>_s<seed>/. Step 4 keeps its clips at <drive>/outputs/step4/<uid>/scale<f>_s<seed>/ (video.mp4 + meta.json);
``collect`` copies each finished clip there with a meta.json that records the scale next to the runner's own record.
``screen_row`` turns the camera check's CSV and tower.py's CSV into the row written to screen.csv; ``write_screen``
keeps the eye_call column filled in by hand when the file is rewritten. Pure logic: test_step4.py covers it.
The decision rule is PREREG.md's (Step 4); nothing here applies it.
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT = "hans_e1_step4"
SCALES = (1.0, 0.1794)          # order of generation: every scale-1.0 clip first
SEEDS = (0, 1, 2)

_spec = importlib.util.spec_from_file_location("hans_e1_tower", Path(__file__).with_name("tower.py"))
tower = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tower)
parse_hidden = tower.parse_hidden

SCREEN_COLUMNS = [
    "uid", "scale", "seed", "camera_verdict", "generated_final_yaw", "target_final_yaw", "input_final_yaw",
    "dist_to_target", "dist_to_input", "reference_err_final", "reference_err_max", "source_err_final",
    "source_err_max", "iou_visible", "area_visible_mean", "area_hidden_mean", "hidden_area_ratio", "present_hidden",
    "first_frame_lost", "first_latent_off_position", "eye_call",
]


def condition(scale: float) -> str:
    """The runner's condition name for a scale, and the output folder prefix: 1.0 -> 'scale1.0'."""
    return f"scale{float(scale)}"


def clip_dir(out_root: str | Path, uid: str, scale: float, seed: int) -> Path:
    return Path(out_root) / uid / f"{condition(scale)}_s{seed}"


def runner_dir(persist_root: str | Path, uid: str, scale: float, seed: int) -> Path:
    """Where vmem.experiments.run.output_dir puts the clip."""
    return Path(persist_root) / "outputs" / EXPERIMENT / condition(scale) / f"{uid}_s{seed}"


def plan(out_root, uid: str) -> list[dict]:
    """The six clips in generation order, with whether each is already in place (video.mp4 exists)."""
    return [{"scale": s, "seed": k, "dir": clip_dir(out_root, uid, s, k),
             "have": (clip_dir(out_root, uid, s, k) / "video.mp4").exists()} for s in SCALES for k in SEEDS]


def collect(src: str | Path, dest: str | Path, scale: float, seed: int) -> bool:
    """Copy a finished runner clip (video.mp4, meta.json) into the step-4 layout. False if not finished yet;
    an existing dest/video.mp4 is never overwritten."""
    src, dest = Path(src), Path(dest)
    if (dest / "video.mp4").exists():
        return True
    if not ((src / "video.mp4").exists() and (src / "meta.json").exists()):
        return False
    meta = json.loads((src / "meta.json").read_text())
    rec, s = meta["record"], meta["config"]["sampling"]
    got = float(s.get("camera_translation_scale", 1.0))
    if not math.isclose(got, scale) or int(rec["seed"]) != seed:
        raise ValueError(f"{src}: scale {got} seed {rec['seed']}, expected {scale} and {seed}")
    dest.mkdir(parents=True, exist_ok=True)
    out = {
        "uid": rec["case_uid"], "scale": scale, "seed": seed, "condition": rec["condition"],
        "settings": {k: s.get(k) for k in ("steps", "cfg_scale", "width", "height", "num_frames", "sigma_shift",
                                           "camera_translation_scale")},
        "prompt_source": meta["case"].get("extra", {}).get("prompt_source"),
        "commit": rec.get("git_commit"), "recammaster_commit": rec.get("recammaster_commit"),
        "config_hash": rec.get("config_hash"), "gpu": rec.get("gpu_type"), "minutes": rec.get("minutes"),
        "started_at": rec.get("started_at"), "runner_output": str(src), "prereg": "notebooks/hans_e1/PREREG.md, Step 4",
        "runner_meta": meta,
    }
    (dest / "meta.json").write_text(json.dumps(out, indent=1))
    shutil.copy2(src / "video.mp4", dest / "video.mp4")      # last: a video.mp4 means the clip is complete
    return True


def camera_summary(csv: str | Path) -> dict:
    """The numbers scripts/camera_follow_check.py prints, from the CSV it writes (same formulas)."""
    t = pd.read_csv(csv, index_col=0)
    last = t.iloc[-1]
    g, tgt, inp = last["generated_est_yaw"], last["reference_true_yaw"], last["source_true_yaw"]
    dt, di = abs(g - tgt), abs(g - inp)
    out = {"camera_verdict": "TARGET" if dt < di else "INPUT", "generated_final_yaw": g, "target_final_yaw": tgt,
           "input_final_yaw": inp, "dist_to_target": dt, "dist_to_input": di}
    for v in ("reference", "source"):
        err = (t[f"{v}_est_yaw"] - t[f"{v}_true_yaw"]).abs()
        out[f"{v}_err_final"], out[f"{v}_err_max"] = float(err.iloc[-1]), float(err.max())
    return out


def tower_summary(csv: str | Path, hidden: set[int]) -> dict:
    """From tower.py's per-frame CSV: overlap with the requested position over the visible frames, tracked area in
    the hidden frames against the visible-frame average, and the first frame where the object is not present
    (tower.py's rule: tracked area below PRESENT_FRACTION of the requested-view area)."""
    t = pd.read_csv(csv)
    hid = t["video_frame"].isin(hidden)
    present = t["area"] >= tower.PRESENT_FRACTION * t["requested_area"].clip(lower=1)
    away = t[(t["iou"] < 0.1) & (t["latent_frame"] > 0)]
    lost = t[~present & (t["video_frame"] > 0)]
    vis_mean = float(t.loc[~hid, "area"].mean()) if (~hid).any() else math.nan
    hid_mean = float(t.loc[hid, "area"].mean()) if hid.any() else math.nan
    return {
        "iou_visible": float(t.loc[~hid, "iou"].mean()) if (~hid).any() else math.nan,
        "area_visible_mean": vis_mean, "area_hidden_mean": hid_mean,
        "hidden_area_ratio": hid_mean / vis_mean if vis_mean else math.nan,
        "present_hidden": float(present[hid].mean()) if hid.any() else math.nan,
        "first_frame_lost": int(lost["video_frame"].min()) if len(lost) else None,
        "first_latent_off_position": int(away["latent_frame"].min()) if len(away) else None,
    }


def screen_row(uid: str, scale: float, seed: int, camera_csv, tower_csv, hidden: set[int]) -> dict:
    return {"uid": uid, "scale": scale, "seed": seed, **camera_summary(camera_csv),
            **tower_summary(tower_csv, hidden), "eye_call": ""}


def write_screen(rows: list[dict], path: str | Path) -> pd.DataFrame:
    """Write screen.csv: one row per (scale, seed), new rows replacing old ones, eye_call kept from the old file."""
    path = Path(path)
    new = pd.DataFrame(rows, columns=SCREEN_COLUMNS)
    if path.exists():
        old = pd.read_csv(path, dtype={"eye_call": str}, keep_default_na=False)
        calls = {(float(r.scale), int(r.seed)): r.eye_call for r in old.itertuples()}
        keep = old[[(float(s), int(k)) not in set(zip(new.scale.astype(float), new.seed.astype(int)))
                    for s, k in zip(old.scale, old.seed)]]
        new["eye_call"] = [calls.get((float(s), int(k)), "") for s, k in zip(new.scale, new.seed)]
        new = pd.concat([keep, new], ignore_index=True) if len(keep) else new
    order = {s: i for i, s in enumerate(SCALES)}
    new = new.assign(_o=new.scale.astype(float).map(order).fillna(len(order))).sort_values(["_o", "seed"])
    new = new.drop(columns="_o")[SCREEN_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    measured = [c for c in SCREEN_COLUMNS if c not in ("uid", "scale", "seed", "camera_verdict", "eye_call")]
    shown = new.copy()
    shown[measured] = shown[measured].apply(pd.to_numeric, errors="coerce").round(3)   # never round the scale
    shown.replace({np.nan: ""}).to_csv(path, index=False)
    return new
