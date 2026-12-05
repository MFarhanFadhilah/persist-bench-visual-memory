"""E3U stage 1 readout: PSNR against the baseline by latent frame, and the steer_log summary (prereg/E3U.md, amendment 2).

    E3M_RESULTS=<results folder> python e3u_readout.py [--out ../results/e3u_stage1_readout.json]

Reads ``$E3M_RESULTS/outputs/E3U/<condition>/<uid>_s0/{video.mp4, logs.npz}`` as ``vmem.experiments.run`` wrote them.
No GPU, no judge, no reference-view data.

* **PSNR** (secondary outcome): whole frame, against the baseline clip. One video frame per latent frame: the last
  video frame of latent frame k, i.e. video frame 4k (``TokenGrid.video_frames_of_latent_frame``). The per-video-frame
  values are written too.
* **Manipulation check**: calls, blocks, steps and branches in ``steer_log``; ``|u|`` range; the largest ``|s|``
  after the edit.
* **Write-back**: ``s_before / s_object`` per muted block, averaged over steps, branches and batch, and ``s_before``
  itself (for the random control ``u`` is a unit vector, so the prereg quotes ``s_before``, not the share).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from _paths import RESULTS

from vmem.analysis.frames import frame_scores
from vmem.data.tokens import TokenGrid
from vmem.experiments.clips import read_video

UID = "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"
SEED = 0
CONDITIONS = ("mute_b12_23", "mute_random_b12_23", "mute_near_b12_23")
HIDDEN_LATENT = list(range(16, 21))     # hidden_frames 64-80 in data/cases/dev.csv


def clip(condition: str) -> Path:
    return RESULTS / "outputs" / "E3U" / condition / f"{UID}_s{SEED}"


def psnr_by_latent(condition: str, baseline: np.ndarray, grid: TokenGrid) -> dict:
    video = read_video(clip(condition) / "video.mp4")
    scores = frame_scores(video, baseline)
    per_video = [round(float(v), 2) for v in scores["psnr"]]
    per_latent = {k: per_video[grid.video_frames_of_latent_frame(k)[-1]] for k in range(grid.f)}
    hidden = [per_latent[k] for k in HIDDEN_LATENT]
    return {"psnr_by_latent_frame": per_latent, "psnr_hidden_range": [min(hidden), max(hidden)],
            "psnr_by_video_frame": per_video}


def steer_summary(condition: str) -> dict:
    logs = np.load(clip(condition) / "logs.npz")
    cols = [str(c) for c in logs["steer_log_columns"]]
    log = {c: logs["steer_log"][:, i] for i, c in enumerate(cols)}
    blocks = sorted({int(b) for b in log["block"]})
    share = log["s_before"] / log["s_object"]
    return {
        "calls": int(len(log["step"])),
        "steps": int(len(set(log["step"]))),
        "blocks": blocks,
        "branches": int(len(set(log["branch"]))),
        "u_norm_range": [round(float(log["u_norm"].min()), 2), round(float(log["u_norm"].max()), 2)],
        "max_abs_s_after": float(np.abs(log["s_after"]).max()),
        "clamped_calls": int(log["clamped"].sum()),
        "s_before_share_of_s_object_by_block": {b: round(float(share[log["block"] == b].mean()), 2) for b in blocks},
        "s_before_by_block": {b: round(float(log["s_before"][log["block"] == b].mean()), 2) for b in blocks},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "e3u_stage1_readout.json")
    args = ap.parse_args()
    grid = TokenGrid()
    baseline = read_video(clip("baseline") / "video.mp4")
    out = {
        "experiment": "E3U stage 1 (prereg/E3U.md, amendment 2)",
        "case": UID,
        "seed": SEED,
        "hidden_latent_frames": HIDDEN_LATENT,
        "provenance": {c: {k: v for k, v in json.loads((clip(c) / "meta.json").read_text())["record"].items()
                           if k in ("config_hash", "git_commit", "recammaster_commit", "session", "gpu_type")}
                       for c in ("baseline", *CONDITIONS)},
        "psnr_note": "whole frame vs baseline; latent frame k read at video frame 4k (its last frame)",
        "conditions": {c: {**psnr_by_latent(c, baseline, grid), "steer_log": steer_summary(c)} for c in CONDITIONS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for c in CONDITIONS:
        p = out["conditions"][c]["psnr_by_latent_frame"]
        print(c, {k: p[k] for k in (0, 4, 8, 12, 13, 15)}, "hidden", out["conditions"][c]["psnr_hidden_range"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
