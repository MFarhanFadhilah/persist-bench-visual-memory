"""How different are two conditions' clips? Stable Flow's criterion for a vital layer.

Per case, the frames of condition B are compared with the frames of condition A at the same index
(PSNR and SSIM, :mod:`vmem.analysis.frames`); the table has one row per case plus the mean over
cases. Use the unablated baseline as A: the blocks whose removal moves the output most are the
vital ones.

This reads the clips ``vmem.experiments.run`` wrote (``outputs/<exp>/<cond>/<uid>_s<seed>/video.mp4``),
so it works before anything has been scored and needs no GPU, no judge and no dataset.

**The memory segment is per case.** The object leaves the input view at a different frame in every
case (``hidden_frames`` in ``data/cases/*.csv``), so comparing "the memory segment" with one global
frame index would use the wrong exit for every case but one. :func:`exit_frames` builds the per-case
mapping from a case table, and the frame each row actually started at is reported in the
``start_frame`` column, so a table never hides which window it measured.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.analysis.frames import frame_scores
from vmem.data.tokens import parse_frame_ranges
from vmem.metrics.replay import clip_dir, read_video

COLUMNS = ("uid", "start_frame", "frames", "psnr_mean", "ssim_mean", "psnr_min", "ssim_min")


def exit_frames(cases) -> dict[str, int]:
    """``{uid: first frame out of the input view}`` from a case table or a list of ``Case``.

    A case with no ``hidden_frames`` is left out, so it keeps whatever ``start_frame`` the caller
    passed rather than silently scoring an empty segment.
    """
    rows = cases.to_dict("records") if isinstance(cases, pd.DataFrame) else [
        {"uid": c.uid, "hidden_frames": c.hidden_frames} for c in cases
    ]
    out = {}
    for row in rows:
        frames = parse_frame_ranges(row.get("hidden_frames"))
        if frames:
            out[str(row["uid"])] = int(min(frames))
    return out


def clips(outputs_root: str | Path, experiment: str, condition: str, uids, seed: int) -> dict[str, Path]:
    """``{uid: video path}`` for the clips of one condition that exist."""
    found = {}
    for uid in uids:
        path = clip_dir(outputs_root, experiment, condition, uid, seed) / "video.mp4"
        if path.is_file():
            found[str(uid)] = path
    return found


def compare_videos(
    videos_a: Mapping[str, Path],
    videos_b: Mapping[str, Path],
    *,
    start_frame: int = 0,
    start_frames: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """One row per case both conditions produced, plus a ``mean`` row.

    ``psnr_*`` values are clipped at 100, because identical frames give an infinite PSNR.
    ``start_frames`` overrides ``start_frame`` for the uids it names (see :func:`exit_frames`).
    """
    rows = []
    for uid in sorted(set(videos_a) & set(videos_b)):
        a = read_video(videos_a[uid])
        b = read_video(videos_b[uid])
        n = min(len(a), len(b))
        first = int((start_frames or {}).get(uid, start_frame))
        if not 0 <= first < n:
            raise ValueError(f"{uid}: start frame {first} outside the {n} frames both conditions produced")
        with np.errstate(divide="ignore"):  # identical frames: PSNR is infinite, clipped below
            scores = frame_scores(b[first:n], a[first:n])
        psnr = np.clip(scores["psnr"], 0, 100)
        rows.append({
            "uid": uid,
            "start_frame": first,
            "frames": int(n - first),
            "psnr_mean": float(psnr.mean()),
            "ssim_mean": float(scores["ssim"].mean()),
            "psnr_min": float(psnr.min()),
            "ssim_min": float(scores["ssim"].min()),
        })
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    if not table.empty:
        mean = {column: float(table[column].mean()) for column in COLUMNS[3:]}
        table = pd.concat(
            [table, pd.DataFrame([{"uid": "mean", "start_frame": "", "frames": int(table["frames"].sum()), **mean}])],
            ignore_index=True,
        )
    return table


def compare_conditions(
    outputs_root: str | Path,
    experiment: str,
    condition_a: str,
    condition_b: str,
    uids,
    seed: int,
    *,
    start_frame: int = 0,
    start_frames: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """:func:`compare_videos` over two conditions of one experiment."""
    return compare_videos(
        clips(outputs_root, experiment, condition_a, uids, seed),
        clips(outputs_root, experiment, condition_b, uids, seed),
        start_frame=start_frame,
        start_frames=start_frames,
    )
