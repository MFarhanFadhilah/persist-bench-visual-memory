"""Where a finished clip is, and how to read it back.

``vmem.experiments.run`` writes one folder per job::

    <persist_root>/outputs/<experiment>/<condition>/<uid>_s<seed>/
        video.mp4  logs.npz  meta.json  [tweedie_sNN.mp4]

Everything that reads clips afterwards - the block ranking, run-diff, the scorer's replay model -
goes through this module. It deliberately imports nothing but imageio, so measuring a sweep needs
only the pod's existing stack: no ``persistbench``, no judge, no dataset. That matters, because
ranking the blocks is the cheap half of the plan and should be readable the moment a sweep finishes.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CLIP_VIDEO = "video.mp4"


def clip_dir(outputs_root: str | os.PathLike, experiment: str, condition: str, uid: str, seed: int) -> Path:
    """Where ``vmem.experiments.run`` put one clip (its ``output_dir``)."""
    return Path(outputs_root) / "outputs" / experiment / condition / f"{uid}_s{seed}"


def read_video(path: str | os.PathLike, num_frames: int | None = None) -> np.ndarray:
    """An mp4 as uint8 RGB [T, H, W, 3]. Reads at most ``num_frames`` frames when given."""
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(path))
    try:
        frames = []
        for index, frame in enumerate(reader):
            if num_frames is not None and index >= num_frames:
                break
            frames.append(np.asarray(frame, dtype=np.uint8)[..., :3])
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"{path}: no frames")
    return np.stack(frames)


def clips(outputs_root: str | os.PathLike, experiment: str, condition: str, uids, seed: int) -> dict[str, Path]:
    """``{uid: video path}`` for the clips of one condition that exist."""
    found = {}
    for uid in uids:
        path = clip_dir(outputs_root, experiment, condition, uid, seed) / CLIP_VIDEO
        if path.is_file():
            found[str(uid)] = path
    return found
