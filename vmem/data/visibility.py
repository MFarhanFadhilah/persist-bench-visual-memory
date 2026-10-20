"""Official PersistBench visibility (view_0_visibility) for a case.

PersistBench labels each input frame 1.0 (visible), 0.5 (transition: the camera is turning
away) or 0.0 (hidden), and scores "visible" > 0.7 and "invisible" < 0.3, skipping the
transition. The label is a planned schedule, not a measurement: PersistBenchDataGen's
`create_visibility_dict` (lib/visibility_utils.py, view_0 "persist", invisible_start=False,
as in its documented commands) sets, with u = frame / (n - 1):

    start = period_min + window_move_ratio,   end = start + window_ratio
    1.0 for u < start,   0.5 for start <= u <= end,   0.0 for u > end

`window_ratio` and `window_move_ratio` are stored per case, both in visibility_dict.npy and
in the public Hugging Face metadata, so the schedule can be rebuilt for any case
(`schedule`). period_min is the generator default, 0.2. scripts/rebuild_visibility.py checks
the rebuild against Guangzhao's real files before it is trusted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PERIOD_MIN = 0.2
INVISIBLE, VISIBLE = 0.3, 0.7  # PersistBench thresholds (docs/metrics.md)


def schedule(n: int, window_ratio: float, window_move_ratio: float,
             period_min: float = PERIOD_MIN) -> np.ndarray:
    """view_0_visibility for an n-frame case, exactly as the generator builds it."""
    u = np.arange(n) / (n - 1) if n > 1 else np.array([0.0])
    start = period_min + window_move_ratio
    end = start + window_ratio
    vis = (u <= end).astype(np.float32)
    vis[(u >= start) & (u <= end)] = 0.5
    return vis


def load(path: str | Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return d.item() if d.dtype == object else dict(d)


def view0(path: str | Path) -> np.ndarray:
    return np.asarray(load(path)["view_0_visibility"], dtype=np.float32)


def make_dict(n: int, window_ratio: float, window_move_ratio: float) -> dict:
    """Same keys as Guangzhao's files, so PersistBench's evaluator can read it."""
    return {"mode": "persist", "window_ratio": float(window_ratio),
            "window_move_ratio": float(window_move_ratio),
            "view_0_visibility": schedule(n, window_ratio, window_move_ratio),
            "view_1_visibility": np.ones(n, dtype=bool)}
