"""Everything we use from PersistBench (``extern/PersistBench``), re-exported in one place.

PersistBench owns the dataset format, the model-adapter interface, the three metrics, the
visible/invisible thresholds and the ``persistbench`` CLI (``infer`` / ``evaluate`` / ``aggregate``).
We never re-implement any of that; we call it. Keeping the imports here means one file to fix when
the pin moves, and it is the only module in ``vmem`` allowed to import ``persistbench``
(``tests/test_import_boundaries.py``).

**How our clips reach the official scorer.** ``vmem.experiments.run`` generates ``video.mp4`` per
clip; it does not write PersistBench run directories. ``persistbench evaluate --predictions <dir>``
needs, per case, ``input/``, ``prediction/``, ``input_camera_params.npy`` and
``target_camera_params.npy`` (``engine._link_existing_results``), and takes the reference frames,
masks and visibility from its own dataset. Rather than build that layout by hand we run
``persistbench infer`` with :mod:`vmem.metrics.replay`, a model that returns the frames of a
finished clip, so upstream writes the directory exactly as it writes its own.

**Case identity.** The metadata release identifies a case by (subset, id), and ``load_dataset``
joins them into ``uid = "<subset>__<id>"`` (``data.py``: ``safe_component(subset + "__" + case_id)``),
because 5 ids appear in both subsets. Our case tables keep the two apart, so :func:`case_uid` is the
one place that converts.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from persistbench import BaseModel, ModelInput, ModelOutput
from persistbench.aggregation import METRICS, SCORE_KEYS, extract_scores
from persistbench.data import load_dataset, split_cases
from persistbench.engine import load_pickle_npy
from persistbench.model import load_frames as _load_frames

# PersistBench's frame classification (extern/PersistBench docs/metrics.md): visibility > 0.7 is
# visible, < 0.3 is invisible, anything between belongs to neither group. vmem/data/visibility.py
# states the same two numbers for the rebuild; they must stay in step.
VISIBLE_THRESHOLD = 0.7
INVISIBLE_THRESHOLD = 0.3

__all__ = [
    "BaseModel",
    "INVISIBLE_THRESHOLD",
    "METRICS",
    "ModelInput",
    "ModelOutput",
    "SCORE_KEYS",
    "VISIBLE_THRESHOLD",
    "PERSISTBENCH_SUBSETS",
    "case_uid",
    "cli_command",
    "extract_scores",
    "load_cases",
    "load_prediction_frames",
    "load_visibility",
    "run_cli",
    "split_cases",
]


def case_uid(subset: str, uid: str) -> str:
    """PersistBench's canonical uid for one of our cases: ``"<subset>__<uid>"``.

    This is the name of the per-case folder in every predictions and results directory, so it is
    also how a row of ``data/cases/*.csv`` is joined to a score.
    """
    return f"{subset}__{uid}"


# The subsets the released benchmark has. Our own tables may add others (data/cases/synthetic.csv),
# so this is for callers that need the stricter check, not for parsing.
PERSISTBENCH_SUBSETS = ("static", "dynamic")


def split_case_uid(case_uid_: str) -> tuple[str, str]:
    """The inverse of :func:`case_uid`. Raises when the uid is not subset-joined at all.

    The subset is not checked against :data:`PERSISTBENCH_SUBSETS`, because our case tables may
    carry others; what is checked is the shape, which is what catches a bare uid being passed where
    a joined one belongs. Case ids contain single underscores, never ``__``, so the first separator
    is the join.
    """
    subset, sep, uid = case_uid_.partition("__")
    if not sep or not subset or not uid:
        raise ValueError(f"{case_uid_!r} is not a '<subset>__<id>' PersistBench uid")
    return subset, uid


def load_cases(dataset_root: str | Path, db_path: str | Path | None = None) -> tuple[list[dict], str]:
    """Rows of the benchmark database (``success = 1``) and PersistBench's dataset identity hash.

    Each row carries ``uid`` (see :func:`case_uid`), ``case_id``, ``subset``, ``object_dir``,
    ``visibility_dict_path`` and the generator's parameters (``fov``, ``window_ratio``,
    ``window_move_ratio``, ...).
    """
    return load_dataset(dataset_root, db_path)


def load_visibility(path: str | Path) -> np.ndarray:
    """Per-frame visibility of the object in the input view, values in {0, 0.5, 1}."""
    return np.asarray(load_pickle_npy(str(path)).item()["view_0_visibility"], dtype=float)


def load_prediction_frames(directory: str | Path) -> np.ndarray:
    """The PNG/JPG frames of a prediction (or input) folder as uint8 [T, H, W, 3], in
    PersistBench's own order (lexicographic)."""
    return np.rint(_load_frames(str(directory)) * 255).astype(np.uint8)


def cli_command(python: str | Path, *args: str, module: str = "persistbench") -> list[str]:
    """argv for ``persistbench ...`` under a specific interpreter. ``module`` may name a launcher
    that wraps the CLI (:mod:`vmem.metrics.launcher`)."""
    return [str(python), "-m", module, *args]


def run_cli(
    python: str | Path,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    dry_run: bool = False,
    module: str = "persistbench",
) -> int:
    """Run ``persistbench ...``; ``env`` is the complete subprocess environment (default: inherit)."""
    argv = cli_command(python, *args, module=module)
    if dry_run:
        print("[dry-run]", " ".join(argv))
        return 0
    environment = dict(env) if env is not None else dict(os.environ)
    return subprocess.run(argv, env=environment, cwd=cwd, check=False).returncode
