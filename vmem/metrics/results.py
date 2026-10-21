"""Read what ``persistbench evaluate`` / ``aggregate`` wrote, into tables.

A results directory is ``<metrics>/persist_bench/<run>/`` holding ``<subset>__<uid>/result.json``
per case and, after aggregation, ``results.json`` and ``summary.json``. Score validation is
PersistBench's own (``extract_scores``), so a table here never disagrees with the official summary.

Every table carries ``subset`` and ``uid`` split back out of PersistBench's joined uid, so it
joins straight to ``data/cases/*.csv`` and to the manifest, and ``judge`` / ``scorer_tier`` from
``vmem_judge.json``, so tier A and tier B rows cannot be averaged together by accident.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.metrics.judges import read_record
from vmem.metrics.persistbench import METRICS, SCORE_KEYS, extract_scores, split_case_uid


def frames_since_exit(visible: np.ndarray, invisible: np.ndarray) -> np.ndarray:
    """Frames elapsed since the object last left the input view, per frame.

    0 on every frame up to and including the last visible one, then 1, 2, 3 ... through the
    invisible window. The transition frames PersistBench scores as neither keep counting, because
    the object has already started leaving. -1 when the case never has a visible frame.
    """
    out = np.zeros(len(visible), dtype=int)
    last_visible: int | None = None
    for index in range(len(visible)):
        if visible[index]:
            last_visible = index
            out[index] = 0
        elif last_visible is None:
            out[index] = -1
        else:
            out[index] = index - last_visible
    return out


def iter_case_results(results_dir: str | Path) -> Iterator[dict]:
    for path in sorted(Path(results_dir).glob("*/result.json")):
        try:
            case = json.loads(path.read_text())
            extract_scores(case)  # PersistBench's own validation; fail with the offending file named
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        yield case


def case_scores(case: dict) -> dict:
    """The six official scalars plus the evaluation metadata worth joining on."""
    scores = extract_scores(case)
    metadata = case["results"]["metadata"]
    visible = np.asarray(metadata["visible_mask"], dtype=bool)
    invisible = np.asarray(metadata["invisible_mask"], dtype=bool)
    subset, uid = split_case_uid(case["uid"])
    return {
        "case_uid": case["uid"],
        "subset": subset,
        "uid": uid,
        **scores,
        "eval_num_frames": int(len(visible)),
        "eval_visible_frames": int(visible.sum()),
        "eval_invisible_frames": int(invisible.sum()),
        "track_start_frame_idx": metadata.get("track_start_frame_idx"),
        "matching_score": metadata.get("matching_score"),
    }


def load_case_results(results_dir: str | Path) -> pd.DataFrame:
    rows = [case_scores(case) for case in iter_case_results(results_dir)]
    columns = ["case_uid", "subset", "uid", *SCORE_KEYS]
    return pd.DataFrame.from_records(rows) if rows else pd.DataFrame(columns=columns)


def load_per_frame(results_dir: str | Path) -> pd.DataFrame:
    """Long table: one row per (case, frame) with each metric's frame score, the frame's visibility
    group and frames elapsed since the object left the input view."""
    rows = []
    for case in iter_case_results(results_dir):
        payload = case["results"]
        metadata = payload["metadata"]
        visible = np.asarray(metadata["visible_mask"], dtype=bool)
        invisible = np.asarray(metadata["invisible_mask"], dtype=bool)
        since_exit = frames_since_exit(visible, invisible)
        subset, uid = split_case_uid(case["uid"])
        for frame in range(len(visible)):
            row = {
                "case_uid": case["uid"],
                "subset": subset,
                "uid": uid,
                "frame": frame,
                "visible": bool(visible[frame]),
                "invisible": bool(invisible[frame]),
                "frames_since_exit": int(since_exit[frame]),
            }
            for metric in METRICS:
                value = payload[metric]["per_frame"]["score"][frame]
                row[metric] = np.nan if value is None else float(value)
            rows.append(row)
    columns = ["case_uid", "subset", "uid", "frame", "visible", "invisible", "frames_since_exit", *METRICS]
    return pd.DataFrame.from_records(rows, columns=columns)


def load_summary(results_dir: str | Path) -> dict | None:
    path = Path(results_dir) / "summary.json"
    return json.loads(path.read_text()) if path.is_file() else None


def load_run(results_dir: str | Path, cases: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-case scores, joined with a case table when given (left join on subset + uid).

    ``judge`` and ``scorer_tier`` come from ``vmem_judge.json``; they are None when the run was
    evaluated outside :mod:`vmem.metrics.pipeline`, which is itself worth seeing in the table.
    """
    scores = load_case_results(results_dir)
    record = read_record(results_dir) or {}
    scores["judge"] = record.get("judge")
    scores["scorer_tier"] = record.get("scorer_tier")
    scores["path_result"] = [str(Path(results_dir) / uid) for uid in scores["case_uid"]]
    if cases is not None and not scores.empty:
        keys = [key for key in ("subset", "uid") if key in cases.columns]
        scores = scores.merge(cases, on=keys, how="left", suffixes=("", "_case"))
    return scores


def compare_runs(baseline_dir: str | Path, run_dir: str | Path, cases: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per case with each official score and its change from the baseline run.

    This is measurement 1 of ``docs/ablation_plan.md`` section 5: the signature of a memory block is
    a drop on the invisible segment with the visible segment roughly intact, so the deltas are what
    is read, never the absolute numbers on their own.
    """
    base = load_run(baseline_dir, cases).set_index("case_uid")
    run = load_run(run_dir, cases).set_index("case_uid")
    shared = sorted(set(base.index) & set(run.index))
    if not shared:
        raise ValueError(f"no case is scored in both {Path(baseline_dir).name} and {Path(run_dir).name}")
    table = run.loc[shared].copy()
    for key in SCORE_KEYS:
        table[f"delta_{key}"] = run.loc[shared, key].astype(float) - base.loc[shared, key].astype(float)
    return table.reset_index()
