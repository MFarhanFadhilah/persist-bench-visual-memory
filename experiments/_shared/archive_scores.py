"""hans_e1: join Guangzhao's tier-B archive scores to a camera table, in memory only.

archive_camera_paths.csv carries camera columns only (the scored copy left the repo; PREREG.md, Phase 4 disclosure).
Readers that need rcm_inv, rcm_vis, gen3c_inv or gen3c_vis take them from per_case_scores.csv (gitignored, never
committed) through `with_scores`, with the same definitions hans_e1_camera_paths.archive_check used:
  <p>_inv = object_permanence_invisible, <p>_vis = object_permanence_visible, p = rcm (ReCamMaster), gen3c (GEN3C).
A table that already carries score columns (the synthetic tables of the tests) is returned unchanged.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SCORES = REPO / "data" / "raw" / "per_case_scores.csv"      # gitignored
MODELS = {"rcm": "ReCamMaster", "gen3c": "GEN3C"}
SCORE_COLUMNS = ["rcm_inv", "rcm_vis", "gen3c_inv", "gen3c_vis"]


def scores_wide(scores_csv: Path = SCORES) -> pd.DataFrame:
    """subset, uid and the four score columns; one row per (subset, uid, model) asserted."""
    raw = pd.read_csv(scores_csv)
    raw = raw[raw.model.isin(MODELS.values())]
    dup = raw.duplicated(["subset", "uid", "model"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate score rows per (subset, uid, model) in {scores_csv}")
    out = None
    for p, name in MODELS.items():
        m = raw[raw.model == name][["subset", "uid", "object_permanence_invisible", "object_permanence_visible"]]
        m = m.rename(columns={"object_permanence_invisible": f"{p}_inv", "object_permanence_visible": f"{p}_vis"})
        out = m if out is None else out.merge(m, on=["subset", "uid"], how="outer")
    return out


def with_scores(t: pd.DataFrame, scores_csv: Path | None = SCORES) -> pd.DataFrame:
    """t with the four score columns (inner join, as archive_check); unchanged if it has any of them already."""
    if set(SCORE_COLUMNS) & set(t.columns):
        return t
    if scores_csv is None or not Path(scores_csv).is_file():
        raise SystemExit(f"this step needs the archive scores: pass --scores <per_case_scores.csv> (not {scores_csv})")
    return t.merge(scores_wide(Path(scores_csv)), on=["subset", "uid"], how="inner")
