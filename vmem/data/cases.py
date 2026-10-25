"""Case tables.

A case table is a CSV committed under ``data/cases/``. One row per case:

    uid             PersistBench case uid (joins to Guangzhao's CSV)
    subset          static | dynamic
    split           dev | test_candidate | smoke
    prompt          text prompt (ReCamMaster metadata.csv "text")
    source_video    path to the input video (relative to paths.data_root)
    camera          "preset:<1-10>" or path to a trajectory file (see inputs.py)
    source_mask     optional: object mask in the source video (.npy/.npz/dir of PNGs)
    reference_mask  optional: object mask in the reference (target-view) video
    hidden_frames   optional: video frames where the object is hidden, e.g. "20-60"
    camera_reference optional: c2w trajectory whose first pose the target poses are relative
                    to (the input camera, input_c2w.npy); blank = the target's own first pose
    pool            optional: positive | negative | partial (from the CSV)

Media live on the volume (``/workspace/data/persistbench``); only the table
is in git.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REQUIRED = ["uid", "subset", "split", "prompt", "source_video", "camera"]
OPTIONAL = ["source_mask", "reference_mask", "hidden_frames", "pool", "camera_reference"]


@dataclass
class Case:
    uid: str
    subset: str
    split: str
    prompt: str
    source_video: str
    camera: str
    source_mask: str | None = None
    reference_mask: str | None = None
    hidden_frames: str | None = None
    pool: str | None = None
    camera_reference: str | None = None
    extra: dict = field(default_factory=dict)


def _resolve(value, root: Path):
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    value = str(value)
    if value.startswith("preset:") or os.path.isabs(value):
        return value
    return str(root / value)


def load_cases(table: str | Path, data_root: str | Path, uids: list[str] | None = None,
               splits: list[str] | None = None) -> list[Case]:
    df = pd.read_csv(table, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing columns {missing}")
    if uids is not None:
        if len(uids) == 0:
            raise ValueError("cases.uids is an empty list (a TODO in the config?); "
                             "fill it in, or set it to null to use the whole table")
        df = df[df["uid"].isin(uids)]
        absent = set(uids) - set(df["uid"])
        if absent:
            raise ValueError(f"uids not in {table}: {sorted(absent)}")
    if splits:
        df = df[df["split"].isin(splits)]
    root = Path(data_root)
    cases = []
    for _, r in df.iterrows():
        row = r.to_dict()
        kw = {c: row.pop(c) for c in REQUIRED}
        for c in OPTIONAL:
            kw[c] = row.pop(c, None) or None
        for c in ("source_video", "camera", "source_mask", "reference_mask", "camera_reference"):
            kw[c] = _resolve(kw[c], root)
        cases.append(Case(**kw, extra=row))
    return cases
