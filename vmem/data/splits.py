"""Case pools and source-video-grouped splits (playbook §10). Owner: Hans.

    python -m vmem.data.splits --csv /path/to/persistbench_scores.csv --seed 0

Pools (ReCamMaster rows only):
    positive  visible permanence >= 0.8 and invisible permanence == 1.0
    negative  visible permanence >= 0.8 and invisible permanence == 0.0
    partial   visible permanence >= 0.8 and 0 < invisible permanence < 1
    excluded  visible permanence <  0.8

Split rules: a source video appears in exactly one split, at most one case
per video per split; balance static / dynamic; random with a fixed seed.

COLUMN NAMES BELOW ARE PLACEHOLDERS: set them from the real CSV header.
Check the pool counts against playbook §10 (e.g. static positive = 551).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

COL = {
    "model": "model",                 # TODO: real column names
    "uid": "uid",
    "subset": "subset",               # static | dynamic
    "video": "source_video_id",       # grouping key (569 unique)
    "perm_vis": "permanence_visible",
    "perm_inv": "permanence_invisible",
}
MODEL_NAME = "ReCamMaster"


def assign_pools(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df[COL["model"]] == MODEL_NAME].copy()
    vis, inv = df[COL["perm_vis"]], df[COL["perm_inv"]]
    df["pool"] = np.select(
        [vis < 0.8, inv == 1.0, inv == 0.0],
        ["excluded", "positive", "negative"],
        default="partial",
    )
    return df


def pool_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["pool", COL["subset"]])
    return pd.DataFrame({"cases": g.size(), "videos": g[COL["video"]].nunique()}).unstack(COL["subset"])


def draw(df: pd.DataFrame, pool: str, subset: str, n: int, used_videos: set, rng) -> pd.DataFrame:
    """n cases from pool/subset, one per video, skipping videos already used."""
    cand = df[(df["pool"] == pool) & (df[COL["subset"]] == subset) & (~df[COL["video"]].isin(used_videos))]
    one_per_video = cand.groupby(COL["video"]).sample(1, random_state=rng.integers(2**31))
    if len(one_per_video) < n:
        raise ValueError(f"only {len(one_per_video)} videos left for {pool}/{subset}, need {n}")
    pick = one_per_video.sample(n, random_state=rng.integers(2**31))
    used_videos.update(pick[COL["video"]])
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = assign_pools(pd.read_csv(a.csv))
    print(pool_table(df))
    # Selection itself (Dev ~20, Test candidates 14) is left to Hans: test
    # candidates must be drawn from videos not used by Dev. Use draw() with a
    # shared `used_videos` set across Dev and Test, then write
    # data/cases/dev.csv and data/cases/test_candidates.csv and commit both
    # this script and the uid lists.


if __name__ == "__main__":
    main()
