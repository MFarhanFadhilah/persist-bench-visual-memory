"""Case pools and source-video-grouped splits (playbook §10). Owner: Hans.

    python -m vmem.data.splits --csv data/raw/per_case_scores.csv           # seed 5787
    python -m vmem.data.splits --csv data/raw/per_case_scores.csv --check   # only print + verify pools

Pools (ReCamMaster rows of Guangzhao's per-case CSV):
    positive  visible permanence >= 0.8 and invisible permanence == 1.0
    negative  visible permanence >= 0.8 and invisible permanence == 0.0
    partial   visible permanence >= 0.8 and 0 < invisible permanence < 1
    excluded  visible permanence <  0.8   (model fails even with the object in view)

Split rules: a source video appears in exactly one split, at most one case per
video per split; balance static / dynamic; random with a fixed seed.

Facts checked against the CSV (16 Oct):
* Source video = "<YouTubeCategory>_<11-char YouTube id>" = uid minus
  "_<7-digit clip>_obj_<n>": 569 videos over the 2,000 ReCamMaster cases.
* uid is NOT unique in the CSV: 5 uids appear in both subsets. The key is
  (subset, uid). Within our tables uids are unique (one case per video).

Every stratum is shuffled once and consumed in order, so a smaller experiment is
always a prefix of the larger one (budget cuts: E2 -> 4, E1 -> 6, E4 -> 8 cases).

Writes to data/cases/:
    dev.csv, test_candidates.csv    case tables (media columns blank until rebuilt)
    selection_manifest.csv          role, rank, video and CSV scores per selected case
    experiment_uids.yaml            nested uid lists per experiment
    human_check_40.csv              40 of Guangzhao's outputs for the human check (§6.4)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vmem.data.cases import OPTIONAL, REQUIRED

SEED = 5787
MODEL_NAME = "ReCamMaster"
VIS_MIN = 0.8
SUCCESS = 0.5  # playbook §5: a "flip" crosses 0.5

# Logical name -> exact header in Guangzhao's per-case CSV (see vmem/metrics/schema.py).
COL = {
    "model": "model",
    "uid": "uid",
    "subset": "subset",                        # static | dynamic
    "video": "video",                          # derived by assign_pools (not in the CSV)
    "perm_vis": "object_permanence_visible",
    "perm_inv": "object_permanence_invisible",
    "cont_inv": "motion_continuity_invisible",
    "app_inv": "appearance_preservation_invisible",
}
KEY = [COL["subset"], COL["uid"]]
CASE_COLUMNS = REQUIRED + OPTIONAL

EXPECTED = {  # playbook §10: (cases, videos); None = not stated
    ("positive", "static"): (551, 229), ("positive", "dynamic"): (259, 174),
    ("negative", "static"): (142, 93), ("negative", "dynamic"): (287, 184),
    ("partial", "static"): (227, None), ("partial", "dynamic"): (320, None),
    ("excluded", "static"): (80, None), ("excluded", "dynamic"): (134, None),
}


def video_id(uid: pd.Series) -> pd.Series:
    return uid.str.replace(r"_\d{7}_obj_\d+$", "", regex=True)


def assign_pools(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df[COL["model"]] == MODEL_NAME].copy()
    if df.duplicated(KEY).any():
        raise ValueError("duplicate (subset, uid) rows for ReCamMaster")
    vis, inv = df[COL["perm_vis"]], df[COL["perm_inv"]]
    df["pool"] = np.select(
        [vis < VIS_MIN, inv == 1.0, inv == 0.0],
        ["excluded", "positive", "negative"],
        default="partial",
    )
    df[COL["video"]] = video_id(df[COL["uid"]])
    return df


def pool_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["pool", COL["subset"]])
    t = pd.DataFrame({"cases": g.size(), "videos": g[COL["video"]].nunique()}).unstack(COL["subset"])
    return t.reindex(["positive", "negative", "partial", "excluded"])


def check_pools(df: pd.DataFrame) -> None:
    t = pool_table(df)
    for (pool, sub), (n, nv) in EXPECTED.items():
        if t.loc[pool, ("cases", sub)] != n or (nv is not None and t.loc[pool, ("videos", sub)] != nv):
            raise ValueError(f"pool {pool}/{sub} does not match playbook §10: {t.loc[pool].to_dict()}")


def draw(df: pd.DataFrame, pool: str | list[str], subset: str, n: int, used_videos: set, rng) -> pd.DataFrame:
    """n cases from pool(s)/subset, one per video, skipping videos already used.

    Candidates are sorted by (subset, uid) before shuffling, so the result depends
    only on the rng state and the call order, not on CSV row order.
    """
    pools = [pool] if isinstance(pool, str) else list(pool)
    cand = df[df["pool"].isin(pools) & (df[COL["subset"]] == subset) & ~df[COL["video"]].isin(used_videos)]
    cand = cand.sort_values(KEY).reset_index(drop=True)
    cand = cand.iloc[rng.permutation(len(cand))]
    pick = cand.drop_duplicates(COL["video"]).head(n)  # first case per video in shuffle order
    if len(pick) < n:
        raise ValueError(f"only {len(pick)} videos left for {pools}/{subset}, need {n}")
    used_videos.update(pick[COL["video"]])
    return pick


def interleave(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """a0, b0, a1, b1, ... so every even-length prefix is balanced across subsets."""
    rows = [x for pair in zip(a.itertuples(index=False), b.itertuples(index=False)) for x in pair]
    return pd.DataFrame(rows, columns=a.columns)


def _ranked(a, b, role):
    out = interleave(a, b)
    out["role"], out["rank"] = role, range(1, len(out) + 1)
    return out


def make_splits(df: pd.DataFrame, seed: int = SEED, n_dev_pos: int = 8, n_dev_neg: int = 12,
                n_test_hard: int = 10, n_test_pos: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dev = 8 positives + 12 negatives (6 core + 6 reserve for E3 matching).
    Test candidates = 10 negative/partial + 4 positive. Each block half static, half dynamic.
    Dev is drawn first; Test then draws only from videos Dev did not use.
    """
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    h = lambda n: n // 2  # noqa: E731
    pos = _ranked(draw(df, "positive", "static", h(n_dev_pos), used, rng),
                  draw(df, "positive", "dynamic", h(n_dev_pos), used, rng), "dev_pos")
    # negatives start with dynamic so E0 (first 3 pos + first 3 neg) is 3 static / 3 dynamic
    neg = _ranked(draw(df, "negative", "dynamic", h(n_dev_neg), used, rng),
                  draw(df, "negative", "static", h(n_dev_neg), used, rng), "dev_neg")
    dev = pd.concat([pos, neg], ignore_index=True).assign(split="dev")
    hard = _ranked(draw(df, ["negative", "partial"], "static", h(n_test_hard), used, rng),
                   draw(df, ["negative", "partial"], "dynamic", h(n_test_hard), used, rng), "test_hard")
    tpos = _ranked(draw(df, "positive", "static", h(n_test_pos), used, rng),
                   draw(df, "positive", "dynamic", h(n_test_pos), used, rng), "test_pos")
    test = pd.concat([hard, tpos], ignore_index=True).assign(split="test_candidate")
    assert not set(dev[COL["video"]]) & set(test[COL["video"]])
    assert not dev[COL["video"]].duplicated().any() and not test[COL["video"]].duplicated().any()
    return dev, test


def experiment_uids(dev: pd.DataFrame, n_e1: int = 8, n_e2: int = 6) -> dict[str, list[str]]:
    """Nested uid lists in rank order; a prefix of any list is a valid smaller run."""
    p = dev[dev.role == "dev_pos"].sort_values("rank")[COL["uid"]].tolist()
    n = dev[dev.role == "dev_neg"].sort_values("rank")[COL["uid"]].tolist()
    return {
        "e0": p[:3] + n[:3],              # pos s,d,s + neg d,s,d -> 3 static / 3 dynamic
        "e0s": p[:2] + n[:2],             # 1s+1d positives, 1d+1s negatives
        "e1": p[:n_e1],
        "e2": p[:n_e2],
        "e3_pos": p[:6],
        "e3_neg_fixed": n[:3],            # the E0 negatives
        "e3_neg_pending_match": n[3:],    # pick 3 by difficulty matching (vmem/data/matching.py)
    }


def human_check(df: pd.DataFrame, avoid_videos: set, seed: int, per_cell: int = 10) -> pd.DataFrame:
    """40 of Guangzhao's outputs: 20 static / 20 dynamic, half success (inv >= 0.5).
    Non-excluded cases only, one per video, never from a Test-candidate video."""
    rng = np.random.default_rng(seed)
    used, rows = set(avoid_videos), []
    for sub in ("static", "dynamic"):
        for ok in (True, False):
            c = df[(df.pool != "excluded") & (df[COL["subset"]] == sub)
                   & ((df[COL["perm_inv"]] >= SUCCESS) == ok) & ~df[COL["video"]].isin(used)]
            c = c.sort_values(KEY).reset_index(drop=True)
            c = c.iloc[rng.permutation(len(c))].drop_duplicates(COL["video"]).head(per_cell)
            used.update(c[COL["video"]])
            rows.append(c.assign(csv_success=ok))
    return pd.concat(rows, ignore_index=True)


def case_table(s: pd.DataFrame) -> pd.DataFrame:
    """Rows in the data/cases schema (vmem/data/cases.py). Media columns stay blank
    until the cases are rebuilt from the PersistBench dataset."""
    out = pd.DataFrame({"uid": s[COL["uid"]], "subset": s[COL["subset"]],
                        "split": s["split"], "pool": s["pool"]})
    return out.reindex(columns=CASE_COLUMNS, fill_value="").reset_index(drop=True)


def write_all(df: pd.DataFrame, out: Path, seed: int = SEED) -> dict:
    dev, test = make_splits(df, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    case_table(dev).to_csv(out / "dev.csv", index=False)
    case_table(test).to_csv(out / "test_candidates.csv", index=False)
    keep = ["split", "role", "rank", COL["uid"], COL["subset"], COL["video"], "pool",
            COL["perm_vis"], COL["perm_inv"], COL["cont_inv"], COL["app_inv"]]
    pd.concat([dev, test])[keep].to_csv(out / "selection_manifest.csv", index=False)
    hc = human_check(df, set(test[COL["video"]]), seed + 1)
    hc[[COL["uid"], COL["subset"], COL["video"], "pool", COL["perm_vis"], COL["perm_inv"], "csv_success"]] \
        .to_csv(out / "human_check_40.csv", index=False)
    lists = experiment_uids(dev)
    lists["e4_candidates"] = test.sort_values(["role", "rank"])[COL["uid"]].tolist()
    lists["seed"] = seed
    (out / "experiment_uids.yaml").write_text(yaml.safe_dump(lists, sort_keys=False))
    return lists


def main():
    from vmem.metrics.schema import GUANGZHAO_COLUMNS

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="data/cases")
    ap.add_argument("--check", action="store_true", help="print and verify pools only")
    a = ap.parse_args()
    raw = pd.read_csv(a.csv)
    if list(raw.columns) != GUANGZHAO_COLUMNS:
        raise SystemExit(f"CSV header differs from vmem.metrics.schema: {list(raw.columns)}")
    df = assign_pools(raw)
    print(pool_table(df).to_string())
    check_pools(df)
    print("pool counts match playbook §10")
    if a.check:
        return
    lists = write_all(df, Path(a.out), a.seed)
    for k, v in lists.items():
        print(k, v)


if __name__ == "__main__":
    main()
