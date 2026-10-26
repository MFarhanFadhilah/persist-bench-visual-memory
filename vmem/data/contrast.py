"""Qualitative contrast cases (playbook §3 and week 2, H7): where ReCamMaster forgets the object
and GEN3C keeps it. Owner: Hans.

    python -m vmem.data.contrast --csv data/raw/per_case_scores.csv      # writes data/cases/contrast_cases.csv

In Guangzhao's per-case CSV, ReCamMaster scores invisible permanence 0.0 on 410 cases where GEN3C
scores 1.0 (118 static, 292 dynamic). Side by side, input, reference, ReCamMaster and GEN3C, they
show what "remembering" looks like. This picks the ones worth showing, from the CSV only:

* **Never Test.** A case whose source video is in ``test_candidates.csv`` is out, so nothing we
  look at closely comes from the held-out videos. Dev cases and spare cases (in neither table) stay.
* **Both models see the object while it is in view** (visible permanence >= 0.8 for both), so the
  contrast is about the hidden part, not about losing the object outright.
* **ReCamMaster's 0 is a real miss**, not a judge rejection: cases where SAM2 still tracked an
  object (a motion-continuity score on the invisible segment) are the "tracked but rejected" kind
  (playbook §3) and are kept in the table but flagged and left out of the shortlist.

The **shortlist** (``shortlist`` = 1..4 per subset, one case per source video) takes the eligible
cases in this order: Dev cases in a run list first (E0, E0-S, E1, E2, E3: their media is prepared
and our own ReCamMaster baseline clip comes for free), then other Dev cases (media prepared, one
clip to generate), then spare cases (media and clip both still to make). Within each group, the
cases where most of the other ten models also succeed come first (the failure is ReCamMaster's,
not the case's), then a fixed-seed shuffle. Rerunning
reproduces the file byte for byte. Scores are rounded to 6 decimals so that holds across pandas
versions.

The CSV holds scores, not videos. A panel needs a GEN3C clip for the case: ``TODO: verify``
whether the PersistBench release or Guangzhao has GEN3C outputs; and a shortlisted case is shown
only if our own baseline run fails it too (the CSV's verdict is one generation, ours is the
reference).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vmem.data.splits import COL, KEY, SEED, SUCCESS, VIS_MIN, video_id

CASES = Path("data/cases")
OURS, THEIRS = "ReCamMaster", "GEN3C"
PER_SUBSET = 4
RUN_LISTS = ("e0", "e0s", "e1", "e2", "e3")   # the final uid lists that get generated (not reserves)
COLUMNS = ["shortlist", "subset", "uid", "video", "split", "experiments", "eligible", "why_not",
           "rcm_perm_visible", "rcm_perm_invisible", "rcm_tracked_invisible",
           "gen3c_perm_visible", "gen3c_perm_invisible", "other_models_succeeding"]


def contrasts(raw: pd.DataFrame, cases: Path = CASES) -> pd.DataFrame:
    """Every case ReCamMaster fails (0.0) and GEN3C passes (1.0), with eligibility and reasons."""
    def scores(model):
        t = raw[raw[COL["model"]] == model].set_index(KEY)
        if t.index.duplicated().any():
            raise ValueError(f"duplicate (subset, uid) rows for {model}")
        return t

    rcm, gen = scores(OURS), scores(THEIRS)
    both = rcm.index.intersection(gen.index)
    hit = both[(rcm.loc[both, COL["perm_inv"]] == 0.0).to_numpy() & (gen.loc[both, COL["perm_inv"]] == 1.0).to_numpy()]
    t = pd.DataFrame(index=hit)
    t["rcm_perm_visible"] = rcm.loc[hit, COL["perm_vis"]]
    t["rcm_perm_invisible"] = rcm.loc[hit, COL["perm_inv"]]
    t["rcm_tracked_invisible"] = rcm.loc[hit, COL["cont_inv"]].notna()
    t["gen3c_perm_visible"] = gen.loc[hit, COL["perm_vis"]]
    t["gen3c_perm_invisible"] = gen.loc[hit, COL["perm_inv"]]
    others = raw[~raw[COL["model"]].isin([OURS, THEIRS])]
    ok = (others[COL["perm_inv"]] >= SUCCESS).groupby([others[k] for k in KEY]).sum()
    t["other_models_succeeding"] = ok.reindex(hit).fillna(0).astype(int)
    t = t.reset_index()
    t["video"] = video_id(t[COL["uid"]])

    dev = pd.read_csv(cases / "dev.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(cases / "test_candidates.csv", dtype=str, keep_default_na=False)
    dev_keys = set(zip(dev.subset, dev.uid))
    test_videos = set(video_id(test.uid))
    t["split"] = ["dev" if (s, u) in dev_keys else "spare" for s, u in zip(t.subset, t.uid)]
    lists = yaml.safe_load((cases / "experiment_uids.yaml").read_text())
    member = {}
    for name in RUN_LISTS:
        uids = lists.get(name) or []
        if uids:
            for u in uids:
                member.setdefault(u, []).append(name)
    t["experiments"] = [" ".join(member.get(u, [])) if s == "dev" else "" for s, u in zip(t.split, t.uid)]

    why = np.select(
        [t.video.isin(test_videos),
         (t.rcm_perm_visible < VIS_MIN) | (t.gen3c_perm_visible < VIS_MIN),
         t.rcm_tracked_invisible],
        ["test video", "visible permanence < 0.8", "tracked but rejected"], default="")
    t["why_not"] = why
    t["eligible"] = t.why_not == ""
    return t


def shortlist(t: pd.DataFrame, per_subset: int = PER_SUBSET, seed: int = SEED) -> pd.DataFrame:
    t = t.copy()
    t["_tie"] = np.random.default_rng(seed).permutation(len(t))
    t["_dev"] = (t.split == "dev").astype(int) + (t.experiments != "").astype(int)   # 2: a clip is coming
    t["shortlist"] = ""
    for subset in ("static", "dynamic"):
        pool = t[t.eligible & (t.subset == subset)].sort_values(
            ["_dev", "other_models_succeeding", "_tie"], ascending=[False, False, True])
        pool = pool.drop_duplicates("video")
        for rank, i in enumerate(pool.index[:per_subset], 1):
            t.loc[i, "shortlist"] = str(rank)
    t["_rank"] = pd.to_numeric(t.shortlist, errors="coerce")
    t = t.sort_values(["_rank", "eligible", "subset", "_dev", "other_models_succeeding", "_tie"],
                      ascending=[True, False, False, False, False, True], na_position="last")
    out = t[COLUMNS].reset_index(drop=True)
    scores = ["rcm_perm_visible", "rcm_perm_invisible", "gen3c_perm_visible", "gen3c_perm_invisible"]
    out[scores] = out[scores].astype(float).round(6)   # same text on any pandas version
    return out


def main(argv=None) -> int:
    from vmem.metrics.schema import GUANGZHAO_COLUMNS

    ap = argparse.ArgumentParser(description="ReCamMaster-fails / GEN3C-succeeds contrast cases (H7)")
    ap.add_argument("--csv", required=True, help="Guangzhao's per_case_scores.csv (data/raw/, not committed)")
    ap.add_argument("--out", type=Path, default=CASES / "contrast_cases.csv")
    ap.add_argument("--per-subset", type=int, default=PER_SUBSET)
    a = ap.parse_args(argv)
    raw = pd.read_csv(a.csv)
    if list(raw.columns) != GUANGZHAO_COLUMNS:
        raise SystemExit(f"CSV header differs from vmem.metrics.schema: {list(raw.columns)}")
    t = shortlist(contrasts(raw), a.per_subset)
    t.to_csv(a.out, index=False)
    print(f"{len(t)} cases where {OURS} = 0 and {THEIRS} = 1: {t.subset.value_counts().to_dict()}")
    print("not eligible:", t.why_not[t.why_not != ""].value_counts().to_dict())
    e = t[t.eligible]
    print(f"eligible: {len(e)} cases from {e.video.nunique()} videos, {e.subset.value_counts().to_dict()}; "
          f"{(e.split == 'dev').sum()} are Dev cases")
    print("shortlist:")
    print(t[t.shortlist != ""][["shortlist", "subset", "uid", "split", "experiments",
                                "other_models_succeeding"]].to_string(index=False))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
