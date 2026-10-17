"""Split rules (playbook §10). Synthetic tests always run; the real-CSV checks run
when data/raw/per_case_scores.csv is present (it is not committed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data.splits import (COL, assign_pools, check_pools, experiment_uids, make_splits,  # noqa: E402
                              video_id)
from vmem.metrics.schema import GUANGZHAO_COLUMNS  # noqa: E402

CSV = ROOT / "data/raw/per_case_scores.csv"


def test_video_id_keeps_underscored_youtube_ids():
    s = pd.Series(["People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "Comedy_8lCTOnkF5jQ_0000003_obj_0012"])
    assert video_id(s).tolist() == ["People_Blogs_4AEMa_Zt4_4", "Comedy_8lCTOnkF5jQ"]


def synthetic(n_videos=60, per_video=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_videos):
        for k in range(per_video):
            for sub in ("static", "dynamic"):
                rows.append({"model": "ReCamMaster", "subset": sub, "uid": f"Cat_vid{v:05d}xxxx_{k:07d}_obj_0001",
                             COL["perm_vis"]: rng.choice([0.5, 0.9, 1.0]),
                             COL["perm_inv"]: rng.choice([0.0, 0.3, 1.0])})
    return pd.DataFrame(rows)


def test_split_rules_on_synthetic_data():
    df = assign_pools(synthetic())
    dev, test = make_splits(df, seed=1)
    for s in (dev, test):
        assert not s[COL["video"]].duplicated().any()                       # one case per video per split
        assert (s[COL["subset"]] == "static").sum() == (s[COL["subset"]] == "dynamic").sum()
    assert not set(dev[COL["video"]]) & set(test[COL["video"]])            # a video in one split only
    assert set(dev[dev.role == "dev_pos"].pool) == {"positive"}
    assert set(test[test.role == "test_hard"].pool) <= {"negative", "partial"}
    lists = experiment_uids(dev)
    assert lists["e0s"] == lists["e0"][:2] + lists["e0"][3:5] and lists["e2"] == lists["e1"][:6]
    sub = dev.set_index(COL["uid"])[COL["subset"]]
    assert sub[lists["e0"]].value_counts().to_dict() == {"static": 3, "dynamic": 3}


def test_same_seed_same_draw():
    df = assign_pools(synthetic())
    a, _ = make_splits(df, seed=7)
    b, _ = make_splits(df.sample(frac=1, random_state=3), seed=7)  # row order must not matter
    assert a[COL["uid"]].tolist() == b[COL["uid"]].tolist()


@pytest.mark.skipif(not CSV.exists(), reason="Guangzhao's CSV not in data/raw/")
def test_real_csv_pools_and_committed_lists():
    raw = pd.read_csv(CSV)
    assert list(raw.columns) == GUANGZHAO_COLUMNS
    df = assign_pools(raw)
    check_pools(df)
    assert df[COL["video"]].nunique() == 569
    committed = yaml.safe_load((ROOT / "data/cases/experiment_uids.yaml").read_text())
    dev, _ = make_splits(df, seed=committed["seed"])
    fresh = experiment_uids(dev)
    for k, v in fresh.items():
        assert committed[k] == v, k
