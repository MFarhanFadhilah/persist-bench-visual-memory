"""experiments/_shared/select_cases.py: the pool filters, one case per video, deterministic picks, the cost line."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("hans_e1_select_cases", Path(__file__).resolve().parents[2] / "experiments/_shared/select_cases.py")
sl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sl)


def _files(tmp_path, n=400, seed=1):
    rng = np.random.default_rng(seed)
    uid = [f"Cat_vid{i % 150:03d}_{i:07d}_obj_0001" for i in range(n)]     # several cases share a video
    paths = pd.DataFrame({"subset": np.where(rng.random(n) < 0.7, "static", "dynamic"), "uid": uid,
                          "path": rng.lognormal(2.4, 0.8, n), "net_forward": rng.normal(size=n),
                          "rcm_inv": rng.integers(0, 2, n).astype(float), "rcm_vis": 1.0,
                          "gen3c_inv": rng.integers(0, 2, n).astype(float), "gen3c_vis": 1.0})
    starts = pd.DataFrame({"subset": paths["subset"], "uid": uid, "start_turn_deg": 5.0, "start_shift": 0.0,
                           "start_overlap": rng.uniform(0, 1, n)})
    paths.to_csv(tmp_path / "p.csv", index=False)
    starts.to_csv(tmp_path / "s.csv", index=False)
    return tmp_path / "p.csv", tmp_path / "s.csv"


def test_pool_filters(tmp_path):
    t = sl.pool(*_files(tmp_path), ["static"], exclude=set())
    assert (t["start_overlap"] >= 0.5).all() and (t["subset"] == "static").all()
    fail = t[t["role"] == "failure"]
    assert ((fail["rcm_inv"] < 0.5) & (fail["gen3c_inv"] >= 0.5)).all()
    assert (t[t["role"] == "kept"]["rcm_inv"] >= 0.5).all()


def test_select_is_deterministic_and_one_case_per_video(tmp_path):
    t = sl.pool(*_files(tmp_path), ["static"], exclude=set())
    a, b = sl.select(t, 2, 1), sl.select(t, 2, 1)
    pd.testing.assert_frame_equal(a, b)
    chosen = a[a["pick"] == "chosen"]
    assert a["uid"].map(sl.video_id).is_unique                   # chosen and alternates alike
    per_cell = chosen.groupby(["role", "cell"]).size()
    assert (per_cell.loc["failure"] <= 2).all() and (per_cell.loc["kept"] <= 1).all()
    assert len(per_cell.loc["failure"]) == 6                     # 3 path bins x 2 directions


def test_exclude_and_cost(tmp_path):
    p, s = _files(tmp_path)
    first = sl.select(sl.pool(p, s, ["static"], set()), 2, 1)
    gone = set(first[first["pick"] == "chosen"]["uid"])
    again = sl.select(sl.pool(p, s, ["static"], gone), 2, 1)
    assert not (set(again["uid"].map(sl.video_id)) & {sl.video_id(u) for u in gone})   # whole videos excluded
    assert sl.cost(18, 3, 2) == "18 cases x 3 settings x 2 seeds = 108 clips ~ 17.1 h ~ 33 units"
