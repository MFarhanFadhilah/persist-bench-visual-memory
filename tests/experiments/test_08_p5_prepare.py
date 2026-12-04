"""experiments/08_scaling_ablations/scripts/p5/p5_prepare.py: the registered case rule on synthetic guides (no media, no GPU)."""
import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location("hans_e1_p5_prepare", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p5/p5_prepare.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def test_rank_by_sharpness_filter_s_and_fill_to_n():
    uids = [f"c{i}" for i in range(6)]
    cases = pd.DataFrame({"uid": uids, "source": "spare"})
    guides = pd.DataFrame({"uid": uids, "depth_scale": [2.0, 20.0, 0.1, 3.0, 4.0, 5.0],
                           "scale_sharpness": [3.0, 2.9, 2.8, 2.7, 2.6, 2.6]})
    depth = pd.DataFrame({"uid": uids, "s_dp_radial": [7.5, 1.0, 1.0, 30.0, 15.0, 5.0]})
    sel = pp.select(guides, depth, cases, n=3)
    assert sel["uid"].tolist() == ["c0", "c3", "c4"]                   # c1 (s 20) and c2 (s 0.1) excluded
    assert sel["rank"].tolist() == [1, 4, 5]                           # ranks before filtering; tie c4/c5 by uid
    assert sel["factor"].round(6).tolist() == [2.0, 0.5, 1.0]          # 15 / Z_input


def test_the_committed_selection_matches_the_registration():
    sel = pd.read_csv(pp.SELECTION)
    assert pp.check_registered(sel) == [] and len(sel) == pp.N_CASES
    assert sel["depth_scale"].between(*pp.S_RANGE).all()
