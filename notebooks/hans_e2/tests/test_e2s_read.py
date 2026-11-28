"""e2s_read on synthetic per-case scores (no real data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_p = Path(__file__).resolve().parents[1] / "e2s" / "e2s_read.py"
_spec = importlib.util.spec_from_file_location("hans_e2_e2s_read", _p)
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)


def _cases(n_shrink=32, n_unch=8):
    rows = [{"uid": f"s{i}", "slot": i + 1, "block": 1, "category": "c", "path_stratum": "long",
             "factor_side": "shrink", "factor": 0.5} for i in range(n_shrink)]
    rows += [{"uid": f"u{i}", "slot": n_shrink + i + 1, "block": 2, "category": "c", "path_stratum": "short",
              "factor_side": "unchanged", "factor": 1.0} for i in range(n_unch)]
    return pd.DataFrame(rows)


def _scores(cs, gain_shrink=0.2, gain_ttm=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u, side in zip(cs.uid, cs.factor_side):
        base = rng.uniform(0.2, 0.6)
        arms = {er.X1: base, er.TTM: base + gain_ttm + rng.normal(0, 0.05)}
        if side == "shrink":
            arms[er.SHRINK] = base + gain_shrink + rng.normal(0, 0.05)
        for arm, v in arms.items():
            rows.append({"arm": arm, "seed": 0, "uid": u, "motion_continuity_invisible": v,
                         "motion_continuity_visible": 0.7, "object_permanence_visible": 0.9,
                         "appearance_preservation_visible": 0.8, "object_permanence_invisible": 0.5,
                         "appearance_preservation_invisible": 0.5})
    return pd.DataFrame(rows)


def test_shrink_confirmed_on_shrink_side_and_copied_elsewhere():
    cs = _cases()
    text = er.report(_scores(cs), cs)
    assert "shrink_15_over_Z confirmed" in text
    assert "E2-S verdict (ttm_masked_shrink, shrink side): not confirmed" in text
    assert "needs < 0.025" in text


def test_shrink_clip_for_factor_one_case_is_refused():
    cs = _cases(4, 2)
    s = _scores(cs)
    s = pd.concat([s, s[s.uid == "u0"].assign(arm=er.SHRINK)])
    with pytest.raises(ValueError):
        er.with_copied_shrink(s, cs)


def test_two_arm_variant_reads_only_ttm_at_alpha_005():
    cs = _cases()
    s = _scores(cs, gain_ttm=0.2)
    s = s[s.arm != er.SHRINK]
    text = er.report(s, cs, two_arm=True)
    assert "ttm_masked_shrink confirmed" in text and "shrink_15_over_Z" not in text and "needs < 0.05" in text
