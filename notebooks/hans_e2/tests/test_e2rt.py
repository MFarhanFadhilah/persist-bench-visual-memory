"""E2-RT's registered analysis on synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e2rt_analyse as rt  # noqa: E402


def _synthetic(effect=0.08, n_vid=150, per=4, seed=2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_vid):
        for j in range(per):
            path = float(np.exp(rng.normal(np.log(11), 0.6)))
            turn = float(rng.uniform(0, 90))
            fwd = rng.random() < 0.6
            lp = -1.2 + 1.5 * (np.log(path) - np.log(11)) + effect * (turn - 30) + 0.8 * fwd
            lost = rng.random() < 1 / (1 + np.exp(-lp))
            rows.append({"subset": "static", "uid": f"u{v}_{j}", "video": f"v{v}", "eligible": True, "pilot": False,
                         "path": path, "dir_primary": "forward" if fwd else "backward", "max_target_turn_deg": turn,
                         "offcentre0_deg": float(rng.uniform(0, 10)), "rcm_op_inv": 0.0 if lost else 1.0,
                         "gen3c_op_inv": 0.0 if rng.random() < 0.3 else 1.0,
                         "rcm_mc_inv": np.nan if rng.random() < 0.1 else float(np.clip(0.8 - 0.004 * turn
                                                                                       + rng.normal(0, .1), 0, 1))})
    return pd.DataFrame(rows)


def test_turn_effect_is_found_for_rcm_and_not_for_gen3c():
    R = rt.run(_synthetic(), n_boot=200)
    p = R["primary_rcm"]
    assert p["status"] == "ok" and p["reading"]["turn10"] == "raises loss"
    assert 0.5 < p["coef"]["turn10"] < 1.2                      # true 0.8 per 10 degrees
    assert R["control_gen3c"]["reading"]["turn10"] == "not established"
    assert R["secondary_drastic_rcm"]["reading"]["drastic"] == "raises loss"
    assert R["secondary_mc_rcm"]["no_track_0"]["reading"]["turn10"] == "lowers the score"
    assert "## Primary (registered)" in rt.report(R)


def test_no_effect_is_not_established():
    R = rt.run(_synthetic(effect=0.0), n_boot=200)
    assert R["primary_rcm"]["reading"]["turn10"] == "not established"
