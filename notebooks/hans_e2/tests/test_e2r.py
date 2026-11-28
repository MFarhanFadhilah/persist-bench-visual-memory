"""E2-R: the input-rotation measure and the registered analysis, on synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e2r_analyse as ea  # noqa: E402
import rotation_measure as rm  # noqa: E402

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def _yaw(deg: float) -> np.ndarray:
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    return T


def _masks(points_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    m = np.zeros((len(c2w), 480, 640), bool)
    for k, T in enumerate(c2w):
        p = np.linalg.inv(T) @ np.r_[points_world, 1.0]
        u, v = (K @ (p[:3] / p[2]))[:2]
        u, v = int(round(u)), int(round(v))
        if 15 <= u < 625 and 15 <= v < 465 and p[2] > 0:
            m[k, v - 12:v + 13, u - 12:u + 13] = True
    return m


def test_pure_rotation_is_all_rotation_and_translation_is_residual():
    far = np.array([0.0, 0.0, 1e6])
    rot = np.stack([_yaw(15.0 * k / 80) for k in range(81)])
    r = rm.measure(rot, _masks(far, rot), K)
    assert r["in_resid_max_deg"] < 0.1 and abs(r["in_obs_max_deg"] - r["in_rot_max_deg"]) < 0.1
    assert abs(r["in_rot_max_deg"] - 15.0) < 0.2 and abs(r["in_turn_max_deg"] - 15.0) < 1e-6
    slide = np.tile(np.eye(4), (81, 1, 1))
    slide[:, 0, 3] = np.linspace(0, 2.0, 81)
    near = np.array([0.0, 0.0, 10.0])
    s = rm.measure(slide, _masks(near, slide), K)
    assert s["in_rot_max_deg"] == 0.0 and s["in_turn_max_deg"] == 0.0
    assert abs(s["in_resid_max_deg"] - np.degrees(np.arctan(0.2))) < 0.2
    empty = np.zeros((81, 480, 640), bool)
    assert np.isnan(rm.measure(rot, empty, K)["in_rot_mean_deg"])


def _synthetic(n_vid=120, per=4, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_vid):
        for j in range(per):
            path = float(np.exp(rng.normal(np.log(11), 0.6)))
            rot = float(rng.uniform(0, 25))
            fwd = rng.random() < 0.6
            off = float(rng.uniform(0, 10))
            z = float(np.exp(rng.normal(np.log(20), 1.0)))
            lp = -1.0 + 1.5 * (np.log(path) - np.log(11)) + 0.12 * rot + 0.8 * fwd
            lost = rng.random() < 1 / (1 + np.exp(-lp))
            g_lost = rng.random() < 0.3
            rows.append({"subset": "static", "uid": f"u{v}_{j}", "video": f"v{v}", "eligible": True, "pilot": False,
                         "path": path, "dir_primary": "forward" if fwd else "backward", "offcentre0_deg": off,
                         "in_rot_mean_deg": rot, "in_rot_max_deg": 2 * rot, "in_turn_max_deg": 3 * rot + 5,
                         "in_resid_mean_deg": float(rng.uniform(0, 8)), "depth0": z, "reliable": True,
                         "rcm_op_inv": 0.0 if lost else 1.0, "gen3c_op_inv": 0.0 if g_lost else 1.0,
                         "rcm_mc_inv": (np.nan if rng.random() < 0.1 else float(np.clip(1 - 0.02 * rot
                                                                                       + rng.normal(0, .1), 0, 1)))})
    return pd.DataFrame(rows)


def test_registered_analysis_recovers_a_rotation_effect_for_rcm_only():
    t = _synthetic()
    R = ea.run(t, n_boot=200)
    p, g = R["primary_rcm"], R["control_gen3c"]
    assert p["status"] == "ok" and p["reading_rot"] == "raises loss"
    assert 0.6 < p["b_rot10"] < 2.0                          # true 1.2 per 10 degrees
    assert g["reading_rot"] == "not established"
    assert R["rcm_minus_gen3c_b_rot10"]["CI"][0] > 0
    assert R["mc_rcm"]["no_track_0"]["reading_rot"] == "lowers the score"
    assert set(R["three_way_rcm"]["depth0"]["cells"]) == {a + b + c for a in "HL" for b in "HL" for c in "HL"}
    two = R["depth_rcm"]["two_sided_abs_log_depth_minus_log15"]
    assert two["terms"][-1] == "abs_log_depth_minus_log15" and "b_extra_5" in two
    assert "## Primary (registered)" in ea.report(R)


def test_too_few_lost_gives_no_claim():
    t = _synthetic(n_vid=30, per=1)
    t["rcm_op_inv"] = 1.0
    t.loc[t.index[:5], "rcm_op_inv"] = 0.0
    m = ea.logit_model(t, "rcm_op_inv", float(np.median(np.log(t.path))), n_boot=50)
    assert m["status"].startswith("no claim")
