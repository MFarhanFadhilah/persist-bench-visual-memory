"""experiments/08_scaling_ablations/scripts/p4/scripts/analyse.py on synthetic data only (no score file)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("sklearn")
_spec = importlib.util.spec_from_file_location(
    "hans_e1_p4_analyse", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p4/scripts" / "analyse.py")
an = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = an          # dataclasses need the module registered
_spec.loader.exec_module(an)


def _synthetic_c(n=1500, seed=1, coef=(-6.0, 2.0, 0.8, -0.3), sq_coef=None):
    rng = np.random.default_rng(seed)
    lt = rng.uniform(math.log(1.5), math.log(80), n)
    lz = rng.uniform(math.log(3), math.log(200), n)
    eta = coef[0] + coef[1] * lt + coef[2] * lz + coef[3] * lt * lz + (sq_coef * lz * lz if sq_coef else 0)
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return lt, lz, y


def _frame(n=300, seed=2):
    rng = np.random.default_rng(seed)
    path = rng.lognormal(2.3, 0.6, n)
    m = path * rng.uniform(0.5, 2, n)
    y = np.clip(1 - m / m.max() + rng.normal(0, 0.2, n), 0, 1)
    return pd.DataFrame({"path": path, "M_15_deg": m, "Y": y, "video": rng.integers(0, 60, n)})


def test_bootstrap_is_reproducible_with_the_seed():
    df = _frame()
    a = an.part_a(df, "Y", "M_15_deg", n_boot=200, seed=0, secondaries=False)
    b = an.part_a(df, "Y", "M_15_deg", n_boot=200, seed=0, secondaries=False)
    c = an.part_a(df, "Y", "M_15_deg", n_boot=200, seed=1, secondaries=False)
    assert a["G_p2.5"] == b["G_p2.5"] and a["G_p97.5"] == b["G_p97.5"]
    assert (a["G_p2.5"], a["G_p97.5"]) != (c["G_p2.5"], c["G_p97.5"])
    i1 = [x.tolist() for x in an.bootstrap_indices(df.video.to_numpy(), 5, 0)]
    i2 = [x.tolist() for x in an.bootstrap_indices(df.video.to_numpy(), 5, 0)]
    assert i1 == i2


def test_video_bootstrap_resamples_whole_videos():
    vid = np.array([0, 0, 0, 1, 2, 2])
    for idx in an.bootstrap_indices(vid, 50, 0):
        counts = pd.Series(vid[idx]).value_counts()
        assert all(counts.get(v, 0) % (vid == v).sum() == 0 for v in (0, 1, 2))


@pytest.mark.parametrize("sq", [False, True])
def test_pipeline_predicts_half_at_t50_plain(sq):
    lt, lz, y = _synthetic_c(sq_coef=0.05 if sq else None)
    fit = an.fit_logit(an.feats_c(lt, lz, sq), y)
    assert fit.kind == "plain"
    for z in an.Z_VALUES:
        t = an.t50(fit, z, sq)
        if np.isfinite(t):
            p = fit.prob(an.feats_c([math.log(t)], [math.log(z)], sq))[0]
            assert abs(p - 0.5) < 0.001


def test_pipeline_predicts_half_at_t50_ridge():
    lt, lz, y = _synthetic_c()
    X = an.feats_c(lt, lz, False)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fit = an.Fit("ridge", pipe=make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y))
    n_finite = 0
    for z in an.Z_VALUES:
        t = an.t50(fit, z, False)
        if np.isfinite(t):
            n_finite += 1
            assert abs(fit.prob(an.feats_c([math.log(t)], [math.log(z)], False))[0] - 0.5) < 0.001
    assert n_finite >= 2


def test_plain_t50_matches_the_closed_form():
    lt, lz, y = _synthetic_c()
    fit = an.fit_logit(an.feats_c(lt, lz, False), y)
    assert fit.kind == "plain"
    for z in an.Z_VALUES:
        t = an.t50(fit, z, False)
        if np.isfinite(t) and an.slope_c(fit, z, False) > 0:
            assert t == pytest.approx(an.t50_closed_form(fit.params, z), rel=1e-6)


def test_separation_falls_back_to_ridge():
    x = np.linspace(-3, 3, 200)
    y = (x > 0).astype(int)                                     # perfectly separated
    f = an.fit_logit(x[:, None], y)
    assert f.kind == "ridge"


def test_duplicate_score_rows_stop_the_analysis(tmp_path):
    rows = [{"subset": "static", "method": "recammaster", "model": "ReCamMaster", "uid": "a", "judge": an.JUDGE,
             "object_permanence_visible": 1.0, "object_permanence_invisible": 0.0,
             "motion_continuity_visible": 1.0, "motion_continuity_invisible": None,
             "appearance_preservation_visible": 1.0, "appearance_preservation_invisible": None}]
    pd.DataFrame(rows * 2).to_csv(tmp_path / "s.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        an.load_scores(tmp_path / "s.csv")
    with pytest.raises(ValueError):
        an.assert_unique(pd.DataFrame(rows * 2))


def test_geometric_first_crossing():
    assert an.geometric_first_crossing(15, 5.0) is None               # Z = D: no misplacement at all
    t = an.geometric_first_crossing(200, 5.0)
    err = math.degrees(abs(math.atan(t / 15) - math.atan(t / 200)))
    assert t < math.sqrt(15 * 200) and abs(err - 5.0) < 0.01         # first crossing, before the peak
