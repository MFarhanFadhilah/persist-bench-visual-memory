"""experiments/08_scaling_ablations/scripts/p5/p5_read.py: the registered Phase 5 rule on synthetic tower.py summaries."""
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("hans_e1_p5_read", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p5/p5_read.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)

UIDS = [f"case{i:02d}" for i in range(12)]
BASE = [(1, .5, .8)] * 3 + [(0, 0, .6)] * 9                       # 3 of 12 in place


def _write(checks, arm, values):
    for uid, (p, h, v) in zip(UIDS, values):
        (checks / f"{pr.check_name(arm, uid)}.json").write_text(
            json.dumps({"present_hidden": p, "iou_hidden": h, "iou_visible": v}))


def _all(checks, scale, masked, both):
    _write(checks, "x1.0", BASE)
    _write(checks, "scale_15_over_Z", scale)
    _write(checks, "ttm_masked", masked)
    _write(checks, "ttm_masked_scale", both)


def test_works_needs_two_more_and_a_gain_and_no_harm(tmp_path):
    plus2 = BASE[:3] + [(1, .5, .6)] * 2 + [(0, 0, .6)] * 7          # +2 in place, gain 2*.5/12 = 0.083 < 0.10
    plus3 = BASE[:3] + [(1, .5, .6)] * 3 + [(0, 0, .6)] * 6          # +3, gain 0.125
    harm = [(0, 0, .8)] * 2 + [(1, .5, .8)] + [(1, .6, .6)] * 5 + [(0, 0, .6)] * 4   # +3 but loses 2 x1.0 kept
    _all(tmp_path, plus2, plus3, harm)
    text, r = pr.verdict(pr.load(tmp_path, UIDS))
    assert not r["scale_15_over_Z"]["works"] and r["scale_15_over_Z"]["call"] == "not carried"
    assert r["ttm_masked"]["works"] and r["ttm_masked"]["no_harm"]
    assert r["ttm_masked"]["call"] == "carried to a confirmation phase"
    assert r["ttm_masked_scale"]["works"] and not r["ttm_masked_scale"]["no_harm"]   # 2 lost > slack 1
    assert "MISSING" not in text and "DESCRIPTIVE" in text


def test_visible_share_guard_and_descriptive_comparison(tmp_path):
    good = BASE[:3] + [(1, .5, .6)] * 3 + [(0, 0, .6)] * 6
    blurred = [(p, h, v * 0.8) for p, h, v in good]                 # places as well, follows the camera worse
    _all(tmp_path, blurred, good, good)
    _, r = pr.verdict(pr.load(tmp_path, UIDS))
    assert r["scale_15_over_Z"]["works"] and not r["scale_15_over_Z"]["no_harm"]     # 0.8x < 0.9x
    d = r["descriptive"]                                                              # masked+scale vs masked
    assert d["in_place"] == d["base_in_place"] and abs(d["gain"]) < 1e-12 and d["call"] == "not carried"


def test_missing_checks_leave_the_verdict_not_final(tmp_path):
    _write(tmp_path, "x1.0", BASE)
    text, _ = pr.verdict(pr.load(tmp_path, UIDS))
    assert "MISSING 36 checks" in text and "Incomplete" in text


def test_registered_cases_are_the_selection():
    assert len(pr.cases()) == 12 and len(set(pr.cases())) == 12
