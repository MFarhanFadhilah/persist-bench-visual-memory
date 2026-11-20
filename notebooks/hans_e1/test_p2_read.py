"""notebooks/hans_e1/p2_read.py: the registered Phase 2 rule on synthetic tower.py summaries and toy videos."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_p2_read", Path(__file__).with_name("p2_read.py"))
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


def _write(checks, setting, values):
    """values: one (present_hidden, iou_hidden, iou_visible) per case, in CASES order."""
    for uid, (p, h, v) in zip(pr.CASES, values):
        (checks / f"{pr.check_name(setting, uid)}.json").write_text(
            json.dumps({"present_hidden": p, "iou_hidden": h, "iou_visible": v}))


BASE = [(1, .5, .8), (0, 0, .6), (0, 0, .5), (0, 0, .5), (0, 0, .7), (1, .3, .6)]      # 2 of 6 in place


def test_an_arm_that_places_three_more_and_keeps_motion_works(tmp_path):
    _write(tmp_path, "x1.0", BASE)
    _write(tmp_path, "ttm_3_7", [(1, .6, .8), (1, .4, .6), (1, .3, .6), (1, .2, .5), (0, 0, .7), (1, .3, .6)])
    _write(tmp_path, "inv_s", [(1, .5, .8), (1, .2, .6), (0, 0, .5), (0, 0, .5), (0, 0, .7), (1, .3, .6)])
    t = pr.load(tmp_path)
    text, r = pr.verdict(t, "pass")
    assert r["ttm_3_7"]["works"] and r["ttm_3_7"]["no_harm"] and r["ttm_3_7"]["call"] == "ADOPTED for Phase 3"
    assert not r["inv_s"]["works"] and r["inv_s"]["call"] == "not adopted"         # only +1 in place
    assert pr.verdict(t, "fail")[1]["ttm_3_7"]["call"].startswith("places but degrades")
    assert pr.verdict(t)[1]["ttm_3_7"]["call"] == "places, quality unchecked"
    assert "MISSING" not in text


def test_harm_blocks_an_arm_that_places_more(tmp_path):
    _write(tmp_path, "x1.0", BASE)
    # +3 in place, but loses both cases x1.0 kept (slack 1) -> harm
    _write(tmp_path, "ttm_3_7", [(0, 0, .8), (1, .6, .6), (1, .6, .5), (1, .6, .5), (1, .6, .7), (0, 0, .6)])
    _write(tmp_path, "inv_s", [(1, .5, .3), (1, .5, .3), (1, .5, .2), (1, .5, .2), (0, 0, .3), (1, .3, .3)])
    _, r = pr.verdict(pr.load(tmp_path), "pass")
    assert r["ttm_3_7"]["works"] and not r["ttm_3_7"]["no_harm"]
    assert r["inv_s"]["works"] and not r["inv_s"]["no_harm"]                       # iou_visible halves


def test_missing_checks_are_reported(tmp_path):
    _write(tmp_path, "x1.0", BASE)
    text, _ = pr.verdict(pr.load(tmp_path))
    assert "MISSING 12 checks" in text


def test_quality_needs_both_cases_and_counts_the_eye():
    a, b = pr.FULL_CASES
    sharp = {("ttm_3_7_full", a): 80.0, ("x1.0_full", a): 100.0, ("ttm_3_7_full", b): 90.0, ("x1.0_full", b): 100.0}
    assert pr.quality(sharp, {a: "minor", b: "none"})[0] == "pass"
    assert pr.quality(sharp, {a: "severe", b: "none"})[0] == "fail"
    assert pr.quality({**sharp, ("ttm_3_7_full", b): 50.0}, {a: "none", b: "none"})[0] == "fail"
    assert pr.quality({k: v for k, v in sharp.items() if k[1] == a}, {a: "none", b: "none"})[0] == "not checked"
    with pytest.raises(ValueError):
        pr.quality(sharp, {a: "bad", b: "none"})


def test_sharpness_ranks_a_blurred_video_lower(tmp_path):
    pytest.importorskip("imageio")
    pytest.importorskip("scipy")
    from scipy.ndimage import uniform_filter

    from vmem.data.prepare import write_video

    rng = np.random.default_rng(0)
    sharp = (rng.random((8, 64, 96, 3)) * 255).astype(np.uint8)
    blur = np.stack([uniform_filter(f.astype(float), size=(5, 5, 1)) for f in sharp]).astype(np.uint8)
    write_video(tmp_path / "s.mp4", sharp, 16)
    write_video(tmp_path / "b.mp4", blur, 16)
    assert pr.sharpness(tmp_path / "s.mp4", range(4, 8)) > 2 * pr.sharpness(tmp_path / "b.mp4", range(4, 8))
