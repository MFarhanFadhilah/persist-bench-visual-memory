"""experiments/_shared/e2_read.py: the pre-registered E2 rule on synthetic tower-check results."""
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("hans_e1_e2_read", Path(__file__).resolve().parents[2] / "experiments/_shared/e2_read.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)

IN = {"present_hidden": 1.0, "iou_hidden": 0.30, "iou_visible": 0.5, "first_latent_off_position": None}
OUT = {"present_hidden": 0.0, "iou_hidden": 0.0, "iou_visible": 0.1, "first_latent_off_position": 4}


def _write(checks, setting, uid, seed, s):
    (checks / f"{er.check_name(setting, uid, seed)}.json").write_text(json.dumps(s))


def _scenario(tmp_path, fixed_in, cap_in, kept_fixed=IN, kept_cap=IN):
    """x1.0: only the kept clip in place. fixed/cap: the first n failure clip-seeds in place."""
    checks = tmp_path / "checks"
    checks.mkdir()
    fails = [u for u in er.CLIPS if u != er.KEPT]
    for seed in er.SEEDS:
        _write(checks, "x1.0", er.KEPT, seed, IN)
        _write(checks, "x0.1794", er.KEPT, seed, kept_fixed)
        _write(checks, "cap10m", er.KEPT, seed, kept_cap)
    for k, (uid, seed) in enumerate((u, s) for u in fails for s in er.SEEDS):
        _write(checks, "x1.0", uid, seed, OUT)
        _write(checks, "x0.1794", uid, seed, IN if k < fixed_in else OUT)
        if uid not in er.CAP_IS_BASELINE:
            _write(checks, "cap10m", uid, seed, IN if k < cap_in else OUT)
    return er.load(checks)


def test_cap_rows_for_short_paths_come_from_the_baseline(tmp_path):
    t = _scenario(tmp_path, 0, 0)
    cap_short = t[(t["setting"] == "cap10m") & t["uid"].isin(er.CAP_IS_BASELINE)]
    assert len(cap_short) == 6 and (cap_short["from"] == "x1.0").all() and cap_short["found"].all()


def test_fixed_helps_but_harms_the_kept_clip_cap_wins(tmp_path):
    t = _scenario(tmp_path, fixed_in=9, cap_in=6, kept_fixed=OUT)
    text, r = er.verdict(t)
    assert r["x0.1794"]["helps"] and not r["x0.1794"]["no_harm"]
    assert r["cap10m"]["helps"] and r["cap10m"]["no_harm"]
    assert "cap10m goes to full runs" in text


def test_small_gains_do_not_count(tmp_path):
    text, r = er.verdict(_scenario(tmp_path, fixed_in=3, cap_in=3))
    assert not r["x0.1794"]["helps"] and not r["cap10m"]["helps"]
    assert "neither setting passes" in text


def test_missing_checks_are_reported(tmp_path):
    _scenario(tmp_path, 9, 9)
    (tmp_path / "checks" / f"{er.check_name('x0.1794', er.KEPT, 0)}.json").unlink()
    text, _ = er.verdict(er.load(tmp_path / "checks"))
    assert "MISSING 1 checks" in text and "Incomplete" in text
