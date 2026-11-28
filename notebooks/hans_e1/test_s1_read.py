"""notebooks/hans_e1/s1_read.py: the registered S1 rule on synthetic tower-check results."""
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("hans_e1_s1_read", Path(__file__).with_name("s1_read.py"))
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)


def _write(checks, setting, uid, seed, vis, placed=True):
    s = {"present_hidden": 1.0 if placed else 0.0, "iou_hidden": 0.3 if placed else 0.0, "iou_visible": vis}
    (checks / f"{sr.check_name(setting, uid, seed)}.json").write_text(json.dumps(s))


def _scenario(tmp_path, gain, wins=8, control=0.5, poor_lost=0, skip=None):
    checks = tmp_path / "checks"
    checks.mkdir(parents=True)
    pairs = [(u, s) for u in sr.POOR for s in sr.SEEDS]
    for i, (u, s) in enumerate(pairs):
        _write(checks, "x1.0", u, s, 0.20)
        _write(checks, "rotate", u, s, 0.20 + (gain if i < wins else -0.01), placed=i >= poor_lost)
    for u in sr.GOOD:
        for s in sr.SEEDS:
            _write(checks, "x1.0", u, s, 0.5)
            _write(checks, "rotate", u, s, control)
    if skip:
        (checks / f"{sr.check_name(*skip)}.json").unlink()
    return sr.load(checks)


def test_adopted_when_it_works_without_harm(tmp_path):
    text, r = sr.verdict(_scenario(tmp_path, gain=0.2))
    assert r["rotate"]["works"] and r["rotate"]["no_harm"] and "rotate is adopted" in text


def test_needs_six_of_eight_and_enough_gain(tmp_path):
    _, r = sr.verdict(_scenario(tmp_path / "a", gain=0.3, wins=5))
    assert not r["rotate"]["works"]
    _, r = sr.verdict(_scenario(tmp_path / "b", gain=0.04))
    assert not r["rotate"]["works"]


def test_harm(tmp_path):
    text, r = sr.verdict(_scenario(tmp_path / "a", gain=0.2, control=0.4))       # controls below 90%
    assert not r["rotate"]["no_harm"] and "rotate is not adopted" in text
    _, r = sr.verdict(_scenario(tmp_path / "b", gain=0.2, poor_lost=2))         # two fewer hidden in place
    assert not r["rotate"]["no_harm"]


def test_missing(tmp_path):
    text, _ = sr.verdict(_scenario(tmp_path, 0.1, skip=("rotate", sr.GOOD[0], 1)))
    assert "MISSING 1 checks" in text and "Incomplete" in text
