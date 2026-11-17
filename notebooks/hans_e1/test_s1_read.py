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


def _scenario(tmp_path, frame0_gain, rotate_gain, rotate_wins=8, control_rotate=0.5, skip=None):
    checks = tmp_path / "checks"
    checks.mkdir(parents=True)
    pairs = [(u, s) for u in sr.POOR for s in sr.SEEDS]
    for i, (u, s) in enumerate(pairs):
        _write(checks, "x1.0", u, s, 0.20)
        _write(checks, "frame0", u, s, 0.20 + frame0_gain)
        _write(checks, "rotate", u, s, 0.20 + (rotate_gain if i < rotate_wins else -0.01))
    for u in sr.GOOD:
        for s in sr.SEEDS:
            _write(checks, "x1.0", u, s, 0.5)
            _write(checks, "frame0", u, s, 0.5)
            _write(checks, "rotate", u, s, control_rotate)
    if skip:
        (checks / f"{sr.check_name(*skip)}.json").unlink()
    return sr.load(checks)


def test_rules(tmp_path):
    text, r = sr.verdict(_scenario(tmp_path / "a", frame0_gain=0.03, rotate_gain=0.2))
    assert not r["frame0"]["works"] and r["rotate"]["works"] and r["rotate"]["no_harm"]
    assert "rotate is adopted" in text
    _, r = sr.verdict(_scenario(tmp_path / "b", frame0_gain=0.1, rotate_gain=0.3, rotate_wins=5))
    assert r["frame0"]["works"] and not r["rotate"]["works"]                # 5/8 pairs is not enough
    _, r = sr.verdict(_scenario(tmp_path / "c", frame0_gain=0.1, rotate_gain=0.3, control_rotate=0.4))
    assert r["rotate"]["works"] and not r["rotate"]["no_harm"]             # controls dropped below 90%
    text, _ = sr.verdict(_scenario(tmp_path / "d", frame0_gain=0.105, rotate_gain=0.1))
    assert "rotate is adopted (tie)" in text


def test_missing(tmp_path):
    text, _ = sr.verdict(_scenario(tmp_path, 0.1, 0.1, skip=("rotate", sr.GOOD[0], 1)))
    assert "MISSING 1 checks" in text and "Incomplete" in text
