"""experiments/07_translation_downscaling/scripts/e2c_read.py: the registered E2C rule on synthetic tower-check results."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location("hans_e1_e2c_read", Path(__file__).resolve().parents[2] / "experiments/07_translation_downscaling/scripts/e2c_read.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)

IN = {"present_hidden": 1.0, "iou_hidden": 0.40, "iou_visible": 0.5}
OUT = {"present_hidden": 0.0, "iou_hidden": 0.0, "iou_visible": 0.4}
CASES = pd.DataFrame({"uid": [f"f{i}" for i in range(12)] + [f"k{i}" for i in range(6)],
                      "role": ["failure"] * 12 + ["kept"] * 6, "cell": ["c"] * 18})


def _scenario(tmp_path, fixed_in, fwd_in, kept_fixed_out=0, kept_fwd_out=0, skip=None):
    checks = tmp_path / "checks"
    checks.mkdir(parents=True)
    fails = [(u, s) for u in CASES.uid[:12] for s in er.SEEDS]
    kept = [(u, s) for u in CASES.uid[12:] for s in er.SEEDS]
    for setting, n_in, k_out in (("x1.0", 0, 0), ("x0.1794", fixed_in, kept_fixed_out),
                                 ("fwd0.1794", fwd_in, kept_fwd_out)):
        for i, (u, s) in enumerate(fails):
            (checks / f"{er.check_name(setting, u, s)}.json").write_text(json.dumps(IN if i < n_in else OUT))
        for i, (u, s) in enumerate(kept):
            (checks / f"{er.check_name(setting, u, s)}.json").write_text(json.dumps(OUT if i < k_out else IN))
    if skip:
        (checks / f"{er.check_name(*skip)}.json").unlink()
    return er.load(checks, CASES)


def test_needs_a_quarter_of_the_failures(tmp_path):
    _, r = er.verdict(_scenario(tmp_path, fixed_in=5, fwd_in=6))
    assert not r["x0.1794"]["helps"] and r["fwd0.1794"]["helps"]          # 24 failure clip-seeds -> +6


def test_harm_and_tie_break(tmp_path):
    _, r1 = er.verdict(_scenario(tmp_path / "a", fixed_in=8, fwd_in=8, kept_fixed_out=1))
    assert r1["x0.1794"]["no_harm"] is True                                # one fewer kept: within the slack
    text, r = er.verdict(_scenario(tmp_path / "c", fixed_in=8, fwd_in=8, kept_fixed_out=2))
    assert r["x0.1794"]["no_harm"] is False                                # two fewer: harm
    assert "fwd0.1794 goes to full runs" in text
    text2, r2 = er.verdict(_scenario(tmp_path / "b", fixed_in=9, fwd_in=8))
    assert "x0.1794 goes to full runs" in text2                            # more failures in place wins


def test_missing_is_reported(tmp_path):
    t = _scenario(tmp_path, 8, 8, skip=("fwd0.1794", "k0", 1))
    text, _ = er.verdict(t)
    assert "MISSING 1 checks" in text and "Incomplete" in text
