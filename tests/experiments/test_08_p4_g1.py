"""experiments/08_scaling_ablations/scripts/p4/scripts/g1_track.py: the G1 rules on synthetic rays (no clip, no SAM2)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "hans_e1_p4_g1_track", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p4/scripts" / "g1_track.py")
g1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = g1
_spec.loader.exec_module(g1)


def _rays(deg_by_frame):
    return {f: np.array([math.sin(math.radians(d)), 0.0, math.cos(math.radians(d))]) for f, d in deg_by_frame.items()}


def test_shift_needs_three_counting_frames_in_the_window():
    a = _rays({16: 0, 20: 1, 24: 1})
    b = _rays({16: 0, 20: 0, 24: 0})
    s, n = g1.mean_shift(a, b, g1.FRAMES_PRIMARY)
    assert math.isnan(s) and n == 2                              # frame 16 is outside 20-80
    a[28], b[28] = _rays({28: 2})[28], _rays({28: 0})[28]
    s, n = g1.mean_shift(a, b, g1.FRAMES_PRIMARY)
    assert n == 3 and abs(s - (1 + 1 + 2) / 3) < 1e-9


def test_reading_thresholds():
    assert g1.reading(0.3) == "supports H1 (fixed implied depth)"
    assert g1.reading(0.1) == "supports correct geometry"
    assert g1.reading(0.2) == "inconclusive"
    assert g1.reading(float("nan")) == "not computable"


def test_ratio_is_not_computable_when_a_shift_is():
    meta = {}
    rays = {f"E3O/{c}/{u}/0": _rays({20: 0, 24: 0, 28: 0}) for u in (g1.DAM, g1.MID_TREE)
            for c in ("off0", *g1.SIDEWAYS, *g1.FORWARD)}
    out = g1.g1_statistics(rays, meta, set())
    assert out["primary"]["side1"]["reading"] == "not computable"          # no near-tree clips at all


def test_touches_edge_and_frame_format():
    m = np.zeros((10, 10), bool)
    m[3:6, 3:6] = True
    assert not g1.touches_edge(m)
    m[0, 4] = True
    assert g1.touches_edge(m)
    assert g1.fmt_frames([0, 4, 8, 20, 40, 44]) == "0-8, 20, 40-44" and g1.fmt_frames([]) == "none"
