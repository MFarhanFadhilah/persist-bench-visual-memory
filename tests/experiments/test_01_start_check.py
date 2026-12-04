"""experiments/01_case_selection/scripts/start_check.py: start pose, frame-0 overlap in the model's band, the logistic fit, and the
registered verdict on synthetic archives (no real data)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_start_check", Path(__file__).resolve().parents[2] / "experiments/01_case_selection/scripts/start_check.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def _yaw(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    m[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return m


def test_start_pose_is_relative_to_the_input():
    inp = _yaw(20.0)
    inp[:3, 3] = [5, 0, 1]
    ref = _yaw(28.0)
    ref[:3, 3] = [5, 0, 1]
    turn, shift = sc.start_pose(inp, ref)
    assert turn == pytest.approx(8.0) and shift == pytest.approx(0.0, abs=1e-9)


def test_start_overlap_counts_only_the_band():
    a = np.zeros((768, 1024), bool)
    b = np.zeros((768, 1024), bool)
    a[300:400, 100:200] = True
    b[300:400, 150:250] = True                              # half-shifted: IoU 1/3
    b[:50, :] = True                                        # outside the band: ignored
    iou, ap, bp = sc.start_overlap(a, b)
    assert iou == pytest.approx(1 / 3) and ap == bp == 100 * 100
    a2 = np.zeros_like(a)
    a2[:60, :] = True                                       # input object only above the band
    assert math.isnan(sc.start_overlap(a2, b)[0])


def test_logit_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(5000), rng.normal(size=5000)])
    y = (rng.random(5000) < 1 / (1 + np.exp(-(0.5 + 1.5 * x[:, 1])))).astype(float)
    b, se = sc.logit_fit(x, y)
    assert b == pytest.approx([0.5, 1.5], abs=0.12) and (se > 0).all()


def _archive(tmp_path, rcm_cares, gen_cares, n=1200, seed=0):
    rng = np.random.default_rng(seed)
    path = rng.lognormal(2.3, 0.7, n)
    overlap = rng.uniform(0, 1, n)

    def outcome(cares):
        z = 1.0 - 1.0 * (np.log(path) - 2.3) + (3.0 * (overlap - 0.5) if cares else 0)
        return (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)

    subset = np.where(np.arange(n) % 2, "static", "dynamic")
    uid = [f"u{i}" for i in range(n)]
    pd.DataFrame({"subset": subset, "uid": uid, "path": path, "net_forward": rng.normal(size=n),
                  "rcm_inv": outcome(rcm_cares), "gen3c_inv": outcome(gen_cares)}).to_csv(tmp_path / "p.csv",
                                                                                      index=False)
    pd.DataFrame({"subset": subset, "uid": uid, "start_turn_deg": 10 * (1 - overlap), "start_shift": 0.0,
                  "start_overlap": overlap}).to_csv(tmp_path / "s.csv", index=False)
    return tmp_path / "p.csv", tmp_path / "s.csv"


@pytest.mark.parametrize("rcm, gen, verdict", [(True, False, "CONFIRMED"), (True, True, "GENERAL"),
                                               (False, False, "NOT SUPPORTED")])
def test_verdicts(tmp_path, rcm, gen, verdict):
    text, r = sc.compare(*_archive(tmp_path, rcm, gen), n_boot=200)
    assert r["verdict"].startswith(verdict), text
    assert "Success by start overlap" in text


def test_measure_reads_the_archive_format(tmp_path):
    pytest.importorskip("vmem.data.archive")
    archive = tmp_path / "archive"
    for uid, turn in (("a", 6.0), ("b", 0.0)):
        for view, deg, cols in (("input", 0.0, slice(100, 200)), ("reference", turn, slice(150, 250))):
            d = archive / "static" / uid / view
            d.mkdir(parents=True)
            np.save(d / "camera_params.npy", {"cam_poses": np.stack([_yaw(deg)] * 3), "cam_intrinsic": np.eye(3)})
            m = np.zeros((3, 768, 1024), bool)
            m[0, 300:400, cols] = True
            np.savez(d / "masks.npz", packed=np.packbits(m), shape=np.array(m.shape), names=np.array(["obj"]))
    paths = tmp_path / "paths.csv"
    pd.DataFrame({"subset": ["static"] * 3, "uid": ["a", "b", "gone"]}).to_csv(paths, index=False)
    df, missing = sc.measure(archive, paths, tmp_path / "starts.csv")
    assert missing == ["static/gone"] and len(df) == 2
    assert df.set_index("uid").loc["a", "start_turn_deg"] == pytest.approx(6.0)
    assert df["start_overlap"].tolist() == pytest.approx([1 / 3, 1 / 3], abs=1e-4)
