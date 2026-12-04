"""experiments/_shared/depth_check.py: the band ReCamMaster sees, the per-case depth numbers, the pre-registered
comparison, and estimate() end to end with a stub depth model (no GPU, no network, no real data).
Run with: pytest tests/experiments"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_depth_check", Path(__file__).resolve().parents[2] / "experiments/_shared/depth_check.py")
dc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dc)


def test_model_band_for_the_archive_frames():
    """1024x768 -> cover-resize x0.8125 to 832x624, crop 72 rows top and bottom: rows ~88.6-679.4, all columns."""
    rows, cols = dc.model_band(1024, 768)
    assert (rows.start, rows.stop) == (88, 680)
    assert (cols.start, cols.stop) == (0, 1024)
    rows, cols = dc.model_band(832, 480)                  # already the model's size: everything
    assert (rows.start, rows.stop, cols.start, cols.stop) == (0, 480, 0, 832)


def test_depth_stats_ignore_rows_outside_the_band_and_bad_values():
    depth = np.full((768, 1024), 10.0)
    depth[:88] = 1000.0                                   # cropped away by the model: must not count
    depth[680:] = 1000.0
    depth[300:310, :] = np.nan                            # invalid pixels: ignored
    depth[400:500, 100:200] = 2.0                         # a near object
    mask = np.zeros((768, 1024), bool)
    mask[400:500, 100:200] = True
    s = dc.depth_stats(depth, mask)
    assert s["depth_median"] == pytest.approx(10.0)
    assert s["depth_p20"] == pytest.approx(10.0)
    assert s["depth_object_median"] == pytest.approx(2.0)
    assert s["object_px"] == 100 * 100


def test_object_depth_needs_enough_pixels_and_masks_are_resized():
    depth = np.full((768, 1024), 5.0)
    tiny = np.zeros((768, 1024), bool)
    tiny[400:403, 400:403] = True                         # 9 px < MIN_OBJECT_PX
    assert np.isnan(dc.depth_stats(depth, tiny)["depth_object_median"])
    half = np.zeros((384, 512), bool)
    half[200:250, 200:250] = True                         # a half-size mask still lands on the object
    assert dc.depth_stats(depth, half)["object_px"] == 100 * 100


def _archive(n=600, seed=0, depth_matters=True):
    rng = np.random.default_rng(seed)
    path = rng.lognormal(2.3, 0.8, n)
    depth = rng.lognormal(2.0, 0.9, n)
    driver = path / depth if depth_matters else path
    rcm_inv = (rng.random(n) < 1 / (1 + (driver / np.median(driver)) ** 2)).astype(float)
    paths = pd.DataFrame({"subset": np.where(np.arange(n) % 2, "static", "dynamic"), "uid": [f"u{i}" for i in range(n)],
                          "path": path, "rcm_inv": rcm_inv, "rcm_vis": 1.0, "gen3c_inv": rng.random(n)})
    depths = pd.DataFrame({"subset": paths["subset"], "uid": paths["uid"], "fx_px": 800.0, "est_focal_px": 800.0,
                           "depth_p20": depth, "depth_median": depth * 1.5, "depth_object_median": depth,
                           "object_px": 500, "seconds": 0.1})
    return paths, depths


def test_compare_says_better_when_failures_follow_path_over_depth(tmp_path):
    paths, depths = _archive(depth_matters=True)
    paths.to_csv(tmp_path / "paths.csv", index=False)
    depths.to_csv(tmp_path / "depth.csv", index=False)
    text, verdict = dc.compare(tmp_path / "paths.csv", tmp_path / "depth.csv", n_boot=300)
    assert verdict["better"] and verdict["gain"] >= dc.BETTER_BY and verdict["ci_low"] > 0
    assert "BETTER: path / depth predicts" in text


def test_compare_says_not_better_when_depth_is_irrelevant(tmp_path):
    paths, depths = _archive(depth_matters=False)
    paths.to_csv(tmp_path / "paths.csv", index=False)
    depths.to_csv(tmp_path / "depth.csv", index=False)
    text, verdict = dc.compare(tmp_path / "paths.csv", tmp_path / "depth.csv", n_boot=300)
    assert not verdict["better"]
    assert "NOT BETTER" in text


def test_bootstrap_is_reproducible():
    rng = np.random.default_rng(1)
    x, y, z = rng.random(200), rng.random(200), rng.random(200)
    assert dc.bootstrap_gain(x, y, z, n_boot=100) == dc.bootstrap_gain(x, y, z, n_boot=100)


def test_estimate_rescales_to_the_given_focal_and_resumes(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    frames, masks = tmp_path / "frames", tmp_path / "masks"
    rows = []
    for i, subset in enumerate(["static", "dynamic", "static"]):
        uid = f"case{i}"
        (frames / subset).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((96, 128, 3), np.uint8)).save(frames / subset / f"{uid}.jpg")
        (masks / subset).mkdir(parents=True, exist_ok=True)
        m = np.zeros((384, 512), np.uint8)
        m[150:250, 200:300] = 255
        Image.fromarray(m).save(masks / subset / f"{uid}.png")
        rows.append({"subset": subset, "uid": uid, "fx": 800.0, "fy": 800.0, "cx": 256, "cy": 192,
                     "width": 512, "height": 384})
    pd.DataFrame(rows).to_csv(tmp_path / "intrinsics.csv", index=False)

    calls = []

    def stub(image):                                      # Depth Pro stand-in: 4 m everywhere, focal 100 px
        calls.append(image.size)
        return np.full((image.height, image.width), 4.0), 100.0

    out = tmp_path / "depth_stats.csv"
    dc.estimate(frames, tmp_path / "intrinsics.csv", out, masks, limit=2, model_fn=stub)
    df = dc.estimate(frames, tmp_path / "intrinsics.csv", out, masks, model_fn=stub)       # resumes: only case2
    assert len(calls) == 3 and len(df) == 3 and df["uid"].is_unique
    # fx 800 at 512 px wide -> 200 px at the 128-px JPEG; depth 4 m at focal 100 -> 8 m at focal 200
    assert df["fx_px"].tolist() == [200.0] * 3
    assert df["depth_median"].tolist() == pytest.approx([8.0] * 3)
    assert (df["object_px"] > dc.MIN_OBJECT_PX).all() and df["depth_object_median"].tolist() == pytest.approx([8.0] * 3)


def test_export_masks_reads_the_archive_format(tmp_path):
    pytest.importorskip("vmem.data.archive")
    from PIL import Image

    archive = tmp_path / "archive"
    for subset, uid, blank in (("static", "a", False), ("dynamic", "b", True)):
        d = archive / subset / uid / "input"
        d.mkdir(parents=True)
        m = np.zeros((3, 48, 64), bool)
        if not blank:
            m[0, 10:20, 10:30] = True
        np.savez(d / "masks.npz", packed=np.packbits(m), shape=np.array(m.shape), names=np.array(["obj"]))
    paths = tmp_path / "paths.csv"
    pd.DataFrame({"subset": ["static", "dynamic", "static"], "uid": ["a", "b", "gone"]}).to_csv(paths, index=False)
    written, missing, empty = dc.export_masks(archive, paths, tmp_path / "out")
    assert written == 2 and missing == ["static/gone"] and empty == ["dynamic/b"]
    png = np.asarray(Image.open(tmp_path / "out" / "masks" / "static" / "a.png")) > 127
    assert png.sum() == 10 * 20
