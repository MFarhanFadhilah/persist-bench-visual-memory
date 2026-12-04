"""experiments/_shared/e2_diag.py: the camera and placement calls, the visible-frame drift, and the picture's pieces."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_e2_diag", Path(__file__).resolve().parents[2] / "experiments/_shared/e2_diag.py")
dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dg)


def _cam(verdict="TARGET", target=-30.0, inp=0.0, err=2.0):
    return {"camera_verdict": verdict, "target_final_yaw": target, "input_final_yaw": inp,
            "reference_err_max": err, "source_err_max": err / 2}


def test_camera_call():
    assert dg.camera_call(_cam()) == "follows"
    assert dg.camera_call(_cam("INPUT")) == "input"
    assert dg.camera_call(_cam(err=15.0)) == "unclear"          # error >= half of the 30-degree gap
    assert dg.camera_call(_cam(target=0.0)) == "unclear"        # no gap: nothing to tell apart


def test_placement():
    assert dg.placement({"present_hidden": 1.0, "iou_hidden": 0.3, "iou_visible": 0.5}) == "kept"
    assert dg.placement({"present_hidden": 1.0, "iou_hidden": 0.02, "iou_visible": 0.4}) == "lost after view"
    assert dg.placement({"present_hidden": 1.0, "iou_hidden": 0.0, "iou_visible": 0.03}) == "never placed"
    assert dg.placement({"present_hidden": 0.0, "iou_hidden": None, "iou_visible": None}) == "never placed"


def _write_clip(checks, setting, uid, seed, direction, yaw, summary):
    name = dg.e2_read.check_name(setting, uid, seed)
    frames = list(range(0, 81, 4))
    pd.DataFrame({"video_frame": frames, "direction_deg": direction}).to_csv(checks / f"{name}.csv", index=False)
    (checks / f"{name}.json").write_text(json.dumps(summary))
    pd.DataFrame({"generated_est_yaw": yaw, "reference_true_yaw": -30.0, "source_true_yaw": 0.0,
                  "reference_est_yaw": -29.0, "source_est_yaw": 0.5},
                 index=pd.Index(range(81), name="frame")).to_csv(checks / f"{dg.camera_name(setting, uid, seed)}.csv")


def test_drift_and_table(tmp_path):
    uid = dg.e2_read.KEPT
    yaw = np.linspace(0, -30, 81)                               # camera turns left 30 deg
    still = 0 + (0 - yaw[::4])                                  # a still object moves right by the same angle
    moving = still.copy()
    moving[10:] += 12.0                                         # ... this one also slides 12 deg by itself
    s = {"present_hidden": 1.0, "iou_hidden": 0.3, "iou_visible": 0.5, "first_latent_off_position": None}
    _write_clip(tmp_path, "x1.0", uid, 0, still, yaw, s)
    _write_clip(tmp_path, "x1.0", uid, 1, moving, yaw, s)
    hidden = {u: "64-80" for u in dg.e2_read.CLIPS}
    t = dg.table(tmp_path, hidden, settings=("x1.0",))
    assert len(t) == 2 and (t["camera"] == "follows").all() and (t["placement"] == "kept").all()
    assert t.loc[t.seed == 0, "drift_visible_deg"].item() == pytest.approx(0.0, abs=1e-6)
    assert t.loc[t.seed == 1, "drift_visible_deg"].item() == pytest.approx(12.0)
    assert dg.counts(t).loc[("x1.0", uid), "kept / camera follows"] == 2


def test_overlays_and_grid():
    f = np.zeros((8, 10, 3), np.uint8)
    m = np.zeros((8, 10), bool)
    m[2:6, 2:7] = True
    tinted = dg._tint(f, m, (0, 200, 0), alpha=0.5)
    assert tinted[3, 3, 1] == 100 and tinted[0, 0].sum() == 0
    edge = dg._outline(f, m, (255, 0, 0), width=1)
    assert edge[2, 2, 0] == 255 and edge[3, 4, 0] == 0          # border drawn, inside left alone
    g = dg.grid([[f, f], [f, f]], gap=2)
    assert g.shape == (18, 22, 3)


def test_unpack_masks_reads_towers_format(tmp_path):
    masks = np.zeros((3, 4, 5), bool)
    masks[1, 1:3, 1:4] = True
    np.savez_compressed(tmp_path / "t_masks.npz", masks=np.packbits(masks, axis=None), shape=np.array(masks.shape),
                        video_frames=np.array([0, 4, 8]))
    m, frames = dg.unpack_masks(tmp_path / "t_masks.npz")
    assert (m == masks).all() and frames == [0, 4, 8]
