"""experiments/01_case_selection/scripts/start_fix.py: the rotation homography lands a point where the requested camera sees it, and both
variants write a consistent case folder (cameras, frames, masks)."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_start_fix", Path(__file__).resolve().parents[2] / "experiments/01_case_selection/scripts/start_fix.py")
sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sf)

K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])


def _yaw_pitch(yaw, pitch):
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return ry @ rx


def _project(k, c2w, x):
    xc = np.linalg.inv(c2w) @ np.append(x, 1.0)
    p = k @ xc[:3]
    return p[:2] / p[2]


def test_warp_moves_a_point_to_where_the_requested_camera_sees_it():
    pytest.importorskip("cv2")
    inp = np.eye(4)
    tgt = np.eye(4)
    tgt[:3, :3] = _yaw_pitch(6.0, -3.0)
    x = np.array([0.3, -0.2, 4.0])                         # a world point both cameras see
    u_in = _project(K, inp, x)
    u_tg = _project(K, tgt, x)
    img = np.zeros((240, 320), np.uint8)
    img[int(round(u_in[1])) - 2:int(round(u_in[1])) + 3, int(round(u_in[0])) - 2:int(round(u_in[0])) + 3] = 255
    r, angle, shift = sf.start_rotation(inp[None], tgt[None])
    out = sf.warp(img, sf.homography(K, r))
    ys, xs = np.nonzero(out > 127)
    assert abs(xs.mean() - u_tg[0]) < 1.0 and abs(ys.mean() - u_tg[1]) < 1.0
    assert angle == pytest.approx(math.degrees(math.acos((np.trace(tgt[:3, :3]) - 1) / 2))) and shift == 0


def _case(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("imageio")
    from vmem.data.prepare import write_video

    d = tmp_path / "case"
    d.mkdir()
    rng = np.random.default_rng(0)
    frames = (rng.random((5, 240, 320, 3)) * 255).astype(np.uint8)
    write_video(d / "source.mp4", frames, 16)
    (d / "reference.mp4").write_bytes(b"ref")
    masks = np.zeros((5, 240, 320), bool)
    masks[:, 100:140, 140:180] = True
    np.savez_compressed(d / "source_mask.npz", masks=masks)
    np.savez_compressed(d / "reference_mask.npz", masks=masks)
    inp = np.tile(np.eye(4), (5, 1, 1))
    inp[:, :3, 3] = np.linspace(0, 1, 5)[:, None] * [1.0, 0, 0]
    tgt = inp.copy()
    tgt[:, :3, :3] = _yaw_pitch(8.0, 0.0)
    np.save(d / "input_c2w.npy", inp)
    np.save(d / "target_c2w.npy", tgt)
    (d / "case.json").write_text(json.dumps({"hidden_frames": "3-4", "intrinsic": K.tolist()}))
    return d, inp, tgt, masks


def test_rotate_variant_makes_the_requested_start_the_identity(tmp_path):
    d, inp, tgt, masks = _case(tmp_path)
    rec = sf.fix_case(d, tmp_path / "rot", "rotate")
    new_inp = np.load(tmp_path / "rot" / "input_c2w.npy")
    rel0 = np.linalg.inv(new_inp[0]) @ tgt[0]
    assert np.allclose(rel0, np.eye(4), atol=1e-9)        # the requested path now starts with no turn
    assert np.allclose(new_inp[:, :3, 3], inp[:, :3, 3])   # camera centres unchanged
    m = np.load(tmp_path / "rot" / "source_mask.npz")["masks"]
    assert m.shape == masks.shape and (m != masks).any(axis=(1, 2)).all()   # every frame's mask moved
    assert rec["start_turn_deg"] == pytest.approx(8.0) and 0 < rec["border_share"] < 0.2
    info = json.loads((tmp_path / "rot" / "case.json").read_text())
    assert info["hidden_frames"] == "3-4" and info["start_fix"]["variant"] == "rotate"
    assert (tmp_path / "rot" / "reference.mp4").read_bytes() == b"ref"


def test_frame0_variant_touches_only_frame_0(tmp_path):
    d, inp, tgt, masks = _case(tmp_path)
    sf.fix_case(d, tmp_path / "f0", "frame0")
    assert np.allclose(np.load(tmp_path / "f0" / "input_c2w.npy"), inp)
    m = np.load(tmp_path / "f0" / "source_mask.npz")["masks"]
    assert (m[0] != masks[0]).any() and (m[1:] == masks[1:]).all()


def test_rejects_intrinsics_that_do_not_fit_the_video(tmp_path):
    d, *_ = _case(tmp_path)
    info = json.loads((d / "case.json").read_text())
    info["intrinsic"] = (K * [[4], [4], [1]]).tolist()     # principal point for a 4x larger image
    (d / "case.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="principal point"):
        sf.fix_case(d, tmp_path / "bad", "rotate")
