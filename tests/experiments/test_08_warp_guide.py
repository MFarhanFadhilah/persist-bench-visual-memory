"""experiments/08_scaling_ablations/scripts/warp_guide.py on a synthetic textured plane seen by known cameras: lifting and projecting agree,
the depth scale is recovered from the input's own motion, and the fused cloud lands where the requested camera sees
the scene, including an object the input stops seeing."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_warp_guide", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/warp_guide.py")
wg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wg)

H, W = 96, 128
K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]])
PLANE_Z = 5.0


def _cam(x=0.0, yaw=0.0):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    m = np.eye(4)
    m[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    m[0, 3] = x
    return m


def _texture(xw, yw):
    rgb = np.stack([128 + 100 * np.sin(3 * xw), 128 + 100 * np.sin(4 * yw + 1), 128 + 80 * np.cos(2 * xw + 3 * yw)], -1)
    obj = (np.abs(xw - 1.2) < 0.35) & (np.abs(yw) < 0.35)          # an object off to the right
    rgb[obj] = [230, 20, 20]
    return np.clip(rgb, 0, 255).astype(np.uint8), obj


def _view(c2w):
    """Ray-cast the plane z = PLANE_Z: image, depth (camera z), object mask."""
    ys, xs = np.mgrid[0:H, 0:W]
    pix = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs, float)], -1) @ np.linalg.inv(K).T
    dirs = pix @ c2w[:3, :3].T
    t = (PLANE_Z - c2w[2, 3]) / dirs[..., 2]
    pts = c2w[:3, 3] + dirs * t[..., None]
    img, obj = _texture(pts[..., 0], pts[..., 1])
    depth = t * pix[..., 2]                                          # camera-z depth (pix z = 1)
    return img, depth, obj


def test_lift_then_project_returns_the_pixels():
    c2w = _cam(0.3, 4.0)
    _, depth, _ = _view(c2w)
    pts, rc = wg.lift(depth, K, c2w, stride=7)
    uv, z = wg.project(pts, K, c2w)
    assert np.allclose(uv, rc[:, ::-1] + 0.5, atol=1e-6) and (z > 0).all()


def test_depth_scale_is_recovered_from_the_input_motion():
    cams = np.stack([_cam(0.02 * t) for t in range(30)])
    views = [_view(c) for c in cams]
    frames = np.stack([v[0] for v in views])
    s, fit = wg.fit_depth_scale(frames, views[0][1] / 2.0, K, cams)   # depth given at half its true size
    assert s == pytest.approx(2.0, rel=0.12) and not fit["at_edge"] and fit["sharpness"] > 1.5


def test_render_matches_the_requested_view():
    cams = [_cam(0.0), _cam(0.5), _cam(1.0)]
    pts, cols, labs = [], [], []
    for c in cams:
        img, depth, obj = _view(c)
        p, rc = wg.lift(depth, K, c, 1)
        pts.append(p)
        cols.append(img[rc[:, 0], rc[:, 1]])
        labs.append(obj[rc[:, 0], rc[:, 1]])
    target = _cam(0.6, 6.0)
    img, cov, lab = wg.render(np.concatenate(pts), np.concatenate(cols), np.concatenate(labs), K, target, H, W)
    want, _, want_obj = _view(target)
    err = np.abs(img.astype(int) - want.astype(int))[cov].mean()
    assert cov.mean() > 0.8 and err < 12                             # the turn shows some unseen area
    assert (lab & want_obj).sum() / max((lab | want_obj).sum(), 1) > 0.8


def test_fill_holes_takes_the_nearest_colour():
    img = np.zeros((4, 4, 3), np.uint8)
    img[0, 0] = [10, 20, 30]
    cov = np.zeros((4, 4), bool)
    cov[0, 0] = True
    assert (wg.fill_holes(img, cov) == [10, 20, 30]).all()


def test_build_and_check_end_to_end(tmp_path):
    pytest.importorskip("imageio")
    pytest.importorskip("scipy")
    from vmem.data.prepare import write_video

    n = 81
    inp = np.stack([_cam(0.012 * t) for t in range(n)])                 # input pans right slowly
    tgt = np.stack([_cam(0.012 * t, 6.0 if t > 40 else 6.0 * t / 40) for t in range(n)])
    views = [_view(c) for c in inp]
    frames = np.stack([v[0] for v in views])
    d = tmp_path / "case"
    d.mkdir()
    write_video(d / "source.mp4", frames, 16)
    np.savez_compressed(d / "source_mask.npz", masks=np.stack([v[2] for v in views]))
    np.savez_compressed(d / "reference_mask.npz", masks=np.stack([_view(c)[2] for c in tgt]))
    np.save(d / "input_c2w.npy", inp)
    np.save(d / "target_c2w.npy", tgt)
    (d / "case.json").write_text(json.dumps({"intrinsic": K.tolist(), "hidden_frames": "60-80"}))
    depth = {i: v[1] for i, v in enumerate(views)}
    calls = []

    def depth_fn(frame, fx):
        i = int(np.argmin([np.abs(frame.astype(int) - f.astype(int)).mean() for f in frames]))
        calls.append(i)
        return depth[i]

    rec = wg.build(d, tmp_path / "warp", depth_fn)
    assert calls == list(range(0, n, 4)) and rec["depth_scale"] == pytest.approx(1.0, rel=0.15)
    for f in ("warp.mp4", "warp_mask.npz", "warp_object.npz", "warp.json"):
        assert (tmp_path / "warp" / f).exists()
    res = wg.check(d, tmp_path / "warp", height=H, width=W)
    assert res["iou_frame0"] > 0.6 and res["coverage_crop"] > 0.8
