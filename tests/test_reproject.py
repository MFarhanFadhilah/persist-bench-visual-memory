"""vmem.data.reproject: one camera-to-camera matrix equals the trip through the world; rotation needs no depth;
translation of a plane matches the plane homography; unseen pixels are marked unknown."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data.reproject import c2c, project, warp  # noqa: E402

K = np.array([[554.7, 0, 416.0], [0, 554.7, 240.0], [0, 0, 1]])
RNG = np.random.default_rng(0)


def pose(yaw_deg=0.0, pitch_deg=0.0, centre=(0, 0, 0)):
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = Ry @ Rx, centre
    return P


def texture(h=480, w=832):
    img = cv2.resize(RNG.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), 2)


def test_one_c2c_matrix_equals_the_trip_through_the_world():
    src, tgt = pose(12, -4, (103.0, -7.0, 250.0)), pose(-20, 6, (104.5, -6.2, 247.0))   # far from the origin
    px, py = RNG.uniform(0, 832, 500), RNG.uniform(0, 480, 500)
    rho = RNG.uniform(1 / 300, 1 / 2, 500)
    qx, qy, _ = project(px, py, rho, K, K, c2c(src, tgt))
    X_src = (np.c_[px, py, np.ones(500)] @ np.linalg.inv(K).T) / rho[:, None]          # source camera
    X_w = X_src @ src[:3, :3].T + src[:3, 3]                                           # c2w_source
    w2c = np.linalg.inv(tgt)
    X_t = X_w @ w2c[:3, :3].T + w2c[:3, 3]                                             # w2c_target
    p = X_t @ K.T
    np.testing.assert_allclose(qx, p[:, 0] / p[:, 2], atol=1e-6)
    np.testing.assert_allclose(qy, p[:, 1] / p[:, 2], atol=1e-6)


def test_identity_returns_the_image():
    img = texture()
    out, known = warp(img, np.full((480, 832), 0.1, np.float32), K, K, np.eye(4))
    assert known.all() and np.abs(out.astype(int) - img.astype(int)).max() <= 1


def test_a_pure_turn_is_the_same_homography_at_any_depth():
    img, T = texture(), c2c(pose(0), pose(6, 3))
    H = K @ T[:3, :3] @ np.linalg.inv(K)
    want = cv2.warpPerspective(img, H, (832, 480))
    for rho in (1 / 1000, 1 / 20, 1 / 2):
        out, known = warp(img, np.full((480, 832), rho, np.float32), K, K, T)
        inner = known & (cv2.erode(known.astype(np.uint8), np.ones((5, 5))) > 0)
        assert np.abs(out[inner].astype(int) - want[inner].astype(int)).mean() < 2.0


def test_a_slide_matches_the_plane_homography_and_depends_on_depth():
    img, d = texture(), 8.0
    T = c2c(pose(centre=(0, 0, 0)), pose(centre=(0.6, 0, 0)))                          # slide 0.6 right
    n = np.array([0.0, 0.0, 1.0])
    H = K @ (T[:3, :3] + np.outer(T[:3, 3], n) / d) @ np.linalg.inv(K)                  # plane z = d
    want = cv2.warpPerspective(img, H, (832, 480))
    out, known = warp(img, np.full((480, 832), 1 / d, np.float32), K, K, T)
    inner = known & (cv2.erode(known.astype(np.uint8), np.ones((5, 5))) > 0)
    assert np.abs(out[inner].astype(int) - want[inner].astype(int)).mean() < 2.0
    assert not known[:, -30:].any() and known[:, :700].all()   # the slide reveals the right edge: unknown
    far, _ = warp(img, np.full((480, 832), 1 / 800, np.float32), K, K, T)               # far: under half a pixel
    H_far = K @ (T[:3, :3] + np.outer(T[:3, 3], n) / 800) @ np.linalg.inv(K)
    want_far = cv2.warpPerspective(img, H_far, (832, 480))
    assert np.abs(far[:, 100:700].astype(int) - want_far[:, 100:700].astype(int)).mean() < 2.0


def test_what_the_source_never_saw_is_unknown():
    img = texture()
    rho = np.full((480, 832), 1 / 50, np.float32)
    rho[:, 380:452] = 1 / 3                                                            # a near post
    out, known = warp(img, rho, K, K, c2c(pose(), pose(centre=(0.5, 0, 0))))
    assert 0.0 < (~known[:, 200:700]).mean() < 0.3                                     # a gap opens beside it
    _, behind = warp(img, np.full((480, 832), 1.0, np.float32), K, K, c2c(pose(), pose(centre=(0, 0, 2.0))))
    assert not behind.any()                                                            # everything is behind


def test_a_near_object_occludes_what_is_behind_it():
    img = texture()
    img[:, 380:452] = (230, 20, 20)                                                    # a red post ...
    rho = np.full((480, 832), 1 / 50, np.float32)
    rho[:, 380:452] = 1 / 3                                                            # ... 3 units away
    out, known = warp(img, rho, K, K, c2c(pose(), pose(centre=(0.5, 0, 0))))
    shift = K[0, 0] * 0.5 / 3                                                          # ~92 px left
    cols = slice(int(380 - shift) + 6, int(452 - shift) - 6)
    assert known[:, cols].all()
    post = (out[:, cols, 0] > 200) & (out[:, cols, 1] < 60)
    assert post.mean() > 0.95                                                          # the post, not the background
