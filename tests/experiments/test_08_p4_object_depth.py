"""experiments/08_scaling_ablations/scripts/p4/scripts/object_depth.py: triangulation on synthetic cameras."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "hans_e1_p4_object_depth", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p4/scripts" / "object_depth.py")
od = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(od)

K = np.array([[500.0, 0, 512], [0, 500.0, 384], [0, 0, 1]])


def poses(centres):
    p = np.repeat(np.eye(4)[None], len(centres), 0)
    p[:, :3, 3] = centres
    return p


def uv_of(X, c2w):
    x = np.linalg.inv(c2w) @ np.append(X, 1.0)
    h = K @ (x[:3] / x[2])
    return h[:2]


def test_known_point_is_recovered_from_noise_free_rays():
    X = np.array([1.0, -0.5, 12.0])
    c2w = poses([[0.3 * k, 0.05 * k, 0.1 * k] for k in range(10)])
    uv = np.array([uv_of(X, p) for p in c2w])
    s = od.depth_stats(c2w, uv, K, c0=np.zeros(3))
    assert s["status"] == "triangulated" and s["in_front"]
    assert abs(s["depth0"] - np.linalg.norm(X)) < 1e-6
    assert s["reproj_err_deg"] < 1e-6 and s["n_frames_used"] == 10
    assert s["max_ray_angle_deg"] > 5 * s["ray_noise_deg"]
    assert abs(s["ray_noise_deg"] - np.degrees(np.arctan(2 / 500))) < 1e-12


def test_parallel_rays_are_unconstrained():
    c2w = poses([[0.0, 0.0, 0.5 * k] for k in range(8)])        # moving along the ray: no parallax at all
    uv = np.tile([512.0, 384.0], (8, 1))
    s = od.depth_stats(c2w, uv, K, c0=np.zeros(3))
    assert s["status"] == "unconstrained" and np.isnan(s["depth0"]) and not s["in_front"]
    assert s["cond_A"] > od.SINGULAR_COND


def test_point_behind_the_cameras_is_not_in_front():
    X = np.array([0.5, 0.0, -10.0])                              # behind cameras that look along +z
    c2w = poses([[0.4 * k, 0.0, 0.0] for k in range(8)])
    uv = np.array([uv_of(X, p) for p in c2w])                    # same pixel line as the mirrored point
    s = od.depth_stats(c2w, uv, K, c0=np.zeros(3))
    assert s["status"] == "triangulated" and not s["in_front"]


def test_single_frame_is_unconstrained():
    s = od.depth_stats(poses([[0.0, 0.0, 0.0]]), np.array([[512.0, 384.0]]), K, c0=np.zeros(3))
    assert s["status"] == "unconstrained" and s["n_frames_used"] == 1
