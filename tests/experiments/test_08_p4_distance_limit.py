"""experiments/08_scaling_ablations/scripts/p4/scripts/case_geometry.py: parallax P and misplacement M(D) on synthetic cameras."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "hans_e1_p4_case_geometry", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p4/scripts" / "case_geometry.py")
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)

N, H, W, F = 81, 100, 200, 100.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
HIDDEN = np.arange(40, N)
VWTFM = "Film_Animation_vwTFMeeFads_0000017_obj_0003"


def pose(c, R=None):
    p = np.eye(4)
    p[:3, :3], p[:3, 3] = (np.eye(3) if R is None else R), c
    return p


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def blob(u, v, half=2):
    """A (2*half+1)^2 square centred on integer pixel (u, v): its centroid is exactly (u, v)."""
    m = np.zeros((H, W), bool)
    m[v - half:v + half + 1, u - half:u + half + 1] = True
    return m


def project(X, c2w):
    x = np.linalg.inv(c2w) @ np.append(X, 1.0)
    uv = K @ (x[:3] / x[2])
    return uv[0], uv[1]


def sideways_case(Z=10.0, step=-0.1, centres=None):
    """Input fixed at the origin; requested camera translates along x (no rotation); point at (0, 0, Z).
    step -0.1 at F=100, Z=10 moves the point exactly one pixel per frame, so every centroid is exact."""
    X = np.array([0.0, 0.0, Z])
    inp = np.stack([pose(np.zeros(3)) for _ in range(N)])
    cs = centres if centres is not None else [np.array([step * k, 0.0, 0.0]) for k in range(N)]
    ref = np.stack([pose(c) for c in cs])
    masks = []
    for p in ref:
        u, v = project(X, p)
        masks.append(blob(int(round(u)), int(round(v))))
    return inp, ref, np.stack(masks)


def test_zero_translation_gives_m_equal_p():
    inp = np.stack([pose(np.zeros(3)) for _ in range(N)])
    ref = np.stack([pose(np.zeros(3), rot_y(0.3 * k)) for k in range(N)])
    masks = np.stack([blob(100 + (k % 7), 50) for k in range(N)])
    g = cg.geometry(inp, ref, masks, K, HIDDEN)
    assert g["P_deg"] > 1
    for D in cg.DEPTHS:
        assert g[f"M_{D:g}_deg"] == pytest.approx(g["P_deg"], abs=1e-9)


def test_point_at_its_depth_is_not_misplaced_and_m_grows_away_from_it():
    inp, ref, masks = sideways_case(Z=10.0)
    g = cg.geometry(inp, ref, masks, K, HIDDEN, depths=(2, 5, 8, 10, 12, 20, 50))
    assert g["M_10_deg"] == pytest.approx(0.0, abs=1e-6)
    assert g["M_2_deg"] > g["M_5_deg"] > g["M_8_deg"] > g["M_10_deg"]
    assert g["M_10_deg"] < g["M_12_deg"] < g["M_20_deg"] < g["M_50_deg"]
    assert g["P_deg"] > 5                       # a real parallax, so the test is not degenerate
    assert g["dir_dominant"] == "sideways" and not g["looping"]


def test_very_large_depth_converges_to_p():
    inp, ref, masks = sideways_case(Z=10.0)
    g = cg.geometry(inp, ref, masks, K, HIDDEN, depths=(1e4,))
    assert abs(g["M_10000_deg"] - g["P_deg"]) < 0.1


def test_zero_net_displacement_is_flagged_without_loopiness():
    cs = [np.array([-0.1 * min(k, N - 1 - k), 0.0, 0.0]) for k in range(N)]    # out and back
    inp, ref, masks = sideways_case(centres=cs)
    g = cg.geometry(inp, ref, masks, K, HIDDEN)
    assert g["net_disp"] < 1e-6 and g["path"] > 1
    assert np.isnan(g["loopiness"]) and g["looping"]


def test_empty_frame0_mask_is_flagged_and_has_no_p_or_m():
    inp, ref, masks = sideways_case()
    masks[0] = False
    g = cg.geometry(inp, ref, masks, K, HIDDEN)
    assert g["frame0_flag"] == "empty" and g["n_empty_ref"] == 1
    assert np.isnan(g["P_deg"]) and all(np.isnan(g[f"M_{D:g}_deg"]) for D in cg.DEPTHS)


def test_point_at_the_camera_is_skipped_and_counted():
    inp, ref, masks = sideways_case(Z=10.0)
    k = 60
    ref[k] = pose(np.array([0.0, 0.0, 10.0]))    # camera sits on C_0 + 10 r_0
    masks[k] = blob(150, 50)                      # any usable mask
    g = cg.geometry(inp, ref, masks, K, HIDDEN, depths=(10, 20))
    assert g["n_undefined_M"] == 1
    assert np.isfinite(g["M_10_deg"]) and np.isfinite(g["M_20_deg"])


def test_border_and_tiny_masks_leave_p_and_m_but_are_counted():
    inp, ref, masks = sideways_case(Z=10.0)
    clean = cg.geometry(inp, ref, masks, K, HIDDEN[~np.isin(HIDDEN, [50, 60, 70, 80])])
    masks[50] = False
    masks[50][:, :3] = True                       # touches the left border
    masks[60] = blob(120, 50, half=1)             # 9 px of 20,000 < 0.1%
    masks[70] = False
    masks[70][0, 100:110] = True                  # touches the top border
    masks[80] = blob(150, 50, half=0)
    g = cg.geometry(inp, ref, masks, K, HIDDEN)
    assert g["n_border"] == 4 and g["n_empty_ref"] == 0
    assert g["P_deg"] == pytest.approx(clean["P_deg"]) and g["M_10_deg"] == pytest.approx(clean["M_10_deg"])
    assert np.isfinite(g["offcentre_hidden_deg"])  # those frames still count for the off-centre angle


@pytest.mark.skipif(not (os.environ.get("ARCHIVE") and os.environ.get("E3M_RESULTS")),
                    reason="needs $ARCHIVE and $E3M_RESULTS (the rebuilt visibility)")
def test_vwtfm_reproduces_e3t():
    vis = Path(os.environ["E3M_RESULTS"]) / "p4" / "visibility"
    g = cg.case_row(os.environ["ARCHIVE"], vis, "static", VWTFM, depths=(*cg.DEPTHS, 1e4))
    assert g["vis_source"] == "official"
    assert g["path"] == pytest.approx(23.25, abs=0.01)
    assert g["P_deg"] == pytest.approx(0.88, abs=0.05)
    assert g["M_5_deg"] == pytest.approx(114, abs=1.0)
    assert g["M_100_deg"] == pytest.approx(6, abs=0.5)
    assert abs(g["M_10000_deg"] - g["P_deg"]) < 0.1


def test_incl_border_equals_primary_when_no_frame_touches_the_border():
    inp, ref, masks = sideways_case(Z=10.0)
    g = cg.geometry(inp, ref, masks, K, HIDDEN)
    assert g["n_border"] == 0 and g["n_hidden_used"] == len(HIDDEN)
    assert g["P_deg_incl_border"] == g["P_deg"]
    for D in cg.DEPTHS:
        assert g[f"M_{D:g}_deg_incl_border"] == g[f"M_{D:g}_deg"]
    assert g["frame0_area_frac"] == pytest.approx(25 / (H * W))


def test_incl_border_keeps_a_clipped_frame0():
    inp, ref, masks = sideways_case(Z=10.0)
    masks[0][:, :3] = True                        # frame 0 now touches the border
    g = cg.geometry(inp, ref, masks, K, HIDDEN)
    assert g["frame0_flag"] == "border" and np.isnan(g["P_deg"]) and g["n_hidden_used"] == 0
    assert np.isfinite(g["P_deg_incl_border"]) and np.isfinite(g["M_15_deg_incl_border"])
