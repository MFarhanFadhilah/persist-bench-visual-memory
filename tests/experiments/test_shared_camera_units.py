"""experiments/_shared/camera_units.py: the scaled copy equals main's camera_translation_scale, through the branch's
own camera code; the path report and the table copy (no GPU, no network, no real data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_camera_units", Path(__file__).resolve().parents[2] / "experiments/_shared/camera_units.py")
cu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cu)


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _poses(n, rng):
    out = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        out[i, :3, :3] = _rot_y(rng.uniform(-40, 40)) @ _rot_y(0)
        out[i, :3, 3] = rng.normal(size=3) * 5
    return out


def test_scaling_matches_mains_relative_translation_scale():
    """main: rel = inv(ref0) @ target; rel[:, :3, 3] *= s. Here: scale the centres, then the same relative pose."""
    rng = np.random.default_rng(0)
    target, ref = _poses(81, rng), _poses(81, rng)
    s = 0.1794
    mains = np.linalg.inv(ref[0]) @ target
    mains[:, :3, 3] *= s
    ours = np.linalg.inv(ref[0]) @ cu.scale_translations(target, ref, s)
    np.testing.assert_allclose(ours, mains, atol=1e-10)
    np.testing.assert_allclose(cu.scale_translations(target, ref, s)[:, :3, :3], target[:, :3, :3])   # no turn
    np.testing.assert_allclose(cu.scale_translations(target, ref, 1.0), target)
    with pytest.raises(ValueError):
        cu.scale_translations(target, ref, 0.0)


def test_the_branchs_camera_embedding_sees_exactly_the_scaled_translation():
    """Through vmem.data.inputs (the code the runs use): rotation columns unchanged, translation column x scale."""
    torch = pytest.importorskip("torch")
    from vmem.data.inputs import _relative_embedding

    rng = np.random.default_rng(1)
    target, ref = _poses(21, rng), _poses(21, rng)
    base = _relative_embedding(list(target), ref).reshape(21, 3, 4)
    scaled = _relative_embedding(list(cu.scale_translations(target, ref, 0.25)), ref).reshape(21, 3, 4)
    torch.testing.assert_close(scaled[:, :, :3], base[:, :, :3])
    torch.testing.assert_close(scaled[:, :, 3], 0.25 * base[:, :, 3])


def test_path_table_reads_a_sideways_slide():
    poses = np.tile(np.eye(4), (81, 1, 1))
    poses[:, 0, 3] = np.arange(81) * 0.1                 # 0.1 to the right per video frame
    t = cu.path_table(poses, None)
    assert len(t) == 21
    assert t["sideways_x"].iloc[5] == pytest.approx(2.0)
    assert t["distance_so_far"].iloc[-1] == pytest.approx(8.0)
    assert t["yaw_deg"].abs().max() == pytest.approx(0.0)
    with pytest.raises(ValueError, match="embedding"):
        cu.path_table(np.zeros((21, 12)), None)


def test_build_table_points_the_camera_column_at_scaled_copies(tmp_path):
    rng = np.random.default_rng(2)
    data = tmp_path / "data"
    case = data / "static" / "uid1"
    case.mkdir(parents=True)
    target, ref = _poses(81, rng), _poses(81, rng)
    np.save(case / "target_c2w.npy", target)
    np.save(case / "input_c2w.npy", ref)
    table = tmp_path / "cases.csv"
    pd.DataFrame([{"uid": "uid1", "camera": "static/uid1/target_c2w.npy",
                   "camera_reference": "static/uid1/input_c2w.npy", "prompt": "a dam"}]).to_csv(table, index=False)
    out_table = tmp_path / "units.csv"
    cu.build_table(table, data, 0.5, tmp_path / "units", out_table)
    row = pd.read_csv(out_table, dtype=str, keep_default_na=False).iloc[0]
    assert Path(row["camera"]).is_absolute() and row["camera"].endswith("units/uid1/target_c2w.npy")
    assert row["camera_reference"] == "static/uid1/input_c2w.npy" and row["prompt"] == "a dam"   # rest unchanged
    np.testing.assert_allclose(np.load(row["camera"]), cu.scale_translations(target, ref, 0.5))


def test_build_table_can_scale_only_some_cases(tmp_path):
    rng = np.random.default_rng(3)
    data = tmp_path / "data"
    rows = []
    for uid in ("kept", "lost"):
        case = data / "static" / uid
        case.mkdir(parents=True)
        np.save(case / "target_c2w.npy", _poses(81, rng))
        np.save(case / "input_c2w.npy", _poses(81, rng))
        rows.append({"uid": uid, "camera": f"static/{uid}/target_c2w.npy",
                     "camera_reference": f"static/{uid}/input_c2w.npy"})
    table = tmp_path / "cases.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    out = cu.build_table(table, data, 0.1794, tmp_path / "units", tmp_path / "lost_only.csv", uids=["lost"])
    cams = dict(zip(out["uid"], out["camera"]))
    assert cams["kept"] == "static/kept/target_c2w.npy"               # untouched
    assert cams["lost"].endswith("units/lost/target_c2w.npy")
    assert not (tmp_path / "units" / "kept").exists()
    with pytest.raises(ValueError, match="not in"):
        cu.build_table(table, data, 0.5, tmp_path / "u2", tmp_path / "x.csv", uids=["nope"])


def test_cap_shortens_only_long_paths(tmp_path):
    poses = np.tile(np.eye(4), (81, 1, 1))
    poses[:, 0, 3] = np.arange(81) * 0.25                # 20 units over the 21 latent poses
    assert cu.cap_scale(poses, None, 10.0) == pytest.approx(0.5)
    assert cu.cap_scale(poses, None, 25.0) == 1.0
    scaled = cu.scale_translations(poses, None, cu.cap_scale(poses, None, 10.0))
    assert cu.path_table(scaled, None)["distance_so_far"].iloc[-1] == pytest.approx(10.0)

    data = tmp_path / "data"
    rows = []
    for uid, step in (("long", 0.25), ("short", 0.05)):  # 20 units and 4 units
        d = data / "static" / uid
        d.mkdir(parents=True)
        p = np.tile(np.eye(4), (81, 1, 1))
        p[:, 0, 3] = np.arange(81) * step
        np.save(d / "target_c2w.npy", p)
        rows.append({"uid": uid, "camera": f"static/{uid}/target_c2w.npy", "camera_reference": ""})
    table = tmp_path / "cases.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    out = cu.build_table(table, data, 0.1794, tmp_path / "cap", tmp_path / "cap.csv", cap=10.0)
    by = out.set_index("uid")
    assert float(by.loc["long", "scale"]) == pytest.approx(0.5)
    assert by.loc["long", "camera"].endswith("cap/long/target_c2w.npy")
    assert float(by.loc["short", "scale"]) == 1.0 and by.loc["short", "camera"] == "static/short/target_c2w.npy"
    assert cu.path_table(np.load(by.loc["long", "camera"]), None)["distance_so_far"].iloc[-1] == pytest.approx(10.0)


def test_forward_only_scales_just_the_forward_part():
    ref = np.tile(np.eye(4), (81, 1, 1))
    ref[:, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]      # input camera looks along world +x
    ref[:, :3, 3] = [2.0, 0.0, 1.0]
    tgt = ref.copy()
    tgt[:, :3, 3] += np.linspace(0, 1, 81)[:, None] * np.array([4.0, 1.0, 3.0])   # forward 4 (world x), etc.
    out = cu.scale_forward(tgt, ref, 0.25)
    rel_in, rel_out = cu.relative_to(tgt, ref), cu.relative_to(out, ref)
    assert np.allclose(rel_out[:, 2, 3], 0.25 * rel_in[:, 2, 3])     # forward (z) scaled
    assert np.allclose(rel_out[:, :2, 3], rel_in[:, :2, 3])          # sideways and vertical kept
    assert np.allclose(out[:, :3, :3], tgt[:, :3, :3])               # rotations kept
    assert np.isclose(rel_in[-1, 2, 3], 4.0)


def test_scales_give_each_case_its_own_factor(tmp_path):
    rng = np.random.default_rng(5)
    data = tmp_path / "data"
    rows, poses = [], {}
    for uid in ("a", "b", "c"):
        case = data / "static" / uid
        case.mkdir(parents=True)
        poses[uid] = (_poses(81, rng), _poses(81, rng))
        np.save(case / "target_c2w.npy", poses[uid][0])
        np.save(case / "input_c2w.npy", poses[uid][1])
        rows.append({"uid": uid, "camera": f"static/{uid}/target_c2w.npy",
                     "camera_reference": f"static/{uid}/input_c2w.npy"})
    table = tmp_path / "cases.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    out = cu.build_table(table, data, 1.0, tmp_path / "inv_s", tmp_path / "t.csv", scales={"a": 0.25, "b": 0.5})
    assert dict(zip(out["uid"], out["scale"])) == {"a": "0.25", "b": "0.5", "c": "1.0"}
    assert out.set_index("uid").loc["c", "camera"] == "static/c/target_c2w.npy"
    for uid, f in (("a", 0.25), ("b", 0.5)):
        np.testing.assert_allclose(np.load(tmp_path / "inv_s" / uid / "target_c2w.npy"),
                                   cu.scale_translations(*poses[uid], f))
    with pytest.raises(ValueError, match="replaces"):
        cu.build_table(table, data, 1.0, tmp_path / "x", tmp_path / "x.csv", uids=["a"], scales={"a": 0.5})
