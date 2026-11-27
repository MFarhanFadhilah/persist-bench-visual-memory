"""Camera convention (H1): target poses relative to the input camera's first pose, and the run
pre-flight that refuses a case with no prompt or a missing camera_reference."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data.cameras import first_pose_offsets, relative_poses, rotation_deg  # noqa: E402
from vmem.data.cameras import main as cameras_main  # noqa: E402


def yaw(deg):
    out = np.tile(np.eye(4), (len(deg), 1, 1))
    for i, d in enumerate(np.radians(deg)):
        out[i, :3, :3] = [[np.cos(d), 0, np.sin(d)], [0, 1, 0], [-np.sin(d), 0, np.cos(d)]]
    return out


def test_default_origin_is_the_target_first_pose():
    t = yaw(np.linspace(10, 40, 21))
    rel = relative_poses(t)
    assert np.allclose(rel[0], np.eye(4))                       # inference-script convention
    assert abs(rotation_deg(np.eye(4), rel[-1]) - 30) < 1e-6


def test_input_origin_keeps_the_offset_between_cameras():
    inp, t = yaw(np.zeros(21)), yaw(np.linspace(10, 40, 21))
    rel = relative_poses(t, inp)
    assert abs(rotation_deg(np.eye(4), rel[0]) - 10) < 1e-6     # starts 10 deg away from the input
    assert abs(rotation_deg(np.eye(4), rel[-1]) - 40) < 1e-6
    assert np.allclose(relative_poses(t, t), relative_poses(t))  # same first pose -> same answer


def test_first_pose_offsets_and_report(tmp_path, capsys):
    off = first_pose_offsets(yaw([0, 5]), yaw([3, 9]))
    assert abs(off["rotation_deg"] - 3) < 1e-3 and not off["identical"]
    assert first_pose_offsets(yaw([7]), yaw([7]))["identical"]
    for uid, a in (("u1", 0.0), ("u2", 4.0)):
        d = tmp_path / "media" / "static" / uid
        d.mkdir(parents=True)
        np.save(d / "input_c2w.npy", yaw(np.zeros(81)))
        np.save(d / "target_c2w.npy", yaw(np.full(81, a)))
    pd.DataFrame({"uid": ["u1", "u2"], "subset": ["static"] * 2}).to_csv(tmp_path / "t.csv", index=False)
    assert cameras_main(["--media", str(tmp_path / "media"), "--tables", str(tmp_path / "t.csv")]) == 0
    out = capsys.readouterr().out
    assert "identical first pose in 1" in out and "0.00-4.00 deg" in out


def test_load_camera_uses_the_reference(tmp_path):
    torch = pytest.importorskip("torch")
    from vmem.data.inputs import load_camera
    from vmem.data.tokens import TokenGrid

    g = TokenGrid()
    inp, t = yaw(np.zeros(g.num_video_frames)), yaw(np.linspace(10, 40, g.num_video_frames))
    np.save(tmp_path / "in.npy", inp)
    np.save(tmp_path / "t.npy", t)
    plain = load_camera(str(tmp_path / "t.npy"), "", g)
    ref = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "in.npy"))
    sub = slice(None, None, g.temporal_stride)
    def emb(rel):
        return torch.as_tensor(rel[:, :3, :].reshape(g.f, 12), dtype=torch.float32)

    assert torch.allclose(plain, emb(relative_poses(t[sub])))
    assert torch.allclose(ref, emb(relative_poses(t[sub], inp[sub])))
    assert not torch.allclose(plain[0], ref[0])                # the 10 deg offset is now in frame 0
    with pytest.raises(ValueError):
        load_camera("preset:1", "", g, reference=str(tmp_path / "in.npy"))


def _table(tmp_path, prompt, with_reference=True):
    d = tmp_path / "data" / "static" / "u"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("source.mp4", "target_c2w.npy", "input_c2w.npy"):
        (d / f).write_bytes(b"x")
    row = {"uid": "u", "subset": "static", "split": "dev", "prompt": prompt,
           "source_video": "static/u/source.mp4", "camera": "static/u/target_c2w.npy",
           "source_mask": "", "reference_mask": "", "hidden_frames": "60-80", "pool": "positive",
           "camera_reference": "static/u/input_c2w.npy" if with_reference else "static/u/missing.npy"}
    pd.DataFrame([row]).to_csv(tmp_path / "t.csv", index=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"inherit: {ROOT / 'configs/base.yaml'}\nexperiment: t\n"
                   f"paths:\n  data_root: {tmp_path / 'data'}\n  persist_root: {tmp_path / 'p'}\n"
                   f"  stage_root: {tmp_path / 's'}\n"
                   f"cases:\n  table: {tmp_path / 't.csv'}\n  uids: [u]\n")
    return cfg


def test_run_refuses_an_empty_prompt(tmp_path, capsys):
    from vmem.experiments.run import main

    cfg = _table(tmp_path, prompt="")
    assert main(["--config", str(cfg), "--yes"]) == 2
    assert "empty prompt" in capsys.readouterr().out
    main(["--config", str(cfg), "--dry-run"])               # the dry run only notes it
    assert "NOTE" in capsys.readouterr().out


def test_run_refuses_a_missing_camera_reference(tmp_path, capsys):
    from vmem.experiments.run import main

    cfg = _table(tmp_path, prompt="a street", with_reference=False)
    assert main(["--config", str(cfg), "--yes"]) == 2
    out = capsys.readouterr().out
    assert "missing input" in out and "missing.npy" in out


def test_translation_scale_scales_translation_only():
    from vmem.data.cameras import path_length

    inp = yaw(np.zeros(5))
    t = yaw(np.linspace(0, 20, 5))
    t[:, 0, 3] = np.arange(5) * 3.0                      # camera moves 3 units per pose
    rel1, rel = relative_poses(t, inp), relative_poses(t, inp, translation_scale=0.1)
    np.testing.assert_allclose(rel[:, :3, :3], rel1[:, :3, :3])          # rotations unchanged
    np.testing.assert_allclose(rel[:, :3, 3], 0.1 * rel1[:, :3, 3])
    assert path_length(rel) == pytest.approx(0.1 * path_length(rel1))
    with pytest.raises(ValueError):
        relative_poses(t, inp, translation_scale=0.0)


def test_scale_report_gives_the_factor_for_the_median_case(tmp_path):
    import pandas as pd

    from vmem.data.cameras import scale_report

    rows = []
    for i, step in enumerate((0.5, 1.0, 2.0)):           # paths 40, 80, 160 over 21 latent poses
        d = tmp_path / "static" / f"u{i}"
        d.mkdir(parents=True)
        p = yaw(np.zeros(81))
        p[:, 0, 3] = np.arange(81) * step
        np.save(d / "target_c2w.npy", p)
        np.save(d / "input_c2w.npy", p)
        rows.append({"uid": f"u{i}", "subset": "static"})
    pd.DataFrame(rows).to_csv(tmp_path / "t.csv", index=False)
    df, factor = scale_report(tmp_path, [tmp_path / "t.csv"])
    assert df.target_path.tolist() == [40.0, 80.0, 160.0]
    assert factor == pytest.approx(2.0 / 80.0)
    assert cameras_main(["--media", str(tmp_path), "--tables", str(tmp_path / "t.csv"), "--scale-report"]) == 0


def test_load_camera_applies_the_scale_and_refuses_it_for_presets(tmp_path):
    torch = pytest.importorskip("torch")
    from vmem.data.inputs import load_camera
    from vmem.data.tokens import TokenGrid

    g = TokenGrid()
    t = yaw(np.linspace(0, 30, g.num_video_frames))
    t[:, 2, 3] = np.linspace(0, 20, g.num_video_frames)
    np.save(tmp_path / "t.npy", t)
    np.save(tmp_path / "in.npy", t)
    one = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "in.npy"))
    small = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "in.npy"), translation_scale=0.1)
    m1, m = one.reshape(g.f, 3, 4), small.reshape(g.f, 3, 4)
    assert torch.allclose(m[:, :, :3], m1[:, :, :3]) and torch.allclose(m[:, :, 3], 0.1 * m1[:, :, 3], atol=1e-6)
    with pytest.raises(ValueError):
        load_camera("preset:1", "", g, translation_scale=0.5)


def test_run_refuses_an_unfilled_scale(tmp_path, capsys):
    from vmem.experiments.run import main

    cfg = _table(tmp_path, prompt="a street")
    cfg.write_text(cfg.read_text() + "conditions:\n  - name: scaled\n    override:\n"
                   "      sampling:\n        camera_translation_scale: null\n")
    assert main(["--config", str(cfg), "--dry-run"]) == 2
    assert "camera_translation_scale" in capsys.readouterr().out


def test_offset_shifts_translation_in_the_origin_axes_with_a_ramp():
    t = yaw(np.linspace(0, 30, 21))
    t[:, 2, 3] = np.linspace(0, 20, 21)
    base = relative_poses(t, t)
    off = relative_poses(t, t, offset={"x": 4.0, "z": 1.0, "ramp_latent": 5})
    assert np.allclose(off[:, :3, :3], base[:, :3, :3])                     # rotations untouched
    shift = off[:, :3, 3] - base[:, :3, 3]
    assert np.allclose(shift[0], 0) and np.allclose(shift[2], [1.6, 0, 0.4]) and np.allclose(shift[5:], [4, 0, 1])
    assert np.allclose(relative_poses(t, t, offset={"x": 4.0})[:, :3, 3] - base[:, :3, 3], [4, 0, 0])  # ramp 0
    assert np.allclose(relative_poses(t, t, offset={}), base) and np.allclose(relative_poses(t, t, offset=None), base)
    scaled = relative_poses(t, t, translation_scale=0.5, offset={"x": 4.0})  # the shift is added after the scale
    assert np.allclose(scaled[:, :3, 3], 0.5 * base[:, :3, 3] + [4, 0, 0])


@pytest.mark.parametrize("bad", [{"left": 1.0}, {"x": "4"}, {"x": True}, {"x": 1.0, "ramp_latent": -1},
                                 {"x": 1.0, "ramp_latent": 2.5}, [1, 0, 0]])
def test_offset_settings_are_checked(bad):
    t = yaw(np.linspace(0, 30, 21))
    with pytest.raises(ValueError, match="camera_offset"):
        relative_poses(t, t, offset=bad)


def test_load_camera_applies_the_offset_and_refuses_it_for_presets(tmp_path):
    torch = pytest.importorskip("torch")
    from vmem.data.inputs import load_camera
    from vmem.data.tokens import TokenGrid

    g = TokenGrid()
    t = yaw(np.linspace(0, 30, g.num_video_frames))
    t[:, 0, 3] = np.linspace(0, 5, g.num_video_frames)
    np.save(tmp_path / "t.npy", t)
    one = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "t.npy"))
    off = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "t.npy"),
                      offset={"x": 8.0, "ramp_latent": 5})
    m1, m = one.reshape(g.f, 3, 4), off.reshape(g.f, 3, 4)
    assert torch.allclose(m[:, :, :3], m1[:, :, :3])
    assert torch.allclose(m[5:, 0, 3] - m1[5:, 0, 3], torch.full((g.f - 5,), 8.0)) and torch.allclose(m[0], m1[0])
    with pytest.raises(ValueError, match="camera_offset"):
        load_camera("preset:1", "", g, offset={"x": 1.0})


def test_run_refuses_a_malformed_offset(tmp_path, capsys):
    from vmem.experiments.run import main

    cfg = _table(tmp_path, prompt="a street")
    cfg.write_text(cfg.read_text() + "conditions:\n  - name: shifted\n    override:\n"
                   "      sampling:\n        camera_offset: {left: 4}\n")
    assert main(["--config", str(cfg), "--dry-run"]) == 2
    assert "camera_offset" in capsys.readouterr().out


def test_rotation_only_keeps_the_turns_and_drops_every_translation():
    t = yaw(np.linspace(0, 40, 21))
    t[:, :3, 3] = np.c_[np.linspace(0, 9, 21), np.zeros(21), np.linspace(0, -23, 21)]   # a long path, as vwTFM
    base = relative_poses(t, t)
    rot = relative_poses(t, t, rotation_only=True)
    assert np.allclose(rot[:, :3, :3], base[:, :3, :3]) and np.allclose(rot[:, :3, 3], 0)
    assert np.abs(base[:, :3, 3]).max() > 20
    for bad in ({"translation_scale": 0.5}, {"offset": {"x": 1.0}}):
        with pytest.raises(ValueError, match="camera_rotation_only"):
            relative_poses(t, t, rotation_only=True, **bad)


def test_load_camera_rotation_only(tmp_path):
    torch = pytest.importorskip("torch")
    from vmem.data.inputs import load_camera
    from vmem.data.tokens import TokenGrid

    g = TokenGrid()
    t = yaw(np.linspace(0, 30, g.num_video_frames))
    t[:, 2, 3] = np.linspace(0, -12, g.num_video_frames)
    np.save(tmp_path / "t.npy", t)
    full = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "t.npy")).reshape(g.f, 3, 4)
    rot = load_camera(str(tmp_path / "t.npy"), "", g, reference=str(tmp_path / "t.npy"),
                      rotation_only=True).reshape(g.f, 3, 4)
    assert torch.allclose(rot[:, :, :3], full[:, :, :3]) and torch.all(rot[:, :, 3] == 0)
    assert full[:, :, 3].abs().max() > 10
    with pytest.raises(ValueError, match="camera_rotation_only"):
        load_camera("preset:1", "", g, rotation_only=True)


def test_run_refuses_rotation_only_with_a_translation_setting(tmp_path, capsys):
    from vmem.experiments.run import main

    cfg = _table(tmp_path, prompt="a street")
    cfg.write_text(cfg.read_text() + "conditions:\n  - name: rot\n    override:\n"
                   "      sampling:\n        camera_rotation_only: true\n        camera_offset: {x: 1.0}\n")
    assert main(["--config", str(cfg), "--dry-run"]) == 2
    assert "camera_rotation_only" in capsys.readouterr().out
