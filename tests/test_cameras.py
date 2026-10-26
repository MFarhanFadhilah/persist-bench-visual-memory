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
