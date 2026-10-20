"""Archive -> model inputs (vmem.data.prepare) on a synthetic archive in the real format."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

imageio = pytest.importorskip("imageio.v2")
pytest.importorskip("imageio_ffmpeg")

from vmem.data.archive import load_masks  # noqa: E402
from vmem.data.matching import case_features, model_indices, visibility  # noqa: E402

H, W = 48, 64


def yaw(deg):
    out = np.tile(np.eye(4), (len(deg), 1, 1))
    for i, d in enumerate(np.radians(deg)):
        out[i, :3, :3] = [[np.cos(d), 0, np.sin(d)], [0, 1, 0], [-np.sin(d), 0, np.cos(d)]]
    return out


def write_case(root: Path, subset: str, uid: str, n: int, exit_at: int, turn: float):
    """Object visible (full) for frames < exit_at - 4, leaving over 4 frames, then gone."""
    d = root / subset / uid
    m_in = np.zeros((n, H, W), bool)
    for t in range(n):
        width = 16 if t < exit_at - 4 else max(0, 16 - 4 * (t - (exit_at - 4)))
        m_in[t, 10:30, 20:20 + width] = width > 0
    m_ref = np.zeros((n, H, W), bool)
    m_ref[:, 10:30, 20:36] = True
    ang_in = np.r_[np.zeros(exit_at), np.linspace(1, turn, n - exit_at)]
    for view, masks, poses in (("input", m_in, yaw(ang_in)), ("reference", m_ref, yaw(np.zeros(n)))):
        (d / view).mkdir(parents=True)
        np.savez(d / view / "masks.npz", packed=np.packbits(masks, axis=None), shape=np.array(masks.shape),
                 names=np.array([f"mask_{i:04d}.png" for i in range(n)]))
        np.save(d / view / "camera_params.npy",
                {"cam_poses": poses, "cam_intrinsic": np.array([[50., 0, W / 2], [0, 50., H / 2], [0, 0, 1]])})
        frames = np.zeros((n, H, W, 3), np.uint8)
        frames[..., 0] = (np.arange(n) * 3 % 256)[:, None, None]  # frame number encoded in red
        frames[masks] = (0, 200, 0)
        w = imageio.get_writer(str(d / view / "video.mp4"), fps=30, codec="libx264", macro_block_size=16,
                               quality=None, ffmpeg_params=["-crf", "0"])
        for f in frames:
            w.append_data(f)
        w.close()


def test_visibility_and_features():
    n, exit_at = 75, 46
    m = np.zeros((n, H, W), bool)
    for t in range(n):
        width = 16 if t < exit_at - 4 else max(0, 16 - 4 * (t - (exit_at - 4)))
        m[t, 10:30, 20:20 + width] = width > 0
    v = visibility(m)
    assert (v[:42] == "V").all() and (v[46:] == "I").all() and set(v[42:46]) <= {"V", "A", "I"}
    f = case_features(m, yaw(np.r_[np.zeros(exit_at), np.linspace(1, 40, n - exit_at)]), yaw(np.zeros(n)))
    idx = model_indices(n)
    first_hidden = int(np.flatnonzero(idx >= exit_at)[0])
    assert f["hidden_frames"] == f"{first_hidden}-80" and f["frames_after_exit"] == 81 - first_hidden
    assert not f["reenters"] and abs(f["turn_away_max_deg"] - 40) < 1e-6


def test_window_starts_after_last_object_pixel():
    """A partial flicker back into view must not be inside the memory window."""
    n = 81  # model frames == source frames, so indices are the identity
    m = np.zeros((n, H, W), bool)
    m[:40, 10:30, 20:36] = True        # visible 0-39
    m[44:47, 10:30, 20:22] = True       # hidden 40-43, a sliver back at 44-46
    f = case_features(m, yaw(np.zeros(n)), yaw(np.zeros(n)))
    assert f["hidden_frames"] == "47-80" and f["frames_after_exit"] == 34
    assert f["reenters"] and f["frames_hidden_total"] == 81 - 40 - 3


def test_model_indices_match_persistbench_rule():
    assert model_indices(75)[[0, -1]].tolist() == [0, 74] and len(model_indices(75)) == 81
    assert len(set(model_indices(151))) == 81  # long cases skip, never repeat


def test_prepare_end_to_end(tmp_path, monkeypatch):
    work = tmp_path / "repo"
    shutil.copytree(ROOT / "data/cases", work / "data/cases")
    monkeypatch.chdir(work)
    from vmem.data import prepare

    archive = tmp_path / "archive"
    cases = pd.concat([pd.read_csv(work / "data/cases" / t) for t in prepare.TABLES])
    rng = np.random.default_rng(0)
    for s, u in zip(cases.subset, cases.uid):
        write_case(archive, s, u, n=int(rng.choice([61, 75])), exit_at=int(rng.integers(30, 50)),
                   turn=float(rng.uniform(20, 60)))
    from vmem.data.visibility import make_dict
    vis_root = tmp_path / "visibility"
    for s, u in zip(cases.subset, cases.uid):
        n = len(load_masks(archive / s / u / "input/masks.npz"))
        (vis_root / s / u).mkdir(parents=True)
        np.save(vis_root / s / u / "visibility_dict.npy", make_dict(n, 0.3, 0.1), allow_pickle=True)
    out = tmp_path / "prepared"
    args = ["--archive", str(archive), "--out", str(out), "--visibility", str(vis_root)]
    with pytest.raises(SystemExit):
        prepare.main(["--archive", str(archive), "--out", str(out)])  # refuses without labels
    assert prepare.main(args) == 0

    dev = pd.read_csv(work / "data/cases/dev.csv", dtype=str, keep_default_na=False)
    r = dev.iloc[0]
    assert r.source_video == f"{r.subset}/{r.uid}/source.mp4" and r.hidden_frames.endswith("-80")
    mv = pd.read_csv(work / "data/cases/matching_variables.csv")
    assert set(mv.visibility_source) == {"official"}
    # official window (u > 0.2 + 0.1 + 0.3 = 0.6) on 81 frames: after frame round(0.6 * 80) = 48
    assert set(mv.hidden_frames) == {"49-80"}
    assert (out / r.subset / r.uid / "visibility_dict.npy").is_file()
    d = out / r.subset / r.uid
    reader = imageio.get_reader(str(d / "source.mp4"))
    frames = np.stack([f for f in reader])
    assert frames.shape == (81, H, W, 3)
    src = np.stack([f for f in imageio.get_reader(str(archive / r.subset / r.uid / "input/video.mp4"))])
    idx = model_indices(len(src))
    assert np.abs(frames.astype(int) - src[idx].astype(int)).mean() < 2.0  # right frames, ~lossless
    with np.load(d / "source_mask.npz") as z:
        assert z[z.files[0]].shape == (81, H, W)
        assert (z[z.files[0]] == load_masks(archive / r.subset / r.uid / "input/masks.npz")[idx]).all()
    assert np.load(d / "target_c2w.npy").shape == (81, 4, 4)

    lists = yaml.safe_load((work / "data/cases/experiment_uids.yaml").read_text())
    assert len(lists["e3"]) == 12 and lists["e3"][:6] == lists["e3_pos"]
    assert set(lists["e3_neg_fixed"]) <= set(lists["e3"][6:])
    pairs = pd.read_csv(work / "data/cases/e3_pairs.csv")
    assert len(pairs) == 6 and set(pairs.subset) == {"static", "dynamic"}
    # rerun is a no-op for media and gives the same tables
    before = (work / "data/cases/dev.csv").read_text()
    assert prepare.main(args) == 0
    assert (work / "data/cases/dev.csv").read_text() == before


def test_runner_accepts_prepared_paths(tmp_path, monkeypatch):
    """The case-table paths resolve under paths.data_root the way load_cases expects."""
    from vmem.data.cases import load_cases
    t = tmp_path / "t.csv"
    pd.DataFrame([{"uid": "u", "subset": "static", "split": "dev", "prompt": "p",
                   "source_video": "static/u/source.mp4", "camera": "static/u/target_c2w.npy",
                   "source_mask": "static/u/source_mask.npz", "reference_mask": "static/u/reference_mask.npz",
                   "hidden_frames": "46-80", "pool": "positive"}]).to_csv(t, index=False)
    c = load_cases(t, "/workspace/data/persistbench")[0]
    assert c.source_video == "/workspace/data/persistbench/static/u/source.mp4"
    assert c.camera.endswith("target_c2w.npy") and c.hidden_frames == "46-80"


def test_official_window_vs_out_of_view():
    from vmem.data.visibility import schedule
    n = 81
    m = np.zeros((n, H, W), bool)
    m[:40, 10:30, 20:36] = True                      # object pixels until frame 39
    off = schedule(n, window_ratio=0.4, window_move_ratio=0.0)  # 1.0 <16, 0.5 16-48, 0.0 >48
    f = case_features(m, yaw(np.zeros(n)), yaw(np.zeros(n)), official=off)
    assert f["visibility_source"] == "official"
    assert f["out_of_view_frames"] == "40-80" and f["hidden_frames"] == "49-80"
    assert f["frames_after_exit"] == 32 and f["frames_out_of_view"] == 41
    with pytest.raises(ValueError):
        case_features(m, yaw(np.zeros(n)), yaw(np.zeros(n)), official=off[:-1])


def test_schedule_shape():
    from vmem.data.visibility import schedule
    v = schedule(75, 0.57, 0.016)
    assert set(np.unique(v)) == {0.0, 0.5, 1.0}
    assert (np.diff(v) <= 0).all()                    # visible -> transition -> hidden, never back
    assert v[0] == 1.0 and v[-1] == 0.0 and len(v) == 75
