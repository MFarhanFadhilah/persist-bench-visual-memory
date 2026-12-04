"""experiments/_shared/step4.py and step4.yaml: the run order and scales the runner will use, the step-4 clip layout,
the copy from the runner's folder, and the screen row, on synthetic data (no GPU, no network, no real data).
Run with: pytest tests/experiments"""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from vmem.config import load_config
from vmem.data.cases import load_cases
from vmem.experiments.run import REPO_ROOT, expand_jobs, output_dir

HERE = Path(__file__).resolve().parents[2] / "experiments/_shared"
_spec = importlib.util.spec_from_file_location("hans_e1_step4", HERE / "step4.py")
step4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step4)
UID = "Travel_Events_6qYUTQMay3Q_0000132_obj_0002"


@pytest.fixture
def jobs(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "step4.yaml", [f"paths.persist_root={tmp_path}"])
    cases = load_cases(REPO_ROOT / cfg["cases"]["table"], str(tmp_path), uids=cfg["cases"]["uids"])
    return cfg, expand_jobs(cfg, cases)


def test_the_config_runs_every_scale_1_clip_first_then_the_scaled_ones(jobs):
    cfg, js = jobs
    got = [(j.condition, j.seed, j.cfg["sampling"]["camera_translation_scale"]) for j in js]
    assert got == [(step4.condition(s), k, s) for s in step4.SCALES for k in step4.SEEDS]
    assert cfg["experiment"] == step4.EXPERIMENT and {j.case.uid for j in js} == {UID}
    s = js[0].cfg["sampling"]
    assert (s["steps"], s["cfg_scale"], s["width"], s["height"], s["num_frames"]) == (50, 5.0, 832, 480, 81)
    assert not any(js[0].cfg["hooks"].values()), "step 4 is plain generation: no hooks, no early stop"


def test_runner_dir_is_where_the_runner_writes(jobs, tmp_path):
    cfg, js = jobs
    for j in js:
        scale = j.cfg["sampling"]["camera_translation_scale"]
        assert step4.runner_dir(tmp_path, UID, scale, j.seed) == output_dir(j.cfg, j)


def test_clip_layout_and_plan(tmp_path):
    assert step4.clip_dir("/d", UID, 0.1794, 2) == Path(f"/d/{UID}/scale0.1794_s2")
    assert step4.clip_dir("/d", UID, 1.0, 0) == Path(f"/d/{UID}/scale1.0_s0")
    d = step4.clip_dir(tmp_path, UID, 1.0, 1)
    d.mkdir(parents=True)
    (d / "video.mp4").write_bytes(b"x")
    p = step4.plan(tmp_path, UID)
    assert [(r["scale"], r["seed"]) for r in p] == [(1.0, 0), (1.0, 1), (1.0, 2), (0.1794, 0), (0.1794, 1),
                                                     (0.1794, 2)]
    assert [r["have"] for r in p] == [False, True, False, False, False, False]


def _runner_clip(folder: Path, scale: float, seed: int) -> Path:
    folder.mkdir(parents=True)
    (folder / "video.mp4").write_bytes(b"video")
    meta = {"record": {"case_uid": UID, "condition": step4.condition(scale), "seed": seed, "git_commit": "abc",
                       "recammaster_commit": "fcf98bc", "config_hash": "h", "gpu_type": "NVIDIA L4", "minutes": 33.2,
                       "started_at": "t"},
            "config": {"sampling": {"steps": 50, "cfg_scale": 5.0, "width": 832, "height": 480, "num_frames": 81,
                                    "sigma_shift": 5.0, "camera_translation_scale": scale}},
            "case": {"extra": {"prompt_source": "caption_final"}}}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def test_collect_copies_a_finished_clip_with_its_scale_and_never_overwrites(tmp_path):
    src, dest = tmp_path / "runner", tmp_path / "step4"
    assert step4.collect(src, dest, 0.1794, 1) is False                  # not generated yet
    _runner_clip(src, 0.1794, 1)
    assert step4.collect(src, dest, 0.1794, 1) is True
    m = json.loads((dest / "meta.json").read_text())
    assert (m["scale"], m["seed"], m["gpu"], m["minutes"], m["commit"]) == (0.1794, 1, "NVIDIA L4", 33.2, "abc")
    assert m["settings"]["camera_translation_scale"] == 0.1794 and m["prompt_source"] == "caption_final"
    (dest / "video.mp4").write_bytes(b"kept")
    assert step4.collect(src, dest, 0.1794, 1) and (dest / "video.mp4").read_bytes() == b"kept"
    with pytest.raises(ValueError):
        step4.collect(src, tmp_path / "other", 1.0, 1)                   # wrong scale for this folder


def test_camera_summary_matches_the_check_script(tmp_path):
    t = pd.DataFrame({"reference_est_yaw": [0, 20.0], "reference_true_yaw": [0, 30.0],
                      "source_est_yaw": [0, -50.0], "source_true_yaw": [0, -55.0], "generated_est_yaw": [0, 25.0]})
    t.index.name = "frame"
    t.to_csv(tmp_path / "c.csv")
    s = step4.camera_summary(tmp_path / "c.csv")
    assert s["camera_verdict"] == "TARGET" and s["dist_to_target"] == 5 and s["dist_to_input"] == 80
    assert (s["reference_err_final"], s["reference_err_max"], s["source_err_max"]) == (10, 10, 5)


def test_tower_summary_area_ratio_and_first_lost_frame(tmp_path):
    frames = list(range(0, 81, 4))
    area = [400 if v < 58 else (300 if v < 68 else 0) for v in frames]     # hidden 58-80: frames 60-80
    pd.DataFrame({"video_frame": frames, "latent_frame": [v // 4 for v in frames], "area": area,
                  "requested_area": 400, "iou": [0.6 if a else 0.0 for a in area]}).to_csv(tmp_path / "t.csv")
    s = step4.tower_summary(tmp_path / "t.csv", step4.parse_hidden("58-80"))
    assert s["first_frame_lost"] == 68 and s["first_latent_off_position"] == 17
    assert s["area_visible_mean"] == 400 and s["iou_visible"] == pytest.approx(0.6)
    assert s["hidden_area_ratio"] == pytest.approx((300 * 2 + 0 * 4) / 6 / 400)   # frames 60, 64 | 68-80


def test_write_screen_keeps_eye_calls_and_orders_scale_1_first(tmp_path):
    p = tmp_path / "screen.csv"
    row = {c: 1 for c in step4.SCREEN_COLUMNS} | {"uid": UID, "eye_call": "", "camera_verdict": "TARGET",
                                                  "first_frame_lost": None}
    step4.write_screen([row | {"scale": 0.1794, "seed": 0}, row | {"scale": 1.0, "seed": 0}], p)
    t = pd.read_csv(p, dtype={"eye_call": str}, keep_default_na=False)
    t.loc[t.scale == 1.0, "eye_call"] = "kept"
    t.to_csv(p, index=False)
    out = step4.write_screen([row | {"scale": 1.0, "seed": 0, "iou_visible": 0.5}, row | {"scale": 1.0, "seed": 1}],
                             p)
    assert list(zip(out.scale, out.seed)) == [(1.0, 0), (1.0, 1), (0.1794, 0)]
    assert list(out.eye_call) == ["kept", "", ""] and out.iou_visible.iloc[0] == 0.5
    on_disk = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert list(on_disk.scale) == ["1.0", "1.0", "0.1794"] and set(on_disk.camera_verdict) == {"TARGET"}
    assert set(on_disk.first_frame_lost) == {""}                          # never lost: blank, not "None"
