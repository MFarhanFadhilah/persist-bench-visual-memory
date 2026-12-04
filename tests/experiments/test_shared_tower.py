"""experiments/_shared/tower.py: the camera model, the movement the camera does not explain, the summary, and the whole
check on a synthetic clip with SAM2 replaced by a stub (no GPU, no network, no real data)."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_tower", Path(__file__).resolve().parents[2] / "experiments/_shared/tower.py")
tower = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tower)


def test_generated_intrinsic_matches_e0c_field_of_view():
    """E0C's note: the 832x480 crop of the lost case has a half field of view of 29.6 deg. A 1024x768 archive frame
    with fx = 1024 / (2 tan 35 deg) covers-and-crops to the same kind of number, computed the camera check's way."""
    fx = 1024 / (2 * math.tan(math.radians(35)))
    k = np.array([[fx, 0, 512], [0, fx, 384], [0, 0, 1]])
    g = tower.generated_intrinsic(k, (1024, 768))
    assert g[0, 2] == pytest.approx(416)                  # centred in 832
    half = math.degrees(math.atan(416 / g[0, 0]))
    assert half == pytest.approx(math.degrees(math.atan(416 / (fx * 832 / 1024))), rel=1e-9)
    assert tower.direction_deg(g[0, 2], g) == 0.0
    assert tower.direction_deg(831.0, g) == pytest.approx(half, abs=0.1)


def test_resized_case_video_scales_the_archive_intrinsic_first():
    k = np.array([[800.0, 0, 512], [0, 800.0, 384], [0, 0, 1]])
    half_size = tower.generated_intrinsic(k, (512, 384))
    full_size = tower.generated_intrinsic(k, (1024, 768))
    np.testing.assert_allclose(half_size, full_size)      # same picture, same generated camera


def test_unexplained_is_zero_when_the_camera_turn_explains_the_move():
    yaw = np.array([0.0, 2.0, 5.0, 10.0])                 # camera turns right
    still = 3.0 - yaw                                      # a still object drifts left by the same angle
    np.testing.assert_allclose(tower.unexplained_deg(still, yaw), 0.0)
    slid = still + np.array([0.0, 4.0, 8.0, 15.0])         # plus a slide of its own
    np.testing.assert_allclose(tower.unexplained_deg(slid, yaw), [0.0, 4.0, 8.0, 15.0])


def test_parse_hidden():
    assert tower.parse_hidden("60-80") == set(range(60, 81))
    assert tower.parse_hidden("") == set()
    assert tower.parse_hidden(None) == set()


def _boxes(n_frames, xs, width=40, h=480, w=832):
    """One box per frame at column xs[i] (or none where xs[i] is None)."""
    out = np.zeros((n_frames, h, w), bool)
    for i, x in enumerate(xs):
        if x is not None:
            out[i, 200:260, x:x + width] = True
    return out


def test_summary_reads_a_slide_the_camera_does_not_explain():
    k = tower.generated_intrinsic(np.array([[700.0, 0, 512], [0, 700.0, 384], [0, 0, 1]]), (1024, 768))
    picked = [0, 4, 8, 12, 16, 20]
    requested = _boxes(21, [400] * 21)                     # requested view: the object stays put
    tracked = dict(zip(picked, _boxes(6, [400, 420, 540, 640, 760, None])))   # output: slides right, then leaves
    yaw = pd.Series(np.zeros(21))                          # camera does not turn
    t = tower.frame_table(tracked, requested, k, yaw)
    s = tower.summarize_frames(t, hidden=set(range(16, 21)))
    assert s["first_latent_off_position"] == 2
    assert s["present_hidden"] == 0.5                      # frame 16 still has it (off position), 20 does not
    assert s["iou_hidden"] == pytest.approx(0.0)
    assert s["max_unexplained_deg"] > tower.MOVED_DEG
    assert s["reading"].startswith("the object moved by itself")


def test_summary_reads_a_camera_turn():
    k = tower.generated_intrinsic(np.array([[700.0, 0, 512], [0, 700.0, 384], [0, 0, 1]]), (1024, 768))
    picked = [0, 4, 8]
    xs = [416, 380, 340]
    tracked = dict(zip(picked, _boxes(3, xs)))
    yaw = pd.Series({v: -tower.direction_deg(x + 20, k) + tower.direction_deg(416 + 20, k)
                     for v, x in zip(picked, xs)})        # the turn that moves a still object exactly there
    t = tower.frame_table(tracked, _boxes(9, [416] * 9), k, yaw)
    s = tower.summarize_frames(t, hidden=set())
    assert s["max_unexplained_deg"] == pytest.approx(0.0, abs=0.05)
    assert s["reading"] == "the camera's turn explains the object's movement"
    assert math.isnan(s["present_hidden"])


def test_no_camera_csv_gives_position_only():
    k = tower.generated_intrinsic(np.array([[700.0, 0, 512], [0, 700.0, 384], [0, 0, 1]]), (1024, 768))
    t = tower.frame_table({0: _boxes(1, [400])[0]}, _boxes(1, [400]), k, None)
    assert tower.summarize_frames(t, set())["reading"].startswith("no camera check")


def test_check_video_end_to_end_with_a_stub_tracker(tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio.v2")
    case = tmp_path / "static" / "uid"
    case.mkdir(parents=True)
    n = 81
    xs = [300 + 2 * i for i in range(n)]
    np.savez_compressed(case / "source_mask.npz", _boxes(n, xs))
    np.savez_compressed(case / "reference_mask.npz", _boxes(n, [300] * n))
    (case / "case.json").write_text(json.dumps({"intrinsic": [[700.0, 0, 416], [0, 700.0, 240], [0, 0, 1]]}))
    frames = (np.random.default_rng(0).random((n, 480, 832, 3)) * 255).astype(np.uint8)
    imageio.mimwrite(case / "reference.mp4", frames[:2], fps=16)
    video = tmp_path / "video.mp4"
    imageio.mimwrite(video, frames, fps=16)
    pd.DataFrame({"generated_est_yaw": np.zeros(n)}, index=pd.RangeIndex(n, name="frame")).to_csv(tmp_path / "cam.csv")

    def stub(frames_in, prompt, checkpoint, device):     # "tracks" the source boxes at the picked frames
        return [_boxes(n, xs)[4 * i] for i in range(len(frames_in))]

    monkeypatch.setattr(tower, "track", stub)
    out = tmp_path / "checks" / "lost_final"
    s = tower.check_video(case, video, "ckpt.pt", out, set(range(60, 81)), tmp_path / "cam.csv", device="cpu")
    t = pd.read_csv(f"{out}.csv")
    assert len(t) == 21 and list(t["video_frame"][:3]) == [0, 4, 8]
    assert s["max_unexplained_deg"] > tower.MOVED_DEG      # 160 px slide with a still camera
    assert (tmp_path / "checks" / "lost_final_masks.npz").exists()
    row = tower.summarize_dir(tmp_path / "checks").iloc[0]
    assert row["name"] == "lost_final" and row["reading"].startswith("the object moved by itself")


def test_input_direction_and_who_moved_first():
    """Output tower slides from latent 1 while the input tower holds still until latent 4."""
    k = tower.generated_intrinsic(np.array([[700.0, 0, 512], [0, 700.0, 384], [0, 0, 1]]), (1024, 768))
    picked = [0, 4, 8, 12, 16]
    tracked = dict(zip(picked, _boxes(5, [400, 460, 520, 580, 640])))
    source = _boxes(17, [400] * 16 + [600])               # input: still, then moves at video frame 16
    t = tower.frame_table(tracked, _boxes(17, [400] * 17), k, None, source)
    assert t["input_direction_deg"].iloc[0] == pytest.approx(t["direction_deg"].iloc[0])
    s = tower.summarize_frames(t, set())
    assert s["first_latent_output_moved"] == 1
    assert s["first_latent_input_moved"] == 4
    assert tower.first_moved(t.drop(columns="input_direction_deg"), "input_direction_deg") is None
