"""Replaying finished clips into the scorer, and measuring the distance between two conditions.

Both work on the clip layout ``vmem.experiments.run`` writes, so these tests build that layout from
real mp4 files and read it back the way the scorer and the block ranking do.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("imageio")
pytest.importorskip("persistbench")

from vmem.analysis.ablation import rank_blocks, sweep_conditions_present  # noqa: E402
from vmem.analysis.run_diff import clips, compare_videos, exit_frames  # noqa: E402
from vmem.metrics.persistbench import ModelInput  # noqa: E402
from vmem.metrics.replay import ReplayModel, clip_dir, read_video  # noqa: E402

FRAMES, HEIGHT, WIDTH = 9, 32, 48
EXPERIMENT, SEED = "E1b", 0


def write_clip(root: Path, condition: str, uid: str, *, subset="static", seed=SEED,
               shade: int = 100, source="video.mp4", meta=True) -> Path:
    """One clip folder, as the runner leaves it."""
    import imageio.v2 as imageio

    directory = clip_dir(root, EXPERIMENT, condition, uid, seed)
    directory.mkdir(parents=True, exist_ok=True)
    frames = np.zeros((FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    for t in range(FRAMES):
        frames[t, :, : WIDTH // 2] = shade
        frames[t, :, WIDTH // 2:] = (shade + 11 * t) % 256
    writer = imageio.get_writer(str(directory / source), fps=10, macro_block_size=1)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    if meta:
        (directory / "meta.json").write_text(json.dumps({"case": {"subset": subset, "uid": uid}}))
    return directory


def sample(uid: str) -> ModelInput:
    return ModelInput(
        uid=uid,
        input_frames=np.zeros((FRAMES, HEIGHT, WIDTH, 3), dtype=np.float32),
        input_cameras={}, target_cameras={},
    )


def model(root: Path, condition="baseline", **over) -> ReplayModel:
    kwargs = dict(outputs_root=str(root), experiment=EXPERIMENT, condition=condition, seed=SEED,
                  num_frames=FRAMES, height=HEIGHT, width=WIDTH)
    kwargs.update(over)
    return ReplayModel(**kwargs)


# ----------------------------------------------------------------- the replay model
def test_it_returns_the_clip_that_is_on_disk(tmp_path):
    write_clip(tmp_path, "baseline", "case_a", shade=70)
    out = model(tmp_path).predict(sample("static__case_a"))
    assert out.frames.shape == (FRAMES, HEIGHT, WIDTH, 3)
    assert out.frames.dtype == np.uint8
    assert abs(int(out.frames[0, 0, 0, 0]) - 70) < 6   # mp4 is lossy, but it is the clip we wrote


def test_it_declares_the_geometry_persistbench_should_stage(tmp_path):
    """PersistBench resamples the case to the model's num_frames/resolution, so they must match
    the sampling block the clips were generated with."""
    replay = model(tmp_path)
    assert replay.eval_length == FRAMES
    assert replay.eval_reso == (HEIGHT, WIDTH)


def test_a_missing_clip_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="Generate it first"):
        model(tmp_path).predict(sample("static__case_a"))


def test_a_missing_source_names_the_video(tmp_path):
    write_clip(tmp_path, "baseline", "case_a")
    with pytest.raises(FileNotFoundError, match="tweedie_s10.mp4"):
        model(tmp_path, source="tweedie_s10.mp4").predict(sample("static__case_a"))


def test_a_tweedie_video_can_be_replayed_as_a_prediction(tmp_path):
    write_clip(tmp_path, "baseline", "case_a", source="tweedie_s10.mp4")
    out = model(tmp_path, source="tweedie_s10.mp4").predict(sample("static__case_a"))
    assert out.frames.shape[0] == FRAMES


def test_a_subset_collision_is_refused_rather_than_mis_scored(tmp_path):
    """Clip folders are named by uid alone; a uid present in both subsets would collide. meta.json
    is what turns that into an error instead of a wrong score."""
    write_clip(tmp_path, "baseline", "case_a", subset="dynamic")
    with pytest.raises(ValueError, match="Two cases share a uid"):
        model(tmp_path).predict(sample("static__case_a"))


def test_a_clip_without_meta_is_still_replayable(tmp_path):
    """An older clip has nothing to check against; that must not break scoring."""
    write_clip(tmp_path, "baseline", "case_a", meta=False)
    assert model(tmp_path).predict(sample("static__case_a")).frames.shape[0] == FRAMES


def test_a_geometry_mismatch_explains_itself(tmp_path):
    write_clip(tmp_path, "baseline", "case_a")
    replay = model(tmp_path)
    wrong = ModelInput(uid="static__case_a",
                       input_frames=np.zeros((FRAMES, HEIGHT + 8, WIDTH, 3), dtype=np.float32),
                       input_cameras={}, target_cameras={})
    with pytest.raises(ValueError, match="have to agree"):
        replay.predict(wrong)


def test_reading_a_video_can_be_truncated(tmp_path):
    write_clip(tmp_path, "baseline", "case_a")
    path = clip_dir(tmp_path, EXPERIMENT, "baseline", "case_a", SEED) / "video.mp4"
    assert len(read_video(path)) == FRAMES
    assert len(read_video(path, num_frames=4)) == 4


# ----------------------------------------------------------------- run-diff
def test_exit_frames_comes_from_the_case_table():
    import pandas as pd

    cases = pd.DataFrame([
        {"uid": "a", "hidden_frames": "64-80"},
        {"uid": "b", "hidden_frames": "55-80"},
        {"uid": "c", "hidden_frames": ""},        # no exit: left out, not defaulted to 0
    ])
    assert exit_frames(cases) == {"a": 64, "b": 55}


def test_identical_clips_score_the_ceiling(tmp_path):
    write_clip(tmp_path, "baseline", "case_a", shade=90)
    write_clip(tmp_path, "ablate_b00", "case_a", shade=90)
    table = compare_videos(
        clips(tmp_path, EXPERIMENT, "baseline", ["case_a"], SEED),
        clips(tmp_path, EXPERIMENT, "ablate_b00", ["case_a"], SEED),
    )
    row = table[table.uid == "case_a"].iloc[0]
    assert row["psnr_mean"] == pytest.approx(100.0)   # clipped, not infinite
    assert row["ssim_mean"] == pytest.approx(1.0, abs=1e-6)


def test_a_changed_clip_scores_lower(tmp_path):
    write_clip(tmp_path, "baseline", "case_a", shade=90)
    write_clip(tmp_path, "ablate_b00", "case_a", shade=200)
    table = compare_videos(
        clips(tmp_path, EXPERIMENT, "baseline", ["case_a"], SEED),
        clips(tmp_path, EXPERIMENT, "ablate_b00", ["case_a"], SEED),
    )
    assert table[table.uid == "case_a"].iloc[0]["psnr_mean"] < 50


def test_the_mean_row_is_appended(tmp_path):
    for uid, shade in (("case_a", 90), ("case_b", 60)):
        write_clip(tmp_path, "baseline", uid, shade=shade)
        write_clip(tmp_path, "ablate_b00", uid, shade=shade + 40)
    table = compare_videos(
        clips(tmp_path, EXPERIMENT, "baseline", ["case_a", "case_b"], SEED),
        clips(tmp_path, EXPERIMENT, "ablate_b00", ["case_a", "case_b"], SEED),
    )
    assert list(table["uid"]) == ["case_a", "case_b", "mean"]
    mean = table[table.uid == "mean"].iloc[0]
    assert mean["psnr_mean"] == pytest.approx(table.iloc[:2]["psnr_mean"].mean())


def test_the_start_frame_is_per_case_and_reported(tmp_path):
    """Each case leaves view at its own frame; the row has to say which window it measured."""
    for uid in ("case_a", "case_b"):
        write_clip(tmp_path, "baseline", uid)
        write_clip(tmp_path, "ablate_b00", uid, shade=150)
    table = compare_videos(
        clips(tmp_path, EXPERIMENT, "baseline", ["case_a", "case_b"], SEED),
        clips(tmp_path, EXPERIMENT, "ablate_b00", ["case_a", "case_b"], SEED),
        start_frames={"case_a": 5, "case_b": 2},
    )
    rows = table.set_index("uid")
    assert rows.loc["case_a", "start_frame"] == 5 and rows.loc["case_a", "frames"] == FRAMES - 5
    assert rows.loc["case_b", "start_frame"] == 2 and rows.loc["case_b", "frames"] == FRAMES - 2


def test_a_start_frame_past_the_end_is_an_error(tmp_path):
    write_clip(tmp_path, "baseline", "case_a")
    write_clip(tmp_path, "ablate_b00", "case_a")
    with pytest.raises(ValueError, match="outside the"):
        compare_videos(
            clips(tmp_path, EXPERIMENT, "baseline", ["case_a"], SEED),
            clips(tmp_path, EXPERIMENT, "ablate_b00", ["case_a"], SEED),
            start_frame=FRAMES + 1,
        )


# ----------------------------------------------------------------- the block ranking
def test_conditions_are_discovered_in_block_order(tmp_path):
    for condition in ("ablate_b10", "ablate_b02", "ablate_b00-02", "baseline"):
        write_clip(tmp_path, condition, "case_a")
    found = sweep_conditions_present(tmp_path, EXPERIMENT)
    assert found == ["ablate_b00-02", "ablate_b02", "ablate_b10"]
    assert "baseline" not in found


def test_blocks_are_ranked_most_changed_first(tmp_path):
    write_clip(tmp_path, "baseline", "case_a", shade=100)
    write_clip(tmp_path, "ablate_b00", "case_a", shade=101)   # barely moved
    write_clip(tmp_path, "ablate_b01", "case_a", shade=220)   # moved a lot
    table = rank_blocks(tmp_path, EXPERIMENT, ["case_a"], SEED)
    assert list(table["condition"]) == ["ablate_b01", "ablate_b00"]
    assert list(table["blocks"]) == [[1], [0]]
    assert table.iloc[0]["psnr_mean"] < table.iloc[1]["psnr_mean"]


def test_a_group_condition_reports_all_its_blocks(tmp_path):
    write_clip(tmp_path, "baseline", "case_a")
    write_clip(tmp_path, "ablate_b00-02", "case_a", shade=180)
    table = rank_blocks(tmp_path, EXPERIMENT, ["case_a"], SEED)
    assert table.iloc[0]["blocks"] == [0, 1, 2]


def test_ungenerated_conditions_are_named_not_dropped_silently(tmp_path):
    write_clip(tmp_path, "baseline", "case_a")
    write_clip(tmp_path, "ablate_b00", "case_a", shade=180)
    table = rank_blocks(tmp_path, EXPERIMENT, ["case_a"], SEED,
                        conditions=["ablate_b00", "ablate_b01"])
    assert list(table["condition"]) == ["ablate_b00"]
    assert table.attrs["missing"] == ["ablate_b01"]


def test_no_baseline_is_an_error_not_an_empty_table(tmp_path):
    write_clip(tmp_path, "ablate_b00", "case_a")
    with pytest.raises(FileNotFoundError, match="no baseline clips"):
        rank_blocks(tmp_path, EXPERIMENT, ["case_a"], SEED)
