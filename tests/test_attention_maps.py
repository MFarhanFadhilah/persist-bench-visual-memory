"""Attention maps: settings, sizes, which tokens are chosen, and how a run reaches them.

The maps themselves are checked against ReCamMaster's real DiTBlock in ``tests/test_hooks.py``;
this file covers everything around them that needs no model.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.config import load_config  # noqa: E402
from vmem.data.tokens import TokenGrid, background_tokens, map_tokens, select_query_tokens  # noqa: E402
from vmem.experiments.sweep import projected_output_bytes  # noqa: E402
from vmem.models import attention_maps  # noqa: E402

GRID = TokenGrid()          # 81 frames at 480x832: 21 x 30 x 52


def object_grid():
    """An object in latent frames 0-9 only, as an input mask looks once the object leaves the view."""
    g = np.zeros((GRID.f, GRID.h, GRID.w), dtype=bool)
    g[:10, 10:16, 20:30] = True
    return g


# ----------------------------------------------------------------- settings and sizes
def test_settings_fill_the_defaults():
    s = attention_maps.settings({})
    assert s["directions"] == list(attention_maps.DIRECTIONS)
    assert s["tokens"] == {"object": 48, "background": 16, "seed": 0, "frames": "all"}
    assert (s["heads"], s["branch"], s["steps"], s["blocks"]) == ("all", "cond", "all", "all")


@pytest.mark.parametrize("bad, match", [
    ({"directions": ["sideways"]}, "unknown"),
    ({"heads": "max"}, "heads"),
    ({"branch": "both"}, "branch"),
    ({"tokens": {"object": 0, "background": 0}}, "no tokens"),
    ({"tokens": {"frames": "visible"}}, "frames"),
])
def test_settings_refuse_what_they_cannot_do(bad, match):
    with pytest.raises(ValueError, match=match):
        attention_maps.settings(bad)


def test_the_projected_size_is_the_file_size():
    """11 steps x 30 blocks x 128 tokens x 12 heads x 21 x 1,560 keys x 2 bytes: ~33 GB a clip."""
    maps = {"steps": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49], "tokens": {"object": 48, "background": 16}}
    size = attention_maps.projected_bytes(maps, 50)
    assert size == 11 * 30 * 128 * 12 * 21 * 1560 * 2
    assert attention_maps.projected_bytes({**maps, "heads": "mean"}, 50) * 12 == size


def test_maps_count_on_the_volume_and_once_on_the_pod_disk():
    plain = projected_output_bytes(2, 0)
    with_maps = projected_output_bytes(2, 0, attention_map_bytes=[10**9, 10**9])
    assert with_maps["clips"] - plain["clips"] == 2 * 10**9     # every clip ends up on the volume
    assert with_maps["staging"] == 10**9 and plain["staging"] == 0   # one clip at a time on the pod disk
    # a condition that adds maps counts for its own clips only; the pod disk needs the largest
    mixed = projected_output_bytes(2, 0, attention_map_bytes=[0, 5 * 10**8])
    assert mixed["clips"] - plain["clips"] == 5 * 10**8 and mixed["staging"] == 5 * 10**8


def test_a_clip_is_priced_with_its_disk_time():
    """Attention logs are disk-bound: written while sampling and then copied to the volume."""
    from vmem.experiments.run import Job, clip_log_bytes, estimate_minutes

    cfg = load_config(ROOT / "configs" / "e3_maps.yaml")
    plain = {**cfg, "hooks": {}}
    job = Job("r", "E3M", "baseline", 0, None, cfg, "h")
    size_mb = clip_log_bytes(cfg) / 1e6
    assert clip_log_bytes(plain) == 0
    sampling = (34.0 - 1.9) * 2.5 + 1.9                        # measured L4 clip x group-attention factor
    disk = size_mb / 500 / 60 + size_mb / 200 / 60              # the assumed rates
    assert estimate_minutes(job) == pytest.approx(sampling + disk)
    assert estimate_minutes(Job("r", "E3M", "baseline", 0, None, plain, "h")) == pytest.approx(34.0)


def test_the_dry_run_needs_no_torch():
    """A laptop without torch can still plan and price E3M. The disk check is pretended to pass: this is about
    torch, and a CI runner's free disk (12.8 GiB) is below what E3M's two clips need."""
    import subprocess

    code = ("import sys, shutil, collections; sys.modules['torch'] = None\n"
            "usage = collections.namedtuple('usage', 'total used free')\n"
            "shutil.disk_usage = lambda path: usage(10**13, 0, 10**13)\n"
            "from vmem.experiments import run\n"
            "sys.exit(run.main(['--config', 'configs/e3_maps.yaml', '--dry-run']))")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "attention logs" in done.stdout


# ----------------------------------------------------------------- which tokens
def test_object_tokens_sit_on_the_object_and_background_tokens_off_it():
    obj = object_grid()
    idx, frame, kind = map_tokens(obj, GRID, n_object=12, n_background=6, seed=0)
    assert list(kind) == ["object"] * 12 + ["background"] * 6
    for t, f, k in zip(idx, frame, kind):
        i, j = divmod(int(t) - f * GRID.per_frame, GRID.w)
        assert obj[f, i, j] == (k == "object")
    assert set(frame[kind == "object"]) <= set(range(10))       # only frames where the object is


def test_input_side_tokens_fall_in_the_source_half():
    idx, frame, _ = map_tokens(object_grid(), GRID, n_object=8, n_background=4, source=True)
    assert (idx >= GRID.f * GRID.per_frame).all() and (idx < GRID.seq_len).all()
    assert ((idx - GRID.f * GRID.per_frame) // GRID.per_frame == frame).all()   # frame within its video


def test_no_object_means_grid_tokens():
    for obj in (None, np.zeros((GRID.f, GRID.h, GRID.w), dtype=bool)):
        idx, _, kind = map_tokens(obj, GRID, n_object=5, n_background=3)
        assert len(idx) == 8 and set(kind) == {"grid"}


def test_token_choice_is_reproducible_and_spread_over_frames():
    a = map_tokens(object_grid(), GRID, n_object=20, n_background=21, seed=4)
    b = map_tokens(object_grid(), GRID, n_object=20, n_background=21, seed=4)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    _, frames = background_tokens(object_grid(), GRID, max_tokens=21, seed=4)
    assert len(set(frames)) == 21                                # one per latent frame


def test_tokens_can_be_kept_to_given_frames():
    # 31 over 3 frames and 13 over 3 frames: the quotas round down, so both top-ups run
    idx, frame, kind = map_tokens(object_grid(), GRID, n_object=31, n_background=13, frames=[5, 6, 7])
    assert set(frame) <= {5, 6, 7} and len(idx) == 44 == len(set(idx))   # top-ups stay in the frames too
    assert (kind == "object").sum() == 31 and (kind == "background").sum() == 13


def test_the_target_side_sampler_is_unchanged():
    """select_query_tokens feeds attention_log too; adding ``source`` must not move its picks."""
    obj = object_grid()
    idx, frame = select_query_tokens(obj, GRID, max_tokens=16, seed=0)
    src, src_frame = select_query_tokens(obj, GRID, max_tokens=16, seed=0, source=True)
    assert (src - idx == GRID.f * GRID.per_frame).all() and (src_frame == frame).all()


# ----------------------------------------------------------------- a case and a run
@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    make_synthetic_case.main(["--out", str(out)])
    return out


def test_a_case_gets_tokens_from_its_own_masks(synthetic):
    """Generated side from the reference mask, input side from the input mask (rule 12: logging only)."""
    pytest.importorskip("torch")
    from vmem.data.cases import load_cases
    from vmem.data.inputs import load_mask
    from vmem.data.tokens import mask_to_token_grid
    from vmem.models.recammaster import build_token_info

    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(synthetic / "data"))
    cfg = {"hooks": {"attention_maps": {"tokens": {"object": 10, "background": 4}}}}
    info = build_token_info(case, cfg, GRID)
    assert (info.height, info.width) == (GRID.h, GRID.w)
    for direction, mask, source in (("generated_to_input", case.reference_mask, False),
                                    ("input_to_generated", case.source_mask, True)):
        obj = mask_to_token_grid(load_mask(mask, GRID), GRID)
        idx, frame, kind = info.map_tokens[direction]
        offset = GRID.f * GRID.per_frame if source else 0
        for t, f, k in zip(idx, frame, kind):
            i, j = divmod(int(t) - offset - f * GRID.per_frame, GRID.w)
            assert obj[f, i, j] == (k == "object")
        assert (kind == "object").sum() == 10 and (kind == "background").sum() == 4


def test_hidden_frames_only_on_the_generated_side(synthetic):
    pytest.importorskip("torch")
    import dataclasses

    from vmem.data.cases import load_cases
    from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges
    from vmem.models.recammaster import build_token_info

    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(synthetic / "data"))
    cfg = {"hooks": {"attention_maps": {"tokens": {"object": 10, "background": 4, "frames": "hidden"}}}}
    info = build_token_info(case, cfg, GRID)
    hidden = latent_frames_from_video_frames(parse_frame_ranges(case.hidden_frames), GRID)
    assert set(info.map_tokens["generated_to_input"][1]) <= set(hidden)
    assert not set(info.map_tokens["input_to_generated"][1]) <= set(hidden)   # input side: where the object is
    with pytest.raises(ValueError, match="no hidden_frames"):
        build_token_info(dataclasses.replace(case, hidden_frames=""), cfg, GRID)


def test_the_runner_hands_each_clip_its_own_folder(synthetic, monkeypatch):
    """The maps are written where the clip is staged, so finalize_dir moves them with it."""
    pytest.importorskip("torch")
    import vmem.models.hooks as hooks_module
    from vmem.experiments import run

    seen = []

    class Spy(hooks_module.HookManager):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("out_dir"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(hooks_module, "HookManager", Spy)
    stage = synthetic / "stage"
    assert run.main(["--config", str(ROOT / "configs" / "rehearse.yaml"), "--yes", "--limit", "1",
                     "--set", f"paths.persist_root={synthetic}", f"paths.data_root={synthetic / 'data'}",
                     f"paths.stage_root={stage}", f"paths.metrics_root={synthetic / 'persistbench'}"]) == 0
    (out_dir,) = seen
    (record,) = (synthetic / "logs" / "manifest").glob("*.json")
    assert Path(out_dir) == stage / record.stem                 # stage_root / run_id
