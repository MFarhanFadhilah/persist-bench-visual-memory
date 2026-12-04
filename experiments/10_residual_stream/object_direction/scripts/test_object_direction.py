"""Object direction (vmem.analysis.object_direction) on a synthetic clip whose answers are known by construction."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.analysis import e3m  # noqa: E402
from vmem.analysis import object_direction as od  # noqa: E402
from vmem.data.tokens import TokenGrid, token_groups  # noqa: E402

GRID = TokenGrid(num_video_frames=13, height=64, width=80)   # 4 latent frames of 4 x 5 tokens
F, H, W = GRID.f, GRID.h, GRID.w
G = 6 * F
HIDDEN = [2, 3]
STEPS, BLOCKS = [0, 10], [4, 9, 14]
WIDTH = 256
HIDDEN_SHARE, VISIBLE_SHARE, NEAR_SHARE = 0.4, 0.8, 0.25


def make_clip(path: Path) -> tuple[e3m.Clip, np.ndarray]:
    gen = np.zeros((F, H, W), bool)
    gen[:, 1:3, 1:3] = True                      # the reference keeps the object in every frame
    inp = np.zeros((F, H, W), bool)
    inp[:2, 1:3, 1:3] = True                     # the input shows it in frames 0-1 only
    groups = token_groups(gen, inp, GRID, near_radius=1)
    sizes = np.bincount(groups, minlength=G)
    clip = e3m.Clip(path, groups.astype(np.int64), sizes, F, H, W, HIDDEN, {"states": STEPS}, {"states": BLOCKS})
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, (len(STEPS), len(BLOCKS), G, WIDTH))
    obj = np.zeros(WIDTH)
    obj[:3] = [3.0, 4.0, 0.0]                    # the object lives in two channels: |obj| = 5, PR = 1.85
    x[..., clip.groups(1, range(F), e3m.OBJECT), :] += obj
    x[..., clip.groups(0, HIDDEN, e3m.OBJECT), :] += HIDDEN_SHARE * obj
    x[..., clip.groups(0, clip.generated_visible, e3m.OBJECT), :] += VISIBLE_SHARE * obj
    x[..., clip.groups(0, HIDDEN, e3m.NEAR), :] += NEAR_SHARE * obj
    return clip, x


def test_direction_and_strengths(tmp_path):
    clip, x = make_clip(tmp_path)
    df = od.by_block(x, clip, STEPS, BLOCKS)
    assert len(df) == len(STEPS) * len(BLOCKS) and set(df.block) == set(BLOCKS)
    assert np.allclose(df.hidden_object, HIDDEN_SHARE, atol=0.02)
    assert np.allclose(df.visible_object, VISIBLE_SHARE, atol=0.02)
    assert np.allclose(df.hidden_near, NEAR_SHARE, atol=0.02)
    assert (df.random.abs() < 0.1).all()                              # carries nothing along a random direction
    assert np.allclose(df.participation_ratio, (9 + 16) ** 2 / (81 + 256), atol=0.05)
    assert np.allclose(df.norm, 5.0, atol=0.05)


def test_random_direction_has_a_third_of_the_width():
    u = np.random.default_rng(0).standard_normal(1536)
    assert od.participation_ratio(u) == pytest.approx(512, rel=0.1)
    assert od.participation_ratio(np.eye(10)[0]) == pytest.approx(1.0)


def test_empty_frames_are_skipped(tmp_path):
    clip, x = make_clip(tmp_path)
    u = od.direction(x[0, 0], clip)
    assert np.isnan(od.strength(x[0, 0], clip, u, []))
    assert od.contrasts(x[0, 0], clip, []).shape == (0, WIDTH)


def test_over_denoising(tmp_path):
    clip, x = make_clip(tmp_path)
    df = od.over_denoising(x, clip, STEPS, BLOCKS, ref_step=10, block_range=range(9, 30), n_random=200)
    obj = df[(df.direction == "object") & (df.frames == "hidden")]
    assert (obj.cosine > 0.95).all()                                  # the contrast lies along the object
    band = df[df.direction.str.startswith("random")]
    assert (band.cosine.abs() < 0.3).all()
    assert set(df.step) == set(STEPS)


def test_main_reads_a_clip_folder_without_maps(tmp_path):
    clip, x = make_clip(tmp_path)
    folder = tmp_path / "clip"
    folder.mkdir()
    np.savez(folder / "logs.npz", attn_groups_token_group=clip.token_group, attn_groups_sizes=clip.sizes,
             attn_groups_head_map_groups=np.array([clip.gid(0, t, e3m.OBJECT) for t in HIDDEN]),
             attn_groups_states_steps=np.array(STEPS), attn_groups_states_blocks=np.array(BLOCKS),
             attn_groups_states_written=np.ones((len(STEPS), len(BLOCKS)), bool))
    np.save(folder / "attn_groups_residual.npy", x.astype(np.float32))
    loaded = e3m.Clip.load(folder, grid=(H, W))
    assert loaded.hidden == HIDDEN and loaded.blocks["states"] == BLOCKS
    with pytest.raises(ValueError, match="grid"):
        e3m.Clip.load(folder, grid=(H + 1, W))
    out = tmp_path / "out"
    summary = od.analyse(loaded, out, ref_step=10, plots=False)
    assert summary["peak"] == pytest.approx(HIDDEN_SHARE, abs=0.02)
    assert (out / "object_direction_by_block.csv").exists()
    assert json.loads((out / "object_direction_summary.json").read_text())["uid"] == "clip"
