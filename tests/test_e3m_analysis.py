"""E3M analysis (vmem.analysis.e3m) on small synthetic clips whose answers are known by construction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.analysis import e3m  # noqa: E402
from vmem.data.tokens import TokenGrid, token_groups  # noqa: E402

GRID = TokenGrid(num_video_frames=13, height=64, width=80)   # 4 latent frames of 4 x 5 tokens
F, H, W = GRID.f, GRID.h, GRID.w
S, G = 2 * F * H * W, 6 * F
HIDDEN = [2, 3]
MASS_STEPS = list(range(21))              # as in the real config: masses at more steps than maps
MAP_STEPS = [0, 5, 10, 15, 20]
BLOCK_IDS = [3, 7, 11]                    # a block selection, so array positions are not block numbers
BLOCKS, HEADS, WIDTH = len(BLOCK_IDS), 2, 6


def masks(always: bool, sliver: bool = False):
    gen = np.zeros((F, H, W), bool)
    gen[:, 1:3, 1:3] = True                       # the reference keeps the object in every frame
    inp = np.zeros((F, H, W), bool)
    inp[:2, 1:3, 1:3] = True                      # the input shows it in frames 0-1 only
    if always:
        inp[:, 1, 1] = True                       # one spot the input object never leaves
    if sliver:
        inp[2, 0, 4] = True                       # a hidden frame where the input still shows a sliver
    return gen, inp


def strength_at(step: int, strength: float) -> float:
    return strength * (1 + step / 20) / 2         # varies with the step, so step mix-ups change R


def make_clip(path: Path, strength: float = 0.5, always: bool = False, p_value: float = 3.0,
              sliver: bool = False, value_scale: float = 7.0) -> e3m.Clip:
    """Uniform attention everywhere, except: the hidden-frame generated object puts ``strength_at(step)`` of
    its mass on the input object (by size, in block position 1 only half of it), and its maps read
    ``p_value * (1 + step / 20)`` on input object tokens, 1 elsewhere. Value-weighted rows are the attention
    rows times ``value_scale``: their sums are not 1, as in real clips."""
    gen, inp = masks(always, sliver)
    groups = token_groups(gen, inp, GRID, near_radius=1)
    sizes = np.bincount(groups, minlength=G)
    clip = e3m.Clip(path, groups.astype(np.int64), sizes, F, H, W, HIDDEN, {}, {})
    base = sizes / S
    obj = np.zeros(G)
    keys = clip.groups(1, range(F), e3m.OBJECT)
    obj[keys] = sizes[keys] / sizes[keys].sum()
    mass = np.empty((len(MASS_STEPS), BLOCKS, HEADS, G, G), np.float32)
    for i, step in enumerate(MASS_STEPS):
        for b in range(BLOCKS):
            k = strength_at(step, strength) * (0.5 if b == 1 else 1.0)
            rows = np.tile(base, (G, 1))
            for f in HIDDEN:
                rows[clip.gid(0, f, e3m.OBJECT)] = (1 - k) * base + k * obj
            rows[sizes == 0] = np.nan                 # empty query groups have no queries
            mass[i, b] = rows
    maps = np.ones((len(MAP_STEPS), BLOCKS, 3 * F, 2 * F, H, W), np.float16)
    for i, step in enumerate(MAP_STEPS):
        for f in HIDDEN:
            g = clip.gid(0, f, e3m.OBJECT)
            maps[i, :, g, F:][:, inp] = p_value * (1 + step / 20)
            maps[i, :, g, F:, 0, 0] = 50.0            # off the footprint: must not count
            if always:
                maps[i, :, g, F:, 1, 1] = 100.0       # never absent: must not count
    rng = np.random.default_rng(0)
    states = rng.normal(0, 0.1, (2, BLOCKS, G, WIDTH)).astype(np.float32)
    states[..., keys, 0] += 5.0                                       # the input object's direction
    states[..., clip.groups(0, HIDDEN, e3m.OBJECT), 0] += 5.0 * strength
    states[..., clip.groups(0, HIDDEN, e3m.BACKGROUND), 1] += 5.0
    final = rng.normal(size=(2, F, 2 * H, 2 * W))
    on_object = np.zeros((F, H, W), bool)
    on_object[HIDDEN] = gen[HIDDEN]                   # noise only on the hidden-frame object, in latent pixels
    on_object = on_object.repeat(2, axis=1).repeat(2, axis=2)
    x0 = np.stack([final + (1 - k / 2) * on_object * rng.normal(size=final.shape) for k in range(3)])
    x0 = x0.astype(np.float32)

    path.mkdir(parents=True)
    np.save(path / "attn_groups_mass.npy", mass)
    np.save(path / "attn_groups_value_mass.npy", mass * value_scale)
    np.save(path / "attn_groups_maps.npy", maps)
    np.save(path / "attn_groups_residual.npy", states)
    np.save(path / "attn_groups_attention_write.npy", states)
    np.savez(path / "logs.npz", attn_groups_token_group=groups, attn_groups_sizes=sizes,
             attn_groups_head_map_groups=np.array([clip.gid(0, f, e3m.OBJECT) for f in HIDDEN]),
             attn_groups_masses_steps=np.array(MASS_STEPS), attn_groups_maps_steps=np.array(MAP_STEPS),
             attn_groups_states_steps=np.array([0, 5]), **{f"attn_groups_{c}_blocks": np.array(BLOCK_IDS)
                                                           for c in ("masses", "maps", "states")},
             attn_groups_masses_written=np.ones((len(MASS_STEPS), BLOCKS), bool),
             tweedie_steps=np.array([0, 25, 49]), tweedie_x0=x0)
    return e3m.Clip.load(path)


def test_the_clip_index(tmp_path):
    c = make_clip(tmp_path / "c")
    assert (c.frames, c.height, c.width, c.hidden) == (F, H, W, HIDDEN)
    assert c.input_visible == [0, 1] and c.generated_visible == [0, 1]
    assert c.steps["masses"] == MASS_STEPS and c.steps["maps"] == MAP_STEPS and c.blocks["maps"] == BLOCK_IDS


def test_a_clip_with_unwritten_cells_is_refused(tmp_path):
    c = make_clip(tmp_path / "c")
    z = dict(np.load(c.path / "logs.npz"))
    z["attn_groups_masses_written"][3, 1] = False
    np.savez(c.path / "logs.npz", **z)
    with pytest.raises(ValueError, match="never written"):
        e3m.Clip.load(c.path)


def test_the_grid_comes_from_key_maps_or_the_caller(tmp_path):
    """E3R's clips save only key_maps; the object direction passes the grid and needs no maps at all (T47)."""
    c = make_clip(tmp_path / "c")
    maps = np.load(c.path / "attn_groups_maps.npy")
    (c.path / "attn_groups_maps.npy").unlink()
    with pytest.raises(ValueError, match="pass grid"):
        e3m.Clip.load(c.path)
    given = e3m.Clip.load(c.path, grid=(H, W))
    assert (given.height, given.width) == (H, W)
    with pytest.raises(ValueError, match="does not match"):
        e3m.Clip.load(c.path, grid=(H, W + 1))
    np.save(c.path / "attn_groups_key_maps.npy", maps)
    from_keys = e3m.Clip.load(c.path)
    assert (from_keys.height, from_keys.width) == (H, W)


def expected_r(share: float, k: float) -> float:
    return ((1 - k) * share + k) / share


@pytest.mark.parametrize("sliver", [False, True])
def test_retrieval_ratio_is_the_registered_ratio(tmp_path, sliver):
    c = make_clip(tmp_path / "c", strength=0.5, sliver=sliver)
    keys = c.groups(1, range(F), e3m.OBJECT)
    assert (c.gid(1, 2, e3m.OBJECT) in keys) == sliver      # an input frame showing a sliver counts as visible
    share = c.share(keys)
    i = MASS_STEPS.index(10)
    r = e3m.retrieval_ratio(np.asarray(c.array("mass")[i], np.float64), c)
    k = strength_at(10, 0.5)
    assert np.allclose(r, [expected_r(share, k), expected_r(share, k / 2), expected_r(share, k)])


@pytest.mark.parametrize("always", [False, True])
def test_position_matched_ratio_compares_the_same_spots(tmp_path, always):
    c = make_clip(tmp_path / "c", always=always, p_value=3.0)
    assert e3m.position_matched_ratio(c.array("maps")[0, 0], c) == pytest.approx(3.0)
    assert e3m.position_matched_ratio(c.array("maps")[MAP_STEPS.index(10), 2], c) == pytest.approx(4.5)


def test_no_spot_where_the_object_comes_and_goes_gives_nan(tmp_path):
    c = make_clip(tmp_path / "c")
    _, inp = c.object_grids()
    c.token_group = c.token_group.copy()
    c.token_group[F * H * W:][inp.reshape(-1)] = c.gid(1, 0, e3m.BACKGROUND)   # no input object at all
    assert np.isnan(e3m.position_matched_ratio(c.array("maps")[0, 0], c))


def test_the_decision_rule():
    r_kept = np.array([[3, 3, 1], [3, 3, 3], [3, 3, 3], [3, 1, 3], [1, 3, 3]], float)   # (steps, blocks)
    p_kept = np.array([[2, 2, 2], [2, 2, 0.5], [2, 2, 0.5], [2, 2, 2], [2, 2, 2]], float)
    r_lost = np.array([[1, 1, 1], [1, 1, 1], [1, 4, 1], [1, 1, 1], [1, 1, 1]], float)
    d = e3m.retrieving_blocks(r_kept, p_kept, r_lost)
    assert d.kept_steps.tolist() == [4, 4, 2]           # block 2: P <= 1 at two of its R >= 2 steps
    assert d.steps_met.tolist() == [4, 3, 2]
    assert d.retrieving.tolist() == [True, True, False]
    assert d.strict.tolist() == [True, False, False]     # block 1: the lost case is higher at one kept step


def test_rollout_rows_are_distributions_and_follow_the_chain():
    g = 3
    a = np.zeros((2, 1, g, g))
    a[0, 0] = [[1, 0, 0], [0, 0, 1], [0, 0, 1]]          # block 0: group 1 reads group 2
    a[1, 0] = [[0, 1, 0], [0, 1, 0], [0, 0, 1]]          # block 1: group 0 reads group 1
    roll = e3m.rollout(a)
    assert np.allclose(roll.sum(1), 1)
    # group 0: half itself, half group 1 at block 1; group 1 was half itself, half group 2 at block 0
    assert np.allclose(roll[0], [0.5, 0.25, 0.25])
    assert np.allclose(roll[1], [0, 0.5, 0.5])
    assert np.allclose(e3m.rollout(np.full((1, 1, g, g), np.nan)), np.eye(g))   # empty rows: identity
    # rows that do not sum to 1 (value-weighted) get the same residual weight as attention rows
    assert np.allclose(e3m.rollout(a * np.array([3.0, 0.5, 20.0])[:, None]), roll)


def test_rollout_shares_sum_to_one_and_ignore_the_value_scale(tmp_path):
    c = make_clip(tmp_path / "c")
    attention = e3m.rollout_shares(e3m.rollout(np.asarray(c.array("mass")[0], np.float64)), c)
    value = e3m.rollout_shares(e3m.rollout(np.asarray(c.array("value_mass")[0], np.float64)), c)
    assert sum(attention.values()) == pytest.approx(1) and attention["input_object"] > c.share(c.groups(1, range(F), 0))
    assert value == pytest.approx(attention)


def test_paths_and_localization_are_enrichment_over_uniform(tmp_path):
    c = make_clip(tmp_path / "c", strength=1.0)
    m = np.asarray(c.array("mass")[MASS_STEPS.index(20)], np.float64)     # strength_at(20, 1.0) = 1.0
    p = e3m.path_strengths(m, c)
    share = c.share(c.groups(1, range(F), e3m.OBJECT))
    assert np.allclose(p["direct"][[0, 2]], 1 / share) and np.allclose(p["direct"][1], expected_r(share, 0.5))
    assert np.allclose(p["hop1"], 1) and np.allclose(p["hop2"][[0, 2]], 0)   # all of it went to the input
    loc = e3m.localization(m, c)
    assert np.allclose(loc.visible_object, 1) and np.allclose(loc.visible_near, 1)
    assert (loc.hidden_object > 1).all() and (loc.hidden_near < 1).all()


def test_state_similarity_finds_the_shared_direction(tmp_path):
    c = make_clip(tmp_path / "c", strength=1.0)
    sim = e3m.state_similarity(c.array("residual")[0], c)
    assert (sim.hidden_object > 0.9).all() and (sim.hidden_background < sim.hidden_object).all()


def test_settling_reads_the_hidden_frame_object_region(tmp_path):
    """The fixture's estimates differ from the final one only on the hidden-frame object, in latent pixels: a
    wrong mask, frame or upsampling would show a background distance or lose the object's."""
    c = make_clip(tmp_path / "c")
    _, x0 = c.tweedie()
    st = e3m.settling(x0, c)
    assert st.object.iloc[0] > 0.3 and st.object.iloc[-1] == 0 and st.object.is_monotonic_decreasing
    assert (st.background == 0).all()


def test_the_whole_analysis(tmp_path):
    kept = make_clip(tmp_path / "kept", strength=0.5, p_value=3.0)
    lost = make_clip(tmp_path / "lost", strength=0.02, p_value=0.5)
    assert e3m.main(["--kept", str(kept.path), "--lost", str(lost.path), "--out", str(tmp_path / "out")]) == 0
    decision = pd.read_csv(tmp_path / "out" / "decision.csv")
    assert decision.block.tolist() == BLOCK_IDS and decision.retrieving.all() and decision.strict.all()
    for t in ("primary", "rollout", "paths", "localization", "states", "settling"):
        assert set(pd.read_csv(tmp_path / "out" / f"{t}.csv").get("block", BLOCK_IDS)) <= set(BLOCK_IDS)
    prim = pd.read_csv(tmp_path / "out" / "primary.csv").set_index(["case", "step", "block"])
    share = kept.share(kept.groups(1, range(F), e3m.OBJECT))
    for step in (0, 13, 20):                                   # R at its own step, under its own block number
        assert prim.R[("kept", step, 7)] == pytest.approx(expected_r(share, strength_at(step, 0.5) / 2))
    assert prim.P[("kept", 15, 11)] == pytest.approx(3.0 * 1.75) and prim.P[("lost", 15, 11)] == pytest.approx(0.875)
    assert prim.P.notna().sum() == 2 * len(MAP_STEPS) * BLOCKS and prim.R.notna().all()


def test_the_rule_needs_p_above_one(tmp_path):
    """Same R as above, but the kept case's attention does not follow the object at matched positions."""
    kept = make_clip(tmp_path / "kept", strength=0.5, p_value=0.6)
    lost = make_clip(tmp_path / "lost", strength=0.02, p_value=0.5)
    assert e3m.main(["--kept", str(kept.path), "--lost", str(lost.path), "--out", str(tmp_path / "out")]) == 0
    assert not pd.read_csv(tmp_path / "out" / "decision.csv").retrieving.any()
