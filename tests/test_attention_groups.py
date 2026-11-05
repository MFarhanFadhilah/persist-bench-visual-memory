"""Group-level attention: the groups, the settings, the sizes, and how a case reaches them.

The attention, maps and states themselves are checked against ReCamMaster's real DiTBlock in
``tests/test_hooks.py``; this file covers what needs no model.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.config import load_config  # noqa: E402
from vmem.data.cases import Case  # noqa: E402
from vmem.data.tokens import TokenGrid, dilate, group_labels, sample_group_queries, token_groups  # noqa: E402
from vmem.models import attention_groups  # noqa: E402

GRID = TokenGrid()          # 21 x 30 x 52 per video


def object_grid():
    g = np.zeros((GRID.f, GRID.h, GRID.w), dtype=bool)
    g[:, 10:14, 20:26] = True
    return g


# ----------------------------------------------------------------- groups
def test_the_near_ring_surrounds_the_object_and_excludes_it():
    obj = object_grid()
    ring = dilate(obj, 2) & ~obj
    assert ring[0].sum() == (4 + 4) * (6 + 4) - 4 * 6            # an 8 x 10 box minus the 4 x 6 object
    assert not (ring & obj).any()
    assert np.array_equal(dilate(obj, 0), obj)


def test_every_token_has_the_group_its_id_says():
    groups = token_groups(object_grid(), None, GRID, near_radius=2)
    labels = group_labels(GRID.f)
    assert len(labels) == 6 * GRID.f and groups.min() >= 0 and groups.max() < len(labels)
    t = GRID.token(3, 11, 21)                                    # generated, frame 3, on the object
    assert labels[groups[t]] == "generated/f03/object"
    assert labels[groups[GRID.token(3, 9, 21)]] == "generated/f03/near"
    assert labels[groups[GRID.token(3, 0, 0)]] == "generated/f03/background"
    sizes = np.bincount(groups, minlength=len(labels))
    assert sizes[labels.index("input/f05/background")] == GRID.per_frame   # no input mask: all background
    assert sizes[labels.index("input/f05/object")] == 0


def test_queries_cover_every_group_up_to_the_cap():
    groups = token_groups(object_grid(), object_grid(), GRID, near_radius=2)
    queries = sample_group_queries(groups, 100, seed=3)
    per_group = np.bincount(groups[queries], minlength=6 * GRID.f)
    sizes = np.bincount(groups, minlength=6 * GRID.f)
    assert np.array_equal(per_group, np.minimum(sizes, 100))
    assert np.array_equal(queries, sample_group_queries(groups, 100, seed=3))       # reproducible
    assert (np.diff(queries) > 0).all()


# ----------------------------------------------------------------- settings and sizes
def test_settings_fill_the_defaults_and_refuse_nonsense():
    s = attention_groups.settings({"masses": {}, "states": True, "maps": None})
    assert s["masses"] == s["states"] == {"steps": "all", "blocks": "all"}   # present: on, everything
    assert s["maps"] is None and s["head_maps"] is None                      # absent or null: off
    with pytest.raises(ValueError, match="none of"):
        attention_groups.settings({})                             # nothing selected is refused
    s = attention_groups.settings({"masses": {"steps": [0]}})
    assert (s["branch"], s["near_radius"], s["max_queries_per_group"]) == ("cond", 2, 256)
    assert s["masses"] == {"steps": [0], "blocks": "all"}
    for bad in ({"branch": "both", "masses": {"steps": [0]}}, {"near_radius": -1, "masses": {"steps": [0]}}):
        with pytest.raises(ValueError):
            attention_groups.settings(bad)


def test_key_maps_take_the_input_object_and_refuse_other_keys():
    s = attention_groups.settings({"key_maps": {"steps": [0, 5]}})
    assert s["key_maps"] == {"steps": [0, 5], "blocks": "all", "keys": "input_object"}
    with pytest.raises(ValueError, match="keys"):
        attention_groups.settings({"key_maps": {"keys": "reference_object"}})   # not a set the hook knows
    groups, labels = attention_groups.key_sets("input_object", GRID.f)
    names = group_labels(GRID.f)
    assert len(groups) == 1 + GRID.f and labels[0] == "input/object"
    assert [names[g] for g in groups[0]] == [f"input/f{f:02d}/object" for f in range(GRID.f)]
    assert [names[g[0]] for g in groups[1:]] == labels[1:]


def test_the_key_maps_config_projects_its_size():
    cfg = load_config(ROOT / "configs" / "e3r_key_maps.yaml")
    a = cfg["hooks"]["attention_groups"]
    assert attention_groups.settings(a)["key_maps"]["keys"] == "input_object"
    want = (11 * 30 * (1 + 21) * 42 * 1560 * 2       # key maps: 11 steps x 30 blocks x 22 key sets x every token
            + 11 * 30 * (30 + 5) * 42 * 1560 * 2)    # hop maps: 1-30 hops and the 5-region two-hop split
    assert attention_groups.projected_bytes(a, 50) == want
    assert not any(attention_groups.settings(a)[c] for c in ("masses", "maps", "head_maps", "states"))


def test_hop_maps_need_every_block():
    s = attention_groups.settings({"hop_maps": {"steps": [0]}})
    assert s["hop_maps"] == {"steps": [0], "blocks": "all", "max_hops": None}
    assert attention_groups.max_hops(s, 30) == 30
    with pytest.raises(ValueError, match="every block"):
        attention_groups.settings({"hop_maps": {"blocks": [18]}})
    with pytest.raises(ValueError, match="max_hops"):
        attention_groups.settings({"hop_maps": {"max_hops": 1}})


def test_the_two_hop_regions_split_every_token():
    groups = token_groups(object_grid(), object_grid(), GRID, near_radius=2)
    r = attention_groups.via_regions(groups, GRID.f, hidden_frames=[19, 20])
    labels = group_labels(GRID.f)
    want = {"generated/f03/object": 0, "generated/f19/object": 1, "generated/f03/near": 2,
            "generated/f20/background": 2, "input/f03/object": 3, "input/f19/near": 4, "input/f00/background": 4}
    for label, region in want.items():
        assert set(r[groups == labels.index(label)]) == {region}
    assert set(r) == set(range(len(attention_groups.VIA_REGIONS)))


def _tracer_brute_force(A, u, regions, n, k):
    """Mean over every choice of k of the first n blocks of A_bk ... A_b1 u; with regions, the two-hop split."""
    from itertools import combinations

    import torch
    picks = list(combinations(range(n), k))
    if regions is None:
        out = torch.zeros_like(u)
        for chosen in picks:
            v = u
            for b in chosen:
                v = A[b] @ v
            out += v
        return out / len(picks)
    return torch.stack([sum(A[b2] @ ((regions == r).double() * (A[b1] @ u)) for b1, b2 in picks) / len(picks)
                        for r in range(5)], 1)


def test_the_hop_tracer_counts_every_path_and_its_sum_is_the_rollout():
    """Exact hop counts against brute force over every choice of blocks, on random row-stochastic attention; weighting
    them by C(n, k) / 2^n gives back the rollout (0.5 I + 0.5 A_b) ... u."""
    torch = pytest.importorskip("torch")
    from math import comb

    gen = torch.Generator().manual_seed(0)
    S, n_blocks = 40, 6
    A = [torch.softmax(3 * torch.randn(S, S, generator=gen, dtype=torch.float64), -1) for _ in range(n_blocks)]
    u = (torch.rand(S, generator=gen) < 0.2).double()
    regions = torch.randint(0, 5, (S,), generator=gen)
    tracer = attention_groups.HopTracer(u.float(), regions, max_hops=n_blocks)
    rollout = u.clone()
    for b in range(n_blocks):
        attended = A[b].float() @ tracer.columns()
        tracer.update(attended)
        rollout = 0.5 * rollout + 0.5 * A[b] @ rollout
        snap = tracer.snapshot().double() * u.sum() / S                    # back to amounts
        n = b + 1
        for k in range(1, n_blocks + 1):
            if k > n:
                assert torch.isnan(snap[:, k - 1]).all()
            else:
                torch.testing.assert_close(snap[:, k - 1], _tracer_brute_force(A, u, None, n, k), rtol=1e-4, atol=1e-6)
        if n >= 2:
            want = _tracer_brute_force(A, u, regions, n, 2)
            torch.testing.assert_close(snap[:, n_blocks:], want, rtol=1e-4, atol=1e-6)
        else:
            assert torch.isnan(snap[:, n_blocks:]).all()
        T = [u] + [snap[:, k - 1] for k in range(1, n + 1)]
        torch.testing.assert_close(sum(comb(n, k) * T[k] for k in range(n + 1)) / 2 ** n, rollout, rtol=1e-4, atol=1e-6)
    tracer.reset()
    assert tracer.n == 0 and torch.equal(tracer.T[:, 0], u.float()) and not tracer.T[:, 1:].any()


def test_the_shipped_config_projects_its_size():
    cfg = load_config(ROOT / "configs" / "e3_maps.yaml")
    a = cfg["hooks"]["attention_groups"]
    G, keys = 126, 21 * 1560
    want = (27 * 30 * 12 * G * G * 4 * 2            # masses + value-weighted masses, float32, 27 steps
            + 11 * 30 * 63 * 2 * keys * 2            # head-averaged maps, float16
            + 6 * 30 * 5 * 12 * keys * 2             # per-head maps, 5 hidden-frame object groups
            + 11 * 30 * G * 1536 * 4 * 2)            # residual + attention write means, float32
    assert attention_groups.projected_bytes(a, 50, head_map_groups=5) == want
    assert attention_groups.projected_bytes(a, 50) > want     # without the case: every frame, an upper bound


def test_a_clip_is_sized_by_its_own_hidden_frames():
    from vmem.experiments.run import clip_log_bytes

    cfg = load_config(ROOT / "configs" / "e3_maps.yaml")
    kept = Case("k", "static", "dev", "p", "v.mp4", "c.npy", hidden_frames="63-80")   # latent frames 16-20
    lost = Case("l", "static", "dev", "p", "v.mp4", "c.npy", hidden_frames="58-80")   # latent frames 15-20
    a = cfg["hooks"]["attention_groups"]
    assert clip_log_bytes(cfg, kept) == attention_groups.projected_bytes(a, 50, head_map_groups=5)
    assert clip_log_bytes(cfg, lost) == attention_groups.projected_bytes(a, 50, head_map_groups=6)


# ----------------------------------------------------------------- a case
def test_a_case_gets_groups_from_its_own_masks(tmp_path):
    """Generated-side groups from the reference mask, input-side from the input mask (rule 12: logging)."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.data.cases import load_cases
    from vmem.data.inputs import load_mask
    from vmem.data.tokens import latent_frames_from_video_frames, mask_to_token_grid, parse_frame_ranges
    from vmem.models.recammaster import build_token_info

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = {"hooks": {"attention_groups": {"near_radius": 2, "max_queries_per_group": 64, "masses": {"steps": [0]}}}}
    info = build_token_info(case, cfg, GRID)
    want = token_groups(mask_to_token_grid(load_mask(case.reference_mask, GRID), GRID),
                        mask_to_token_grid(load_mask(case.source_mask, GRID), GRID), GRID, near_radius=2)
    assert np.array_equal(info.groups, want)
    assert np.array_equal(info.group_queries, sample_group_queries(want, 64, seed=0))
    assert info.hidden_latent == latent_frames_from_video_frames(parse_frame_ranges(case.hidden_frames), GRID)
