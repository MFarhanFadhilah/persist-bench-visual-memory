"""steer_direction (E3U): the token sets, the edit itself, and the hook on the CPU stand-in."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data.tokens import TokenGrid, steer_token_sets  # noqa: E402
from vmem.models import steering  # noqa: E402

GRID = TokenGrid(num_video_frames=13, height=128, width=160)     # 4 latent frames of 8 x 10 tokens
F, PER = GRID.f, GRID.per_frame


def object_grid():
    g = np.zeros((F, GRID.h, GRID.w), bool)
    g[:2, 3:5, 3:5] = True                                         # the input shows it in frames 0-1
    return g


# ----------------------------------------------------------------- token sets
def test_token_sets_come_from_the_hidden_frames_and_the_input_mask():
    sets = steer_token_sets(object_grid(), GRID, hidden_latent=[2, 3])
    assert np.array_equal(sets["edit"], np.arange(2 * PER, 4 * PER))                 # generated half, frames 2-3
    assert (sets["object"] >= F * PER).all() and (sets["background"] >= F * PER).all()
    assert np.array_equal(sets["object"], F * PER + np.flatnonzero(object_grid().reshape(-1)))
    frames = (np.concatenate([sets["near"], sets["background"]]) - F * PER) // PER
    assert set(frames.tolist()) == {0, 1}                          # only the input frames that show the object
    assert not set(sets["object"]) & set(sets["near"]) and not set(sets["near"]) & set(sets["background"])
    assert len(sets["near"]) == 2 * (6 * 6 - 4)                    # the 2x2 object grown by 2, minus itself
    assert np.array_equal(sets["input"], np.arange(F * PER, 2 * F * PER))


def test_token_set_refusals():
    with pytest.raises(ValueError, match="hidden_frames"):
        steer_token_sets(object_grid(), GRID, hidden_latent=[])
    with pytest.raises(ValueError, match="no object tokens"):
        steer_token_sets(np.zeros((F, GRID.h, GRID.w), bool), GRID, hidden_latent=[3])


def test_a_case_gets_its_steer_sets_from_the_input_view_only(tmp_path):
    """The reference mask changes nothing (AGENTS.md rule 12)."""
    pytest.importorskip("torch")
    import dataclasses

    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.data.cases import load_cases
    from vmem.models.recammaster import build_token_info

    grid = TokenGrid()
    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = {"hooks": {"ablation": {"mode": "steer_direction", "blocks": [12], "gain": 0.0}}}
    info = build_token_info(case, cfg, grid)
    without_reference = build_token_info(dataclasses.replace(case, reference_mask=None), cfg, grid)
    for name, idx in info.steer.items():
        assert np.array_equal(idx, without_reference.steer[name]), name
    with pytest.raises(ValueError, match="hidden_frames"):
        build_token_info(dataclasses.replace(case, hidden_frames=""), cfg, grid)
    with pytest.raises(ValueError, match="source_mask"):
        build_token_info(dataclasses.replace(case, source_mask=None), cfg, grid)


# ----------------------------------------------------------------- settings
def test_settings_defaults_and_refusals():
    s = steering.settings({"gain": 0.0})
    assert (s.direction, s.gain, s.add, s.clamp, s.near_radius) == ("object", 0.0, 0.0, (1.0, 99.0), 2)
    assert not s.amplifies and steering.settings({"gain": 2}).amplifies and steering.settings({"add": 1}).amplifies
    assert steering.settings({"gain": 2, "clamp": None}).clamp is None
    for bad, match in [({}, "baseline"), ({"gain": 1.0, "add": 0.0}, "baseline"), ({"gain": -1}, "gain"),
                       ({"gain": 0, "direction": "reference"}, "direction"), ({"gain": 2, "clamp": [99, 1]}, "clamp"),
                       ({"gain": 2, "clamp": 5}, "clamp"), ({"gain": 0, "near_radius": 0}, "near_radius")]:
        with pytest.raises(ValueError, match=match):
            steering.settings(bad)


# ----------------------------------------------------------------- the edit
def _stream(seed=0, width=24):
    """A [1, 2F*PER, width] stream whose input object sits well apart from the background."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 2 * F * PER, width, generator=g)
    sets = steer_token_sets(object_grid(), GRID, hidden_latent=[2, 3])
    x[0, sets["object"]] += 3.0 * torch.linspace(-1, 1, width)                     # a planted object direction
    x[0, sets["edit"][:20]] += 1.5 * torch.linspace(-1, 1, width)                  # some hidden tokens carry it
    return x, {k: torch.as_tensor(v) for k, v in sets.items()}


def _parts(x, tokens, direction="object"):
    torch = pytest.importorskip("torch")
    bg = x[0, tokens["background"]].mean(0)
    u = x[0, tokens[direction]].mean(0) - bg
    d = u / u.norm()
    h = x[0, tokens["edit"]] - bg
    s = h @ d
    return s, h - s[:, None] * d, d, torch


def test_mute_zeroes_the_component_and_touches_nothing_else():
    x, tokens = _stream()
    new, (rec,) = steering.steer(x, tokens, steering.settings({"gain": 0.0}))
    s_new, rest_new, _, torch = _parts(new, tokens)
    s_old, rest_old, _, _ = _parts(x, tokens)
    assert torch.allclose(s_new, torch.zeros_like(s_new), atol=1e-5)
    assert torch.allclose(rest_new, rest_old, atol=1e-5)                    # orthogonal part unchanged
    untouched = torch.ones(x.shape[1], dtype=torch.bool)
    untouched[tokens["edit"]] = False
    assert torch.equal(new[0, untouched], x[0, untouched])                  # input and visible frames bit-identical
    assert rec["s_after"] == pytest.approx(0.0, abs=1e-5) and rec["clamped"] == 0.0
    assert rec["s_before"] == pytest.approx(float(s_old.mean()), rel=1e-5)
    assert torch.equal(x, _stream()[0])                                     # the input tensor is not modified


def test_excite_scales_the_component_and_the_clamp_bounds_it():
    x, tokens = _stream()
    s_old, rest_old, d, torch = _parts(x, tokens)
    free, (rec_free,) = steering.steer(x, tokens, steering.settings({"gain": 3.0, "clamp": None}))
    assert torch.allclose(_parts(free, tokens)[0], 3.0 * s_old, atol=1e-4)
    assert rec_free["clamped"] == 0.0

    bounded, (rec,) = steering.steer(x, tokens, steering.settings({"gain": 3.0, "clamp": [1, 99]}))
    s_new, rest_new, _, _ = _parts(bounded, tokens)
    bg = x[0, tokens["background"]].mean(0)
    spread = (x[0, tokens["input"]] - bg) @ d
    lo, hi = torch.quantile(spread, torch.tensor([0.01, 0.99]))
    assert (s_new <= torch.maximum(hi, s_old) + 1e-4).all() and (s_new >= torch.minimum(lo, s_old) - 1e-4).all()
    assert (s_new.abs() >= s_old.abs() - 1e-4).all()                       # never pulled back past its own s
    assert 0.0 < rec["clamped"] <= 1.0
    assert torch.allclose(rest_new, rest_old, atol=1e-4)


def test_add_injects_the_input_objects_contrast():
    x, tokens = _stream()
    s_old, _, d, torch = _parts(x, tokens)
    new, (rec,) = steering.steer(x, tokens, steering.settings({"add": 1.0, "clamp": None}))
    bg = x[0, tokens["background"]].mean(0)
    s_object = float(((x[0, tokens["object"]] - bg) @ d).mean())
    assert rec["s_object"] == pytest.approx(s_object, rel=1e-5)
    assert torch.allclose(_parts(new, tokens)[0], s_old + s_object, atol=1e-4)


def test_controls_use_their_own_direction():
    x, tokens = _stream()
    near, _ = steering.steer(x, tokens, steering.settings({"gain": 0.0, "direction": "near"}))
    s_near, _, _, torch = _parts(near, tokens, "near")
    assert torch.allclose(s_near, torch.zeros_like(s_near), atol=1e-5)

    r = steering.random_direction(x.shape[-1], seed=0, block=12)
    assert float(r.norm()) == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(r, steering.random_direction(x.shape[-1], seed=0, block=12))
    assert not torch.equal(r, steering.random_direction(x.shape[-1], seed=0, block=13))
    rand, _ = steering.steer(x, tokens, steering.settings({"gain": 0.0, "direction": "random"}), r)
    bg = x[0, tokens["background"]].mean(0)
    assert torch.allclose((rand[0, tokens["edit"]] - bg) @ r, torch.zeros(len(tokens["edit"])), atol=1e-5)
    with pytest.raises(ValueError, match="random_dir"):
        steering.steer(x, tokens, steering.settings({"gain": 0.0, "direction": "random"}))


def test_a_degenerate_direction_leaves_the_stream_alone():
    torch = pytest.importorskip("torch")
    sets = steer_token_sets(object_grid(), GRID, hidden_latent=[3])
    x = torch.ones(1, 2 * F * PER, 8)
    new, (rec,) = steering.steer(x, {k: torch.as_tensor(v) for k, v in sets.items()},
                                 steering.settings({"gain": 0.0}))
    assert torch.equal(new, x) and rec == {"u_norm": 0.0}


# ----------------------------------------------------------------- the hook, on the stand-in
def _stand_in_tokens():
    from vmem.models.hooks import TokenInfo
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH

    grid = TokenGrid(num_video_frames=81, height=LATENT_HEIGHT * 16, width=LATENT_WIDTH * 16)
    obj = np.zeros((grid.f, grid.h, grid.w), bool)
    obj[:13, 2:4, 3:6] = True                                      # the input shows it in latent frames 0-12
    sets = steer_token_sets(obj, grid, hidden_latent=[16, 17, 18, 19, 20])
    return TokenInfo(num_frames=grid.f, per_frame=grid.per_frame, query_idx=np.arange(1),
                     query_frame=np.zeros(1, int), steer=sets)


def test_the_steering_hook_runs_logs_and_undoes_itself_on_the_stand_in(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.config import load_config
    from vmem.data.cases import load_cases
    from vmem.models.hooks import STEER_LOG_COLUMNS, HookManager
    from vmem.models.recammaster import generate
    from vmem.models.tiny_recammaster import load_pipeline

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = load_config(ROOT / "configs" / "rehearse.yaml")
    cfg["sampling"]["steps"] = 3
    pipe, _ = load_pipeline(cfg)

    def as_array(imgs):
        return np.stack([np.asarray(im, dtype=np.float32) for im in imgs])

    base = as_array(generate(pipe, case, cfg, None)[0])
    abl = {"mode": "steer_direction", "gain": 0.0, "blocks": {"start": 12, "end": 24}, "steps": {"start": 1, "end": 3}}
    with pytest.warns(UserWarning, match="steer_direction"):
        hooks = HookManager(pipe, {"ablation": abl}, 3, _stand_in_tokens())
    try:
        muted = as_array(generate(pipe, case, cfg, hooks)[0])
        described = hooks.describe()["ablation"]
        logged = hooks.export_arrays()
    finally:
        hooks.remove()
    again = as_array(generate(pipe, case, cfg, None)[0])
    assert not np.allclose(muted, base)
    np.testing.assert_array_equal(again, base)                     # every patch undone

    log = logged["steer_log"]
    assert list(logged["steer_log_columns"]) == list(STEER_LOG_COLUMNS)
    assert len(log) == 12 * 2 * 2                                  # 12 blocks x steps 1-2 x both CFG branches
    assert set(log[:, 0]) == {1, 2} and set(log[:, 1]) == set(range(12, 24)) and set(log[:, 2]) == {0, 1}
    np.testing.assert_allclose(log[:, 5], 0.0, atol=1e-5)          # s after the mute
    assert described["direction"] == "object" and described["gain"] == 0.0
    assert described["blocks"] == list(range(12, 24))
    assert described["num_ablated_tokens"] == 5 * 60 and described["num_steered_calls"] == 48


def test_steering_settings_are_checked():
    pytest.importorskip("torch")
    from vmem.models.hooks import HookManager
    from vmem.models.tiny_recammaster import load_pipeline

    pipe, _ = load_pipeline({"model": {}})
    with pytest.raises(ValueError, match="hidden frames and input mask"):
        HookManager(pipe, {"ablation": {"mode": "steer_direction", "blocks": [12], "gain": 0.0}}, 2, None)
    with pytest.raises(ValueError, match="baseline"):
        HookManager(pipe, {"ablation": {"mode": "steer_direction", "blocks": [12]}}, 2, _stand_in_tokens())
    with pytest.raises(ValueError, match="token_mask"):
        HookManager(pipe, {"ablation": {"mode": "steer_direction", "blocks": [12], "gain": 0.0,
                                        "token_mask": "hidden_target"}}, 2, _stand_in_tokens())
    with pytest.raises(ValueError, match="apply to steer_direction only"):
        HookManager(pipe, {"ablation": {"mode": "zero_branch", "blocks": [0], "gain": 2.0}}, 2, None)
