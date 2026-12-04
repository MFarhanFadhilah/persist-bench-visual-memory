"""Token sets for mask_object_attention: which queries and which keys, from the input view only (rule 12)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data.tokens import TokenGrid, knockout_keys  # noqa: E402

GRID = TokenGrid(num_video_frames=13, height=64, width=80)      # 4 latent frames of 4 x 5 tokens
F, PER = GRID.f, GRID.per_frame


def object_grid():
    g = np.zeros((F, GRID.h, GRID.w), bool)
    g[:2, 1:3, 1:3] = True                                         # the input shows it in frames 0-1
    return g


def test_object_keys_are_the_input_objects_tokens():
    keys = knockout_keys(object_grid(), GRID, "input_object")
    assert (keys >= F * PER).all()                                 # input half of the sequence
    want = np.flatnonzero(object_grid().reshape(-1)) + F * PER
    assert np.array_equal(keys, want)


def test_random_keys_match_the_object_frame_by_frame_and_avoid_it():
    obj = object_grid()
    keys = knockout_keys(obj, GRID, "random_input", seed=3)
    local = keys - F * PER
    frames, cells = local // PER, local % PER
    assert np.array_equal(np.bincount(frames, minlength=F), obj.reshape(F, -1).sum(1))   # same count per frame
    assert not obj.reshape(F, -1)[frames, cells].any()                                    # never on the object
    assert np.array_equal(keys, knockout_keys(obj, GRID, "random_input", seed=3))         # reproducible
    assert not np.array_equal(keys, knockout_keys(obj, GRID, "random_input", seed=4))


def test_refusals():
    with pytest.raises(ValueError, match="no object tokens"):
        knockout_keys(np.zeros((F, GRID.h, GRID.w), bool), GRID)
    with pytest.raises(ValueError, match="input_object or random_input"):
        knockout_keys(object_grid(), GRID, "reference_object")


def test_a_case_gets_its_knockout_sets_from_the_input_view_only(tmp_path):
    """Hidden frames choose the queries, the input mask the keys; the reference mask changes nothing (rule 12)."""
    pytest.importorskip("torch")
    import dataclasses

    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.data.cases import load_cases
    from vmem.data.inputs import load_mask
    from vmem.data.tokens import latent_frames_from_video_frames, mask_to_token_grid, parse_frame_ranges
    from vmem.models.recammaster import build_token_info

    grid = TokenGrid()
    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = {"hooks": {"ablation": {"mode": "mask_object_attention", "blocks": [18], "keys": "input_object"}}}
    info = build_token_info(case, cfg, grid)
    hidden = latent_frames_from_video_frames(parse_frame_ranges(case.hidden_frames), grid)
    assert np.array_equal(info.ablation_tokens, np.concatenate([np.arange(k * grid.per_frame, (k + 1) * grid.per_frame)
                                                                for k in hidden]))
    src = mask_to_token_grid(load_mask(case.source_mask, grid), grid)
    assert np.array_equal(info.ablation_keys, knockout_keys(src, grid, "input_object"))
    without_reference = build_token_info(dataclasses.replace(case, reference_mask=None), cfg, grid)
    assert np.array_equal(without_reference.ablation_tokens, info.ablation_tokens)
    assert np.array_equal(without_reference.ablation_keys, info.ablation_keys)
    with pytest.raises(ValueError, match="hidden_frames"):
        build_token_info(dataclasses.replace(case, hidden_frames=""), cfg, grid)


def test_the_knockout_runs_and_undoes_itself_on_the_stand_in(tmp_path):
    """The HookManager path on the CPU stand-in (60 tokens per latent frame): the output changes while the knockout
    is attached and is back to the baseline after it is removed. Token sets are given in the stand-in's grid; the
    real model's grid is covered by the block-level tests in tests/test_ablation.py."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.config import load_config
    from vmem.data.cases import load_cases
    from vmem.models.hooks import HookManager, TokenInfo
    from vmem.models.recammaster import generate
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH, load_pipeline

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = load_config(ROOT / "configs" / "rehearse.yaml")
    cfg["sampling"]["steps"] = 3
    pipe, _ = load_pipeline(cfg)
    per, frames = LATENT_HEIGHT * LATENT_WIDTH, 21
    tokens = TokenInfo(num_frames=frames, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                       ablation_tokens=np.arange(16 * per, 21 * per),
                       ablation_keys=frames * per + np.arange(0, 12 * per, 3))

    def as_array(imgs):
        return np.stack([np.asarray(im, dtype=np.float32) for im in imgs])

    base = as_array(generate(pipe, case, cfg, None)[0])
    hooks = HookManager(pipe, {"ablation": {"mode": "mask_object_attention", "blocks": [0, 1], "steps": "all"}},
                        3, tokens)
    try:
        cut = as_array(generate(pipe, case, cfg, hooks)[0])
    finally:
        hooks.remove()
    again = as_array(generate(pipe, case, cfg, None)[0])
    assert not np.allclose(cut, base)
    np.testing.assert_array_equal(again, base)


def test_knockout_settings_are_checked(tmp_path):
    pytest.importorskip("torch")
    from vmem.models.hooks import HookManager, TokenInfo
    from vmem.models.tiny_recammaster import load_pipeline

    pipe, _ = load_pipeline({"model": {}})
    tokens = TokenInfo(num_frames=21, per_frame=1560, query_idx=np.arange(3), query_frame=np.zeros(3, int),
                       ablation_tokens=np.arange(5), ablation_keys=np.arange(32760, 32770))
    with pytest.raises(ValueError, match="ablation.keys must be one of"):
        HookManager(pipe, {"ablation": {"mode": "mask_object_attention", "blocks": [0], "keys": "reference"}},
                    2, tokens)
    with pytest.raises(ValueError, match="applies to mask_object_attention and boost_key_attention only"):
        HookManager(pipe, {"ablation": {"mode": "zero_branch", "blocks": [0], "keys": "input_object"}},
                    2, tokens)
    with pytest.raises(ValueError, match="needs the case's"):
        HookManager(pipe, {"ablation": {"mode": "mask_object_attention", "blocks": [0]}}, 2, None)


def test_boost_queries_are_generated_frame_0_at_the_input_objects_frame_0_position():
    """The boost's queries are output frame-0 tokens where the input mask has the object in frame 0 (rule 12)."""
    from vmem.data.tokens import boost_queries

    grid = TokenGrid()
    src = np.zeros((grid.f, grid.h, grid.w), bool)
    src[0, 3:5, 10:13] = True                                   # the object in input frame 0
    src[1, 20:22, 40:42] = True                                 # elsewhere later: not a query
    got = boost_queries(src, grid)
    want = np.sort(np.array([grid.token(0, i, j) for i in (3, 4) for j in (10, 11, 12)]))
    assert np.array_equal(got, want)
    assert got.max() < grid.per_frame                            # all in generated frame 0
    with pytest.raises(ValueError, match="frame 0"):
        boost_queries(np.zeros((grid.f, grid.h, grid.w), bool), grid)


def test_a_case_gets_its_boost_sets_from_the_input_view_only(tmp_path):
    pytest.importorskip("torch")
    import dataclasses

    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.data.cases import load_cases
    from vmem.data.inputs import load_mask
    from vmem.data.tokens import boost_queries, mask_to_token_grid
    from vmem.models.recammaster import build_token_info

    grid = TokenGrid()
    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = {"hooks": {"ablation": {"mode": "boost_key_attention", "blocks": [1], "keys": "input_object",
                                  "target_ratio": 3.5}}}
    info = build_token_info(case, cfg, grid)
    src = mask_to_token_grid(load_mask(case.source_mask, grid), grid)
    assert np.array_equal(info.boost_tokens, boost_queries(src, grid))
    assert np.array_equal(info.ablation_keys, knockout_keys(src, grid, "input_object"))
    without_reference = build_token_info(dataclasses.replace(case, reference_mask=None), cfg, grid)
    assert np.array_equal(without_reference.boost_tokens, info.boost_tokens)


def test_the_boost_runs_and_undoes_itself_on_the_stand_in(tmp_path):
    """HookManager path on the CPU stand-in with target_ratio: the output changes while the boost is attached, the
    record carries the derived target mass, and the baseline is back after removal."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.config import load_config
    from vmem.data.cases import load_cases
    from vmem.models.hooks import HookManager, TokenInfo
    from vmem.models.recammaster import generate
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH, load_pipeline

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = load_config(ROOT / "configs" / "rehearse.yaml")
    cfg["sampling"]["steps"] = 3
    pipe, _ = load_pipeline(cfg)
    per, frames = LATENT_HEIGHT * LATENT_WIDTH, 21
    keys = frames * per + np.arange(0, 12 * per, 3)
    tokens = TokenInfo(num_frames=frames, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                       ablation_keys=keys, boost_tokens=np.arange(0, 20))

    def as_array(imgs):
        return np.stack([np.asarray(im, dtype=np.float32) for im in imgs])

    base = as_array(generate(pipe, case, cfg, None)[0])
    hooks = HookManager(pipe, {"ablation": {"mode": "boost_key_attention", "blocks": [1], "steps": "all",
                                            "target_ratio": 3.5}}, 3, tokens)
    try:
        boosted = as_array(generate(pipe, case, cfg, hooks)[0])
        record = hooks.describe()["ablation"]["boost"]
    finally:
        hooks.remove()
    again = as_array(generate(pipe, case, cfg, None)[0])
    assert not np.allclose(boosted, base)
    np.testing.assert_array_equal(again, base)
    assert record["num_query_tokens"] == 20 and record["num_key_tokens"] == len(keys)
    assert abs(record["target_mass"] - 3.5 * len(keys) / (2 * frames * per)) < 1e-9
    audit = record["audit"]                                       # one entry per boosted call: block x step x branch
    assert len(audit) == 3 * 2 and {a["block"] for a in audit} == {1} and {a["step"] for a in audit} == {0, 1, 2}
    assert all(a["n_chosen"] == 20 for a in audit)
    assert all(a["chosen_after"] >= a["chosen_before"] - 1e-6 for a in audit)
    assert all(abs(a["chosen_after"] - max(a["chosen_before"], record["target_mass"])) < 0.05 or
               a["chosen_after"] >= record["target_mass"] - 0.05 for a in audit)
    with pytest.raises(ValueError, match="exactly one of target_ratio"):
        HookManager(pipe, {"ablation": {"mode": "boost_key_attention", "blocks": [1]}}, 3, tokens)


def test_boost_selection_settings_reach_the_record(tmp_path):
    pytest.importorskip("torch")
    from vmem.models.hooks import HookManager, TokenInfo
    from vmem.models.tiny_recammaster import load_pipeline

    pipe, _ = load_pipeline({"model": {}})
    tokens = TokenInfo(num_frames=21, per_frame=60, query_idx=np.arange(3), query_frame=np.zeros(3, int),
                       ablation_keys=21 * 60 + np.arange(0, 600, 3), boost_tokens=np.arange(0, 12))
    hooks = HookManager(pipe, {"ablation": {"mode": "boost_key_attention", "blocks": [2, 3], "steps": [0, 1, 2],
                                            "queries": "top_per_frame", "target_ratio": 7.0, "rest_ratio": 1.0}},
                        3, tokens)
    try:
        rec = hooks.describe()["ablation"]["boost"]
    finally:
        hooks.remove()
    share = 200 / (2 * 21 * 60)
    assert rec["selection"]["queries"] == "top_per_frame" and rec["selection"]["top_per_frame"] == 12
    assert abs(rec["target_mass"] - 7.0 * share) < 1e-9 and abs(rec["selection"]["rest_mass"] - share) < 1e-9
    with pytest.raises(ValueError, match="ablation.queries must be"):
        HookManager(pipe, {"ablation": {"mode": "boost_key_attention", "blocks": [2], "queries": "everything",
                                        "target_ratio": 7.0}}, 3, tokens)


def test_contiguous_boost_settings_reach_the_record_and_run_on_the_stand_in(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.config import load_config
    from vmem.data.cases import load_cases
    from vmem.models.hooks import HookManager, TokenInfo
    from vmem.models.recammaster import generate
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH, load_pipeline

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = load_config(ROOT / "configs" / "rehearse.yaml")
    cfg["sampling"]["steps"] = 3
    pipe, _ = load_pipeline(cfg)
    per, frames = LATENT_HEIGHT * LATENT_WIDTH, 21
    keys = frames * per + np.arange(0, 12 * per, 3)
    tokens = TokenInfo(num_frames=frames, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                       ablation_keys=keys, boost_tokens=np.arange(0, 20), height=LATENT_HEIGHT, width=LATENT_WIDTH)

    def as_array(imgs):
        return np.stack([np.asarray(im, dtype=np.float32) for im in imgs])

    base = as_array(generate(pipe, case, cfg, None)[0])
    hooks = HookManager(pipe, {"ablation": {"mode": "boost_key_attention", "blocks": [2, 3], "steps": [0, 1],
                                            "queries": "contiguous", "target_ratio": 7.0, "rest_ratio": 1.0,
                                            "seed_fraction": 0.5, "grow_fraction": 0.2, "floor_ratio": 1.0,
                                            "min_structure_ratio": 1.0}}, 3, tokens)
    try:
        boosted = as_array(generate(pipe, case, cfg, hooks)[0])
        rec = hooks.describe()["ablation"]["boost"]
    finally:
        hooks.remove()
    again = as_array(generate(pipe, case, cfg, None)[0])
    assert not np.allclose(boosted, base)
    np.testing.assert_array_equal(again, base)
    assert rec["selection"]["queries"] == "contiguous" and rec["selection"]["seed_fraction"] == 0.5
    assert len(rec["audit"]) == 2 * 2 * 2 and all("n_chosen" in a for a in rec["audit"])   # blocks x steps x passes
    assert rec["selection"]["min_structure_ratio"] == 1.0 and rec["selection"]["floor_ratio"] == 1.0
    share = len(keys) / (2 * frames * per)
    assert abs(rec["target_mass"] - 7.0 * share) < 1e-9 and abs(rec["selection"]["rest_mass"] - share) < 1e-9


def test_oracle_queries_are_the_generated_tokens_inside_the_reference_mask():
    from vmem.data.tokens import oracle_queries

    grid = TokenGrid()
    ref = np.zeros((grid.f, grid.h, grid.w), bool)
    ref[0, 5, 7] = True
    ref[3, 10:12, 20] = True
    got = oracle_queries(ref, grid)
    want = np.sort([grid.token(0, 5, 7), grid.token(3, 10, 20), grid.token(3, 11, 20)])
    assert np.array_equal(got, want) and got.max() < grid.f * grid.per_frame          # generated video only
    with pytest.raises(ValueError, match="no oracle queries"):
        oracle_queries(np.zeros_like(ref), grid)


def test_reference_footprint_queries_need_the_oracle_flag(tmp_path):
    """Rule 12: the reference mask may change what is generated only in a run that says it is an oracle."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.data.cases import load_cases
    from vmem.data.inputs import load_mask
    from vmem.data.tokens import mask_to_token_grid, oracle_queries
    from vmem.models.recammaster import build_token_info

    grid = TokenGrid()
    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    abl = {"mode": "boost_key_attention", "blocks": [18], "keys": "input_object", "target_ratio": 7.0,
           "queries": "reference_footprint"}
    with pytest.raises(ValueError, match="rule 12"):
        build_token_info(case, {"hooks": {"ablation": abl}}, grid)
    info = build_token_info(case, {"hooks": {"ablation": {**abl, "oracle": True}}}, grid)
    ref = mask_to_token_grid(load_mask(case.reference_mask, grid), grid)
    assert np.array_equal(info.oracle_tokens, oracle_queries(ref, grid))
    plain = build_token_info(case, {"hooks": {"ablation": {**abl, "queries": "input_frame0_position"}}}, grid)
    assert plain.oracle_tokens is None                                                  # never built otherwise


def test_the_oracle_boost_runs_records_itself_and_undoes_itself_on_the_stand_in(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.config import load_config
    from vmem.data.cases import load_cases
    from vmem.models.hooks import HookManager, TokenInfo
    from vmem.models.recammaster import generate
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH, load_pipeline

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    cfg = load_config(ROOT / "configs" / "rehearse.yaml")
    cfg["sampling"]["steps"] = 3
    pipe, _ = load_pipeline(cfg)
    per, frames = LATENT_HEIGHT * LATENT_WIDTH, 21
    keys = frames * per + np.arange(0, 12 * per, 3)
    oracle = np.concatenate([f * per + np.arange(10, 16) for f in range(frames)])        # a footprint in every frame
    tokens = TokenInfo(num_frames=frames, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                       ablation_keys=keys, boost_tokens=np.arange(0, 6), oracle_tokens=oracle,
                       height=LATENT_HEIGHT, width=LATENT_WIDTH)
    abl = {"mode": "boost_key_attention", "blocks": [1, 2], "steps": "all", "queries": "reference_footprint",
           "target_ratio": 7.0, "rest_ratio": 1.0, "audit": [0, 2]}
    with pytest.raises(ValueError, match="rule 12"):
        HookManager(pipe, {"ablation": abl}, 3, tokens)
    with pytest.raises(ValueError, match="oracle applies to queries: reference_footprint only"):
        HookManager(pipe, {"ablation": {**abl, "queries": "input_frame0_position", "oracle": True}}, 3, tokens)

    def as_array(imgs):
        return np.stack([np.asarray(im, dtype=np.float32) for im in imgs])

    base = as_array(generate(pipe, case, cfg, None)[0])
    hooks = HookManager(pipe, {"ablation": {**abl, "oracle": True}}, 3, tokens)
    try:
        boosted = as_array(generate(pipe, case, cfg, hooks)[0])
        rec = hooks.describe()["ablation"]["boost"]
    finally:
        hooks.remove()
    again = as_array(generate(pipe, case, cfg, None)[0])
    assert not np.allclose(boosted, base)
    np.testing.assert_array_equal(again, base)
    assert rec["oracle"] is True and rec["selection"]["queries"] == "reference_footprint"
    assert rec["selection"]["num_queries"] == len(oracle) and rec["selection"]["frames_with_queries"] == list(range(21))
    audit = rec["audit"]
    assert {a["step"] for a in audit} == {0, 2} and len(audit) == 2 * 2 * 2              # audit steps x blocks x passes
    assert all(a["n_chosen"] == len(oracle) for a in audit)
    assert all(a["chosen_after"] >= a["chosen_before"] - 1e-6 for a in audit)
