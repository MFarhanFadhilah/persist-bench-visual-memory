"""Sweep expansion and the disk pre-flight: pure logic, no torch, no model.

These run on a laptop, which is the point: a sweep's shape and its cost have to be checkable before
a GPU is rented.
"""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.config import load_config  # noqa: E402
from vmem.experiments.run import expand_conditions  # noqa: E402
from vmem.experiments.sweep import (  # noqa: E402
    block_sets,
    condition_name,
    disk_shortfalls,
    projected_output_bytes,
    resolve_mode,
    sweep_conditions,
)


# ----------------------------------------------------------------- names and block sets
def test_condition_names_carry_the_blocks():
    assert condition_name("ablate", [7]) == "ablate_b07"
    assert condition_name("ablate", [0, 1, 2]) == "ablate_b00-02"
    assert condition_name("ablate", [27, 28, 29]) == "ablate_b27-29"


def test_blocks_sweep_is_one_condition_per_block():
    sets = block_sets({"type": "blocks", "num_blocks": 30})
    assert len(sets) == 30 and sets[0] == [0] and sets[-1] == [29]


def test_groups_cover_every_block_exactly_once():
    sets = block_sets({"type": "block_groups", "num_blocks": 30, "group_size": 3})
    assert len(sets) == 10
    assert [b for group in sets for b in group] == list(range(30))


def test_a_group_size_that_does_not_divide_keeps_the_remainder():
    sets = block_sets({"type": "block_groups", "num_blocks": 10, "group_size": 4})
    assert sets == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_blocks_can_be_restricted_for_a_rehearsal():
    sets = block_sets({"type": "blocks", "num_blocks": 30, "blocks": "0-3"})
    assert sets == [[0], [1], [2], [3]]


def test_unknown_sweep_type_is_rejected():
    with pytest.raises(ValueError, match="unknown sweep type"):
        block_sets({"type": "every_other_block", "num_blocks": 30})


# ----------------------------------------------------------------- variant vs mode
def test_variant_resolves_to_its_mode():
    assert resolve_mode({"variant": "5c5d5e"}) == "zero_branch"
    assert resolve_mode({"variant": "5d"}) == "identity_attention"


def test_mode_alone_is_honoured_and_defaults_to_the_primary():
    assert resolve_mode({"ablation": {"mode": "zero_attn"}}) == "zero_attn"
    assert resolve_mode({}) == "zero_branch"


def test_a_variant_that_contradicts_the_mode_is_an_error():
    """Giving both and disagreeing must fail, not silently prefer one."""
    with pytest.raises(ValueError, match="give one or the other"):
        resolve_mode({"variant": "5d", "ablation": {"mode": "zero_branch"}})


def test_sweep_warns_once_for_a_cautioned_variant():
    with pytest.warns(UserWarning, match=r"the 'ablate' sweep \(4 conditions\)"):
        conditions = sweep_conditions({"type": "blocks", "num_blocks": 4, "variant": "block"})
    assert len(conditions) == 4


# ----------------------------------------------------------------- what the runner sees
def test_conditions_carry_the_mode_and_the_blocks():
    conditions = sweep_conditions({
        "type": "blocks", "num_blocks": 3, "variant": "5c5d5e",
        "ablation": {"steps": "all", "branches": ["cond"]},
    })
    assert [c["name"] for c in conditions] == ["ablate_b00", "ablate_b01", "ablate_b02"]
    ablation = conditions[1]["override"]["hooks"]["ablation"]
    assert ablation == {"steps": "all", "branches": ["cond"], "mode": "zero_branch", "blocks": [1]}


def test_explicit_conditions_come_before_the_sweep():
    cfg = {"conditions": [{"name": "baseline"}], "sweep": {"type": "blocks", "num_blocks": 2}}
    names = [c["name"] for c in expand_conditions(cfg)]
    assert names == ["baseline", "ablate_b00", "ablate_b01"]


def test_no_conditions_means_one_baseline():
    assert expand_conditions({}) == [{"name": "baseline"}]


def test_the_shipped_sweep_configs_expand(tmp_path):
    """configs/e1_blocks.yaml and configs/e1_ablation.yaml must both be loadable and expandable."""
    for name, expected in (("e1_blocks.yaml", 31), ("e1_ablation.yaml", 10)):
        cfg = load_config(ROOT / "configs" / name)
        conditions = expand_conditions(cfg)
        assert len(conditions) == expected, name
        assert len({c["name"] for c in conditions}) == len(conditions), f"{name}: duplicate names"


def test_the_rehearsal_config_uses_the_stand_in():
    cfg = load_config(ROOT / "configs" / "rehearse.yaml")
    assert cfg["model"]["loader"] == "vmem.models.tiny_recammaster:load_pipeline"
    assert cfg["compute"]["gpu_usd_per_hour"] == 0.0
    # it must point at the committed synthetic case table, not at real cases
    assert cfg["cases"]["table"] == "data/cases/synthetic.csv"


def test_every_config_inherits_base():
    """A config that does not inherit base.yaml would silently miss the cost and disk guards."""
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        if path.name == "base.yaml":
            continue
        raw = yaml.safe_load(path.read_text()) or {}
        assert raw.get("inherit") == "base.yaml", f"{path.name} does not inherit base.yaml"


# ----------------------------------------------------------------- disk pre-flight
def test_projection_scales_with_clips_and_kept_steps():
    one = projected_output_bytes(1, 3)
    ten = projected_output_bytes(10, 3)
    assert ten["clips"] == 10 * one["clips"]
    assert projected_output_bytes(1, 6)["clips"] > one["clips"]
    assert one["scoring"] == 0, "scoring frames are only projected when asked for"
    assert projected_output_bytes(1, 3, score=True)["scoring"] > 0


def test_tweedie_latents_are_the_exact_size():
    """16 channels x F latent frames x H/8 x W/8, float16: the number the plan quotes."""
    only_latents = projected_output_bytes(1, 1, latent_frames=21, height=480, width=832)
    from vmem.experiments.sweep import MP4_BYTES_PER_CLIP

    assert only_latents["clips"] - MP4_BYTES_PER_CLIP == 16 * 21 * 60 * 104 * 2


def test_a_sweep_that_fits_reports_no_shortfall(tmp_path):
    assert disk_shortfalls({"clips": tmp_path / "out"}, 10, {"clips": 1024}) == []


def test_a_sweep_that_does_not_fit_says_where_it_fills_up(tmp_path):
    import shutil

    free = shutil.disk_usage(tmp_path).free
    short = disk_shortfalls({"clips": tmp_path / "out"}, 100, {"clips": free * 4})
    assert len(short) == 1
    entry = short[0]
    assert entry["what"] == "clips"
    assert 1 <= entry["fills_at_run"] <= 100
    assert entry["free_gib"] < entry["needed_gib"]


def test_two_roots_on_one_filesystem_are_checked_against_the_total(tmp_path):
    """On a laptop both roots are one disk, so neither may be checked in isolation."""
    import shutil

    free = shutil.disk_usage(tmp_path).free
    projected = {"clips": int(free * 0.6), "scoring": int(free * 0.6)}
    roots = {"clips": tmp_path / "a", "scoring": tmp_path / "b"}
    short = disk_shortfalls(roots, 10, projected)
    assert len(short) == 1, "one filesystem should be reported once"
    assert set(short[0]["what"].split(" + ")) == {"clips", "scoring"}


def test_a_kind_projected_at_zero_is_ignored(tmp_path):
    """Not scoring a sweep must not demand room for scoring frames."""
    import shutil

    free = shutil.disk_usage(tmp_path).free
    projected = {"clips": 1024, "scoring": 0}
    assert disk_shortfalls({"clips": tmp_path / "a", "scoring": tmp_path / "b"}, 1, projected) == []
    projected["scoring"] = free * 4
    assert disk_shortfalls({"clips": tmp_path / "a", "scoring": tmp_path / "b"}, 1, projected) != []


def test_the_preflight_creates_nothing(tmp_path):
    """It runs under --dry-run, where nothing may be written, and paths.persist_root may be a
    directory we have no business creating (/workspace on a laptop)."""
    target = tmp_path / "does" / "not" / "exist"
    assert disk_shortfalls({"clips": target}, 1, {"clips": 1024}) == []
    assert not target.exists() and not (tmp_path / "does").exists()


def test_an_unreadable_root_is_skipped_not_fatal():
    """A volume that is not mounted must not stop a plan from being printed."""
    assert disk_shortfalls({"clips": "/workspace/outputs"}, 1, {"clips": 1024}) == []


def test_the_measured_directory_is_the_nearest_existing_ancestor(tmp_path):
    from vmem.experiments.sweep import measurable_ancestor

    assert measurable_ancestor(tmp_path / "a" / "b" / "c") == tmp_path
    assert measurable_ancestor(tmp_path) == tmp_path


# ----------------------------------------------------------------- cost estimate
def _job(**over):
    from vmem.data.cases import Case
    from vmem.experiments.run import Job

    cfg = load_config(ROOT / "configs/base.yaml")
    for dotted, value in over.items():
        node = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {}) if node.get(k) is None else node[k]
        node[keys[-1]] = value
    case = Case(uid="u", subset="static", split="dev", prompt="", source_video="v", camera="preset:1")
    return Job("r", "E", "c", 0, case, cfg, "h")


def test_the_estimate_is_the_measured_number_at_the_measured_step_count():
    from vmem.experiments.run import estimate_minutes

    assert estimate_minutes(_job()) == pytest.approx(12.3)


def test_fewer_steps_cost_less():
    """Running the sweep at 20 steps is an option in docs/ablation_plan.md section 6. It used to be
    priced like 50 steps and refused against compute.max_usd."""
    from vmem.experiments.run import estimate_minutes

    full = estimate_minutes(_job())
    short = estimate_minutes(_job(**{"sampling.steps": 20}))
    assert short < full
    # the VAE decode does not scale, so the saving is on the denoising half only
    assert short == pytest.approx((12.3 - 0.5) * 20 / 50 + 0.5)


def test_an_early_stop_costs_what_it_runs():
    from vmem.experiments.run import estimate_minutes

    stopped = estimate_minutes(_job(**{"hooks.tweedie": {"steps": [10], "stop_after": 19}}))
    twenty = estimate_minutes(_job(**{"sampling.steps": 20}))
    assert stopped == pytest.approx(twenty), "stopping after step 19 of 50 is 20 steps of work"


def test_attention_logging_makes_a_clip_dearer():
    from vmem.experiments.run import estimate_minutes

    assert estimate_minutes(_job(**{"hooks.attention_log": {"blocks": "all"}})) > estimate_minutes(_job())
