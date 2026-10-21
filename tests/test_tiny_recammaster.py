"""The weightless stand-in, and the real hook/ablation code running on top of it.

This is the one test that exercises a whole generation end to end: the loop, both CFG passes, the
hook manager's step and branch bookkeeping, an ablation, the Tweedie estimate and the decode. On a
CPU, in seconds, with no weights.

What it proves is that the *machinery* runs and records correctly. It proves nothing about
ReCamMaster: the stand-in's blocks are random.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.models.hooks import EarlyStop, HookManager, TokenInfo  # noqa: E402
from vmem.models.recammaster import load_pipeline  # noqa: E402
from vmem.models.tiny_recammaster import DIM, HEADS  # noqa: E402
from vmem.models.tiny_recammaster import load_pipeline as load_tiny  # noqa: E402

FRAMES, HEIGHT, WIDTH = 81, 48, 80   # a small frame size; the latent grid is the stand-in's own
STEPS = 4


def cfg(**over):
    base = {
        "model": {"loader": "vmem.models.tiny_recammaster:load_pipeline", "layers": 4},
        "sampling": {"seed": 0, "steps": STEPS, "cfg_scale": 5.0, "height": HEIGHT, "width": WIDTH,
                     "num_frames": FRAMES, "tiled": True, "fps": 30, "quality": 5},
        "paths": {},
        "hooks": {},
    }
    base.update(over)
    return base


def run(pipe, hooks=None, steps=STEPS, seed=0, cfg_scale=5.0):
    return pipe(
        prompt=["a square"], negative_prompt="", source_video=torch.zeros(1, 3, FRAMES, HEIGHT, WIDTH),
        target_camera=torch.zeros(1, 21, 12), cfg_scale=cfg_scale, num_inference_steps=steps, seed=seed,
        progress_bar_cmd=None if hooks is None else hooks.progress,
        height=HEIGHT, width=WIDTH, num_frames=FRAMES,
    )


def as_array(frames):
    return np.stack([np.asarray(f.convert("RGB"), dtype=np.uint8) for f in frames])


# ----------------------------------------------------------------- the stand-in itself
def test_the_loader_seam_selects_the_stand_in():
    """A config picks the stand-in through model.loader; nothing else in a run changes."""
    pipe, info = load_pipeline(cfg())
    assert info["num_blocks"] == 4 and info["dim"] == DIM and info["num_heads"] == HEADS
    assert "none" in info["weights"], "the stand-in must say it has no weights"
    assert len(pipe.dit.blocks) == 4


def test_a_bad_loader_is_rejected():
    with pytest.raises(ValueError, match="<module>:<function>"):
        load_pipeline(cfg(model={"loader": "vmem.models.tiny_recammaster"}))


def test_it_keeps_the_block_structure_the_ablations_patch():
    """Every seam vmem.models.ablation reaches for has to exist on a stand-in block."""
    from vmem.models import seams

    pipe, _ = load_tiny(cfg())
    block = seams.dit_blocks(pipe)[0]
    assert seams.attention_kernel(block) is block.self_attn.attn
    assert seams.attention_heads(block) == HEADS
    for owner, attribute in (seams.camera_encoder_owner(block), seams.self_attention_owner(block),
                             seams.projector_owner(block)):
        assert hasattr(owner, attribute)
    assert seams.rope_apply(pipe) is not None, "the stand-in must supply its own RoPE"


def test_generation_is_deterministic_and_the_right_shape():
    pipe, _ = load_tiny(cfg())
    first = as_array(run(pipe))
    second = as_array(run(pipe))
    assert first.shape == (FRAMES, HEIGHT, WIDTH, 3)
    np.testing.assert_array_equal(first, second)


def test_the_weights_are_the_same_random_every_time():
    """The blocks are random, but a rehearsal's block ranking has to be reproducible across
    processes, or it cannot show that the ranking code works. Without a fixed weight seed the
    ranking silently reshuffled between runs."""
    one, info = load_tiny(cfg())
    two, _ = load_tiny(cfg())
    assert info["weight_seed"] == 0
    for a, b in zip(one.dit.blocks, two.dit.blocks, strict=True):
        torch.testing.assert_close(a.self_attn.q.weight, b.self_attn.q.weight, rtol=0, atol=0)
    np.testing.assert_array_equal(as_array(run(one)), as_array(run(two)))


def test_a_different_weight_seed_gives_a_different_stand_in():
    pipe, _ = load_tiny({**cfg(), "model": {"layers": 4, "weight_seed": 7}})
    other, _ = load_tiny(cfg())
    assert not np.array_equal(as_array(run(pipe)), as_array(run(other)))


def test_a_different_seed_gives_a_different_clip():
    pipe, _ = load_tiny(cfg())
    assert not np.array_equal(as_array(run(pipe, seed=0)), as_array(run(pipe, seed=1)))


# ----------------------------------------------------------------- hooks on top of it
def test_steps_and_cfg_branches_are_tracked_through_a_whole_generation():
    pipe, _ = load_tiny(cfg())
    hooks = HookManager(pipe, {}, STEPS)
    seen = []
    handle = pipe.dit.blocks[1].register_forward_pre_hook(
        lambda m, a: seen.append((hooks.step, hooks.branch))
    )
    run(pipe, hooks)
    handle.remove()
    hooks.remove()
    assert seen == [(s, b) for s in range(STEPS) for b in ("cond", "uncond")]


def test_one_cfg_pass_when_the_scale_is_one():
    pipe, _ = load_tiny(cfg())
    hooks = HookManager(pipe, {}, STEPS)
    seen = []
    handle = pipe.dit.blocks[0].register_forward_pre_hook(lambda m, a: seen.append(hooks.branch))
    run(pipe, hooks, cfg_scale=1.0)
    handle.remove()
    hooks.remove()
    assert seen == ["cond"] * STEPS


@pytest.mark.parametrize("mode", ["zero_branch", "zero_attn", "identity_attention", "skip_block",
                                  "zero_camera", "mask_source_attention"])
def test_every_mode_changes_the_clip_and_leaves_no_trace(mode):
    """One generation per mode: it must alter the output (so run-diff measures something) and the
    pipeline must generate the baseline clip again afterwards."""
    pipe, _ = load_tiny(cfg())
    baseline = as_array(run(pipe))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hooks = HookManager(pipe, {"ablation": {"blocks": [1], "steps": "all", "mode": mode}}, STEPS)
        ablated = as_array(run(pipe, hooks))
        hooks.remove()
    assert not np.array_equal(baseline, ablated), f"{mode} changed nothing"
    np.testing.assert_array_equal(as_array(run(pipe)), baseline)   # fully restored


def test_a_step_window_differs_from_ablating_everything():
    pipe, _ = load_tiny(cfg())
    full = {"blocks": [1], "steps": "all", "mode": "zero_branch"}
    late = {"blocks": [1], "steps": {"start": 2, "end": STEPS}, "mode": "zero_branch"}
    out = {}
    for name, spec in (("full", full), ("late", late)):
        hooks = HookManager(pipe, {"ablation": spec}, STEPS)
        out[name] = as_array(run(pipe, hooks))
        hooks.remove()
    assert not np.array_equal(out["full"], out["late"])


def test_a_swap_mode_also_honours_the_step_window():
    """The module-swap modes get the same selection through the manager's predicate."""
    pipe, _ = load_tiny(cfg())
    import warnings

    out = {}
    for name, steps in (("all", "all"), ("none", [])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = {"blocks": [1], "steps": steps, "mode": "skip_block"}
            if steps == []:
                # an empty window is refused outright: it would silently be a baseline run
                with pytest.raises(ValueError, match="no blocks|no steps"):
                    HookManager(pipe, {"ablation": spec}, STEPS)
                continue
            hooks = HookManager(pipe, {"ablation": spec}, STEPS)
            out[name] = as_array(run(pipe, hooks))
            hooks.remove()
    baseline = as_array(run(pipe))
    assert not np.array_equal(out["all"], baseline)


def test_tweedie_latents_the_relative_change_and_the_early_stop():
    pipe, _ = load_tiny(cfg())
    hooks = HookManager(pipe, {"tweedie": {"steps": [0, 2]}}, STEPS)
    run(pipe, hooks)
    arrays = hooks.export_arrays()
    hooks.remove()
    assert set(hooks.tweedie) == {0, 2}
    assert list(arrays["tweedie_steps"]) == [0, 2]
    # one relative-change value per step taken, the first undefined
    change = arrays["x0_relative_change"]
    assert len(change) == STEPS and np.isnan(change[0]) and np.isfinite(change[1:]).all()
    assert len(arrays["x0_sigmas"]) == STEPS
    assert (arrays["x0_sigmas"][:-1] >= arrays["x0_sigmas"][1:]).all(), "sigma must decrease"


def test_the_early_stop_carries_the_estimate_it_stopped_on():
    pipe, _ = load_tiny(cfg())
    hooks = HookManager(pipe, {"tweedie": {"steps": [1], "stop_after": 1}}, STEPS)
    with pytest.raises(EarlyStop) as stopped:
        run(pipe, hooks)
    assert stopped.value.step == 1
    torch.testing.assert_close(stopped.value.x0.float(), hooks.tweedie[1].float(), atol=1e-2, rtol=1e-2)
    hooks.remove()
    assert "step" not in vars(pipe.scheduler), "the scheduler's own step must be back"


def test_a_tweedie_latent_decodes_to_frames():
    """decode: [n] in a config writes tweedie_sNN.mp4, which the scorer can replay."""
    from vmem.models.recammaster import decode_latents

    pipe, _ = load_tiny(cfg())
    hooks = HookManager(pipe, {"tweedie": {"steps": [2]}}, STEPS)
    run(pipe, hooks)
    hooks.remove()
    frames = decode_latents(pipe, hooks.tweedie[2], cfg())
    assert as_array(frames).shape == (FRAMES, HEIGHT, WIDTH, 3)


def test_attention_logging_runs_without_diffsynth():
    """The stand-in supplies its own RoPE, so the logging path is exercised off a GPU."""
    pipe, _ = load_tiny(cfg())
    per_frame = 6 * 10          # the stand-in's latent grid
    latent_frames = (FRAMES - 1) // 4 + 1
    query = np.arange(0, 2 * per_frame, 7)
    tokens = TokenInfo(num_frames=latent_frames, per_frame=per_frame,
                       query_idx=query, query_frame=query // per_frame)
    hooks = HookManager(pipe, {"attention_log": {"blocks": [0, 1], "steps": [0, 2]}}, STEPS, tokens)
    run(pipe, hooks)
    arrays = hooks.export_arrays()
    hooks.remove()
    assert list(arrays["attn_steps"]) == [0, 2] and list(arrays["attn_blocks"]) == [0, 1]
    mass = arrays["attn_frame_mass"].astype(np.float32)
    np.testing.assert_allclose(mass.sum(-1), 1.0, atol=5e-3)   # each row is a distribution


def test_logging_only_leaves_the_output_untouched():
    """A probe must not change what is generated (AGENTS.md rule 12: it only observes)."""
    pipe, _ = load_tiny(cfg())
    baseline = as_array(run(pipe))
    per_frame = 6 * 10
    query = np.arange(0, per_frame, 11)
    tokens = TokenInfo(num_frames=(FRAMES - 1) // 4 + 1, per_frame=per_frame,
                       query_idx=query, query_frame=query // per_frame)
    hooks = HookManager(pipe, {"attention_log": {"blocks": "all", "steps": "all"}}, STEPS, tokens)
    logged = as_array(run(pipe, hooks))
    hooks.remove()
    np.testing.assert_array_equal(logged, baseline)


def test_the_manifest_records_what_actually_ran():
    """The config says what someone wrote; describe() says what was attached, defaults resolved."""
    pipe, _ = load_tiny(cfg())
    spec = {"ablation": {"blocks": [1], "mode": "zero_branch"}, "tweedie": {"steps": [1]}}
    hooks = HookManager(pipe, spec, STEPS)
    run(pipe, hooks)
    described = hooks.describe()
    hooks.remove()
    ablation = described["ablation"]
    assert ablation["blocks"] == [1] and ablation["mode"] == "zero_branch"
    # neither was in the config, and both change the result, so both have to be recorded
    assert ablation["steps"] == list(range(STEPS))
    assert ablation["branches"] == ["cond", "uncond"]
    assert described["steps_taken"] == STEPS
    assert described["tweedie"]["kept_steps"] == [1]


def test_describe_is_quiet_about_what_was_not_attached():
    pipe, _ = load_tiny(cfg())
    hooks = HookManager(pipe, {}, STEPS)
    described = hooks.describe()
    hooks.remove()
    assert "ablation" not in described and "attention_log" not in described
    assert "tweedie" not in described


def test_ablating_block_zero_does_not_break_the_cfg_counter():
    """The CFG-branch counter is a pre-hook on blocks[0]. skip_block replaces that block's forward,
    so b00 - a real condition in a 30-block sweep - must still count its two passes."""
    import warnings

    pipe, _ = load_tiny(cfg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hooks = HookManager(pipe, {"ablation": {"blocks": [0], "steps": "all", "mode": "skip_block"}}, STEPS)
        seen = []
        handle = pipe.dit.blocks[2].register_forward_pre_hook(
            lambda m, a: seen.append((hooks.step, hooks.branch))
        )
        run(pipe, hooks)
        handle.remove()
        hooks.remove()
    assert seen == [(s, b) for s in range(STEPS) for b in ("cond", "uncond")]
