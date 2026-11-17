"""The ablation mode ladder, against ReCamMaster's real DiTBlock.

Every mode is checked for the two things that can silently ruin a sweep: that it removes *exactly*
the sub-block terms ``docs/ablation_plan.md`` section 3 says it removes, and that it leaves the
block byte-identical afterwards (one pipeline object serves every clip of a run, so a patch that
does not undo itself contaminates every later clip).

The block, module stubs and RoPE come from the pinned checkout, as in ``tests/test_hooks.py``.
"""
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _recammaster_repo() -> Path:
    candidates = [os.environ.get("RECAMMASTER_REPO"), "/root/ReCamMaster", ROOT / "extern/ReCamMaster"]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            if (Path(candidate) / "diffsynth/models/wan_video_dit.py").exists():
                return Path(candidate)
        except OSError:
            continue
    pytest.skip("no ReCamMaster checkout; run: git submodule update --init extern/ReCamMaster",
                allow_module_level=True)


RCM = _recammaster_repo()
if "diffsynth" not in sys.modules or not hasattr(sys.modules["diffsynth"], "ModelManager"):
    for name, sub in [("diffsynth", ""), ("diffsynth.models", "models"), ("diffsynth.schedulers", "schedulers")]:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(RCM / "diffsynth" / sub)]
            sys.modules[name] = module
import importlib  # noqa: E402

wan = importlib.import_module("diffsynth.models.wan_video_dit")

from vmem.models import ablation, seams  # noqa: E402

DIM, HEADS, F = 24, 2, 2
H, W = 30, 52                 # hard-coded in DiTBlock's cam_emb repeat
PER = H * W
S = 2 * F * PER


class Pipe:
    """Just enough pipeline for the seams: ``dit.blocks`` and a scheduler."""

    def __init__(self, n_blocks=2):
        torch.manual_seed(0)
        blocks = []
        for _ in range(n_blocks):
            block = wan.DiTBlock(False, DIM, HEADS, 2 * DIM)
            block.cam_encoder = torch.nn.Linear(12, DIM)
            block.projector = torch.nn.Linear(DIM, DIM)
            blocks.append(block)
        self.dit = types.SimpleNamespace(blocks=torch.nn.ModuleList(blocks))
        self.scheduler = types.SimpleNamespace()
        d = wan.precompute_freqs_cis_3d(DIM // HEADS)
        f = 2 * F
        self.freqs = torch.cat([
            d[0][:f].view(f, 1, 1, -1).expand(f, H, W, -1),
            d[1][:H].view(1, H, 1, -1).expand(f, H, W, -1),
            d[2][:W].view(1, 1, W, -1).expand(f, H, W, -1)], dim=-1).reshape(f * H * W, 1, -1)
        self.ctx = torch.randn(1, 4, DIM)
        self.cam = torch.randn(1, F, 12)
        self.tmod = torch.randn(1, 6, DIM) * 0.1

    def forward(self, index=0, x=None):
        block = self.dit.blocks[index]
        with torch.no_grad():
            return block(x, self.ctx, self.cam, self.tmod, self.freqs)


@pytest.fixture
def pipe():
    return Pipe()


@pytest.fixture
def x():
    torch.manual_seed(1)
    return torch.randn(1, S, DIM)


def snapshot(block):
    """Everything a patch could replace, so a leak is caught by identity, not by output.

    ``forward`` is read out of the instance dict, not as ``block.forward``: accessing the attribute
    builds a fresh bound method every time, so ``is`` would never hold. None here means "not
    shadowed", which is what restoring ``skip_block`` has to get back to.
    """
    return {
        "forward": vars(block).get("forward"),
        "self_attn": block.self_attn,
        "projector": block.projector,
        "cam_encoder": block.cam_encoder,
        "kernel": block.self_attn.attn,
    }


# ----------------------------------------------------------------- bookkeeping
def test_every_mode_is_classified():
    """A new mode must be either the primary one or carry a documented caution."""
    unclassified = [m for m in ablation.MODES if m != ablation.PRIMARY_MODE and not ablation.caution_for(m)]
    assert unclassified == [], f"modes with neither a caution nor primary status: {unclassified}"
    assert ablation.caution_for(ablation.PRIMARY_MODE) is None
    assert set(ablation.PLAN_VARIANTS.values()) <= set(ablation.MODES)
    assert ablation.PLAN_VARIANTS["5c5d5e"] == ablation.PRIMARY_MODE


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="ablation mode must be one of"):
        ablation.check_mode("zero_everything")
    with pytest.raises(ValueError, match="variant must be one of"):
        ablation.resolve_variant("5x")


def test_hook_modes_are_not_module_swaps(pipe):
    with pytest.raises(ValueError, match="is a forward hook"):
        with ablation.ablated(pipe, [0], "zero_branch"):
            pass


def test_cautioned_modes_warn_and_the_primary_one_does_not(pipe):
    with pytest.warns(UserWarning, match="skip_block"):
        with ablation.ablated(pipe, [0], "skip_block"):
            pass
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the primary mode must not warn
        ablation.warn_if_cautioned(ablation.PRIMARY_MODE, "a sweep")


# ----------------------------------------------------------------- what each mode removes
def test_skip_block_is_the_identity(pipe, x):
    with ablation.ablated(pipe, [0], "skip_block", warn=False):
        got = pipe.forward(0, x)
    assert torch.equal(got, x)


def test_identity_attention_makes_the_kernel_return_its_values(pipe, x):
    block = pipe.dit.blocks[0]
    with ablation.ablated(pipe, [0], "identity_attention", warn=False):
        q = torch.randn(1, S, DIM)
        v = torch.randn(1, S, DIM)
        assert torch.equal(block.self_attn.attn(q, q, v), v)
    with ablation.ablated(pipe, [0], "identity_attention", attention="zero", warn=False):
        v = torch.randn(1, S, DIM)
        assert torch.equal(block.self_attn.attn(v, v, v), torch.zeros_like(v))


def test_no_camera_zeroes_only_the_camera_encoder(pipe, x):
    block = pipe.dit.blocks[0]
    with ablation.ablated(pipe, [0], "zero_camera", warn=False):
        out = block.cam_encoder(pipe.cam)
        assert torch.equal(out, torch.zeros_like(out))
        # the kernel is untouched: zero_camera removes 5c and nothing else
        q = torch.randn(1, S, DIM)
        v = torch.randn(1, S, DIM)
        assert not torch.equal(block.self_attn.attn(q, q, v), v)


def test_swap_camera_makes_the_block_compute_what_it_computes_for_the_other_camera(pipe, x):
    """On ReCamMaster's real DiTBlock: swapping the camera of block 0 gives exactly the block's output for the other
    camera (so swapping every block reproduces a run given that camera), the kernel is untouched, and every module
    is back afterwards."""
    block = pipe.dit.blocks[0]
    before = snapshot(block)
    torch.manual_seed(2)
    other = torch.randn_like(pipe.cam)
    with torch.no_grad():
        want = block(x, pipe.ctx, other, pipe.tmod, pipe.freqs)
    plain = pipe.forward(0, x)
    with ablation.ablated(pipe, [0], "swap_camera", camera=other, warn=False):
        got = pipe.forward(0, x)
        assert block.self_attn.attn is before["kernel"]
    assert torch.equal(got, want) and not torch.equal(got, plain)
    assert all(snapshot(block)[k] is before[k] for k in before)
    assert torch.equal(pipe.forward(0, x), plain)
    with ablation.ablated(pipe, [0], "swap_camera", camera=other, active=lambda: False, warn=False):
        assert torch.equal(pipe.forward(0, x), plain)                  # outside its window it changes nothing


def test_swap_camera_needs_its_camera_in_the_blocks_form_and_no_other_mode_takes_one(pipe, x):
    with pytest.raises(ValueError, match="swap_camera needs camera"):
        with ablation.ablated(pipe, [0], "swap_camera", warn=False):
            pass
    with pytest.raises(ValueError, match="camera applies to swap_camera only"):
        with ablation.ablated(pipe, [0], "zero_camera", camera=pipe.cam, warn=False):
            pass
    with ablation.ablated(pipe, [0], "swap_camera", camera=torch.randn(1, F + 1, 12), warn=False):
        with pytest.raises(ValueError, match="shape"):
            pipe.forward(0, x)


def test_the_ladder_is_strictly_nested(pipe, x):
    """5d, then 5c+5d, then 5c+5d+5e must each change the block further, and in that order."""
    plain = pipe.forward(0, x)
    with ablation.ablated(pipe, [0], "identity_attention", warn=False):
        only_5d = pipe.forward(0, x)
    with ablation.ablated(pipe, [0], "identity_attention_no_camera", warn=False):
        with_5c = pipe.forward(0, x)
    # 5c5d5e is a hook mode, so build its reference the way the hook does: projector output = 0
    block = pipe.dit.blocks[0]
    with torch.no_grad():
        weight, bias = block.projector.weight.clone(), block.projector.bias.clone()
        block.projector.weight.zero_()
        block.projector.bias.zero_()
        branch_removed = pipe.forward(0, x)
        block.projector.weight.copy_(weight)
        block.projector.bias.copy_(bias)
    for name, out in (("5d", only_5d), ("5c5d", with_5c), ("5c5d5e", branch_removed)):
        assert not torch.allclose(out, plain, atol=1e-4), f"{name} changed nothing"
    assert not torch.allclose(only_5d, with_5c, atol=1e-5), "the camera at 5c did nothing"
    assert not torch.allclose(with_5c, branch_removed, atol=1e-5), "the projector bias and gate did nothing"


def test_mask_source_attention_cuts_source_keys_for_target_queries(pipe):
    """With source keys masked, a target query's output must equal attention over target keys only."""
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(3)
    q = torch.randn(1, S, DIM)
    k = torch.randn(1, S, DIM)
    v = torch.randn(1, S, DIM)
    target = S // 2
    with torch.no_grad():
        reference = kernel(q[:, :target], k[:, :target], v[:, :target])
        with ablation.ablated(pipe, [0], "mask_source_attention", warn=False):
            got = block.self_attn.attn(q, k, v)
    torch.testing.assert_close(got[:, :target], reference, atol=1e-4, rtol=1e-3)


def swap_kwargs(mode):
    """Token sets for the modes that need them (mask_object_attention, boost_key_attention), the other camera for
    swap_camera."""
    if mode == "swap_camera":
        return {"camera": torch.randn(1, F, 12, generator=torch.Generator().manual_seed(5))}
    if mode not in ("mask_object_attention", "boost_key_attention"):
        return {}
    sets = {"query_tokens": torch.arange(PER, 2 * PER), "drop_tokens": torch.arange(S // 2 + 10, S // 2 + 40)}
    return {**sets, "scale": 2.0} if mode == "boost_key_attention" else sets


def brute_force_without_keys(q, k, v, heads, query_idx, drop_idx):
    """Plain softmax attention per head, with the dropped keys at -inf for the chosen queries only."""
    b, s, nd = q.shape
    d = nd // heads
    qh, kh, vh = (t.view(b, -1, heads, d).transpose(1, 2).double() for t in (q, k, v))
    logits = qh @ kh.transpose(-1, -2) / d ** 0.5                        # [b, heads, s_q, s_k]
    mask = torch.zeros(s, k.shape[1], dtype=torch.bool)
    mask[query_idx.unsqueeze(1), drop_idx.unsqueeze(0)] = True
    logits = logits.masked_fill(mask, float("-inf"))
    out = torch.softmax(logits, -1) @ vh
    return out.transpose(1, 2).reshape(b, s, nd).to(q.dtype)


def test_mask_object_attention_is_a_masked_softmax_for_the_chosen_queries_only(pipe):
    """Chosen queries lose exactly the chosen keys (a -inf logit); every other query is untouched."""
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(5)
    q, k, v = (torch.randn(1, S, DIM) for _ in range(3))
    query_idx = torch.arange(PER, 2 * PER)                                  # generated frame 1
    drop_idx = torch.tensor(sorted(set(range(S // 2 + 100, S // 2 + 160)) | {S - 1}))   # some input keys
    with torch.no_grad():
        plain = kernel(q, k, v)
        with ablation.ablated(pipe, [0], "mask_object_attention", warn=False,
                              query_tokens=query_idx, drop_tokens=drop_idx):
            got = block.self_attn.attn(q, k, v)
        want = brute_force_without_keys(q, k, v, HEADS, query_idx, drop_idx)
    torch.testing.assert_close(got[:, query_idx], want[:, query_idx], atol=1e-4, rtol=1e-3)
    others = torch.ones(S, dtype=torch.bool)
    others[query_idx] = False
    torch.testing.assert_close(got[:, others], plain[:, others])
    assert not torch.allclose(got[:, query_idx], plain[:, query_idx], atol=1e-5)    # it did something


def test_mask_object_attention_refuses_missing_token_sets(pipe):
    three = torch.arange(3)
    for kwargs in ({}, {"query_tokens": three}, {"query_tokens": three, "drop_tokens": torch.arange(0)}):
        with pytest.raises(ValueError, match="query_tokens and drop_tokens"), \
                ablation.ablated(pipe, [0], "mask_object_attention", warn=False, **kwargs):
            pass


def test_scale_one_is_a_no_op(pipe):
    """scale_source_attention with scale 1 re-derives the same attention through a different path."""
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(4)
    q, k, v = (torch.randn(1, S, DIM) for _ in range(3))
    with torch.no_grad():
        reference = kernel(q, k, v)
        with ablation.ablated(pipe, [0], "scale_source_attention", scale=1.0, warn=False):
            got = block.self_attn.attn(q, k, v)
    torch.testing.assert_close(got, reference, atol=2e-3, rtol=2e-2)


# ----------------------------------------------------------------- restore and selection
@pytest.mark.parametrize("mode", ablation.SWAP_MODES)
def test_every_swap_mode_restores_the_block_exactly(pipe, x, mode):
    before = snapshot(pipe.dit.blocks[0])
    plain = pipe.forward(0, x)
    with ablation.ablated(pipe, [0], mode, warn=False, **swap_kwargs(mode)):
        pass
    after = snapshot(pipe.dit.blocks[0])
    for key, value in before.items():
        assert after[key] is value, f"{mode} left {key} replaced"
    torch.testing.assert_close(pipe.forward(0, x), plain)


@pytest.mark.parametrize("mode", ablation.SWAP_MODES)
def test_an_exception_still_restores(pipe, mode):
    before = snapshot(pipe.dit.blocks[0])
    with pytest.raises(RuntimeError, match="boom"), ablation.ablated(pipe, [0], mode, warn=False, **swap_kwargs(mode)):
        raise RuntimeError("boom")
    after = snapshot(pipe.dit.blocks[0])
    for key, value in before.items():
        assert after[key] is value, f"{mode} leaked {key} after an exception"


def test_inactive_means_the_block_runs_normally(pipe, x):
    """`active()` is how a step window and a CFG-branch choice reach the swap modes."""
    plain = pipe.forward(0, x)
    with ablation.ablated(pipe, [0], "identity_attention", active=lambda: False, warn=False):
        torch.testing.assert_close(pipe.forward(0, x), plain)
    gate = {"on": False}
    with ablation.ablated(pipe, [0], "skip_block", active=lambda: gate["on"], warn=False):
        torch.testing.assert_close(pipe.forward(0, x), plain)
        gate["on"] = True
        assert torch.equal(pipe.forward(0, x), x)


def test_only_the_named_blocks_are_touched(pipe, x):
    plain_other = pipe.forward(1, x)
    with ablation.ablated(pipe, [0], "skip_block", warn=False):
        assert torch.equal(pipe.forward(0, x), x)
        torch.testing.assert_close(pipe.forward(1, x), plain_other)


def test_bad_arguments_are_rejected(pipe):
    with pytest.raises(ValueError, match="attention must be one of"):
        with ablation.ablated(pipe, [0], "identity_attention", attention="random", warn=False):
            pass
    with pytest.raises(ValueError, match="scale must be"):
        with ablation.ablated(pipe, [0], "scale_source_attention", scale=-1, warn=False):
            pass
    with pytest.raises(ValueError, match="out of range"):
        with ablation.ablated(pipe, [99], "skip_block", warn=False):
            pass


# ----------------------------------------------------------------- boost_key_attention
def brute_force_with_boost(q, k, v, heads, query_idx, boost_idx, log_scale):
    """Plain softmax attention per head; the boosted keys' logits are raised by ``log_scale`` for the chosen queries."""
    b, s, nd = q.shape
    d = nd // heads
    qh, kh, vh = (t.view(b, -1, heads, d).transpose(1, 2).double() for t in (q, k, v))
    logits = qh @ kh.transpose(-1, -2) / d ** 0.5
    bias = torch.zeros(s, k.shape[1], dtype=torch.double)
    bias[query_idx.unsqueeze(1), boost_idx.unsqueeze(0)] = log_scale
    out = torch.softmax(logits + bias, -1) @ vh
    return out.transpose(1, 2).reshape(b, s, nd).to(q.dtype)


def test_boost_key_attention_with_a_fixed_scale_matches_brute_force(pipe):
    """Chosen queries see the chosen keys with +log(scale) on the logit; every other query is untouched."""
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(6)
    q, k, v = (torch.randn(1, S, DIM) for _ in range(3))
    query_idx = torch.arange(0, 7)                                            # generated frame 0, some tokens
    boost_idx = torch.tensor(sorted(set(range(S // 2 + 3, S // 2 + 40, 2))))     # some input keys
    with torch.no_grad():
        plain = kernel(q, k, v)
        with ablation.ablated(pipe, [0], "boost_key_attention", warn=False, scale=3.0,
                              query_tokens=query_idx, drop_tokens=boost_idx):
            got = block.self_attn.attn(q, k, v)
        want = brute_force_with_boost(q, k, v, HEADS, query_idx, boost_idx, float(torch.log(torch.tensor(3.0))))
    torch.testing.assert_close(got[:, query_idx], want[:, query_idx], atol=1e-4, rtol=1e-3)
    others = torch.ones(S, dtype=torch.bool)
    others[query_idx] = False
    torch.testing.assert_close(got[:, others], plain[:, others])
    assert not torch.allclose(got[:, query_idx], plain[:, query_idx], atol=1e-5)


def test_boost_key_attention_lifts_each_query_to_the_target_mass(pipe):
    """With target_mass, every chosen query's attention mass on the boosted keys becomes the target (per head),
    unless it already exceeds it (then it is left alone: a boost never cuts)."""
    from vmem.models.attention_scale import attention_with_key_boost
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(7)
    q, k = (torch.randn(1, S, DIM) for _ in range(2))
    query_idx = torch.arange(0, 9)
    boost_idx = torch.arange(S // 2, S // 2 + 30)
    indicator = torch.zeros(1, S, DIM)
    indicator[:, boost_idx, 0::DIM // HEADS] = 1.0                 # channel 0 of every head = mass on the boosted keys
    target = 0.6
    with torch.no_grad():
        before = kernel(q, k, indicator).view(1, S, HEADS, DIM // HEADS)[0, query_idx, :, 0]
        boosted = attention_with_key_boost(kernel, q, k, indicator, query_idx=query_idx, boost_idx=boost_idx,
                                           num_heads=HEADS, target_mass=target)
        after = boosted.view(1, S, HEADS, DIM // HEADS)[0, query_idx, :, 0]
    want = torch.maximum(before, torch.full_like(before, target))
    torch.testing.assert_close(after, want, atol=2e-3, rtol=1e-2)
    assert (before < target).any()                                   # the test actually boosted something


def test_boost_key_attention_refuses_bad_settings(pipe):
    three = torch.arange(3)
    with pytest.raises(ValueError, match="query_tokens and drop_tokens"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, scale=2.0, query_tokens=three):
        pass
    with pytest.raises(ValueError, match="exactly one of scale and target_mass"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, query_tokens=three, drop_tokens=three):
        pass
    with pytest.raises(ValueError, match="scale must be >= 1"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, scale=0.5, query_tokens=three,
                             drop_tokens=three):
        pass
    with pytest.raises(ValueError, match="target_mass must be in"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, target_mass=1.5, query_tokens=three,
                             drop_tokens=three):
        pass


def test_boost_with_per_frame_selection_lifts_the_top_readers_and_lowers_the_rest(pipe):
    """candidate queries (generated frames 1..): per frame the top-N readers of the keys reach the target mass, the
    other candidates of the frame drop to at most rest_mass, frame 0 and the input video are untouched."""
    from vmem.models.attention_scale import key_mass
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(8)
    q, k = (torch.randn(1, S, DIM) for _ in range(2))
    boost_idx = torch.arange(S // 2, S // 2 + 30)
    cand = torch.arange(PER, F * PER)                                   # generated frames 1..F-1
    top, target, rest = 5, 0.5, 0.02
    indicator = torch.zeros(1, S, DIM)
    indicator[:, boost_idx, 0::DIM // HEADS] = 1.0
    with torch.no_grad():
        before = key_mass(kernel, q, k, key_idx=boost_idx, num_heads=HEADS)[0]              # head-averaged, every token
        with ablation.ablated(pipe, [0], "boost_key_attention", warn=False, target_mass=target, drop_tokens=boost_idx,
                              candidate_tokens=cand, top_per_frame=top, tokens_per_frame=PER, rest_mass=rest):
            got = block.self_attn.attn(q, k, indicator)
        plain = kernel(q, k, indicator)
    after = got.view(1, S, HEADS, DIM // HEADS)[0, :, :, 0]                                # per token, per head
    for f in range(1, F):
        tokens = torch.arange(f * PER, (f + 1) * PER)
        order = tokens[torch.argsort(before[tokens], descending=True)]
        chosen, others = order[:top], order[top:]
        assert (after[chosen].mean(-1) >= min(target, 1.0) - 2e-2).all() or (before[chosen] >= target).all()
        assert (after[others] <= rest + 2e-2).all()
    torch.testing.assert_close(got[:, :PER], plain[:, :PER])                                  # frame 0 untouched
    torch.testing.assert_close(got[:, S // 2:], plain[:, S // 2:])                           # input video untouched


def test_boost_selection_refuses_bad_settings(pipe):
    three = torch.arange(3)
    with pytest.raises(ValueError, match="top_per_frame"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, scale=2.0, drop_tokens=three,
                             candidate_tokens=three):
        pass
    with pytest.raises(ValueError, match="rest_mass"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, scale=2.0, drop_tokens=three,
                             candidate_tokens=three, top_per_frame=1, tokens_per_frame=PER, rest_mass=2.0):
        pass


def test_contiguous_selection_takes_one_structure_with_its_skirt_and_leaves_noise_frames_alone():
    """Two blobs in a frame: the heavier connected one is chosen with its weak skirt (hysteresis), the other is in the
    rest; a frame with a weak but concentrated spread is still selected; a frame below the floor is untouched."""
    from vmem.models.attention_scale import contiguous_queries_per_frame
    h, w = 6, 8
    per = h * w
    grid = torch.zeros(3, h, w)
    grid[0, 1, 1:3] = 1.0                                                    # structure A: two strong tokens
    grid[0, 1, 3], grid[0, 1, 4] = 0.3, 0.25                                 # ... and its weak skirt
    grid[0, 4, 6] = 0.9                                                      # structure B: one strong token, lighter
    grid[0, 0, 7] = 0.1                                                      # below the grow threshold: rest
    grid[1, 2:4, 2:4] = 0.08                                                 # weak spread in one area (peak 0.08)
    grid[2] = 0.01                                                           # noise, below the floor
    cand = torch.arange(0, 3 * per)
    chosen, frames, rest = contiguous_queries_per_frame(grid.reshape(-1), cand, per, h, w, high=0.5, low=0.2,
                                                        floor=0.05, rest_above=0.05)
    def tok(f, i, j): return f * per + i * w + j
    assert set(chosen.tolist()) == {tok(0, 1, 1), tok(0, 1, 2), tok(0, 1, 3), tok(0, 1, 4),
                                    tok(1, 2, 2), tok(1, 2, 3), tok(1, 3, 2), tok(1, 3, 3)}
    assert frames.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert set(rest.tolist()) == {tok(0, 4, 6), tok(0, 0, 7)}                # B and the stray token are lowered
    assert not any(t >= 2 * per for t in chosen.tolist() + rest.tolist())    # frame 2 untouched
    # with a minimum structure mean, the weak frame-1 spread (mean 0.08) is no longer lifted or lowered
    chosen2, _, rest2 = contiguous_queries_per_frame(grid.reshape(-1), cand, per, h, w, high=0.5, low=0.2,
                                                     floor=0.05, rest_above=0.05, min_mean=0.1)
    assert set(chosen2.tolist()) == {tok(0, 1, 1), tok(0, 1, 2), tok(0, 1, 3), tok(0, 1, 4)}
    assert not any(per <= t < 2 * per for t in chosen2.tolist() + rest2.tolist())


def test_common_lift_raises_a_structures_mean_mass_and_keeps_its_profile(pipe):
    from vmem.models.attention_scale import attention_with_key_boost, key_mass
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(9)
    q, k = (torch.randn(1, S, DIM) for _ in range(2))
    boost_idx = torch.arange(S // 2, S // 2 + 30)
    chosen = torch.arange(PER + 3, PER + 15)                                 # a "structure" in generated frame 1
    groups = torch.ones(len(chosen), dtype=torch.long)
    indicator = torch.zeros(1, S, DIM)
    indicator[:, boost_idx, 0::DIM // HEADS] = 1.0
    target = 0.5
    with torch.no_grad():
        before = kernel(q, k, indicator).view(1, S, HEADS, DIM // HEADS)[0, chosen, :, 0]       # per token, per head
        got = attention_with_key_boost(kernel, q, k, indicator, query_idx=chosen, boost_idx=boost_idx,
                                       num_heads=HEADS, target_mass=target, group_of_query=groups)
        after = got.view(1, S, HEADS, DIM // HEADS)[0, chosen, :, 0]
    assert torch.allclose(after.mean(0), torch.full((HEADS,), target), atol=2e-2)   # the structure's mean per head
    for hd in range(HEADS):                                                   # same ordering of tokens: profile kept
        assert torch.equal(torch.argsort(before[:, hd]), torch.argsort(after[:, hd]))
    assert (after >= before - 1e-4).all()
    assert len(key_mass(kernel, q, k, key_idx=boost_idx, num_heads=HEADS)[0]) == S


def test_boost_with_fixed_queries_and_a_rest_set_moves_the_reading(pipe):
    """The oracle's replace term: fixed queries reach the target mass per head; rest candidates whose head-averaged
    mass is above rest_mass are brought down to it (per head, never raised); every other token is untouched."""
    from vmem.models.attention_scale import key_mass
    block = pipe.dit.blocks[0]
    kernel = seams.attention_kernel(block)
    torch.manual_seed(11)
    q, k = (torch.randn(1, S, DIM) for _ in range(2))
    boost_idx = torch.arange(S // 2, S // 2 + 30)
    queries = torch.arange(PER + 2, PER + 9)                                  # a fixed "footprint" in frame 1
    rest_cand = torch.tensor([i for i in range(PER, 2 * PER) if i not in set(queries.tolist())])
    d = DIM // HEADS
    indicator = torch.zeros(1, S, DIM)
    indicator[:, boost_idx, 0::d] = 1.0
    with torch.no_grad():
        before = key_mass(kernel, q, k, key_idx=boost_idx, num_heads=HEADS)[0]             # head-averaged
        rest_mass = float(before[rest_cand].median())                                     # half of them lowered
        with ablation.ablated(pipe, [0], "boost_key_attention", warn=False, target_mass=0.6, query_tokens=queries,
                              drop_tokens=boost_idx, rest_candidates=rest_cand, rest_mass=rest_mass):
            got = block.self_attn.attn(q, k, indicator)
        plain = kernel(q, k, indicator)
    after = got.view(1, S, HEADS, d)[0, :, :, 0]
    plain_h = plain.view(1, S, HEADS, d)[0, :, :, 0]
    assert torch.allclose(after[queries], torch.maximum(plain_h[queries], torch.full_like(plain_h[queries], 0.6)),
                          atol=2e-3)
    lowered = rest_cand[before[rest_cand] > rest_mass]
    kept_rest = rest_cand[before[rest_cand] <= rest_mass]
    assert len(lowered) > 0 and len(kept_rest) > 0
    assert (after[lowered] <= rest_mass + 2e-3).all()                                    # each head at most the ceiling
    assert (after[lowered] <= plain_h[lowered] + 1e-4).all()                            # never raised
    torch.testing.assert_close(got[:, kept_rest], plain[:, kept_rest])                  # below the ceiling: untouched
    others = torch.ones(S, dtype=torch.bool)
    others[queries] = False
    others[rest_cand] = False
    torch.testing.assert_close(got[:, others], plain[:, others])


def test_rest_candidates_are_refused_without_their_settings(pipe):
    three = torch.arange(3)
    with pytest.raises(ValueError, match="rest_candidates need rest_mass"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, target_mass=0.5, query_tokens=three,
                             drop_tokens=three, rest_candidates=three):
        pass
    with pytest.raises(ValueError, match="not with candidate_tokens"), \
            ablation.ablated(pipe, [0], "boost_key_attention", warn=False, target_mass=0.5, drop_tokens=three,
                             candidate_tokens=three, top_per_frame=1, tokens_per_frame=PER, rest_candidates=three,
                             rest_mass=0.1):
        pass
