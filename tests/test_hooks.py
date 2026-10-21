"""Hook tests against ReCamMaster's real DiTBlock / RoPE / scheduler code.

Runs on CPU with a tiny model (dim 24, 2 heads, 2 latent frames per video).
Needs torch, einops, safetensors and a ReCamMaster checkout at the pinned
commit: $RECAMMASTER_REPO or /root/ReCamMaster. Skipped otherwise.

The diffsynth package __init__ imports every pipeline (transformers etc.),
so we register bare package stubs and import only the modules we need.
"""
import importlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
def _recammaster_repo() -> Path:
    """$RECAMMASTER_REPO, the pod's clone, or our own pinned submodule (what CI and a laptop have)."""
    candidates = [os.environ.get("RECAMMASTER_REPO"), "/root/ReCamMaster", ROOT / "extern/ReCamMaster"]
    for candidate in candidates:
        if not candidate:
            continue
        try:  # /root is unreadable for a non-root user, which is not "absent"
            if (Path(candidate) / "diffsynth/models/wan_video_dit.py").exists():
                return Path(candidate)
        except OSError:
            continue
    pytest.skip(f"no ReCamMaster checkout (tried {[str(c) for c in candidates if c]}); "
                "run: git submodule update --init extern/ReCamMaster", allow_module_level=True)


RCM = _recammaster_repo()

if "diffsynth" not in sys.modules or not hasattr(sys.modules["diffsynth"], "ModelManager"):
    for name, sub in [("diffsynth", ""), ("diffsynth.models", "models"), ("diffsynth.schedulers", "schedulers")]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(RCM / "diffsynth" / sub)]
            sys.modules[name] = m
wan = importlib.import_module("diffsynth.models.wan_video_dit")
FlowMatchScheduler = importlib.import_module("diffsynth.schedulers.flow_match").FlowMatchScheduler

from vmem.models.hooks import EarlyStop, HookManager, TokenInfo, resolve_steps  # noqa: E402

DIM, HEADS, F = 24, 2, 2
H, W = 30, 52                       # hard-coded in DiTBlock's cam_emb repeat
PER = H * W
S = 2 * F * PER


class TinyDiT(torch.nn.Module):
    def __init__(self, n_blocks=3):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for _ in range(n_blocks):
            b = wan.DiTBlock(False, DIM, HEADS, 2 * DIM)
            b.cam_encoder = torch.nn.Linear(12, DIM)
            b.projector = torch.nn.Linear(DIM, DIM)
            self.blocks.append(b)
        self.freqs = wan.precompute_freqs_cis_3d(DIM // HEADS)


class TinyPipe:
    """Same loop shape as WanVideoReCamMasterPipeline.__call__."""
    def __init__(self, n_blocks=3, steps=4):
        torch.manual_seed(0)
        self.dit = TinyDiT(n_blocks)
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(steps, shift=5.0)
        f = 2 * F
        d = self.dit.freqs
        self.freqs = torch.cat([
            d[0][:f].view(f, 1, 1, -1).expand(f, H, W, -1),
            d[1][:H].view(1, H, 1, -1).expand(f, H, W, -1),
            d[2][:W].view(1, 1, W, -1).expand(f, H, W, -1)], dim=-1).reshape(f * H * W, 1, -1)
        self.ctx = torch.randn(1, 4, DIM)
        self.cam = torch.randn(1, F, 12)
        self.tmod = torch.randn(1, 6, DIM) * 0.1
        self.calls = []

    def model(self, x, branch):
        for blk in self.dit.blocks:
            x = blk(x, self.ctx if branch == "c" else self.ctx * 0, self.cam, self.tmod, self.freqs)
        return x

    def __call__(self, x, progress_bar_cmd=lambda it: it, cfg=True):
        for pid, _timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            v = self.model(x, "c")
            if cfg:
                v = 0.5 * v + 0.5 * self.model(x, "u")
            x = self.scheduler.step(v, self.scheduler.timesteps[pid], x)
        return x


def x0_input():
    torch.manual_seed(1)
    return torch.randn(1, S, DIM)


def tokens(nq=6):
    rng = np.random.default_rng(0)
    q = np.sort(rng.choice(F * PER, nq, replace=False))
    src = np.zeros(S, bool)
    src[F * PER + 100: F * PER + 140] = True
    src[F * PER + PER + 7: F * PER + PER + 20] = True
    return TokenInfo(num_frames=F, per_frame=PER, query_idx=q, query_frame=q // PER, source_object=src)


def test_step_and_branch_tracking():
    pipe = TinyPipe()
    seen = []
    hm = HookManager(pipe, {}, 4)
    pipe.dit.blocks[1].register_forward_pre_hook(lambda m, a: seen.append((hm.step, hm.branch)))
    pipe(x0_input(), hm.progress)
    assert seen == [(s, b) for s in range(4) for b in ("cond", "uncond")]
    hm.remove()


def test_zero_branch_equals_removing_attention_residual():
    pipe = TinyPipe(n_blocks=1)
    blk = pipe.dit.blocks[0]
    x = x0_input()
    hm = HookManager(pipe, {"ablation": {"blocks": [0], "steps": "all"}}, 4)
    hm.step, hm.call_in_step = 0, 0
    with torch.no_grad():
        got = blk(x, pipe.ctx, pipe.cam, pipe.tmod, pipe.freqs)
    hm.remove()
    # reference: same block with the projector forced to output exactly 0
    with torch.no_grad():
        w, b = blk.projector.weight.clone(), blk.projector.bias.clone()
        blk.projector.weight.zero_()
        blk.projector.bias.zero_()
        ref = blk(x, pipe.ctx, pipe.cam, pipe.tmod, pipe.freqs)
        blk.projector.weight.copy_(w)
        blk.projector.bias.copy_(b)
        normal = blk(x, pipe.ctx, pipe.cam, pipe.tmod, pipe.freqs)
    assert torch.allclose(got, ref, atol=1e-6)
    assert not torch.allclose(got, normal, atol=1e-3)
    assert not blk.projector._forward_hooks


def test_ablation_window_and_restore():
    x = x0_input()
    base = TinyPipe()(x)
    pipe = TinyPipe()
    hm = HookManager(pipe, {"ablation": {"blocks": [1], "steps": {"start": 2, "end": 4}}}, 4)
    late = pipe(x, hm.progress)
    hm.remove()
    assert not torch.allclose(late, base, atol=1e-5)
    # steps outside the window untouched: ablating only step 3 vs 2-3 differ
    pipe2 = TinyPipe()
    hm2 = HookManager(pipe2, {"ablation": {"blocks": [1], "steps": [3]}}, 4)
    only3 = pipe2(x, hm2.progress)
    hm2.remove()
    assert not torch.allclose(only3, late, atol=1e-5)
    assert torch.allclose(pipe2(x), base, atol=1e-6)      # hooks fully removed


def test_masked_ablation_touches_only_given_tokens():
    pipe = TinyPipe(n_blocks=1)
    blk = pipe.dit.blocks[0]
    x = x0_input()
    t = tokens()
    t.ablation_tokens = np.arange(PER, 2 * PER)          # target latent frame 1
    with torch.no_grad():
        normal = blk(x, pipe.ctx, pipe.cam, pipe.tmod, pipe.freqs)
    hm = HookManager(pipe, {"ablation": {"blocks": [0], "token_mask": "hidden_target"}}, 4, t)
    hm.step, hm.call_in_step = 0, 0
    with torch.no_grad():
        got = blk(x, pipe.ctx, pipe.cam, pipe.tmod, pipe.freqs)
    hm.remove()
    diff = (got - normal).abs().sum(-1)[0]
    # self-attention residual removed for frame-1 tokens only; other tokens
    # differ only through cross-attn/FFN, which are per-token -> identical
    assert diff[:PER].max() < 1e-6 and diff[2 * PER:].max() < 1e-6
    assert diff[PER:2 * PER].min() > 0


def test_attention_log_matches_actual_attention():
    """Recomputed attention rows must reproduce the module's real output."""
    pipe = TinyPipe(n_blocks=2)
    t = tokens()
    hm = HookManager(pipe, {"attention_log": {"blocks": "all", "steps": [0, 2], "key_chunk": 1000}}, 4, t)
    captured = {}

    def grab(m, inp, out):
        if hm.step == 0 and hm.branch == "cond":
            captured.setdefault(id(m), (inp[0].detach(), out.detach()))
    sa = pipe.dit.blocks[1].self_attn
    h = sa.register_forward_hook(grab)
    pipe(x0_input(), hm.progress)
    h.remove()
    hm.remove()

    x, out = captured[id(sa)]
    with torch.no_grad():
        q = wan.rope_apply(sa.norm_q(sa.q(x)), pipe.freqs, HEADS).view(1, S, HEADS, -1)
        k = wan.rope_apply(sa.norm_k(sa.k(x)), pipe.freqs, HEADS).view(1, S, HEADS, -1)
        v = sa.v(x).view(1, S, HEADS, -1)
        p = torch.softmax(torch.einsum("bqhd,bkhd->bhqk", q[:, t.query_idx], k) / np.sqrt(DIM // HEADS), -1)[0]
        o = sa.o(torch.einsum("hqk,khd->qhd", p, v[0]).reshape(len(t.query_idx), DIM))
    assert torch.allclose(o, out[0, t.query_idx], atol=1e-4)      # brute force == real forward

    arr = hm.export_arrays()
    assert list(arr["attn_steps"]) == [0, 2] and list(arr["attn_blocks"]) == [0, 1]
    fm = arr["attn_frame_mass"].astype(np.float32)               # (S, B, h, G, 2F)
    assert fm.shape == (2, 2, HEADS, len(np.unique(t.query_frame)), 2 * F)
    np.testing.assert_allclose(fm.sum(-1), 1.0, atol=5e-3)       # rows are distributions
    # compare block 1 / step 0 summaries with brute force
    pf = p.view(HEADS, -1, 2 * F, PER).sum(-1).numpy()
    for gi, g in enumerate(arr["attn_query_frames"]):
        sel = t.query_frame == g
        np.testing.assert_allclose(fm[0, 1, :, gi], pf[:, sel].mean(1), atol=2e-3)
        om = (p * torch.as_tensor(t.source_object)).view(HEADS, -1, 2 * F, PER).sum(-1)[:, :, F:].numpy()
        np.testing.assert_allclose(arr["attn_object_mass"][0, 1, :, gi].astype(np.float32),
                                   om[:, sel].mean(1), atol=1e-3)


def test_tweedie_and_early_stop():
    pipe = TinyPipe()
    x = x0_input()
    hm = HookManager(pipe, {"tweedie": {"steps": [0, 1], "stop_after": 1}}, 4)
    with pytest.raises(EarlyStop) as e:
        pipe(x, hm.progress)
    assert e.value.step == 1 and set(hm.tweedie) == {0, 1}
    # x0 = x_t - sigma * v at step 0
    with torch.no_grad():
        v = 0.5 * pipe.model(x, "c") + 0.5 * pipe.model(x, "u")
    ref = x - pipe.scheduler.sigmas[0] * v
    assert torch.allclose(hm.tweedie[0].float(), ref, atol=2e-2)
    torch.testing.assert_close(e.value.x0.float(), hm.tweedie[1].float(), atol=2e-2, rtol=1e-2)
    hm.remove()
    assert "step" not in vars(pipe.scheduler)                    # class method restored
    assert pipe(x).shape == x.shape


def test_step_specs():
    assert resolve_steps("early_third", 50) == set(range(17))
    assert resolve_steps("late_third", 50) == set(range(33, 50))
    assert resolve_steps({"frac": [0, 0.4]}, 50) == set(range(20))
