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


def test_group_logs_at_the_stop_step_are_complete_after_an_early_stop(tmp_path):
    """E3J: masses and maps logged at the step a run stops after are written in every block (the model runs before
    the scheduler step that raises), so the clip's files finish and none is left half-written."""
    pipe = TinyPipe(n_blocks=2)
    every = {"steps": [1, 2], "blocks": "all"}
    cfg = {"attention_groups": {"near_radius": 1, "max_queries_per_group": 12, "query_chunk": 32, "key_chunk": 1000,
                                "masses": every, "maps": every},
           "tweedie": {"steps": [2], "stop_after": 2}}
    hm = HookManager(pipe, cfg, 4, group_tokens(), out_dir=tmp_path)
    with pytest.raises(EarlyStop) as e:
        pipe(x0_input(), hm.progress)
    arr = hm.export_arrays()
    hm.remove()
    assert e.value.step == 2
    assert arr["attn_groups_masses_written"].all() and arr["attn_groups_maps_written"].all()
    assert list(arr["attn_groups_maps_steps"]) == [1, 2] and arr["attn_groups_maps_written"].shape == (2, 2)
    maps = np.load(tmp_path / "attn_groups_maps.npy")
    assert np.isfinite(maps[1, :, :, F:]).any()                      # step 2's rows were really filled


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


# ----------------------------------------------------------------- attention maps
def map_tokens():
    """A few single tokens per direction: generated side in [0, F*PER), input side in [F*PER, S)."""
    rng = np.random.default_rng(3)
    gen = np.sort(rng.choice(F * PER, 4, replace=False))
    inp = F * PER + np.sort(rng.choice(F * PER, 3, replace=False))
    t = tokens()
    t.height, t.width = H, W
    t.map_tokens = {"generated_to_input": (gen, gen // PER, np.array(["object", "object", "background", "grid"])),
                    "input_to_generated": (inp, (inp - F * PER) // PER, np.array(["object"] * 3))}
    return t


def maps_cfg(**over):
    return {"attention_maps": {"blocks": "all", "steps": [0, 2], "key_chunk": 1000, **over}}


def test_attention_maps_match_actual_attention(tmp_path):
    """Each saved map is the token's real softmax row over the other video, x keys in that video."""
    pipe = TinyPipe(n_blocks=2)
    t = map_tokens()
    hm = HookManager(pipe, maps_cfg(), 4, t, out_dir=tmp_path)
    captured = {}

    def grab(m, inp, out):
        if hm.step == 2 and hm.branch == "cond":
            captured.setdefault(id(m), (inp[0].detach(), out.detach()))
    sa = pipe.dit.blocks[1].self_attn
    h = sa.register_forward_hook(grab)
    pipe(x0_input(), hm.progress)
    h.remove()
    arr = hm.export_arrays()
    hm.remove()

    x, out = captured[id(sa)]
    gen, inp = t.map_tokens["generated_to_input"][0], t.map_tokens["input_to_generated"][0]
    with torch.no_grad():
        q = wan.rope_apply(sa.norm_q(sa.q(x)), pipe.freqs, HEADS).view(1, S, HEADS, -1)
        k = wan.rope_apply(sa.norm_k(sa.k(x)), pipe.freqs, HEADS).view(1, S, HEADS, -1)
        v = sa.v(x).view(1, S, HEADS, -1)

        def rows(idx):
            return torch.softmax(torch.einsum("bqhd,bkhd->bhqk", q[:, idx], k) / np.sqrt(DIM // HEADS), -1)[0]
        p_gen, p_inp = rows(gen), rows(inp)
        o = sa.o(torch.einsum("hqk,khd->qhd", p_gen, v[0]).reshape(len(gen), DIM))
    assert torch.allclose(o, out[0, gen], atol=1e-4)          # brute force == the module's own forward

    scale = F * PER                                             # keys in the other video
    g2i = np.load(tmp_path / "attn_map_generated_to_input.npy", mmap_mode="r")
    i2g = np.load(tmp_path / "attn_map_input_to_generated.npy", mmap_mode="r")
    assert g2i.shape == (2, 2, len(gen), HEADS, F, H, W) and g2i.dtype == np.float16
    assert i2g.shape == (2, 2, len(inp), HEADS, F, H, W)
    want_g2i = (p_gen[:, :, F * PER:] * scale).transpose(0, 1).reshape(len(gen), HEADS, F, H, W).numpy()
    want_i2g = (p_inp[:, :, :F * PER] * scale).transpose(0, 1).reshape(len(inp), HEADS, F, H, W).numpy()
    np.testing.assert_allclose(g2i[1, 1].astype(np.float32), want_g2i, rtol=2e-3, atol=1e-3)   # step 2, block 1
    np.testing.assert_allclose(i2g[1, 1].astype(np.float32), want_i2g, rtol=2e-3, atol=1e-3)
    # a map's total is the share of attention crossing to the other video; the rest stays in its own
    own = p_gen[:, :, :F * PER].sum(-1).transpose(0, 1).numpy()
    np.testing.assert_allclose(g2i[1, 1].astype(np.float32).sum((-3, -2, -1)) / scale + own, 1.0, atol=5e-3)

    assert arr["attn_map_written"].all() and list(arr["attn_map_steps"]) == [0, 2]
    assert float(arr["attn_map_scale"]) == scale and str(arr["attn_map_heads"]) == "all"
    assert list(arr["attn_map_generated_to_input_tokens"]) == list(gen)
    assert list(arr["attn_map_input_to_generated_frames"]) == list((inp - F * PER) // PER)


def test_attention_maps_leave_the_output_untouched(tmp_path):
    """Logging observes only (AGENTS.md rule 12): the generated latents are bit-identical."""
    pipe = TinyPipe(n_blocks=2)
    baseline = pipe(x0_input())
    hm = HookManager(pipe, maps_cfg(steps="all"), 4, map_tokens(), out_dir=tmp_path)
    logged = pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()
    assert torch.equal(logged, baseline)


def test_head_mean_is_the_mean_of_the_heads(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    every, mean = tmp_path / "all", tmp_path / "mean"
    for heads, out in (("all", every), ("mean", mean)):
        hm = HookManager(pipe, maps_cfg(heads=heads), 4, map_tokens(), out_dir=out)
        pipe(x0_input(), hm.progress)
        hm.export_arrays()
        hm.remove()
    per_head = np.load(every / "attn_map_generated_to_input.npy").astype(np.float32)
    averaged = np.load(mean / "attn_map_generated_to_input.npy").astype(np.float32)
    assert averaged.shape[3] == 1
    np.testing.assert_allclose(averaged[:, :, :, 0], per_head.mean(3), rtol=2e-3, atol=1e-3)


def test_a_clip_that_never_finished_leaves_no_map_files(tmp_path):
    """On the pod disk the maps are ~150 GB a clip; a failed clip's must not fill the next one's room."""
    pipe = TinyPipe(n_blocks=2)
    hm = HookManager(pipe, maps_cfg(), 4, map_tokens(), out_dir=tmp_path)
    pipe(x0_input(), hm.progress)
    assert (tmp_path / "attn_map_generated_to_input.npy").exists()
    hm.remove()                                  # no export_arrays: the clip failed
    assert not list(tmp_path.glob("attn_map_*.npy"))

    hm = HookManager(pipe, maps_cfg(), 4, map_tokens(), out_dir=tmp_path)
    pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()                                  # finished: the files stay
    assert len(list(tmp_path.glob("attn_map_*.npy"))) == 2
    assert hm.describe()["attention_maps"]["directions"]["generated_to_input"]["object"] == 2


def test_attention_maps_refuse_without_a_folder_or_tokens(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    with pytest.raises(ValueError, match="out_dir"):
        HookManager(pipe, maps_cfg(), 4, map_tokens())
    with pytest.raises(ValueError, match="map_tokens"):
        HookManager(pipe, maps_cfg(), 4, tokens(), out_dir=tmp_path)


def attached_hooks(pipe):
    return sum(len(b._forward_pre_hooks) + len(b.self_attn._forward_hooks) for b in pipe.dit.blocks)


def test_a_full_disk_refuses_before_any_work_and_leaves_nothing_behind(tmp_path, monkeypatch):
    """Sparse map files would turn a full disk into SIGBUS mid-clip; reserving them makes it an
    OSError up front, and the half-built manager takes its hooks and files with it (rule 4)."""
    import errno

    def full(fd, offset, length):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr("os.posix_fallocate", full, raising=False)
    pipe = TinyPipe(n_blocks=2)
    before = attached_hooks(pipe)
    with pytest.raises(OSError, match="no room"):
        HookManager(pipe, maps_cfg(), 4, map_tokens(), out_dir=tmp_path)
    assert attached_hooks(pipe) == before
    assert not list(tmp_path.glob("attn_map_*.npy"))


def test_a_clip_that_fails_after_export_discards_its_maps(tmp_path):
    """e.g. the copy to the volume fails: the clip is not finalized, and its maps must go."""
    pipe = TinyPipe(n_blocks=2)
    hm = HookManager(pipe, maps_cfg(), 4, map_tokens(), out_dir=tmp_path)
    pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.discard_outputs()
    hm.remove()
    assert not list(tmp_path.glob("attn_map_*.npy"))


def test_maps_that_never_fired_are_a_failure_not_a_clip(tmp_path):
    """branch 'uncond' without CFG never runs: refusing beats keeping 150 GB of zeros as 'done'."""
    pipe = TinyPipe(n_blocks=2)
    hm = HookManager(pipe, maps_cfg(branch="uncond"), 4, map_tokens(), out_dir=tmp_path)
    pipe(x0_input(), hm.progress, cfg=False)
    with pytest.raises(ValueError, match="wrote nothing"):
        hm.export_arrays()
    hm.remove()
    assert not list(tmp_path.glob("attn_map_*.npy"))


# ----------------------------------------------------------------- group-level attention and states
def group_tokens(max_queries=12):
    """Object in both generated frames; in the input only in frame 0, so latent frame 1 is hidden."""
    from vmem.data.tokens import TokenGrid, sample_group_queries, token_groups

    grid = TokenGrid(num_video_frames=4 * F - 3)                # F latent frames at 480x832: 30 x 52
    generated = np.zeros((F, H, W), bool)
    generated[:, 5:9, 10:16] = True
    source = np.zeros((F, H, W), bool)
    source[0, 5:9, 12:18] = True
    t = tokens()
    t.height, t.width = H, W
    t.groups = token_groups(generated, source, grid, near_radius=1)
    t.group_queries = sample_group_queries(t.groups, max_queries, seed=0)
    t.hidden_latent = [1]
    return t


def groups_cfg(**over):
    every = {"steps": [0, 2], "blocks": "all"}
    return {"attention_groups": {"near_radius": 1, "max_queries_per_group": 12, "query_chunk": 32,
                                 "key_chunk": 1000, "masses": every, "maps": every, "head_maps": every,
                                 "states": every, "key_maps": every, **over}}


def group_means(values, groups, n):
    """(S, ...) -> (n, ...) means per group, NaN where a group is empty."""
    out = np.full((n, *values.shape[1:]), np.nan)
    for g in range(n):
        if (groups == g).any():
            out[g] = values[groups == g].mean(0)
    return out


def test_group_attention_matches_actual_attention(tmp_path):
    """Masses, value-weighted masses, head-averaged maps and per-head hidden-frame maps all equal a
    brute-force computation from the block's own inputs, and that computation is the block's real one."""
    pipe = TinyPipe(n_blocks=2)
    t = group_tokens()
    hm = HookManager(pipe, groups_cfg(), 4, t, out_dir=tmp_path)
    captured = {}

    def grab(m, inp, out):
        if hm.step == 2 and hm.branch == "cond":
            captured.setdefault("attn", (inp[0].detach(), out.detach()))
    blk = pipe.dit.blocks[1]
    sa = blk.self_attn
    h = sa.register_forward_hook(grab)
    pipe(x0_input(), hm.progress)
    h.remove()
    arr = hm.export_arrays()
    hm.remove()

    x, out = captured["attn"]
    G = 6 * F
    with torch.no_grad():
        q = wan.rope_apply(sa.norm_q(sa.q(x)), pipe.freqs, HEADS).view(S, HEADS, -1)
        k = wan.rope_apply(sa.norm_k(sa.k(x)), pipe.freqs, HEADS).view(S, HEADS, -1)
        v = sa.v(x).view(S, HEADS, -1)
        p_all = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / np.sqrt(DIM // HEADS), -1)    # (h, S, S)
        assert torch.allclose(sa.o(torch.einsum("hqk,khd->qhd", p_all, v).reshape(S, DIM)), out[0], atol=1e-4)
        write = (blk.projector.weight @ sa.o.weight).numpy()
        hd = DIM // HEADS
        weights = np.stack([np.linalg.norm(v[:, i].numpy() @ write[:, i * hd:(i + 1) * hd].T, axis=-1)
                            for i in range(HEADS)])                                           # (h, S)
    p = p_all[:, t.group_queries].numpy()                                                    # (h, nq, S)
    query_groups = t.groups[t.group_queries]
    onehot = np.eye(G)[t.groups]                                                              # (S, G)
    want_mass = np.stack([group_means((p[i] @ onehot), query_groups, G) for i in range(HEADS)])
    want_value = np.stack([group_means(((p[i] * weights[i]) @ onehot), query_groups, G) for i in range(HEADS)])
    rows = np.stack([group_means(p[i], query_groups, G)[:3 * F] for i in range(HEADS)])       # (h, 3F, S)
    scale = F * PER

    mass = np.load(tmp_path / "attn_groups_mass.npy")[1, 1]                                  # step 2, block 1
    np.testing.assert_allclose(mass, want_mass, rtol=1e-4, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(np.nansum(mass, -1)[~np.isnan(mass[..., 0])], 1.0, atol=1e-5)    # rows sum to 1
    np.testing.assert_allclose(np.load(tmp_path / "attn_groups_value_mass.npy")[1, 1], want_value,
                               rtol=1e-4, atol=1e-6, equal_nan=True)
    maps = np.load(tmp_path / "attn_groups_maps.npy")[1, 1].astype(np.float32)               # (3F, 2F, H, W)
    np.testing.assert_allclose(maps.reshape(3 * F, S), rows.mean(0) * scale, rtol=2e-3, atol=1e-3)
    head = np.load(tmp_path / "attn_groups_head_maps.npy")[1, 1].astype(np.float32)           # (1, h, F, H, W)
    hidden_object = 1 * 3                                                                      # generated/f01/object
    np.testing.assert_allclose(head.reshape(1, HEADS, F * PER)[0], rows[:, hidden_object, F * PER:] * scale,
                               rtol=2e-3, atol=1e-3)
    assert list(arr["attn_groups_head_map_groups"]) == [hidden_object]
    assert arr["attn_groups_labels"][hidden_object] == "generated/f01/object"
    assert arr["attn_groups_masses_written"].all() and list(arr["attn_groups_maps_steps"]) == [0, 2]


def test_key_maps_are_every_tokens_attention_on_the_input_object(tmp_path):
    """Per token of both videos: the head-averaged softmax weight summed over the input's object (all frames, then
    each frame), x the set's share of the keys - equal to a brute-force computation from the block's own inputs.
    A frame without object tokens is NaN."""
    pipe = TinyPipe(n_blocks=2)
    t = group_tokens()
    cfg = {"attention_groups": {"near_radius": 1, "key_chunk": 1000, "key_maps": {"steps": [0, 2], "blocks": "all"}}}
    hm = HookManager(pipe, cfg, 4, t, out_dir=tmp_path)
    captured = {}

    def grab(m, inp, out):
        if hm.step == 2 and hm.branch == "cond":
            captured.setdefault("x", inp[0].detach())
    sa = pipe.dit.blocks[1].self_attn
    h = sa.register_forward_hook(grab)
    pipe(x0_input(), hm.progress)
    h.remove()
    arr = hm.export_arrays()
    info = hm.describe()["attention_groups"]
    hm.remove()

    x = captured["x"]
    with torch.no_grad():
        q = wan.rope_apply(sa.norm_q(sa.q(x)), pipe.freqs, HEADS).view(S, HEADS, -1)
        k = wan.rope_apply(sa.norm_k(sa.k(x)), pipe.freqs, HEADS).view(S, HEADS, -1)
        p_all = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / np.sqrt(DIM // HEADS), -1).numpy()  # (h, S, S)
    obj0 = t.groups == (F + 0) * 3                                   # input/f00/object; frame 1 has none
    assert obj0.sum() > 0 and not (t.groups == (F + 1) * 3).any()
    want = p_all[:, :, obj0].sum(-1).mean(0) * S / obj0.sum()        # (S,) x the set's share of the keys
    km = np.load(tmp_path / "attn_groups_key_maps.npy")[1, 1].astype(np.float32)               # step 2, block 1
    assert km.shape == (1 + F, 2 * F, H, W)
    np.testing.assert_allclose(km[0].reshape(S), want, rtol=2e-3, atol=1e-3)                   # all input frames
    np.testing.assert_allclose(km[1].reshape(S), want, rtol=2e-3, atol=1e-3)                   # frame 0 alone
    assert np.isnan(km[2]).all()                                                                # frame 1: no object
    assert list(arr["attn_groups_key_sets"]) == ["input/object", "input/f00/object", "input/f01/object"]
    assert list(arr["attn_groups_key_set_sizes"]) == [obj0.sum(), obj0.sum(), 0]
    assert arr["attn_groups_key_maps_written"].all() and info["key_sets"]["input/object"] == obj0.sum()
    assert not (tmp_path / "attn_groups_mass.npy").exists()                                     # only what was asked


def test_key_maps_averaged_over_a_region_are_the_region_masses(tmp_path):
    """Two independent paths to the same number: the per-token key maps (indicator values through the attention
    kernel), averaged over a region's sampled tokens, equal the region-to-region masses (explicit softmax)."""
    pipe = TinyPipe(n_blocks=2)
    t = group_tokens()
    one = {"steps": [2], "blocks": "all"}
    cfg = {"attention_groups": {"near_radius": 1, "max_queries_per_group": 12, "key_chunk": 1000,
                                "masses": one, "key_maps": one}}
    hm = HookManager(pipe, cfg, 4, t, out_dir=tmp_path)
    pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()
    G = 6 * F
    mass = np.load(tmp_path / "attn_groups_mass.npy")[0].mean(1)                     # (blocks, G, G), heads averaged
    km = np.load(tmp_path / "attn_groups_key_maps.npy")[0].astype(np.float64)         # (blocks, sets, 2F, H, W)
    obj = [(F + f) * 3 for f in range(F)]
    size = np.isin(t.groups, obj).sum()
    for b in range(2):
        per_token = km[b, 0].reshape(S) * size / S                                     # back to a share
        for g in range(G):
            sampled = t.group_queries[t.groups[t.group_queries] == g]
            if len(sampled):
                np.testing.assert_allclose(per_token[sampled].mean(), mass[b, g, obj].sum(), rtol=3e-3, atol=1e-6)


def _model_width_check(device, dtype, frames):
    """key_attention on one ReCamMaster self-attention at the model's width (1536, 12 heads of 128) and 57 columns
    (the E3R run's 22 key sets, 30 hop markers and 5 two-hop regions), against the explicit softmax, head by head."""
    from vmem.models.attention_groups import key_attention

    torch.manual_seed(0)
    sa = wan.SelfAttention(1536, 12).to(device, dtype).eval()
    d = wan.precompute_freqs_cis_3d(128)
    freqs = torch.cat([d[0][:frames].view(frames, 1, 1, -1).expand(frames, H, W, -1),
                       d[1][:H].view(1, H, 1, -1).expand(frames, H, W, -1),
                       d[2][:W].view(1, 1, W, -1).expand(frames, H, W, -1)], dim=-1).reshape(frames * H * W, 1, -1)
    freqs = freqs.to(device)
    n = frames * H * W
    x = torch.randn(1, n, 1536, device=device).to(dtype)
    indicator = torch.cat([(torch.rand(n, 22, device=device) < 0.05).float(), torch.rand(n, 35, device=device)], 1)
    with torch.no_grad():
        got = key_attention(sa, x, freqs, columns=indicator, rope_apply=wan.rope_apply, key_chunk=1000)
        q = wan.rope_apply(sa.norm_q(sa.q(x)), freqs, 12).view(n, 12, 128).float()
        k = wan.rope_apply(sa.norm_k(sa.k(x)), freqs, 12).view(n, 12, 128).float()
        want = torch.zeros(n, 57, device=device)
        for h in range(12):
            want += torch.softmax(q[:, h] @ k[:, h].T / np.sqrt(128), -1) @ indicator / 12
    assert got.shape == (n, 57)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-6)


def test_key_attention_at_the_models_width():
    _model_width_check("cpu", torch.float32, frames=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU: the memory-efficient kernel path")
def test_key_attention_on_the_gpu_kernel():
    """The path the run takes: bfloat16 model, float32 recompute, memory-efficient kernel only. Run on the VM
    before a key_maps run."""
    _model_width_check("cuda", torch.bfloat16, frames=8)


def test_hop_maps_follow_the_object_through_the_real_blocks(tmp_path):
    """Hop maps from a run equal brute force over every choice of blocks, with each block's own attention; their one
    hop after block 0 is that block's key map, and the two-hop split adds up to the two-hop map."""
    from itertools import combinations

    from vmem.models.attention_groups import VIA_REGIONS, via_regions

    n_blocks = 3
    pipe = TinyPipe(n_blocks=n_blocks)
    t = group_tokens()
    one = {"steps": [2], "blocks": "all"}
    cfg = {"attention_groups": {"near_radius": 1, "key_chunk": 1000, "key_maps": one, "hop_maps": one}}
    hm = HookManager(pipe, cfg, 4, t, out_dir=tmp_path)
    captured = {}

    def grab(b):
        def hook(m, inp, out):
            if hm.step == 2 and hm.branch == "cond":
                captured.setdefault(b, inp[0].detach())
        return hook
    handles = [blk.self_attn.register_forward_hook(grab(b)) for b, blk in enumerate(pipe.dit.blocks)]
    pipe(x0_input(), hm.progress)
    for handle in handles:
        handle.remove()
    arr = hm.export_arrays()
    hm.remove()

    A = []
    with torch.no_grad():
        for b, blk in enumerate(pipe.dit.blocks):
            sa, x = blk.self_attn, captured[b]
            q = wan.rope_apply(sa.norm_q(sa.q(x)), pipe.freqs, HEADS).view(S, HEADS, -1)
            k = wan.rope_apply(sa.norm_k(sa.k(x)), pipe.freqs, HEADS).view(S, HEADS, -1)
            A.append(torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / np.sqrt(DIM // HEADS), -1).mean(0).double())
    u = torch.as_tensor(np.isin(t.groups, [(F + f) * 3 for f in range(F)]), dtype=torch.float64)
    scale = S / u.sum()
    regions = torch.as_tensor(via_regions(t.groups, F, t.hidden_latent))
    hops = np.load(tmp_path / "attn_groups_hop_maps.npy")[0].astype(np.float64)        # (blocks, K + 5, 2F, H, W)
    K = n_blocks
    assert hops.shape[1] == K + len(VIA_REGIONS)
    assert list(arr["attn_groups_hop_labels"][:2]) == ["1 hop", "2 hops"]
    for b in range(n_blocks):
        n = b + 1
        for k in range(1, K + 1):
            got = hops[b, k - 1].reshape(S)
            if k > n:
                assert np.isnan(got).all()
                continue
            want = torch.zeros(S, dtype=torch.float64)
            for chosen in combinations(range(n), k):
                v = u
                for bb in chosen:
                    v = A[bb] @ v
                want += v
            want = (want / len(list(combinations(range(n), k))) * scale).numpy()
            np.testing.assert_allclose(got, want, rtol=3e-3, atol=2e-3)
        if n >= 2:
            pairs = list(combinations(range(n), 2))
            for r in range(len(VIA_REGIONS)):
                want = sum(A[b2] @ ((regions == r).double() * (A[b1] @ u)) for b1, b2 in pairs) / len(pairs) * scale
                np.testing.assert_allclose(hops[b, K + r].reshape(S), want.numpy(), rtol=3e-3, atol=2e-3)
            np.testing.assert_allclose(hops[b, K:].sum(0), hops[b, 1], rtol=5e-3, atol=5e-3)
    key = np.load(tmp_path / "attn_groups_key_maps.npy")[0, 0, 0].astype(np.float64)      # block 0, all input frames
    np.testing.assert_allclose(hops[0, 0], key, rtol=3e-3, atol=2e-3)


def test_hop_maps_alone_leave_the_output_untouched(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    baseline = pipe(x0_input())
    cfg = {"attention_groups": {"near_radius": 1, "key_chunk": 1000, "hop_maps": {"steps": "all"}}}
    hm = HookManager(pipe, cfg, 4, group_tokens(), out_dir=tmp_path)
    logged = pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()
    assert torch.equal(logged, baseline)


def test_key_maps_alone_leave_the_output_untouched(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    baseline = pipe(x0_input())
    cfg = {"attention_groups": {"near_radius": 1, "key_chunk": 1000, "key_maps": {"steps": "all", "blocks": "all"}}}
    hm = HookManager(pipe, cfg, 4, group_tokens(), out_dir=tmp_path)
    logged = pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()
    assert torch.equal(logged, baseline)


def test_group_states_are_the_residual_stream_and_the_attention_write(tmp_path):
    """The residual is the block's output; the write is gate * projector(attention), with the gate of the
    block's own adaptive modulation."""
    pipe = TinyPipe(n_blocks=2)
    t = group_tokens()
    hm = HookManager(pipe, groups_cfg(), 4, t, out_dir=tmp_path)
    captured = {}
    blk = pipe.dit.blocks[0]

    def grab(name):
        def hook(m, inp, out):
            if hm.step == 2 and hm.branch == "cond":
                captured.setdefault(name, out.detach())
        return hook
    handles = [blk.projector.register_forward_hook(grab("projector")), blk.register_forward_hook(grab("block"))]
    pipe(x0_input(), hm.progress)
    for handle in handles:
        handle.remove()
    hm.export_arrays()
    hm.remove()

    G = 6 * F
    gate = (blk.modulation + pipe.tmod).chunk(6, dim=1)[2]
    want_write = group_means((captured["projector"] * gate)[0].detach().numpy(), t.groups, G)
    want_residual = group_means(captured["block"][0].numpy(), t.groups, G)
    np.testing.assert_allclose(np.load(tmp_path / "attn_groups_attention_write.npy")[1, 0], want_write,
                               rtol=1e-4, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(np.load(tmp_path / "attn_groups_residual.npy")[1, 0], want_residual,
                               rtol=1e-4, atol=1e-6, equal_nan=True)


def test_group_logging_leaves_the_output_untouched(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    baseline = pipe(x0_input())
    hm = HookManager(pipe, groups_cfg(), 4, group_tokens(), out_dir=tmp_path)
    logged = pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()
    assert torch.equal(logged, baseline)


def test_an_ablated_branch_is_recorded_as_writing_nothing(tmp_path):
    """The states record what the block actually added: under zero_branch, nothing."""
    pipe = TinyPipe(n_blocks=2)
    cfg = {**groups_cfg(), "ablation": {"blocks": [1], "steps": "all", "mode": "zero_branch"}}
    hm = HookManager(pipe, cfg, 4, group_tokens(), out_dir=tmp_path)
    pipe(x0_input(), hm.progress)
    hm.export_arrays()
    hm.remove()
    write = np.load(tmp_path / "attn_groups_attention_write.npy")
    assert np.nanmax(np.abs(write[:, 1])) == 0 and np.nanmax(np.abs(write[:, 0])) > 0


def test_group_logs_that_never_fired_are_refused_and_deleted(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    hm = HookManager(pipe, groups_cfg(branch="uncond"), 4, group_tokens(), out_dir=tmp_path)
    pipe(x0_input(), hm.progress, cfg=False)
    with pytest.raises(ValueError, match="wrote nothing"):
        hm.export_arrays()
    hm.remove()
    assert not list(tmp_path.glob("attn_groups_*.npy"))


def test_head_maps_without_hidden_frames_refuse_and_leave_nothing_behind(tmp_path):
    pipe = TinyPipe(n_blocks=2)
    t = group_tokens()
    t.hidden_latent = []
    before = attached_hooks(pipe)
    with pytest.raises(ValueError, match="hidden"):
        HookManager(pipe, groups_cfg(), 4, t, out_dir=tmp_path)
    assert attached_hooks(pipe) == before and not list(tmp_path.glob("attn_groups_*.npy"))
