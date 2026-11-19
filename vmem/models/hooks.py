"""Hook manager: ablation, attention logging and Tweedie estimates.

Never edit ReCamMaster's files. Everything here attaches to a loaded
pipeline through PyTorch hooks or by wrapping methods on the pipeline
*instance*, and ``remove()`` restores it exactly.

How the pieces attach (ReCamMaster @ fcf98bc):

* Step index: the denoising loop is
  ``for progress_id, timestep in enumerate(progress_bar_cmd(scheduler.timesteps))``.
  We pass ``progress_bar_cmd=hooks.progress`` so we know the step before
  each model call. No monkeypatching needed.
* CFG branch: each step calls the DiT for the positive prompt, then (if
  cfg_scale != 1) the negative one. A pre-hook on ``dit.blocks[0]`` counts
  calls within a step: call 0 = "cond", call 1 = "uncond".
* Ablation ("disable the 3D attention of block i"): in DiTBlock.forward,
  ``x = x + gate_msa * self.projector(self.self_attn(input_x, freqs))``.
  mode ``zero_branch`` zeroes the projector output, removing the whole
  self-attention residual (default, and the plan's first sweep). mode
  ``zero_attn`` zeroes self_attn's output, which leaves the projector bias.
  Optional ``token_mask`` restricts either mode to given query tokens (the
  "hidden target frames" refinement). The rest of the ladder in
  ``docs/ablation_plan.md`` (``identity_attention``, ``skip_block``,
  ``zero_camera``, ``mask_source_attention``, ...) changes what the block
  *computes*, which an output hook cannot do, so those modes replace a
  module instead; :mod:`vmem.models.ablation` owns them and this manager
  applies them under the same ``blocks`` / ``steps`` / ``branches`` selection.
* Attention logging: a forward hook on ``block.self_attn`` re-computes
  q (selected query rows only) and k (all tokens, in chunks) from the same
  inputs, with the module's own norms and RoPE, and stores small summaries.
  The full 65,520 x 65,520 matrix is never materialised.
* Attention maps (:mod:`vmem.models.attention_maps`): the same re-computation
  for single tokens, keeping each one's whole row over the *other* video as a
  3D map, written to the clip's folder as the steps run.
* Tweedie: the scheduler is flow matching with a velocity target
  (``prev = sample + v * (sigma_next - sigma)``), so the clean-video
  estimate is ``x0 = x_t - sigma * v``. We wrap ``pipe.scheduler.step`` on
  the instance. ``stop_after`` raises EarlyStop after that step. The
  estimate is formed at *every* step, because the relative change of x0
  from one step to the next is what says when it settles
  (``docs/ablation_plan.md`` section 5.3) and a norm costs nothing next to
  a DiT forward; only the selected steps are kept as latents.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import torch

from vmem.models import ablation as ablation_modes
from vmem.models import attention_groups, attention_maps, seams, steering
from vmem.models.specs import resolve_blocks, resolve_steps  # noqa: F401  (re-exported; callers import them here)

STEER_LOG_COLUMNS = ("step", "block", "branch", "batch", "s_before", "s_after", "s_object", "clamped", "u_norm")


class EarlyStop(Exception):
    def __init__(self, step: int, x0: torch.Tensor):
        super().__init__(f"early stop after step {step}")
        self.step = step
        self.x0 = x0


@dataclass
class TokenInfo:
    """Per-case token sets used by attention logging / masked ablation."""
    num_frames: int                   # latent frames per video (21)
    per_frame: int                    # tokens per latent frame (1560)
    query_idx: np.ndarray             # target-side query tokens
    query_frame: np.ndarray           # latent frame of each query
    source_object: np.ndarray | None = None   # bool over full sequence
    ablation_tokens: np.ndarray | None = None  # token idx for masked ablation
    ablation_keys: np.ndarray | None = None    # key idx mask_object_attention drops (input view only)
    query_source: str = "grid"        # "reference_mask" | "grid"
    height: int | None = None         # token grid rows per latent frame (30)
    width: int | None = None          # token grid columns per latent frame (52)
    # direction -> (token_idx, latent_frame, kind), for attention maps (vmem.models.attention_maps)
    map_tokens: dict | None = None
    # for group-level attention (vmem.models.attention_groups): every token's group, the sampled query
    # tokens, and the latent frames where the object is out of the input's view
    groups: np.ndarray | None = None
    group_queries: np.ndarray | None = None
    hidden_latent: list | None = None
    # for steer_direction (vmem.models.steering): name -> token idx, vmem.data.tokens.steer_token_sets
    steer: dict | None = None


@dataclass
class _AttnStore:
    steps: list[int]
    blocks: list[int]
    qframes: np.ndarray
    frame_mass: dict = field(default_factory=dict)   # (step, block) -> (heads, nq_frames, 2F)
    object_mass: dict = field(default_factory=dict)  # (step, block) -> (heads, nq_frames, F_src)


def attention_rows(module, x, freqs, query_idx, rope_apply, key_chunk: int = 8192):
    """Softmax attention rows of ``module`` (a ``block.self_attn``) for the queries ``query_idx``.

    Recomputes q for those tokens and k for every token (in chunks), with the module's own norms and
    RoPE, from the inputs its forward received. Returns (heads, queries, all keys), float32.
    """
    nh, hd = module.num_heads, module.head_dim
    S = x.shape[1]
    q = rope_apply(module.norm_q(module.q(x[:, query_idx])), freqs[query_idx], nh)
    q = q.view(1, -1, nh, hd).float()
    logits = []
    for s in range(0, S, key_chunk):
        k = rope_apply(module.norm_k(module.k(x[:, s:s + key_chunk])), freqs[s:s + key_chunk], nh)
        k = k.view(1, -1, nh, hd).float()
        logits.append(torch.einsum("bqhd,bkhd->bhqk", q, k))
        del k
    return torch.softmax(torch.cat(logits, dim=-1) / math.sqrt(hd), dim=-1)[0]


class HookManager:
    def __init__(self, pipe, hooks_cfg: dict | None, num_steps: int, token_info: TokenInfo | None = None,
                 out_dir=None):
        self.pipe = pipe
        self.dit = pipe.dit
        self.cfg = hooks_cfg or {}
        self.num_steps = num_steps
        self.num_blocks = len(self.dit.blocks)
        self.tokens = token_info
        self.out_dir = out_dir          # the clip's folder: where attention maps are written
        self.maps: attention_maps.MapWriter | None = None
        self.group_log: attention_groups.GroupWriter | None = None
        self.step = -1
        self.call_in_step = -1
        self._handles = []
        self._stack = contextlib.ExitStack()   # module-swap ablations (vmem.models.ablation)
        self._orig_step = None
        self.tweedie: dict[int, torch.Tensor] = {}
        # One entry per step taken: how far x0 moved since the previous step, and the step's sigma.
        self.x0_change: list[float | None] = []
        self.x0_sigmas: list[float] = []
        self.attn: _AttnStore | None = None
        self.steer_settings: steering.SteerSettings | None = None
        # One row per steered call: step, block, branch (0 cond, 1 uncond), batch element, then the record
        # steering.steer returns (STEER_LOG_COLUMNS). Small: 50 steps x 12 blocks x 2 branches.
        self.steer_log: list[list[float]] = []
        # Replaced by _attach_ablation; "no ablation configured" is never active.
        self.ablation_active = (lambda: False)
        try:
            self._attach()
        except BaseException:
            # One pipeline serves every clip of a run (rule 4): whatever was attached before the
            # failure comes off again, and a map file already created is deleted.
            self.remove()
            raise

    # ------------------------------------------------------------ plumbing
    @property
    def branch(self) -> str:
        return "cond" if self.call_in_step <= 0 else "uncond"

    def progress(self, iterable: Iterable, *args, **kwargs):
        """Use as ``progress_bar_cmd``; wraps tqdm and tracks the step."""
        try:
            from tqdm import tqdm
            iterable = tqdm(iterable, *args, **kwargs)
        except ImportError:
            pass
        for i, t in enumerate(iterable):
            self.step = i
            self.call_in_step = -1
            yield t

    def _count_call(self, module, args):
        self.call_in_step += 1

    def _attach(self):
        self._handles.append(self.dit.blocks[0].register_forward_pre_hook(self._count_call))
        if self.cfg.get("ablation"):
            self._attach_ablation(self.cfg["ablation"])
        if self.cfg.get("attention_log"):
            self._attach_attention(self.cfg["attention_log"])
        if self.cfg.get("attention_maps"):
            self._attach_attention_maps(self.cfg["attention_maps"])
        if self.cfg.get("attention_groups"):
            self._attach_attention_groups(self.cfg["attention_groups"])
        if self.cfg.get("tweedie"):
            self._attach_tweedie(self.cfg["tweedie"])

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._stack.close()   # undoes every module swap, in reverse order
        for writer in (self.maps, self.group_log):
            if writer is not None:
                writer.close()   # deletes the files of a clip that never reached export_arrays
        if self._orig_step is not None:
            try:
                del self.pipe.scheduler.step  # drop instance attr, class method returns
            except AttributeError:
                pass
            self._orig_step = None

    def discard_outputs(self):
        """Delete what this clip wrote to its folder (attention maps), finished or not. For a clip that
        failed after export_arrays: its folder is not cleaned up, and the maps are ~150 GB."""
        for writer in (self.maps, self.group_log):
            if writer is not None:
                writer.discard()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    # ------------------------------------------------------------ ablation
    def _attach_ablation(self, a: dict):
        blocks = resolve_blocks(a.get("blocks"), self.num_blocks)
        steps = resolve_steps(a.get("steps", "all"), self.num_steps)
        if not blocks or not steps:
            raise ValueError(f"ablation configured with no blocks ({blocks}) or no steps; "
                             "that would silently be a baseline run")
        branches = set(a.get("branches", ["cond", "uncond"]))
        unknown = sorted(branches - {"cond", "uncond"})
        if unknown:
            raise ValueError(f"ablation.branches must be cond and/or uncond, got {unknown}")
        mode = ablation_modes.check_mode(a.get("mode", ablation_modes.PRIMARY_MODE))
        ablation_modes.warn_if_cautioned(mode, f"hooks.ablation on block(s) {blocks}", stacklevel=5)

        def is_active() -> bool:
            """The one selection every mode obeys: inside the step window, in a chosen CFG branch.
            ``step`` is -1 until the denoising loop starts, so nothing fires during VAE work."""
            return self.step in steps and self.branch in branches

        self.ablation_active = is_active
        query_tokens = drop_tokens = None
        if mode == "mask_object_attention":
            if a.get("keys", "input_object") not in ablation_modes.KNOCKOUT_KEYS:
                raise ValueError(f"ablation.keys must be one of {ablation_modes.KNOCKOUT_KEYS}, got {a.get('keys')!r}")
            if self.tokens is None or self.tokens.ablation_tokens is None or self.tokens.ablation_keys is None:
                raise ValueError("mask_object_attention needs the case's hidden frames and input mask")
            query_tokens, drop_tokens = self.tokens.ablation_tokens, self.tokens.ablation_keys
        elif a.get("keys") is not None:
            raise ValueError(f"ablation.keys applies to mask_object_attention only, not {mode!r}")
        if mode == "steer_direction":
            self._attach_steer(a, blocks, is_active)
            return
        stray = [k for k in steering.SETTING_KEYS if a.get(k) is not None]
        if stray:
            raise ValueError(f"ablation {stray} apply to steer_direction only, not {mode!r}")
        if mode in ablation_modes.SWAP_MODES:
            if a.get("token_mask"):
                raise ValueError(
                    f"ablation.token_mask does not apply to mode {mode!r}: that mode changes what the "
                    "block computes for every token, not the output of selected ones. Use one of "
                    f"{ablation_modes.HOOK_MODES} for a token-restricted ablation."
                )
            self._stack.enter_context(
                ablation_modes.ablated(
                    self.pipe, blocks, mode,
                    attention=a.get("attention", "identity"), scale=a.get("scale"),
                    active=is_active, warn=False, query_tokens=query_tokens, drop_tokens=drop_tokens,
                )
            )
            return

        tok = None
        if a.get("token_mask"):
            if self.tokens is None or self.tokens.ablation_tokens is None:
                raise ValueError("ablation.token_mask set but case has no ablation tokens (needs hidden_frames)")
            tok = torch.as_tensor(self.tokens.ablation_tokens, dtype=torch.long)

        def hook(module, inputs, output):
            if not is_active():
                return None
            if tok is None:
                return torch.zeros_like(output)
            out = output.clone()
            out[:, tok.to(out.device)] = 0
            return out

        for b in blocks:
            blk = self.dit.blocks[b]
            target = blk.projector if mode == "zero_branch" else blk.self_attn
            self._handles.append(target.register_forward_hook(hook))

    def _attach_steer(self, a: dict, blocks: list[int], is_active):
        """``steer_direction``: a forward hook on each chosen block's output (the residual stream). It is
        registered before any logging hook on the same block, so ``attention_groups.states`` records the
        stream *after* the edit - the manipulation check."""
        if a.get("token_mask"):
            raise ValueError("ablation.token_mask does not apply to steer_direction: it always edits the hidden "
                             "frames' generated tokens")
        s = steering.settings(a)
        if self.tokens is None or not self.tokens.steer:
            raise ValueError("steer_direction needs the case's hidden frames and input mask "
                             "(vmem.data.tokens.steer_token_sets)")
        self.steer_settings = s
        on_device: dict = {}
        block_of = {id(self.dit.blocks[b]): b for b in blocks}

        def hook(module, inputs, output):
            if not is_active():
                return None
            b = block_of[id(module)]
            dev = output.device
            if dev not in on_device:
                on_device[dev] = {k: torch.as_tensor(v, dtype=torch.long, device=dev)
                                  for k, v in self.tokens.steer.items()}
            rand = steering.random_direction(output.shape[-1], s.seed, b) if s.direction == "random" else None
            new, records = steering.steer(output, on_device[dev], s, rand)
            branch = 0 if self.branch == "cond" else 1
            for i, r in enumerate(records):
                self.steer_log.append([self.step, b, branch, i] + [r.get(c, np.nan) for c in STEER_LOG_COLUMNS[4:]])
            return new

        for b in blocks:
            self._handles.append(self.dit.blocks[b].register_forward_hook(hook))

    # ------------------------------------------------------------ attention
    def _attach_attention(self, a: dict):
        if self.tokens is None or len(self.tokens.query_idx) == 0:
            raise ValueError("attention_log needs TokenInfo with query tokens")
        blocks = resolve_blocks(a.get("blocks", "all"), self.num_blocks)
        steps = resolve_steps(a.get("steps", "all"), self.num_steps)
        branch = a.get("branch", "cond")
        chunk = int(a.get("key_chunk", 8192))
        T = self.tokens
        qframes = np.unique(T.query_frame)
        self.attn = _AttnStore(steps=sorted(steps), blocks=blocks, qframes=qframes)
        # one-hot (nq, n_qframes) for averaging queries within a target frame
        onehot = (T.query_frame[:, None] == qframes[None, :]).astype(np.float32)
        onehot /= onehot.sum(0, keepdims=True)
        dev_cache = {}

        rope_apply = seams.rope_apply(self.pipe)  # ReCamMaster's own RoPE, or a stand-in's

        def hook(module, inputs, output):
            if self.step not in steps or self.branch != branch:
                return None
            x, freqs = inputs[0], inputs[1]
            dev = x.device
            if dev not in dev_cache:
                dev_cache[dev] = (
                    torch.as_tensor(T.query_idx, device=dev),
                    torch.as_tensor(onehot, device=dev),
                    None if T.source_object is None else torch.as_tensor(T.source_object, device=dev),
                )
            qidx, avg, obj = dev_cache[dev]
            nh = module.num_heads
            S = x.shape[1]
            with torch.no_grad():
                p = attention_rows(module, x, freqs, qidx, rope_apply, chunk)       # (h, nq, S)
                F2 = S // T.per_frame
                per_frame = p.view(nh, -1, F2, T.per_frame).sum(-1)              # (h, nq, 2F)
                fm = torch.einsum("hqf,qg->hgf", per_frame, avg)                  # (h, ng, 2F)
                key = (self.step, self._block_of[id(module)])
                self.attn.frame_mass[key] = fm.half().cpu().numpy()
                if obj is not None:
                    om = (p * obj.view(1, 1, S)).view(nh, -1, F2, T.per_frame).sum(-1)[:, :, T.num_frames:]
                    self.attn.object_mass[key] = torch.einsum("hqf,qg->hgf", om, avg).half().cpu().numpy()
                del p
            return None

        self._block_of = {id(self.dit.blocks[b].self_attn): b for b in blocks}
        for b in blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(hook))

    # ------------------------------------------------------------ attention maps
    def _attach_attention_maps(self, a: dict):
        s = attention_maps.settings(a)
        T = self.tokens
        if self.out_dir is None:
            raise ValueError("attention_maps writes its maps into the clip's folder: HookManager needs out_dir")
        if T is None or not T.map_tokens or T.height is None or T.width is None:
            raise ValueError("attention_maps needs TokenInfo with map_tokens, height and width "
                             "(vmem.models.recammaster.build_token_info)")
        missing = [d for d in s["directions"] if d not in T.map_tokens]
        if missing:
            raise ValueError(f"attention_maps: no tokens chosen for {missing}")
        blocks = resolve_blocks(s["blocks"], self.num_blocks)
        steps = sorted(resolve_steps(s["steps"], self.num_steps))
        self.maps = attention_maps.MapWriter(
            self.out_dir, steps, blocks, {d: T.map_tokens[d] for d in s["directions"]},
            num_heads=seams.attention_heads(self.dit.blocks[0]), head_mode=s["heads"],
            num_frames=T.num_frames, height=T.height, width=T.width)
        query_idx = self.maps.query_index()
        step_set, branch, chunk = set(steps), s["branch"], s["key_chunk"]
        rope_apply = seams.rope_apply(self.pipe)
        block_of = {id(self.dit.blocks[b].self_attn): b for b in blocks}
        on_device = {}

        def hook(module, inputs, output):
            if self.step not in step_set or self.branch != branch:
                return None
            x, freqs = inputs[0], inputs[1]
            if x.device not in on_device:
                on_device[x.device] = torch.as_tensor(query_idx, device=x.device)
            with torch.no_grad():
                p = attention_rows(module, x, freqs, on_device[x.device], rope_apply, chunk)
                self.maps.write(self.step, block_of[id(module)], p)
                del p
            return None   # observes only (AGENTS.md rule 12)

        for b in blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(hook))

    # ------------------------------------------------------------ group-level attention and states
    def _attach_attention_groups(self, a: dict):
        s = attention_groups.settings(a)
        T = self.tokens
        if self.out_dir is None:
            raise ValueError("attention_groups writes into the clip's folder: HookManager needs out_dir")
        if T is None or T.groups is None or T.group_queries is None or T.height is None or T.width is None:
            raise ValueError("attention_groups needs TokenInfo with groups, group_queries, height and width "
                             "(vmem.models.recammaster.build_token_info)")
        chosen = attention_groups.selections(s, self.num_steps, self.num_blocks)
        F, num_groups = T.num_frames, 6 * T.num_frames
        sizes = np.bincount(T.groups, minlength=num_groups)
        hidden_objects = [f * 3 for f in (T.hidden_latent or []) if sizes[f * 3] > 0]   # generated/fNN/object
        block0 = self.dit.blocks[0]
        log = attention_groups.GroupWriter(
            self.out_dir, s, chosen, groups=T.groups, queries=T.group_queries, head_map_groups=hidden_objects,
            num_frames=F, height=T.height, width=T.width, num_heads=seams.attention_heads(block0),
            model_dim=seams.residual_width(block0))
        self.group_log = log
        rope_apply = seams.rope_apply(self.pipe)
        branch = s["branch"]
        kind = np.eye(3, dtype=np.float32)[T.groups % 3].reshape(2 * F, T.per_frame, 3)
        tensors = {}

        def on(device):
            if device not in tensors:
                query_groups = T.groups[T.group_queries].astype(np.int64)
                tensors[device] = {
                    "queries": torch.as_tensor(T.group_queries, device=device),
                    "query_groups": torch.as_tensor(query_groups, device=device),
                    "key_kind": torch.as_tensor(kind, device=device),
                    "groups": torch.as_tensor(T.groups.astype(np.int64), device=device),
                    "sizes": torch.as_tensor(sizes, dtype=torch.float32, device=device),
                }
            return tensors[device]

        def group_means(values, t):
            """(1, S, dim) -> (groups, dim) means; empty groups are NaN."""
            sums = torch.zeros(num_groups, values.shape[-1], device=values.device)
            sums.index_add_(0, t["groups"], values[0].float())
            means = sums / t["sizes"].clamp(min=1)[:, None]
            means[t["sizes"] == 0] = float("nan")
            return means

        attention_blocks = sorted({b for name in ("masses", "maps", "head_maps") if name in chosen
                                   for b in chosen[name][1]})
        state_blocks = chosen["states"][1] if "states" in chosen else []
        block_of = {id(self.dit.blocks[b].self_attn): b for b in attention_blocks}
        block_of.update({id(self.dit.blocks[b]): b for b in state_blocks})
        block_of.update({id(self.dit.blocks[b].projector): b for b in state_blocks})
        pending = {}   # block -> (gate, attention write) of the call in progress

        def attention_hook(module, inputs, output):
            if self.branch != branch:
                return None
            b = block_of[id(module)]
            want_mass = log.wants("masses", self.step, b)
            want_rows = log.wants("maps", self.step, b) or log.wants("head_maps", self.step, b)
            if not (want_mass or want_rows):
                return None
            x, freqs = inputs[0], inputs[1]
            t = on(x.device)
            with torch.no_grad():
                write = seams.attention_write_matrix(self.dit.blocks[b]) if want_mass else None
                mass, value_mass, rows = attention_groups.group_attention(
                    module, x, freqs, query_idx=t["queries"], query_group=t["query_groups"],
                    key_kind=t["key_kind"], num_groups=num_groups, gen_groups=3 * F, rope_apply=rope_apply,
                    write_matrix=write, want_mass=want_mass, want_rows=want_rows,
                    query_chunk=s["query_chunk"], key_chunk=s["key_chunk"])
                log.write_attention(self.step, b, mass=mass, value_mass=value_mass, rows=rows)
            return None   # observes only (AGENTS.md rule 12)

        def wants_states(module) -> bool:
            return self.branch == branch and log.wants("states", self.step, block_of[id(module)])

        def gate_hook(block, args):
            if wants_states(block):
                pending[block_of[id(block)]] = {"gate": seams.attention_gate(block, args)}
            return None

        def write_hook(projector, inputs, output):
            if wants_states(projector):
                b = block_of[id(projector)]
                with torch.no_grad():
                    pending[b]["write"] = group_means(output * pending[b]["gate"], on(output.device))
            return None

        def residual_hook(block, inputs, output):
            if wants_states(block):
                b = block_of[id(block)]
                with torch.no_grad():
                    log.write_states(self.step, b, group_means(output, on(output.device)), pending.pop(b)["write"])
            return None

        for b in attention_blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(attention_hook))
        for b in state_blocks:
            blk = self.dit.blocks[b]
            self._handles.append(blk.register_forward_pre_hook(gate_hook))
            self._handles.append(blk.projector.register_forward_hook(write_hook))
            self._handles.append(blk.register_forward_hook(residual_hook))

    # ------------------------------------------------------------ tweedie
    def _attach_tweedie(self, t: dict):
        steps = resolve_steps(t.get("steps"), self.num_steps)
        stop_after = t.get("stop_after")
        sched = self.pipe.scheduler
        orig = sched.step
        self._orig_step = orig

        previous = {"x0": None}

        def step(model_output, timestep, sample, **kw):
            i = self.step
            tid = torch.argmin((sched.timesteps - timestep.to(sched.timesteps.device)).abs())
            sigma = sched.sigmas[tid].to(sample.device, torch.float32)
            x0 = (sample.float() - sigma * model_output.float()).detach()
            # Relative change since the previous step: free next to a DiT forward, and it is what
            # says when the estimate settles (and so whether an early stop is safe). x0 is
            # detached before it is kept, or 50 steps would accumulate 50 autograd graphs.
            last = previous["x0"]
            change = None if last is None else float((x0 - last).norm() / (x0.norm() + 1e-8))
            previous["x0"] = x0
            self.x0_change.append(change)
            self.x0_sigmas.append(float(sigma))
            if i in steps:
                self.tweedie[i] = x0.half().cpu()
            out = orig(model_output, timestep, sample, **kw)
            if stop_after is not None and i == int(stop_after):
                raise EarlyStop(i, x0.to(sample.dtype))
            return out

        sched.step = step

    # ------------------------------------------------------------ provenance
    def describe(self) -> dict:
        """What was actually attached, with every default resolved.

        The config records what someone wrote; this records what ran. They differ whenever a
        default fills something in, and a number has to be attributable to the second
        (AGENTS.md rule 10).
        """
        ablation = self.cfg.get("ablation")
        out: dict = {"num_steps": self.num_steps, "steps_taken": self.step + 1}
        if ablation:
            steps = sorted(resolve_steps(ablation.get("steps", "all"), self.num_steps))
            out["ablation"] = {
                "mode": ablation.get("mode", ablation_modes.PRIMARY_MODE),
                "blocks": resolve_blocks(ablation.get("blocks"), self.num_blocks),
                "steps": steps,
                "branches": sorted(set(ablation.get("branches", ["cond", "uncond"]))),
                "token_mask": ablation.get("token_mask"),
                "num_ablated_tokens": (None if self.tokens is None or self.tokens.ablation_tokens is None
                                       else int(len(self.tokens.ablation_tokens))),
            }
            if self.steer_settings is not None:
                st = self.steer_settings
                out["ablation"].update(
                    direction=st.direction, gain=st.gain, add=st.add,
                    clamp=None if st.clamp is None else list(st.clamp), near_radius=st.near_radius, seed=st.seed,
                    num_ablated_tokens=int(len(self.tokens.steer["edit"])),
                    num_steered_calls=len({(r[0], r[1], r[2]) for r in self.steer_log}),
                )
        if self.attn is not None:
            out["attention_log"] = {"blocks": self.attn.blocks, "steps": self.attn.steps,
                                    "num_query_tokens": int(len(self.tokens.query_idx)),
                                    "query_source": getattr(self.tokens, "query_source", None)}
        if self.cfg.get("tweedie"):
            out["tweedie"] = {"kept_steps": sorted(self.tweedie),
                              "stop_after": self.cfg["tweedie"].get("stop_after")}
        if self.maps is not None:
            out["attention_maps"] = self.maps.describe()
        if self.group_log is not None:
            out["attention_groups"] = self.group_log.describe()
        return out

    # ------------------------------------------------------------ export
    def export_arrays(self) -> dict[str, np.ndarray]:
        """Everything this clip logged, as arrays for one bundled .npz. Attention maps are already in
        their own files; this flushes them and adds their index."""
        out: dict[str, np.ndarray] = {}
        if self.maps is not None:
            out.update(self.maps.finish())
        if self.group_log is not None:
            out.update(self.group_log.finish())
        if self.steer_log:
            out["steer_log"] = np.array(self.steer_log, dtype=np.float64)
            out["steer_log_columns"] = np.array(STEER_LOG_COLUMNS)
        if self.tweedie:
            ks = sorted(self.tweedie)
            out["tweedie_steps"] = np.array(ks)
            out["tweedie_x0"] = np.stack([self.tweedie[k][0].numpy() for k in ks])  # (n, 16, F, H/8, W/8)
        if self.x0_change:
            # One value per step taken; the first is NaN (nothing to compare the first estimate to).
            out["x0_relative_change"] = np.array(
                [np.nan if c is None else c for c in self.x0_change], dtype=np.float32
            )
            out["x0_sigmas"] = np.array(self.x0_sigmas, dtype=np.float32)
        if self.attn is not None and self.attn.frame_mass:
            A = self.attn
            steps = sorted({s for s, _ in A.frame_mass})
            blocks = sorted({b for _, b in A.frame_mass})
            sample = next(iter(A.frame_mass.values()))
            fm = np.full((len(steps), len(blocks)) + sample.shape, np.nan, dtype=np.float16)
            for (s, b), v in A.frame_mass.items():
                fm[steps.index(s), blocks.index(b)] = v
            out.update(attn_steps=np.array(steps), attn_blocks=np.array(blocks),
                       attn_query_frames=A.qframes, attn_frame_mass=fm,
                       attn_query_idx=self.tokens.query_idx,
                       attn_query_frame=self.tokens.query_frame)
            if A.object_mass:
                s0 = next(iter(A.object_mass.values()))
                om = np.full((len(steps), len(blocks)) + s0.shape, np.nan, dtype=np.float16)
                for (s, b), v in A.object_mass.items():
                    om[steps.index(s), blocks.index(b)] = v
                out["attn_object_mass"] = om
        return out
