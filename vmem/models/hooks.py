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
from vmem.models import seams


class EarlyStop(Exception):
    def __init__(self, step: int, x0: torch.Tensor):
        super().__init__(f"early stop after step {step}")
        self.step = step
        self.x0 = x0


# ----------------------------------------------------------------- specs
def resolve_steps(spec, num_steps: int) -> set[int]:
    """'all' | int | [ints] | {start, end} | {frac: [a, b]} | 'early_third' | 'late_third'."""
    if spec is None:
        return set()
    if spec == "all":
        return set(range(num_steps))
    if spec == "early_third":
        return set(range(0, math.ceil(num_steps / 3)))
    if spec == "late_third":
        return set(range(num_steps - math.ceil(num_steps / 3), num_steps))
    if isinstance(spec, int):
        return {spec}
    if isinstance(spec, (list, tuple)):
        return {int(s) for s in spec if 0 <= int(s) < num_steps}
    if isinstance(spec, dict):
        if "frac" in spec:
            a, b = spec["frac"]
            return set(range(int(round(a * num_steps)), int(round(b * num_steps))))
        return set(range(int(spec.get("start", 0)), int(spec.get("end", num_steps))))
    raise ValueError(f"bad step spec {spec!r}")


def resolve_blocks(spec, num_blocks: int) -> list[int]:
    if spec is None:
        return []
    if spec == "all":
        return list(range(num_blocks))
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, dict):
        return list(range(int(spec.get("start", 0)), int(spec.get("end", num_blocks))))
    blocks = [int(b) for b in spec]
    bad = [b for b in blocks if not 0 <= b < num_blocks]
    if bad:
        raise ValueError(f"blocks {bad} out of range (model has {num_blocks})")
    return blocks


@dataclass
class TokenInfo:
    """Per-case token sets used by attention logging / masked ablation."""
    num_frames: int                   # latent frames per video (21)
    per_frame: int                    # tokens per latent frame (1560)
    query_idx: np.ndarray             # target-side query tokens
    query_frame: np.ndarray           # latent frame of each query
    source_object: np.ndarray | None = None   # bool over full sequence
    ablation_tokens: np.ndarray | None = None  # token idx for masked ablation
    query_source: str = "grid"        # "reference_mask" | "grid"


@dataclass
class _AttnStore:
    steps: list[int]
    blocks: list[int]
    qframes: np.ndarray
    frame_mass: dict = field(default_factory=dict)   # (step, block) -> (heads, nq_frames, 2F)
    object_mass: dict = field(default_factory=dict)  # (step, block) -> (heads, nq_frames, F_src)


class HookManager:
    def __init__(self, pipe, hooks_cfg: dict | None, num_steps: int, token_info: TokenInfo | None = None):
        self.pipe = pipe
        self.dit = pipe.dit
        self.cfg = hooks_cfg or {}
        self.num_steps = num_steps
        self.num_blocks = len(self.dit.blocks)
        self.tokens = token_info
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
        # Replaced by _attach_ablation; "no ablation configured" is never active.
        self.ablation_active = (lambda: False)
        self._attach()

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
        if self.cfg.get("tweedie"):
            self._attach_tweedie(self.cfg["tweedie"])

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._stack.close()   # undoes every module swap, in reverse order
        if self._orig_step is not None:
            try:
                del self.pipe.scheduler.step  # drop instance attr, class method returns
            except AttributeError:
                pass
            self._orig_step = None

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
                    active=is_active, warn=False,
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
            nh, hd = module.num_heads, module.head_dim
            S = x.shape[1]
            with torch.no_grad():
                q = rope_apply(module.norm_q(module.q(x[:, qidx])), freqs[qidx], nh)
                q = q.view(1, -1, nh, hd).float()
                logits = []
                for s in range(0, S, chunk):
                    k = rope_apply(module.norm_k(module.k(x[:, s:s + chunk])), freqs[s:s + chunk], nh)
                    k = k.view(1, -1, nh, hd).float()
                    logits.append(torch.einsum("bqhd,bkhd->bhqk", q, k))
                    del k
                p = torch.softmax(torch.cat(logits, dim=-1) / math.sqrt(hd), dim=-1)[0]  # (h, nq, S)
                del logits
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
        if self.attn is not None:
            out["attention_log"] = {"blocks": self.attn.blocks, "steps": self.attn.steps,
                                    "num_query_tokens": int(len(self.tokens.query_idx)),
                                    "query_source": getattr(self.tokens, "query_source", None)}
        if self.cfg.get("tweedie"):
            out["tweedie"] = {"kept_steps": sorted(self.tweedie),
                              "stop_after": self.cfg["tweedie"].get("stop_after")}
        return out

    # ------------------------------------------------------------ export
    def export_arrays(self) -> dict[str, np.ndarray]:
        """Everything this clip logged, as arrays for one bundled .npz."""
        out: dict[str, np.ndarray] = {}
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
