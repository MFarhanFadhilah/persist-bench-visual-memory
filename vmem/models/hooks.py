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
  self-attention residual (default). mode ``zero_attn`` zeroes self_attn's
  output, which leaves the projector bias. Optional ``token_mask`` restricts
  either mode to given query tokens (the "hidden target frames" refinement).
* Attention logging: a forward hook on ``block.self_attn`` re-computes
  q (selected query rows only) and k (all tokens, in chunks) from the same
  inputs, with the module's own norms and RoPE, and stores small summaries.
  The full 65,520 x 65,520 matrix is never materialised.
* Tweedie: the scheduler is flow matching with a velocity target
  (``prev = sample + v * (sigma_next - sigma)``), so the clean-video
  estimate is ``x0 = x_t - sigma * v``. We wrap ``pipe.scheduler.step`` on
  the instance. ``stop_after`` raises EarlyStop after that step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch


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
        self._orig_step = None
        self.tweedie: dict[int, torch.Tensor] = {}
        self.attn: _AttnStore | None = None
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
        mode = a.get("mode", "zero_branch")
        tok = None
        if a.get("token_mask"):
            if self.tokens is None or self.tokens.ablation_tokens is None:
                raise ValueError("ablation.token_mask set but case has no ablation tokens (needs hidden_frames)")
            tok = torch.as_tensor(self.tokens.ablation_tokens, dtype=torch.long)

        def hook(module, inputs, output):
            if self.step not in steps or self.branch not in branches:
                return None
            if tok is None:
                return torch.zeros_like(output)
            out = output.clone()
            out[:, tok.to(out.device)] = 0
            return out

        for b in blocks:
            blk = self.dit.blocks[b]
            target = blk.projector if mode == "zero_branch" else blk.self_attn
            if mode not in ("zero_branch", "zero_attn"):
                raise ValueError(f"unknown ablation mode {mode}")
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

        from diffsynth.models.wan_video_dit import rope_apply  # ReCamMaster's own RoPE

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

        def step(model_output, timestep, sample, **kw):
            i = self.step
            x0 = None
            if i in steps or i == stop_after:
                tid = torch.argmin((sched.timesteps - timestep.to(sched.timesteps.device)).abs())
                sigma = sched.sigmas[tid].to(sample.device, torch.float32)
                x0 = (sample.float() - sigma * model_output.float())
                if i in steps:
                    self.tweedie[i] = x0.half().cpu()
            out = orig(model_output, timestep, sample, **kw)
            if stop_after is not None and i == int(stop_after):
                raise EarlyStop(i, x0.to(sample.dtype))
            return out

        sched.step = step

    # ------------------------------------------------------------ export
    def export_arrays(self) -> dict[str, np.ndarray]:
        """Everything this clip logged, as arrays for one bundled .npz."""
        out: dict[str, np.ndarray] = {}
        if self.tweedie:
            ks = sorted(self.tweedie)
            out["tweedie_steps"] = np.array(ks)
            out["tweedie_x0"] = np.stack([self.tweedie[k][0].numpy() for k in ks])  # (n, 16, F, H/8, W/8)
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
