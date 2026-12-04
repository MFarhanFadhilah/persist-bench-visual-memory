"""Block ablations: pull one mechanism out of a DiT block and see what breaks.

Each of the 30 blocks runs (steps 5a-5g of ``docs/ablation_plan.md``)::

    x = x + gate_msa * projector(self_attn(modulate(norm1(x)) + cam_encoder(cam)), freqs)

then cross-attention and the MLP. The modes below remove one term at a time. Two of them are
forward hooks on an output and live in :mod:`vmem.models.hooks`; the rest have to replace a module,
because an output hook cannot change what the attention kernel *computes*. Both kinds share one
config surface, ``hooks.ablation.mode``, and both honour ``blocks``, ``steps`` and ``branches``:

| mode | removes | what survives in the block |
|---|---|---|
| ``zero_branch`` | 5c + 5d + 5e | cross-attention, MLP |
| ``zero_attn`` | 5d | camera 5c (shifts the values), the projector *bias*, cross-attention, MLP |
| ``identity_attention`` | 5d | camera 5c, projector and gate 5e, cross-attention, MLP |
| ``identity_attention_no_camera`` | 5c + 5d | projector and gate 5e, cross-attention, MLP |
| ``skip_block`` | 5a - 5g | nothing |
| ``zero_camera`` | 5c | everything else |
| ``mask_source_attention`` | target queries cannot attend to source keys | everything else |
| ``scale_source_attention`` | source keys re-weighted by ``scale`` | everything else |
| ``mask_object_attention`` | chosen queries cannot attend to chosen keys | everything else |
| ``boost_key_attention`` | chosen queries see chosen keys with a raised logit (a boost, not a cut) | everything else |
| ``swap_camera`` | 5c's input: the block encodes another camera (a patch, not a removal) | everything else |

``identity_attention`` means the kernel returns its value input, so every token attends only to
itself. That, not a zero kernel, is the definition of removing 5d, because it keeps the per-token
value path and therefore keeps 5c and 5e meaningful; with a zero kernel the three variants would
collapse into one. ``attention: zero`` is available as a robustness check, not as the plan's
definition.

**Run ``zero_branch`` first.** It is the plan's cleanest removal and the first sweep
(``docs/ablation_plan.md`` section 6): the self-attention branch adds nothing to the residual, so
the result is about that branch and nothing else. Every other mode warns when it is selected,
because it perturbs the residual instead of removing a term, answers a different question, or costs
more than the budget table assumes. The reasons are in :data:`CAUTIONS`; read the one for your mode
before spending GPU hours on it.

Why a ladder: ``identity_attention`` minus ``identity_attention_no_camera`` isolates what the camera
does at that block; ``identity_attention_no_camera`` minus ``zero_branch`` isolates the projector's
bias and gate; ``zero_branch`` minus ``skip_block`` isolates cross-attention and the MLP.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from vmem.models import seams
from vmem.models.attention_scale import (
    attention_with_key_boost,
    attention_with_source_scale,
    attention_without_keys,
    contiguous_queries_per_frame,
    key_mass,
    top_queries_per_frame,
)
from vmem.models.patching import Patcher, parse_layers

# Modes implemented as forward hooks on an output (vmem.models.hooks); they need no module swap.
HOOK_MODES = ("zero_branch", "zero_attn")
# Modes that must replace a module, because they change what is computed, not only its output.
SWAP_MODES = (
    "identity_attention",
    "identity_attention_no_camera",
    "skip_block",
    "zero_camera",
    "mask_source_attention",
    "scale_source_attention",
    "mask_object_attention",
    "boost_key_attention",
    "swap_camera",
)
# Key sets mask_object_attention can drop (vmem.data.tokens.knockout_keys): the input video's object tokens, or a
# control with the same number of input tokens per frame drawn away from the object.
KNOCKOUT_KEYS = ("input_object", "random_input")
MODES = HOOK_MODES + SWAP_MODES
ATTENTION_VARIANTS = ("identity", "zero")

# The mode to run first (docs/ablation_plan.md section 6): the only clean removal of the branch.
PRIMARY_MODE = "zero_branch"

# The plan's names for the sub-block removals (docs/ablation_plan.md section 3).
PLAN_VARIANTS = {
    "5d": "identity_attention",
    "5c5d": "identity_attention_no_camera",
    "5c5d5e": "zero_branch",
    "block": "skip_block",
}

# Why every other mode needs a second thought before it is given GPU hours. Absence from this
# mapping is what makes a mode "ready to sweep", so a new mode must be classified here.
CAUTIONS = {
    "zero_attn": (
        "the projector still adds its bias to the residual (x + gate * projector(0)), and the camera "
        "embedding still shifts the values it was computed from, so the block perturbs the stream rather "
        "than leaving it alone"
    ),
    "identity_attention": (
        "the camera embedding still shifts the values and the projector and gate still add them to the "
        "residual, so the block perturbs the stream instead of leaving it alone - an input the model never "
        "saw in training, which a metric drop cannot distinguish from lost memory"
    ),
    "identity_attention_no_camera": (
        "as identity_attention, the projector and gate still add the unmixed values to the residual, so this "
        "is a perturbation of the stream rather than the absence of the branch"
    ),
    "skip_block": (
        "removes cross-attention and the MLP as well, so an effect cannot be attributed to attention or to "
        "memory; this is Stable Flow's own ablation and answers Stable Flow's question, not this project's"
    ),
    "zero_camera": (
        "ablates camera control, not memory; it belongs in the results as a control, not as a memory finding"
    ),
    "mask_source_attention": (
        "splits the kernel call in two per block per denoising pass, so the cost table in "
        "docs/ablation_plan.md section 6 understates the sweep"
    ),
    "scale_source_attention": (
        "splits the kernel call up to four ways per block per denoising pass (the cost table understates the "
        "sweep), and scale > 1 amplifies the source instead of removing it, which is out of distribution"
    ),
    "mask_object_attention": (
        "drops the chosen keys before the softmax, so the remaining keys absorb their attention; any effect is "
        "only meaningful against the same cut of random input keys (keys: random_input)"
    ),
    "boost_key_attention": (
        "raises the chosen keys' logits for the chosen queries, an input the model never saw in training, and "
        "the other keys lose the same mass; any effect is only meaningful against the same boost of random input "
        "keys (keys: random_input)"
    ),
    "swap_camera": (
        "the chosen blocks see another camera than the rest of the model (the case's requested camera with its "
        "translations rescaled): a patch from a second input, not a removal; it locates where the camera is read "
        "into the layout, which is camera control, not memory"
    ),
}


def caution_for(mode: str) -> str | None:
    """The reason to be careful with ``mode``, or None when it is the plan's first sweep."""
    return CAUTIONS.get(mode)


def warn_if_cautioned(mode: str, context: str, stacklevel: int = 3) -> None:
    """Warn once per call site when ``mode`` is not :data:`PRIMARY_MODE`. ``context`` names what is
    about to use it (a condition, a sweep), so the warning says what would spend the GPU."""
    reason = caution_for(mode)
    if reason is None:
        return
    warnings.warn(
        f"{context} uses mode {mode!r}: {reason}. {PRIMARY_MODE!r} is the plan's first sweep "
        "(docs/ablation_plan.md).",
        stacklevel=stacklevel,
    )


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"ablation mode must be one of {MODES}, got {mode!r}")
    return mode


def resolve_variant(variant: str) -> str:
    """A plan variant name (``5d``, ``5c5d``, ``5c5d5e``, ``block``) to its mode."""
    if variant not in PLAN_VARIANTS:
        raise ValueError(f"variant must be one of {tuple(PLAN_VARIANTS)}, got {variant!r}")
    return PLAN_VARIANTS[variant]


# ----------------------------------------------------------------- module stand-ins
def _module_classes():
    """Built lazily so this module imports without torch (configs are validated on a laptop)."""
    import torch

    class SourceScaledKernel(torch.nn.Module):
        """Re-weights source keys for target queries; ``scale=0`` cuts source -> target entirely."""

        def __init__(self, kernel, num_heads, scale, active):
            super().__init__()
            self.kernel = kernel
            self.num_heads = num_heads
            self.scale = float(scale)
            self.active = active

        def forward(self, q, k, v):
            if not self.active():
                return self.kernel(q, k, v)
            return attention_with_source_scale(
                self.kernel, q, k, v, target_tokens=q.shape[1] // 2, num_heads=self.num_heads, scale=self.scale
            )

    class IdentityKernel(torch.nn.Module):
        """Attention map = identity: the output is the value input (or zeros, variant ``zero``)."""

        def __init__(self, kernel, variant, active):
            super().__init__()
            self.kernel = kernel
            self.variant = variant
            self.active = active

        def forward(self, q, k, v):
            if not self.active():
                return self.kernel(q, k, v)
            return v if self.variant == "identity" else torch.zeros_like(v)

    class KeyDroppedKernel(torch.nn.Module):
        """The chosen queries cannot attend to the chosen keys (mask_object_attention)."""

        def __init__(self, kernel, query_idx, drop_idx, active):
            super().__init__()
            self.kernel = kernel
            self.query_idx = torch.as_tensor(query_idx, dtype=torch.long)
            self.drop_idx = torch.as_tensor(drop_idx, dtype=torch.long)
            self.active = active

        def forward(self, q, k, v):
            if not self.active():
                return self.kernel(q, k, v)
            return attention_without_keys(self.kernel, q, k, v, query_idx=self.query_idx.to(q.device),
                                          drop_idx=self.drop_idx.to(q.device))

    class KeyBoostedKernel(torch.nn.Module):
        """The chosen queries see the chosen keys with a raised logit (boost_key_attention). With ``candidate_idx``
        the queries are chosen at every call: in each latent frame, the ``top_per_frame`` candidates with the most
        attention on the keys are lifted, and the other candidates of that frame are lowered to ``rest_mass`` (the
        localisation term)."""

        def __init__(self, kernel, num_heads, query_idx, boost_idx, scale, target_mass, active, *,
                     candidate_idx=None, top_per_frame=None, tokens_per_frame=None, rest_mass=None,
                     contiguous=None, audit=None, context=None, block=None, rest_candidates=None, audit_steps=None):
            super().__init__()
            self.kernel = kernel
            self.num_heads = num_heads
            self.query_idx = None if query_idx is None else torch.as_tensor(query_idx, dtype=torch.long)
            self.boost_idx = torch.as_tensor(boost_idx, dtype=torch.long)
            self.scale, self.target_mass = scale, target_mass
            self.candidate_idx = None if candidate_idx is None else torch.as_tensor(candidate_idx, dtype=torch.long)
            self.top_per_frame, self.tokens_per_frame, self.rest_mass = top_per_frame, tokens_per_frame, rest_mass
            self.contiguous = contiguous          # None, or dict(height, width, high, low, floor, rest_above)
            self.audit, self.context, self.block = audit, context, block   # audit: list that gets one dict per call
            self.audit_steps = None if audit_steps is None else set(int(s) for s in audit_steps)
            # fixed queries plus a rest set (the oracle's replace term): the rest candidates reading the keys above
            # rest_mass are lowered to it at every call
            self.rest_candidates = (None if rest_candidates is None
                                    else torch.as_tensor(rest_candidates, dtype=torch.long))
            self.active = active

        def forward(self, q, k, v):
            if not self.active():
                return self.kernel(q, k, v)
            boost = self.boost_idx.to(q.device)
            if self.candidate_idx is None:
                chosen, rest, groups = self.query_idx.to(q.device), None, None
                if self.rest_candidates is not None and self.rest_mass is not None:
                    rc = self.rest_candidates.to(q.device)
                    m = key_mass(self.kernel, q, k, key_idx=boost, num_heads=self.num_heads, query_idx=rc).mean(0)
                    rest = rc[m > self.rest_mass]
            else:
                cand = self.candidate_idx.to(q.device)
                mass = key_mass(self.kernel, q, k, key_idx=boost, num_heads=self.num_heads, query_idx=cand).mean(0)
                if self.contiguous is None:
                    chosen, rest = top_queries_per_frame(mass, cand, self.tokens_per_frame, self.top_per_frame)
                    groups = None
                else:
                    c = self.contiguous
                    chosen, groups, rest = contiguous_queries_per_frame(
                        mass, cand.cpu(), self.tokens_per_frame, c["height"], c["width"], high=c["high"],
                        low=c["low"], floor=c["floor"], rest_above=c["rest_above"], min_mean=c.get("min_mean", 0.0))
                    chosen, rest = chosen.to(q.device), rest.to(q.device)
                if self.rest_mass is None:
                    rest = None
                if len(chosen) == 0:
                    self._audit(q, k, boost, chosen, rest, skipped=True)
                    return self.kernel(q, k, v)
            out = attention_with_key_boost(self.kernel, q, k, v, query_idx=chosen, boost_idx=boost,
                                           num_heads=self.num_heads, scale=self.scale, target_mass=self.target_mass,
                                           rest_idx=rest, rest_mass=self.rest_mass, group_of_query=groups)
            self._audit(q, k, boost, chosen, rest, groups=groups)
            return out

        def _audit(self, q, k, boost, chosen, rest, groups=None, skipped=False):
            """Record what this call did: the chosen queries' head-averaged mass on the keys before and after the
            boost (the 'after' through the boosted attention itself, exact), and the same for the lowered rest."""
            if self.audit is None:
                return
            if self.audit_steps is not None and self.context is not None \
                    and self.context().get("step") not in self.audit_steps:
                return
            import torch
            rec = {"block": self.block, "n_chosen": int(len(chosen)), "n_rest": 0 if rest is None else int(len(rest)),
                   "skipped": bool(skipped)}
            if self.context is not None:
                rec.update(self.context())
            if not skipped:
                b, s, nd = q.shape
                d = nd // self.num_heads
                values = torch.zeros(1, k.shape[1], nd, dtype=q.dtype, device=q.device)
                values[:, boost, 0::d] = 1.0
                values = values.expand(b, -1, -1)
                before = key_mass(self.kernel, q, k, key_idx=boost, num_heads=self.num_heads)               # [b, s]
                boosted = attention_with_key_boost(self.kernel, q, k, values, query_idx=chosen, boost_idx=boost,
                                                   num_heads=self.num_heads, scale=self.scale,
                                                   target_mass=self.target_mass, rest_idx=rest,
                                                   rest_mass=self.rest_mass, group_of_query=groups)
                after = boosted.view(b, s, self.num_heads, d)[..., 0].float().clamp(0, 1).mean(-1)          # [b, s]
                bc, ac = before[:, chosen].mean().item(), after[:, chosen].mean().item()
                rec.update({"chosen_before": bc, "chosen_after": ac, "chosen_after_min": after[:, chosen].min().item(),
                            "chosen_after_max": after[:, chosen].max().item()})
                if rest is not None and len(rest):
                    rec.update({"rest_before": before[:, rest].mean().item(),
                                "rest_after": after[:, rest].mean().item()})
                if groups is not None:
                    rec["n_structures"] = int(len(torch.unique(groups)))
            self.audit.append(rec)

    class ZeroCameraEncoder(torch.nn.Module):
        def __init__(self, encoder, active):
            super().__init__()
            self.encoder = encoder
            self.active = active

        def forward(self, cam_emb):
            out = self.encoder(cam_emb)
            return torch.zeros_like(out) if self.active() else out

    class SwappedCameraEncoder(torch.nn.Module):
        """``swap_camera``: while active, the block's own encoder encodes ``camera`` (another camera, in the form the
        blocks receive theirs) instead of the camera the block was given. Moved to the given camera's device and
        dtype, as the pipeline moves its own (``target_camera.to(dtype, device)``), so swapping every block at every
        step reproduces a run given that camera exactly."""

        def __init__(self, encoder, camera, active):
            super().__init__()
            self.encoder = encoder
            self.camera = camera
            self.active = active

        def forward(self, cam_emb):
            if not self.active():
                return self.encoder(cam_emb)
            if tuple(self.camera.shape) != tuple(cam_emb.shape):
                raise ValueError(f"swap_camera: the other camera has shape {tuple(self.camera.shape)}, but the block "
                                 f"receives {tuple(cam_emb.shape)}")
            return self.encoder(self.camera.to(device=cam_emb.device, dtype=cam_emb.dtype))

    return (SourceScaledKernel, IdentityKernel, ZeroCameraEncoder, KeyDroppedKernel, KeyBoostedKernel,
            SwappedCameraEncoder)


def _identity_block_forward(original: Callable, active: Callable[[], bool]) -> Callable:
    """``skip_block``: the block becomes the identity while the ablation is active."""

    def forward(x, context, cam_emb, t_mod, freqs, *args, **kwargs):
        if active():
            return x
        return original(x, context, cam_emb, t_mod, freqs, *args, **kwargs)

    return forward


# ----------------------------------------------------------------- the ablation itself
def ALWAYS() -> bool:
    """The default ``active`` predicate: the ablation applies to every call."""
    return True


@contextmanager
def ablated(
    pipe: Any,
    layers: Any,
    mode: str,
    *,
    attention: str = "identity",
    scale: float | None = None,
    active: Callable[[], bool] = ALWAYS,
    warn: bool = True,
    query_tokens: Any = None,
    drop_tokens: Any = None,
    target_mass: float | None = None,
    candidate_tokens: Any = None,
    top_per_frame: int | None = None,
    tokens_per_frame: int | None = None,
    rest_mass: float | None = None,
    contiguous: dict | None = None,
    audit: list | None = None,
    context: Callable[[], dict] | None = None,
    rest_candidates: Any = None,
    audit_steps: list | None = None,
    camera: Any = None,
) -> Iterator[Any]:
    """Apply a module-swap ablation (:data:`SWAP_MODES`) to ``layers`` for the duration of the block.

    ``active`` is consulted at every call, so the same step window and CFG-branch selection the
    hook modes use applies here too (``vmem.models.hooks.HookManager`` passes its own predicate).
    Every patch is undone on exit, including on an exception: one pipeline object serves every clip
    of a run. ``mask_object_attention`` needs ``query_tokens`` and ``drop_tokens`` (token indices);
    ``boost_key_attention`` needs the same two (``drop_tokens`` are then the keys to raise) and exactly one of
    ``scale`` (a fixed factor on the odds) or ``target_mass`` (the attention mass to lift each query to). Instead of
    fixed ``query_tokens`` it can choose them at every call from ``candidate_tokens``: the ``top_per_frame`` with the
    most attention on the keys in each latent frame (``tokens_per_frame``), lowering the other candidates of the frame
    to ``rest_mass`` when given (the localisation term). With fixed ``query_tokens``, ``rest_candidates`` plus
    ``rest_mass`` lower, at every call, the candidates that read the keys above ``rest_mass`` (the replace term).
    ``audit_steps`` limits the audit to those denoising steps. ``swap_camera`` needs ``camera``: the other camera, in
    the form the blocks receive theirs (for ReCamMaster the pipeline's ``target_camera``, ``(1, 21, 12)``).
    """
    check_mode(mode)
    if mode == "swap_camera" and camera is None:
        raise ValueError("swap_camera needs camera: the other camera, in the form the blocks receive theirs")
    if camera is not None and mode != "swap_camera":
        raise ValueError(f"camera applies to swap_camera only, not {mode!r}")
    if rest_candidates is not None:
        if mode != "boost_key_attention" or candidate_tokens is not None:
            raise ValueError("rest_candidates go with the fixed query_tokens of boost_key_attention, "
                             "not with candidate_tokens")
        if rest_mass is None or not 0 < float(rest_mass) < 1:
            raise ValueError("boost_key_attention: rest_candidates need rest_mass in (0, 1)")
    dynamic = mode == "boost_key_attention" and candidate_tokens is not None
    if dynamic and contiguous is None and (top_per_frame is None or tokens_per_frame is None
                                           or int(top_per_frame) < 1 or len(candidate_tokens) == 0):
        raise ValueError("boost_key_attention with candidate_tokens needs top_per_frame >= 1 and tokens_per_frame")
    if dynamic and contiguous is not None:
        need = {"height", "width", "high", "low", "floor", "rest_above"}
        if (tokens_per_frame is None or not need <= set(contiguous) or not set(contiguous) <= need | {"min_mean"}
                or not 0 < contiguous["low"] <= contiguous["high"] <= 1):
            raise ValueError(f"boost_key_attention: contiguous needs {sorted(need)} with 0 < low <= high <= 1, "
                             "and tokens_per_frame")
    if dynamic and rest_mass is not None and not 0 < float(rest_mass) < 1:
        raise ValueError("boost_key_attention: rest_mass must be in (0, 1)")
    if mode in ("mask_object_attention", "boost_key_attention") and not dynamic and (
            query_tokens is None or drop_tokens is None or len(query_tokens) == 0 or len(drop_tokens) == 0):
        raise ValueError(f"{mode} needs non-empty query_tokens and drop_tokens")
    if dynamic and (drop_tokens is None or len(drop_tokens) == 0):
        raise ValueError("boost_key_attention needs non-empty drop_tokens (the keys to raise)")
    if mode == "boost_key_attention":
        if (scale is None) == (target_mass is None):
            raise ValueError("boost_key_attention needs exactly one of scale and target_mass")
        if target_mass is not None and not 0 < float(target_mass) < 1:
            raise ValueError("boost_key_attention: target_mass must be in (0, 1)")
        if scale is not None and float(scale) < 1:
            raise ValueError("boost_key_attention: scale must be >= 1 (a boost, not a cut)")
    if mode in HOOK_MODES:
        raise ValueError(
            f"mode {mode!r} is a forward hook, not a module swap; HookManager applies it "
            f"(see vmem.models.hooks). Module-swap modes are {SWAP_MODES}."
        )
    if attention not in ATTENTION_VARIANTS:
        raise ValueError(f"attention must be one of {ATTENTION_VARIANTS}, got {attention!r}")
    if scale is None and not (mode == "boost_key_attention" and target_mass is not None):
        scale = 0.0 if mode == "mask_source_attention" else 1.0
    if scale is not None and float(scale) < 0:
        raise ValueError("scale must be >= 0")
    if warn:
        warn_if_cautioned(mode, f"ablation mode {mode!r}", stacklevel=4)

    blocks = seams.dit_blocks(pipe)
    indices = parse_layers(layers, len(blocks))
    (SourceScaledKernel, IdentityKernel, ZeroCameraEncoder, KeyDroppedKernel, KeyBoostedKernel,
     SwappedCameraEncoder) = _module_classes()
    patcher = Patcher()

    def zero_camera(block):
        owner, attribute = seams.camera_encoder_owner(block)
        patcher.set(owner, attribute, ZeroCameraEncoder(getattr(owner, attribute), active))

    try:
        for index in indices:
            block = blocks[index]
            if mode == "skip_block":
                patcher.set(block, "forward", _identity_block_forward(block.forward, active))
            elif mode == "zero_camera":
                zero_camera(block)
            elif mode == "swap_camera":
                owner, attribute = seams.camera_encoder_owner(block)
                patcher.set(owner, attribute, SwappedCameraEncoder(getattr(owner, attribute), camera, active))
            elif mode == "mask_object_attention":
                owner, attribute = seams.attention_kernel_owner(block)
                patcher.set(owner, attribute, KeyDroppedKernel(seams.attention_kernel(block), query_tokens,
                                                                drop_tokens, active))
            elif mode == "boost_key_attention":
                owner, attribute = seams.attention_kernel_owner(block)
                kernel = KeyBoostedKernel(seams.attention_kernel(block), seams.attention_heads(block), query_tokens,
                                          drop_tokens, None if target_mass is not None else float(scale), target_mass,
                                          active, candidate_idx=candidate_tokens, top_per_frame=top_per_frame,
                                          tokens_per_frame=tokens_per_frame, rest_mass=rest_mass,
                                          contiguous=contiguous, audit=audit, context=context, block=int(index),
                                          rest_candidates=rest_candidates, audit_steps=audit_steps)
                patcher.set(owner, attribute, kernel)
            elif mode in ("identity_attention", "identity_attention_no_camera"):
                owner, attribute = seams.attention_kernel_owner(block)
                patcher.set(owner, attribute, IdentityKernel(getattr(owner, attribute), attention, active))
                if mode == "identity_attention_no_camera":
                    zero_camera(block)
            else:  # mask_source_attention / scale_source_attention
                owner, attribute = seams.attention_kernel_owner(block)
                effective = 0.0 if mode == "mask_source_attention" else float(scale)
                patcher.set(
                    owner,
                    attribute,
                    SourceScaledKernel(
                        seams.attention_kernel(block), seams.attention_heads(block), effective, active
                    ),
                )
        yield pipe
    finally:
        patcher.restore_all()
