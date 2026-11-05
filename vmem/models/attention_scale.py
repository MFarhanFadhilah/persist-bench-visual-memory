"""Exact re-weighting of cross-video attention, computed *through* the model's own kernel.

Writing out a 65,520 x 65,520 attention matrix is not an option, but the kernel will happily
compute ``softmax(QK^T) V`` for any ``V``. With ``V`` = the indicator of "this key belongs to the
source video", the output is, per query and head, the attention mass that query puts on the source.
That is exact, costs one extra kernel call, and works with FlashAttention, SageAttention or SDPA
alike.

Those masses also let us re-weight cross-video attention exactly: for a target query, ``softmax``
over all keys with the source logits shifted by ``log(scale)`` equals

    ((1-m)*out_T + scale*m*out_S) / ((1-m) + scale*m)

where ``out_T`` / ``out_S`` are the attentions restricted to target / source keys and ``m`` is the
mass on the source. ``scale = 0`` is therefore exactly "target queries cannot see source keys".

All functions take the kernel as a callable ``kernel(q, k, v)`` with ``[b, s, heads*head_dim]``
tensors (what ``block.self_attn.attn`` receives after RoPE). torch is imported lazily so this
module stays importable without a GPU environment.
"""
from __future__ import annotations

from typing import Any


def frame_indicator_values(num_tokens: int, tokens_per_frame: int, num_heads: int, head_dim: int, *, like: Any) -> Any:
    """[1, s, heads*head_dim] values whose channel ``c`` (within every head block) is 1 for keys of
    latent frame ``c``. Requires ``head_dim >= number of frames``."""
    import torch

    frames = num_tokens // tokens_per_frame
    if frames * tokens_per_frame != num_tokens:
        raise ValueError(f"{num_tokens} tokens are not a multiple of {tokens_per_frame} per frame")
    if frames > head_dim:
        raise ValueError(f"{frames} frames do not fit in head_dim {head_dim} indicator channels")
    frame_of_token = torch.arange(num_tokens, device=like.device) // tokens_per_frame
    onehot = torch.nn.functional.one_hot(frame_of_token, num_classes=head_dim).to(like.dtype)  # [s, d]
    return onehot.repeat(1, num_heads).unsqueeze(0)  # [1, s, n*d]


def source_indicator_values(num_tokens: int, target_tokens: int, num_heads: int, head_dim: int, *, like: Any) -> Any:
    """[1, s, heads*head_dim] values whose channel 0 (within every head block) is 1 for source keys."""
    import torch

    values = torch.zeros(1, num_tokens, num_heads * head_dim, dtype=like.dtype, device=like.device)
    values[:, target_tokens:, 0::head_dim] = 1.0
    return values


def frame_attention_map(kernel: Any, q: Any, k: Any, *, num_heads: int, tokens_per_frame: int) -> Any:
    """Mean attention mass from each query frame to each key frame: ``[b, heads, F_q, F_k]``."""
    b, s, nd = q.shape
    d = nd // num_heads
    frames = s // tokens_per_frame
    values = frame_indicator_values(s, tokens_per_frame, num_heads, d, like=q).expand(b, -1, -1)
    out = kernel(q, k, values)  # out[b, i, h*d + c] = mass of query i on key frame c, head h
    out = out.view(b, s, num_heads, d)[..., :frames]  # [b, s, n, F_k]
    out = out.view(b, frames, tokens_per_frame, num_heads, frames).mean(dim=2)  # [b, F_q, n, F_k]
    return out.permute(0, 2, 1, 3).float()


def attention_with_source_scale(
    kernel: Any, q: Any, k: Any, v: Any, *, target_tokens: int, num_heads: int, scale: float
) -> Any:
    """Self-attention where target queries see source keys re-weighted by ``scale``
    (0 = masked out, 1 = unchanged). Source queries are unchanged."""
    import torch

    b, s, nd = q.shape
    d = nd // num_heads
    t = target_tokens
    source_rows = kernel(q[:, t:], k, v)  # source queries attend to everything, as before
    if scale == 0:
        target_rows = kernel(q[:, :t], k[:, :t], v[:, :t])
    else:
        on_target = kernel(q[:, :t], k[:, :t], v[:, :t]).view(b, t, num_heads, d)
        on_source = kernel(q[:, :t], k[:, t:], v[:, t:]).view(b, t, num_heads, d)
        indicator = source_indicator_values(s, t, num_heads, d, like=q).expand(b, -1, -1)
        mass = kernel(q[:, :t], k, indicator).view(b, t, num_heads, d)[..., :1].float().clamp(0.0, 1.0)
        weight_target, weight_source = 1.0 - mass, scale * mass
        mixed = (weight_target * on_target.float() + weight_source * on_source.float()) / (
            weight_target + weight_source
        )
        target_rows = mixed.to(q.dtype).view(b, t, nd)
    return torch.cat([target_rows, source_rows], dim=1)


def attention_without_keys(kernel: Any, q: Any, k: Any, v: Any, *, query_idx: Any, drop_idx: Any) -> Any:
    """Self-attention where the queries in ``query_idx`` cannot attend to the keys in ``drop_idx``: those keys get
    a -inf logit before the softmax, so the remaining keys share all of the attention. Exact, and every other
    query is unchanged. Costs one extra kernel call over the chosen queries and the kept keys."""
    import torch

    out = kernel(q, k, v)
    keep = torch.ones(k.shape[1], dtype=torch.bool, device=k.device)
    keep[drop_idx] = False
    kept = keep.nonzero().squeeze(1)
    out = out.clone()
    out[:, query_idx] = kernel(q[:, query_idx], k[:, kept], v[:, kept])
    return out


def attention_with_key_boost(kernel: Any, q: Any, k: Any, v: Any, *, query_idx: Any, boost_idx: Any, num_heads: int,
                             scale: float | None = None, target_mass: float | None = None, min_scale: float = 1.0,
                             chunk: int = 512) -> Any:
    """Self-attention where the queries in ``query_idx`` see the keys in ``boost_idx`` with their logits shifted by
    ``log(s)``: the attention mass on those keys goes from ``p`` to ``s p / (s p + 1 - p)`` and the rest shrinks
    accordingly. ``s`` is either the fixed ``scale`` or, per query and head, the value that lifts the mass on the
    boosted keys to ``target_mass`` (never below ``min_scale``: a boost, not a cut). Exact (float32 softmax over all
    keys for the chosen queries); every other query is the kernel's own output."""
    import torch

    if (scale is None) == (target_mass is None):
        raise ValueError("give exactly one of scale and target_mass")
    out = kernel(q, k, v).clone()
    b, s, nd = q.shape
    d = nd // num_heads
    qi = torch.as_tensor(query_idx, dtype=torch.long, device=q.device)
    boost = torch.zeros(k.shape[1], dtype=torch.bool, device=k.device)
    boost[torch.as_tensor(boost_idx, dtype=torch.long, device=k.device)] = True
    kh = k.view(b, -1, num_heads, d).transpose(1, 2).float()                      # [b, n, s_k, d]
    vh = v.view(b, -1, num_heads, d).transpose(1, 2).float()
    for start in range(0, len(qi), chunk):
        idx = qi[start:start + chunk]
        qh = q[:, idx].view(b, -1, num_heads, d).transpose(1, 2).float()          # [b, n, c, d]
        logits = qh @ kh.transpose(-1, -2) / d ** 0.5                            # [b, n, c, s_k]
        if target_mass is not None:
            probs = torch.softmax(logits, -1)
            p = probs[..., boost].sum(-1, keepdim=True).clamp(1e-6, 1 - 1e-6)    # [b, n, c, 1]
            m = float(target_mass)
            s_val = (m * (1 - p) / (p * (1 - m))).clamp(min=min_scale)
        else:
            s_val = torch.full((b, num_heads, len(idx), 1), float(scale), device=q.device)
        logits = logits + torch.log(s_val) * boost.view(1, 1, 1, -1)
        rows = torch.softmax(logits, -1) @ vh                                   # [b, n, c, d]
        out[:, idx] = rows.transpose(1, 2).reshape(b, len(idx), nd).to(out.dtype)
    return out
