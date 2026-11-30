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


def _common_scale(p: Any, target: float, lo: float = 1.0, hi: float = 1e6, iters: int = 60) -> Any:
    """One factor per group that lifts the MEAN of s p / (s p + 1 - p) over the group to ``target``; ``p`` is
    ``[..., n]`` (the last axis is the group), the result ``[..., 1]``. Bisection on log s; never below ``lo``."""
    import torch

    llo = torch.full(p.shape[:-1] + (1,), float(torch.log(torch.tensor(lo))), device=p.device)
    lhi = torch.full_like(llo, float(torch.log(torch.tensor(hi))))
    for _ in range(iters):
        mid = (llo + lhi) / 2
        s = torch.exp(mid)
        mean = (s * p / (s * p + 1 - p)).mean(-1, keepdim=True)
        llo = torch.where(mean < target, mid, llo)
        lhi = torch.where(mean < target, lhi, mid)
    return torch.exp((llo + lhi) / 2)


def attention_with_key_boost(kernel: Any, q: Any, k: Any, v: Any, *, query_idx: Any, boost_idx: Any, num_heads: int,
                             scale: float | None = None, target_mass: float | None = None, min_scale: float = 1.0,
                             rest_idx: Any = None, rest_mass: float | None = None, chunk: int = 64,
                             group_of_query: Any = None) -> Any:
    """Self-attention where the queries in ``query_idx`` see the keys in ``boost_idx`` with their logits shifted by
    ``log(s)``: the attention mass on those keys goes from ``p`` to ``s p / (s p + 1 - p)`` and the rest shrinks
    accordingly. ``s`` is either the fixed ``scale`` or, per query and head, the value that lifts the mass on the
    boosted keys to ``target_mass`` (never below ``min_scale``: a boost, not a cut). The optional localisation term:
    the queries in ``rest_idx`` have their mass on the same keys lowered to at most ``rest_mass`` (s <= 1, never
    raised). With ``group_of_query`` (one integer per entry of ``query_idx``, e.g. its latent frame) the lift is one
    factor per group and head, chosen so that the group's MEAN mass reaches ``target_mass``: the tokens keep their
    relative profile (shape-preserving) instead of each being flattened to the target.
    Exact (float32 softmax over all keys for the touched queries); every other query is the kernel's own output."""
    import torch

    if (scale is None) == (target_mass is None):
        raise ValueError("give exactly one of scale and target_mass")
    if (rest_idx is None) != (rest_mass is None):
        raise ValueError("rest_idx and rest_mass go together")
    out = kernel(q, k, v).clone()
    b, s, nd = q.shape
    d = nd // num_heads
    boost = torch.zeros(k.shape[1], dtype=torch.bool, device=k.device)
    boost[torch.as_tensor(boost_idx, dtype=torch.long, device=k.device)] = True
    kh = k.view(b, -1, num_heads, d).transpose(1, 2).float()                      # [b, n, s_k, d]
    vh = v.view(b, -1, num_heads, d).transpose(1, 2).float()

    def rewrite(idx_all, mass_target, lower: bool):
        for start in range(0, len(idx_all), chunk):
            idx = idx_all[start:start + chunk]
            qh = q[:, idx].view(b, -1, num_heads, d).transpose(1, 2).float()      # [b, n, c, d]
            logits = qh @ kh.transpose(-1, -2) / d ** 0.5                        # [b, n, c, s_k]
            if mass_target is not None:
                probs = torch.softmax(logits, -1)
                p = probs[..., boost].sum(-1, keepdim=True).clamp(1e-6, 1 - 1e-6)
                m = float(mass_target)
                s_val = m * (1 - p) / (p * (1 - m))
                s_val = s_val.clamp(max=1.0) if lower else s_val.clamp(min=min_scale)
            else:
                s_val = torch.full((b, num_heads, len(idx), 1), float(scale), device=q.device)
            logits = logits + torch.log(s_val) * boost.view(1, 1, 1, -1)
            rows = torch.softmax(logits, -1) @ vh
            out[:, idx] = rows.transpose(1, 2).reshape(b, len(idx), nd).to(out.dtype)

    qi = torch.as_tensor(query_idx, dtype=torch.long, device=q.device)
    if group_of_query is None or target_mass is None:
        rewrite(qi, target_mass, lower=False)
    else:
        groups = torch.as_tensor(group_of_query, dtype=torch.long, device=q.device)
        for g in torch.unique(groups):
            idx = qi[groups == g]
            # pass 1 (chunked): the group's mass on the keys per query and head, to find one factor per head
            masses = []
            for start in range(0, len(idx), chunk):
                sub = idx[start:start + chunk]
                qh = q[:, sub].view(b, -1, num_heads, d).transpose(1, 2).float()
                logits = qh @ kh.transpose(-1, -2) / d ** 0.5
                masses.append(torch.softmax(logits, -1)[..., boost].sum(-1))              # [b, n, c_chunk]
                del logits
            p = torch.cat(masses, -1).clamp(1e-6, 1 - 1e-6)                                # [b, n, c]
            s_val = _common_scale(p, float(target_mass), lo=min_scale)                     # [b, n, 1]
            # pass 2 (chunked): apply the factor
            for start in range(0, len(idx), chunk):
                sub = idx[start:start + chunk]
                qh = q[:, sub].view(b, -1, num_heads, d).transpose(1, 2).float()
                logits = qh @ kh.transpose(-1, -2) / d ** 0.5
                logits = logits + torch.log(s_val).unsqueeze(-1) * boost.view(1, 1, 1, -1)
                rows = torch.softmax(logits, -1) @ vh
                out[:, sub] = rows.transpose(1, 2).reshape(b, len(sub), nd).to(out.dtype)
                del logits, rows
    if rest_idx is not None and len(rest_idx):
        rewrite(torch.as_tensor(rest_idx, dtype=torch.long, device=q.device), rest_mass, lower=True)
    return out


def key_mass(kernel: Any, q: Any, k: Any, *, key_idx: Any, num_heads: int, query_idx: Any = None) -> Any:
    """Head-averaged attention mass of each query (all, or ``query_idx``) on the keys ``key_idx``: ``[b, n_q]``,
    through the kernel with an indicator as values (one kernel call)."""
    import torch

    b, s, nd = q.shape
    d = nd // num_heads
    values = torch.zeros(1, k.shape[1], nd, dtype=q.dtype, device=q.device)
    values[:, torch.as_tensor(key_idx, dtype=torch.long, device=q.device), 0::d] = 1.0
    qs = q if query_idx is None else q[:, torch.as_tensor(query_idx, dtype=torch.long, device=q.device)]
    out = kernel(qs, k, values.expand(b, -1, -1)).view(b, -1, num_heads, d)[..., 0].float()
    return out.clamp(0.0, 1.0).mean(-1)


def top_queries_per_frame(mass: Any, candidate_idx: Any, tokens_per_frame: int, top: int):
    """Split the candidates by latent frame and keep, in each frame, the ``top`` with the largest mass:
    (chosen, rest) token indices. ``mass`` is ``[n_c]`` (one batch element), aligned with ``candidate_idx``."""
    import torch

    cand = torch.as_tensor(candidate_idx, dtype=torch.long, device=mass.device)
    frames = cand // tokens_per_frame
    chosen, rest = [], []
    for f in torch.unique(frames):
        sel = (frames == f).nonzero().squeeze(1)
        order = sel[torch.argsort(mass[sel], descending=True)]
        chosen.append(cand[order[:top]])
        rest.append(cand[order[top:]])
    return torch.cat(chosen), torch.cat(rest)


def contiguous_queries_per_frame(mass: Any, candidate_idx: Any, tokens_per_frame: int, height: int, width: int, *,
                                 high: float = 0.5, low: float = 0.2, floor: float = 0.0, rest_above: float = 0.0,
                                 min_mean: float = 0.0):
    """The localisation term's selection. Per latent frame of the candidates, on the frame's grid of ``mass``:
    seeds are tokens with mass >= max(high x the frame's peak, floor); each seed grows through 8-connected neighbours
    with mass >= low x peak; the seed-containing region with the largest total mass is the frame's structure. Returns
    (chosen, chosen_frame, rest): the structures' tokens with their frame, and the other candidates of those frames
    whose mass is above ``rest_above`` (the ones to lower). A frame without a seed, or whose structure's mean mass is
    below ``min_mean`` (nothing already placed there to boost), contributes nothing to either."""
    import numpy as np
    import torch

    cand = torch.as_tensor(candidate_idx, dtype=torch.long)
    m = mass.detach().float().cpu().numpy()
    if len(m) != len(cand):
        raise ValueError(f"mass ({len(m)}) must be aligned with candidate_idx ({len(cand)}), one value per candidate")
    frames = (cand // tokens_per_frame).numpy()
    chosen, chosen_frame, rest = [], [], []
    for f in np.unique(frames):
        sel = np.flatnonzero(frames == f)
        if len(sel) != height * width:
            raise ValueError("contiguous selection needs every token of each candidate frame")
        order = np.argsort(cand[sel].numpy())
        sel = sel[order]
        grid = m[sel].reshape(height, width)
        peak = grid.max()
        seeds = grid >= max(high * peak, floor)
        if not seeds.any() or peak <= 0:
            continue
        grow = grid >= low * peak
        labels = _label8(grow)
        best, best_mass = None, -1.0
        for lab in np.unique(labels[seeds]):
            if lab == 0:
                continue
            total = grid[labels == lab].sum()
            if total > best_mass:
                best, best_mass = lab, total
        structure = labels == best
        if grid[structure].mean() < min_mean:
            continue
        flat = structure.reshape(-1)
        chosen.append(cand[sel][flat])
        chosen_frame.append(torch.full((int(flat.sum()),), int(f)))
        others = (~structure).reshape(-1) & (grid.reshape(-1) > rest_above)
        rest.append(cand[sel][others])
    empty = torch.zeros(0, dtype=torch.long)
    return (torch.cat(chosen) if chosen else empty, torch.cat(chosen_frame) if chosen_frame else empty,
            torch.cat(rest) if rest else empty)


def _label8(mask):
    """Connected components of a boolean grid with 8-connectivity; 0 = background."""
    import numpy as np

    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int64)
    current = 0
    for i in range(h):
        for j in range(w):
            if not mask[i, j] or labels[i, j]:
                continue
            current += 1
            stack = [(i, j)]
            labels[i, j] = current
            while stack:
                y, x = stack.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not labels[yy, xx]:
                            labels[yy, xx] = current
                            stack.append((yy, xx))
    return labels
