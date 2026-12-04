"""Group-level attention and hidden states: what every region of both videos reads from every other region,
at every head, block and step, small enough to keep in full - so a clip ReCamMaster keeps and one it loses
can be compared everywhere before anything is saved in detail.

Groups (:func:`vmem.data.tokens.token_groups`): per latent frame of each video, the object (reference mask on
the generated side, input mask on the input side - logging only observes, AGENTS.md rule 12), a ``near`` ring
around it and the background: 2 videos x 21 frames x 3 = 126 groups over the 65,520 tokens. Query groups use
at most ``max_queries_per_group`` sampled tokens each; key groups always use every token. Attention is
recomputed from the self-attention module's own inputs, norms and RoPE, as the attention log does.

Each component has its own step and block selection and its own file in the clip's folder:

* ``masses`` -> ``attn_groups_mass.npy``, float32 (steps, blocks, heads, 126 query groups, 126 key groups):
  the mean over a query group's tokens of the attention summed over a key group; a row sums to 1. And
  ``attn_groups_value_mass.npy``, the same with every key weighted by the norm of what its value writes to
  the residual stream through that head, ``||projector . o_h . v_j||`` (before the gate and the biases):
  attention that moves information, not only attention paid.
* ``maps`` -> ``attn_groups_maps.npy``, float16 (steps, blocks, 63 generated-side query groups, 42 frames of
  both videos, 30, 52): each generated group's head-averaged attention over every key token.
* ``head_maps`` -> ``attn_groups_head_maps.npy``, float16 (steps, blocks, hidden-frame object groups, heads,
  21, 30, 52): per head, generated -> input, for the generated video's object in the frames where it is out
  of the input's view.
* ``states`` -> ``attn_groups_residual.npy`` and ``attn_groups_attention_write.npy``, float32 (steps, blocks,
  126, width): the group mean of each block's output (the residual stream) and of what its self-attention
  branch added to it, ``gate * projector(attention)`` - the quantity the ablations remove.
* ``key_maps`` -> ``attn_groups_key_maps.npy``, float16 (steps, blocks, key sets, 42 frames of both videos, 30,
  52): the other direction, per token. Every token of both videos is a query (no sampling); each value is the
  head-averaged attention it puts on a key set, as a multiple of the set's share of all keys (1.0: the token
  attends to the set as much as to any other keys of its size) - the mean of the token's ``maps``-style values
  over the set's tokens. ``keys: input_object``: the input's object in all input frames together, then in each
  input frame on its own (NaN where a frame has no object tokens). Computed with the block's own q and k in
  float32 and an indicator of each set as the values, so no (queries x keys) matrix is ever held.
* ``hop_maps`` -> ``attn_groups_hop_maps.npy``, float16 (steps, blocks, max_hops + 5, 42 frames, 30, 52): how the
  input object's information spreads over several blocks, per token. A marker starts on the input's object (all
  frames) and is carried through every block of the pass in order (:class:`HopTracer`): after block b, for every
  token, the amount that reached it in exactly k hops (one hop = one block's attention; between hops it stays in
  the token's residual stream), averaged over every choice of the k blocks, for k = 1 .. max_hops (NaN where k > b
  + 1); then the two-hop amount split by the region the first hop landed in (:data:`VIA_REGIONS`; the five sum to
  the two-hop map). Values are multiples of the object's share of all tokens: 1.0 is what uniform mixing gives.
  Weighting hop count k by C(b + 1, k) / 2^(b + 1) and summing (with k = 0, the object itself) is the attention
  rollout with a residual weight of 0.5. Needs every block (``blocks: all``).

Map values are probability x 32,760 (the keys in one video): 1.0 is a uniform share. The index - token
groups, labels, sampled queries, group sizes, steps, blocks, which cells were written - goes into the clip's
``logs.npz`` as ``attn_groups_*`` arrays. The settings and the size arithmetic import nothing heavy.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from vmem.data.tokens import group_labels
from vmem.models import seams
from vmem.models.attention_maps import FLOAT16_MAX, ReservedFiles
from vmem.models.specs import resolve_blocks, resolve_steps

COMPONENTS = ("masses", "maps", "head_maps", "states", "key_maps", "hop_maps")
FILES = {"masses": ("mass", "value_mass"), "maps": ("maps",), "head_maps": ("head_maps",),
         "states": ("residual", "attention_write"), "key_maps": ("key_maps",), "hop_maps": ("hop_maps",)}
KEY_SETS = ("input_object",)
# hop_maps' two-hop split: where the first hop landed. A partition of every token; "hidden" are the generated frames
# where the input no longer shows the object (the case's hidden_frames), "rest" is the near ring and background.
VIA_REGIONS = ("generated object, visible frames", "generated object, hidden frames", "generated rest",
               "input object", "input rest")


def file_name(key: str) -> str:
    return f"attn_groups_{key}.npy"


def settings(cfg: Mapping | None) -> dict:
    """``hooks.attention_groups`` with every default filled in."""
    cfg = dict(cfg or {})
    out = {"branch": cfg.get("branch", "cond"), "near_radius": int(cfg.get("near_radius", 2)),
           "max_queries_per_group": int(cfg.get("max_queries_per_group", 256)), "seed": int(cfg.get("seed", 0)),
           "query_chunk": int(cfg.get("query_chunk", 128)), "key_chunk": int(cfg.get("key_chunk", 8192))}
    for name in COMPONENTS:   # absent, null or false: off; present ({} or true): on, all steps and blocks
        sub = cfg.get(name)
        if sub is None or sub is False:
            out[name] = None
            continue
        sub = {} if sub is True else dict(sub)
        out[name] = {"steps": sub.get("steps", "all"), "blocks": sub.get("blocks", "all")}
        if name == "key_maps":
            out[name]["keys"] = sub.get("keys", "input_object")
            if out[name]["keys"] not in KEY_SETS:
                raise ValueError(f"attention_groups.key_maps.keys must be one of {KEY_SETS}, got {out[name]['keys']!r}")
        if name == "hop_maps":
            if out[name]["blocks"] != "all":
                raise ValueError("attention_groups.hop_maps follows the marker through every block in order: "
                                 "blocks must be 'all'")
            out[name]["max_hops"] = None if sub.get("max_hops") is None else int(sub["max_hops"])
            if out[name]["max_hops"] is not None and out[name]["max_hops"] < 2:
                raise ValueError("attention_groups.hop_maps.max_hops must be >= 2 (or absent: one per block)")
    if out["branch"] not in ("cond", "uncond"):
        raise ValueError(f"attention_groups.branch must be 'cond' or 'uncond', got {out['branch']!r}")
    if out["near_radius"] < 0 or out["max_queries_per_group"] < 1:
        raise ValueError("attention_groups: near_radius must be >= 0 and max_queries_per_group >= 1")
    if not any(out[name] for name in COMPONENTS):
        raise ValueError(f"attention_groups selects none of {COMPONENTS}")
    return out


def selections(s: Mapping, num_steps: int, num_blocks: int) -> dict[str, tuple[list[int], list[int]]]:
    """(steps, blocks) of every configured component."""
    return {name: (sorted(resolve_steps(s[name]["steps"], num_steps)), resolve_blocks(s[name]["blocks"], num_blocks))
            for name in COMPONENTS if s[name]}


def key_sets(keys: str, num_frames: int) -> tuple[list[list[int]], list[str]]:
    """The groups of every key set of ``key_maps`` and their labels: for ``input_object``, the input's object in
    all frames, then in each frame."""
    if keys != "input_object":
        raise ValueError(f"unknown key set {keys!r}; one of {KEY_SETS}")
    F = num_frames
    frames = [[(F + f) * 3] for f in range(F)]                      # input/fNN/object (vmem.data.tokens)
    return [sum(frames, [])] + frames, ["input/object"] + [f"input/f{f:02d}/object" for f in range(F)]


def max_hops(s: Mapping, num_blocks: int) -> int:
    """hop_maps' largest hop count: as set, or one per block."""
    return s["hop_maps"]["max_hops"] or num_blocks


def via_regions(groups: np.ndarray, num_frames: int, hidden_frames) -> np.ndarray:
    """(tokens,) the index in :data:`VIA_REGIONS` of every token's region."""
    F = num_frames
    video, frame, kind = groups // (3 * F), (groups // 3) % F, groups % 3
    generated = np.where(kind == 0, np.where(np.isin(frame, list(hidden_frames or [])), 1, 0), 2)
    return np.where(video == 1, np.where(kind == 0, 3, 4), generated).astype(np.int64)


def projected_bytes(cfg: Mapping | None, num_steps: int, *, latent_frames: int = 21, per_frame: int = 1560,
                    num_blocks: int = seams.NUM_BLOCKS, num_heads: int = seams.NUM_HEADS,
                    model_dim: int = seams.MODEL_DIM, head_map_groups: int | None = None) -> int:
    """Bytes one clip's files take. ``head_map_groups`` is the number of hidden-frame object groups; None
    counts every frame, an upper bound."""
    s = settings(cfg)
    F, G = latent_frames, 6 * latent_frames
    hidden = F if head_map_groups is None else head_map_groups
    cells = {name: len(steps) * len(blocks)
             for name, (steps, blocks) in selections(s, num_steps, num_blocks).items()}
    per_cell = {"masses": 2 * num_heads * G * G * 4, "maps": 3 * F * 2 * F * per_frame * 2,
                "head_maps": hidden * num_heads * F * per_frame * 2, "states": 2 * G * model_dim * 4}
    if s["key_maps"]:
        per_cell["key_maps"] = len(key_sets(s["key_maps"]["keys"], F)[0]) * 2 * F * per_frame * 2
    if s["hop_maps"]:
        per_cell["hop_maps"] = (max_hops(s, num_blocks) + len(VIA_REGIONS)) * 2 * F * per_frame * 2
    return int(sum(n * per_cell[name] for name, n in cells.items()))


def group_attention(module, x, freqs, *, query_idx, query_group, key_kind, num_groups: int, gen_groups: int,
                    rope_apply, write_matrix=None, want_mass: bool = True, want_rows: bool = False,
                    query_chunk: int = 128, key_chunk: int = 8192):
    """Group-level attention of one self-attention call.

    ``x``/``freqs`` are the module's own inputs; ``query_idx`` (n,) the sampled query tokens and
    ``query_group`` (n,) their groups; ``key_kind`` (frames of both videos, tokens per frame, 3) the one-hot
    kind of every key. Returns ``(mass, value_mass, rows)``: (heads, groups, groups) group-to-group means,
    the same weighted by ``write_matrix`` (None skips it), and (heads, gen_groups, keys) the mean softmax row
    of every generated-side group. Groups without sampled queries are NaN.
    """
    import torch

    nh, hd = module.num_heads, module.head_dim
    S = x.shape[1]
    frames, per_frame, _ = key_kind.shape
    k = torch.cat([rope_apply(module.norm_k(module.k(x[:, s:s + key_chunk])), freqs[s:s + key_chunk], nh)
                   .view(-1, nh, hd).float() for s in range(0, S, key_chunk)])                  # (S, h, d)
    weights = None
    if want_mass and write_matrix is not None:
        w = write_matrix.float()                                                              # (dim, h*d)
        weights = torch.empty(nh, S, device=x.device)
        for s in range(0, S, key_chunk):
            v = module.v(x[:, s:s + key_chunk]).float().view(-1, nh, hd)
            for h in range(nh):
                weights[h, s:s + len(v)] = (v[:, h] @ w[:, h * hd:(h + 1) * hd].T).norm(dim=-1)
    mass = torch.zeros(nh, num_groups, num_groups, device=x.device) if want_mass else None
    value_mass = torch.zeros_like(mass) if weights is not None else None
    rows = torch.zeros(nh, gen_groups, S, device=x.device) if want_rows else None
    for start in range(0, len(query_idx), query_chunk):
        qi, qg = query_idx[start:start + query_chunk], query_group[start:start + query_chunk]
        q = rope_apply(module.norm_q(module.q(x[:, qi])), freqs[qi], nh).view(-1, nh, hd).float()
        p = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd), dim=-1)          # (h, q, S)
        if want_mass:
            per_group = torch.einsum("hqfp,fpk->hqfk", p.view(nh, -1, frames, per_frame), key_kind)
            mass.index_add_(1, qg, per_group.reshape(nh, -1, num_groups))
            if weights is not None:
                weighted = (p * weights[:, None, :]).view(nh, -1, frames, per_frame)
                value_mass.index_add_(1, qg, torch.einsum("hqfp,fpk->hqfk", weighted, key_kind)
                                      .reshape(nh, -1, num_groups))
        if want_rows:
            generated = qg < gen_groups
            if generated.any():
                rows.index_add_(1, qg[generated], p[:, generated])
        del p
    counts = torch.bincount(query_group, minlength=num_groups).float()
    empty = counts == 0
    for acc in (mass, value_mass):
        if acc is not None:
            acc /= counts.clamp(min=1)[None, :, None]
            acc[:, empty] = float("nan")
    if rows is not None:
        rows /= counts[:gen_groups].clamp(min=1)[None, :, None]
        rows[:, empty[:gen_groups]] = float("nan")
    return mass, value_mass, rows


def key_attention(module, x, freqs, *, columns, rope_apply, key_chunk: int = 8192, per_head: bool = False):
    """The block's head-averaged attention applied to per-token ``columns`` (S, n): (S, n), float32; with
    ``per_head`` each head's instead: (heads, S, n).

    With an indicator of a key set as a column (1 where a key is in the set), the output is every token's softmax
    weight summed over the set; with any other per-token quantity, its attention-weighted mean (what
    :class:`HopTracer` carries). q and k are recomputed for every token with the module's own norms and RoPE (as
    :func:`group_attention` does), in float32; the attention is applied to the columns as if they were the values,
    without holding the (queries x keys) matrix. On a GPU only the memory-efficient kernel is allowed: the plain
    one would need that matrix (~200 GB at 65,520 tokens) and must fail rather than run.
    """
    import torch
    import torch.nn.functional as fn

    nh, hd = module.num_heads, module.head_dim
    S, n_sets = x.shape[1], columns.shape[1]

    def project(proj, norm):
        return torch.cat([rope_apply(norm(proj(x[:, s:s + key_chunk])), freqs[s:s + key_chunk], nh)
                          .view(-1, nh, hd).float() for s in range(0, S, key_chunk)]).transpose(0, 1)[None]
    q, k = project(module.q, module.norm_q), project(module.k, module.norm_k)              # (1, h, S, d)
    width = -(-n_sets // 8) * 8                                    # value width: a multiple of the kernels' alignment
    v = torch.zeros(1, nh, S, width, device=x.device)
    v[..., :n_sets] = columns.float()[None, None]
    if x.device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out = fn.scaled_dot_product_attention(q, k, v)
    else:
        out = fn.scaled_dot_product_attention(q, k, v)
    out = out[0, :, :, :n_sets]                                                            # (h, S, sets)
    return out if per_head else out.mean(0)


class HopTracer:
    """Carries a marker on the input's object through the blocks of one forward pass and counts the hops.

    T_k after n blocks is the mean, over every choice of k of those blocks b1 < ... < bk, of A_bk ... A_b1 u: u marks
    the seed tokens, A_b is block b's head-averaged attention (rows: the reading token), and what a token received
    stays with it between hops. With P_k the sum over those choices, P_k(n + 1) = P_k(n) + A_b P_(k-1)(n), so
    T_k(n + 1) = (1 - k / (n + 1)) T_k(n) + k / (n + 1) A_b T_(k-1)(n): one pass of the block's attention over the
    columns T_0 .. T_(K-1) per block (:meth:`columns`, then :meth:`update`). The two-hop amount split by where the
    first hop landed (``regions``) follows the same rule with 1_R * T_1 in place of T_1.
    """

    def __init__(self, seed, regions, max_hops: int, num_regions: int = len(VIA_REGIONS)):
        import torch
        self.u = seed.float()
        self.size = float(self.u.sum())
        if self.size == 0:
            raise ValueError("hop_maps: the input's object has no tokens in this case (no input mask?)")
        self.K = int(max_hops)
        self.R = torch.nn.functional.one_hot(regions.long(), num_regions).float()           # (S, regions)
        self.reset()

    def reset(self) -> None:
        import torch
        self.n = 0
        self.T = torch.zeros(len(self.u), self.K + 1, device=self.u.device)
        self.T[:, 0] = self.u
        self.V = torch.zeros(len(self.u), self.R.shape[1], device=self.u.device)

    def columns(self):
        """What this block's attention is applied to: T_0 .. T_(K-1), then 1_R * T_1 for every region."""
        import torch
        return torch.cat([self.T[:, :self.K], self.R * self.T[:, 1:2]], 1)

    def update(self, attended) -> None:
        """``attended``: the block's attention applied to :meth:`columns`."""
        import torch
        m = self.n + 1
        k = torch.arange(1, self.K + 1, device=self.u.device, dtype=torch.float32)
        lam = (k / m).clamp(max=1.0)       # for k > m both terms are 0: no path has more hops than blocks
        self.T[:, 1:] = (1 - lam) * self.T[:, 1:] + lam * attended[:, :self.K]
        if m >= 2:
            self.V = (1 - 2 / m) * self.V + (2 / m) * attended[:, self.K:]
        self.n = m

    def snapshot(self):
        """(S, K + regions): T_1 .. T_K and the two-hop split, as multiples of the seed's share of the tokens;
        NaN where there are not yet enough blocks for that many hops."""
        import torch
        out = torch.cat([self.T[:, 1:], self.V], 1) * (len(self.u) / self.size)
        k = torch.arange(1, self.K + 1, device=out.device)
        bad = torch.cat([k > self.n, torch.full((self.V.shape[1],), self.n < 2, device=out.device)])
        out[:, bad] = float("nan")
        return out


class GroupWriter(ReservedFiles):
    """Owns one clip's group files: creates them, fills one (step, block) cell per call, and finishes
    them (index for ``logs.npz``) or deletes them if the clip never finished."""

    def __init__(self, out_dir: str | Path, s: Mapping, chosen: Mapping[str, tuple[list[int], list[int]]], *,
                 groups: np.ndarray, queries: np.ndarray, head_map_groups: list[int], num_frames: int,
                 height: int, width: int, num_heads: int, model_dim: int, hidden_frames: list[int] | None = None):
        self.s, self.chosen = dict(s), dict(chosen)
        self.groups, self.queries = groups, queries
        self.head_map_groups = list(head_map_groups)
        self.num_frames, self.height, self.width = num_frames, height, width
        self.num_heads, self.model_dim = num_heads, model_dim
        self.num_groups, self.gen_groups = 6 * num_frames, 3 * num_frames
        self.scale = float(num_frames * height * width)   # keys in one video
        if self.scale > FLOAT16_MAX:
            raise ValueError(f"{int(self.scale)} keys per video: probability x keys would overflow float16")
        if "head_maps" in chosen and not self.head_map_groups:
            raise ValueError("attention_groups.head_maps: no generated-video object tokens in the case's hidden "
                             "frames (no hidden_frames, or no reference mask there)")
        F, G = num_frames, self.num_groups
        self.sizes = np.bincount(groups, minlength=G)
        self.key_set_groups, self.key_set_labels = (key_sets(s["key_maps"]["keys"], F) if "key_maps" in chosen
                                                    else ([], []))
        self.key_set_sizes = np.array([int(self.sizes[g].sum()) for g in self.key_set_groups], dtype=np.int64)
        self.hidden_frames = list(hidden_frames or [])
        self.max_hops = (s["hop_maps"]["max_hops"] or len(chosen["hop_maps"][1])) if "hop_maps" in chosen else 0
        self.hop_labels = ([f"{k} hop{'s' if k > 1 else ''}" for k in range(1, self.max_hops + 1)]
                           + [f"2 hops via {r}" for r in VIA_REGIONS]) if "hop_maps" in chosen else []
        self.hop_seed = key_sets("input_object", F)[0][0]                   # the input's object, every frame
        if "hop_maps" in chosen and not self.sizes[self.hop_seed].sum():
            raise ValueError("attention_groups.hop_maps: the input's object has no tokens (no input mask?)")
        shapes = {"mass": ((num_heads, G, G), np.float32), "value_mass": ((num_heads, G, G), np.float32),
                  "maps": ((self.gen_groups, 2 * F, height, width), np.float16),
                  "head_maps": ((len(self.head_map_groups), num_heads, F, height, width), np.float16),
                  "residual": ((G, model_dim), np.float32), "attention_write": ((G, model_dim), np.float32),
                  "key_maps": ((len(self.key_set_groups), 2 * F, height, width), np.float16),
                  "hop_maps": ((len(self.hop_labels), 2 * F, height, width), np.float16)}
        specs = {}
        for name, (steps, blocks) in self.chosen.items():
            for key in FILES[name]:
                shape, dtype = shapes[key]
                specs[key] = (Path(out_dir) / file_name(key), (len(steps), len(blocks), *shape), dtype)
        self.written = {name: np.zeros((len(steps), len(blocks)), dtype=bool)
                        for name, (steps, blocks) in self.chosen.items()}
        self._open(specs)

    def key_indicator(self):
        """(S, sets) float32 tensor: 1 where a token is in a key set (on the CPU; the hook moves it)."""
        import torch
        ind = np.zeros((len(self.groups), len(self.key_set_groups)), dtype=np.float32)
        for j, gs in enumerate(self.key_set_groups):
            ind[np.isin(self.groups, gs), j] = 1.0
        return torch.as_tensor(ind)

    def hop_tracer(self, device) -> HopTracer:
        import torch
        seed = torch.as_tensor(np.isin(self.groups, self.hop_seed), dtype=torch.float32, device=device)
        regions = torch.as_tensor(via_regions(self.groups, self.num_frames, self.hidden_frames), device=device)
        return HopTracer(seed, regions, self.max_hops)

    def wants(self, name: str, step: int, block: int) -> bool:
        if name not in self.chosen:
            return False
        steps, blocks = self.chosen[name]
        return step in steps and block in blocks

    def _cell(self, name: str, step: int, block: int) -> tuple[int, int]:
        steps, blocks = self.chosen[name]
        return steps.index(step), blocks.index(block)

    def write_attention(self, step: int, block: int, mass=None, value_mass=None, rows=None) -> None:
        if mass is not None and self.wants("masses", step, block):
            si, bi = self._cell("masses", step, block)
            self.arrays["mass"][si, bi] = mass.cpu().numpy()
            if value_mass is not None:
                self.arrays["value_mass"][si, bi] = value_mass.cpu().numpy()
            self.written["masses"][si, bi] = True
        F, h, w = self.num_frames, self.height, self.width
        if rows is not None and self.wants("maps", step, block):
            si, bi = self._cell("maps", step, block)
            maps = (rows.mean(0) * self.scale).clamp(max=FLOAT16_MAX)
            self.arrays["maps"][si, bi] = maps.view(self.gen_groups, 2 * F, h, w).half().cpu().numpy()
            self.written["maps"][si, bi] = True
        if rows is not None and self.wants("head_maps", step, block):
            si, bi = self._cell("head_maps", step, block)
            picked = rows[:, self.head_map_groups, F * h * w:].transpose(0, 1)        # (groups, heads, keys)
            self.arrays["head_maps"][si, bi] = ((picked * self.scale).clamp(max=FLOAT16_MAX)
                                                .reshape(len(self.head_map_groups), -1, F, h, w).half().cpu().numpy())
            self.written["head_maps"][si, bi] = True

    def write_key_maps(self, step: int, block: int, mass) -> None:
        """``mass`` (S, sets): each token's attention summed over each set, from :func:`key_attention`."""
        import torch
        si, bi = self._cell("key_maps", step, block)
        S = len(self.groups)
        size = torch.as_tensor(self.key_set_sizes, dtype=torch.float32, device=mass.device)
        values = (mass * S / size.clamp(min=1)).clamp(max=FLOAT16_MAX)                       # x the set's share
        values[:, size == 0] = float("nan")
        self.arrays["key_maps"][si, bi] = (values.T.reshape(-1, 2 * self.num_frames, self.height, self.width)
                                           .half().cpu().numpy())
        self.written["key_maps"][si, bi] = True

    def write_hop_maps(self, step: int, block: int, values) -> None:
        """``values`` (S, hops + regions) from :meth:`HopTracer.snapshot`."""
        si, bi = self._cell("hop_maps", step, block)
        grid = values.clamp(max=FLOAT16_MAX).T.reshape(-1, 2 * self.num_frames, self.height, self.width)
        self.arrays["hop_maps"][si, bi] = grid.half().cpu().numpy()
        self.written["hop_maps"][si, bi] = True

    def write_states(self, step: int, block: int, residual, attention_write) -> None:
        si, bi = self._cell("states", step, block)
        self.arrays["residual"][si, bi] = residual.cpu().numpy()
        self.arrays["attention_write"][si, bi] = attention_write.cpu().numpy()
        self.written["states"][si, bi] = True

    def finish(self) -> dict[str, np.ndarray]:
        """Flush the files; the index arrays, for ``logs.npz``. Refuses a component that wrote nothing
        (e.g. ``branch: uncond`` with ``cfg_scale: 1``) rather than keep its zeros as a finished clip."""
        silent = [name for name, cells in self.written.items() if not cells.any()]
        if silent:
            raise ValueError(f"attention_groups wrote nothing for {silent}: no selected step reached the "
                             "selected blocks in the selected CFG branch (branch 'uncond' with cfg_scale 1?)")
        self._flush()
        out = {"attn_groups_token_group": self.groups, "attn_groups_labels": np.array(group_labels(self.num_frames)),
               "attn_groups_queries": self.queries,
               "attn_groups_query_counts": np.bincount(self.groups[self.queries], minlength=self.num_groups),
               "attn_groups_sizes": self.sizes, "attn_groups_head_map_groups": np.array(self.head_map_groups),
               "attn_groups_scale": np.array(self.scale), "attn_groups_near_radius": np.array(self.s["near_radius"])}
        if self.key_set_groups:
            out["attn_groups_key_sets"] = np.array(self.key_set_labels)
            out["attn_groups_key_set_sizes"] = self.key_set_sizes
        if self.hop_labels:
            out["attn_groups_hop_labels"] = np.array(self.hop_labels)
            out["attn_groups_hop_seed_size"] = np.array(int(self.sizes[self.hop_seed].sum()))
            out["attn_groups_hop_regions"] = via_regions(self.groups, self.num_frames, self.hidden_frames)
            out["attn_groups_hidden_frames"] = np.array(self.hidden_frames, dtype=np.int64)
        for name, (steps, blocks) in self.chosen.items():
            out[f"attn_groups_{name}_steps"] = np.array(steps)
            out[f"attn_groups_{name}_blocks"] = np.array(blocks)
            out[f"attn_groups_{name}_written"] = self.written[name]
        return out

    def describe(self) -> dict:
        labels = group_labels(self.num_frames)
        components = {name: {"steps": steps, "blocks": blocks} for name, (steps, blocks) in self.chosen.items()}
        return {"components": components,
                "groups": self.num_groups, "near_radius": self.s["near_radius"],
                # sampled region queries: used by masses, maps and head_maps; key_maps takes every token
                "queries": (int(len(self.queries)) if set(self.chosen) & {"masses", "maps", "head_maps"} else 0),
                "max_queries_per_group": self.s["max_queries_per_group"],
                "head_map_groups": [labels[g] for g in self.head_map_groups], "branch": self.s["branch"],
                "key_sets": dict(zip(self.key_set_labels, self.key_set_sizes.tolist())),
                "hops": ({"max_hops": self.max_hops, "via": list(VIA_REGIONS),
                          "seed_tokens": int(self.sizes[self.hop_seed].sum())} if self.hop_labels else None),
                "files": sorted(p.name for p in self.paths.values()), "bytes": self.nbytes()}
