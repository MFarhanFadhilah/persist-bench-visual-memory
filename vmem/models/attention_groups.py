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

COMPONENTS = ("masses", "maps", "head_maps", "states")
FILES = {"masses": ("mass", "value_mass"), "maps": ("maps",), "head_maps": ("head_maps",),
         "states": ("residual", "attention_write")}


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


class GroupWriter(ReservedFiles):
    """Owns one clip's group files: creates them, fills one (step, block) cell per call, and finishes
    them (index for ``logs.npz``) or deletes them if the clip never finished."""

    def __init__(self, out_dir: str | Path, s: Mapping, chosen: Mapping[str, tuple[list[int], list[int]]], *,
                 groups: np.ndarray, queries: np.ndarray, head_map_groups: list[int], num_frames: int,
                 height: int, width: int, num_heads: int, model_dim: int):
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
        shapes = {"mass": ((num_heads, G, G), np.float32), "value_mass": ((num_heads, G, G), np.float32),
                  "maps": ((self.gen_groups, 2 * F, height, width), np.float16),
                  "head_maps": ((len(self.head_map_groups), num_heads, F, height, width), np.float16),
                  "residual": ((G, model_dim), np.float32), "attention_write": ((G, model_dim), np.float32)}
        specs = {}
        for name, (steps, blocks) in self.chosen.items():
            for key in FILES[name]:
                shape, dtype = shapes[key]
                specs[key] = (Path(out_dir) / file_name(key), (len(steps), len(blocks), *shape), dtype)
        self.written = {name: np.zeros((len(steps), len(blocks)), dtype=bool)
                        for name, (steps, blocks) in self.chosen.items()}
        self.sizes = np.bincount(groups, minlength=G)
        self._open(specs)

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
                "queries": int(len(self.queries)), "max_queries_per_group": self.s["max_queries_per_group"],
                "head_map_groups": [labels[g] for g in self.head_map_groups], "branch": self.s["branch"],
                "files": sorted(p.name for p in self.paths.values()), "bytes": self.nbytes()}
