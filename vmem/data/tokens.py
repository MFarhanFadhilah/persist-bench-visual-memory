"""Mapping between video pixels/frames and DiT token indices.

Facts from ReCamMaster @ fcf98bc (verify again if the commit changes):
* VAE: 81 video frames -> 21 latent frames (frame 0 alone, then groups of 4),
  8x spatial downsampling; DiT patch (1, 2, 2) -> one token per 16x16 pixels.
  At 480x832 that is a 30 x 52 grid = 1,560 tokens per latent frame.
* ``latents_input = torch.cat([latents, source_latents], dim=2)``: target
  frames come first, then source frames. Tokens are flattened ``(f h w)``, so
  token = f * h * w + i * w + j, with f in [0, 21) for target and [21, 42)
  for source. Joint self-attention runs over all 65,520 tokens.

Pure numpy, so it is unit-testable without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TokenGrid:
    num_video_frames: int = 81
    height: int = 480
    width: int = 832
    pixels_per_token: int = 16
    temporal_stride: int = 4

    @property
    def f(self) -> int:  # latent frames per video (target or source)
        return (self.num_video_frames - 1) // self.temporal_stride + 1

    @property
    def h(self) -> int:
        return self.height // self.pixels_per_token

    @property
    def w(self) -> int:
        return self.width // self.pixels_per_token

    @property
    def per_frame(self) -> int:
        return self.h * self.w

    @property
    def seq_len(self) -> int:
        return 2 * self.f * self.per_frame

    def token(self, frame: int, i: int, j: int, source: bool = False) -> int:
        frame = frame + (self.f if source else 0)
        return frame * self.per_frame + i * self.w + j

    def latent_frame_of_video_frame(self, t: int) -> int:
        return 0 if t == 0 else (t - 1) // self.temporal_stride + 1

    def video_frames_of_latent_frame(self, k: int) -> list[int]:
        if k == 0:
            return [0]
        s = self.temporal_stride
        return list(range(s * (k - 1) + 1, s * k + 1))


def parse_frame_ranges(spec: str | None) -> list[int]:
    """'20-40,60' -> [20..40, 60] (video frames, inclusive)."""
    if spec is None or (isinstance(spec, float) and np.isnan(spec)) or str(spec).strip() == "":
        return []
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def latent_frames_from_video_frames(frames: list[int], grid: TokenGrid) -> list[int]:
    return sorted({grid.latent_frame_of_video_frame(t) for t in frames})


def crop_resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Nearest-neighbour version of ReCamMaster's crop_and_resize + CenterCrop.

    mask: (T, H0, W0) bool. Returns (T, height, width) bool.
    """
    T, h0, w0 = mask.shape
    scale = max(width / w0, height / h0)
    rh, rw = round(h0 * scale), round(w0 * scale)
    top = int(round((rh - height) / 2.0))
    left = int(round((rw - width) / 2.0))
    ys = np.clip(((np.arange(height) + top + 0.5) * h0 / rh).astype(int), 0, h0 - 1)
    xs = np.clip(((np.arange(width) + left + 0.5) * w0 / rw).astype(int), 0, w0 - 1)
    return mask[:, ys][:, :, xs]


def mask_to_token_grid(mask: np.ndarray, grid: TokenGrid, min_fraction: float = 0.25) -> np.ndarray:
    """(T, H, W) pixel mask at model resolution -> (F, h, w) token mask.

    A latent frame takes the union of its video frames; a token is "object"
    if at least ``min_fraction`` of its 16x16 pixels are object.
    """
    T, H, W = mask.shape
    assert (H, W) == (grid.height, grid.width), f"mask is {H}x{W}, expected {grid.height}x{grid.width}"
    p = grid.pixels_per_token
    out = np.zeros((grid.f, grid.h, grid.w), dtype=bool)
    for k in range(grid.f):
        frames = [t for t in grid.video_frames_of_latent_frame(k) if t < T]
        if not frames:
            continue
        m = mask[frames].any(axis=0).astype(np.float32)
        frac = m[: grid.h * p, : grid.w * p].reshape(grid.h, p, grid.w, p).mean(axis=(1, 3))
        out[k] = frac >= min_fraction
    return out


def select_query_tokens(ref_grid: np.ndarray, grid: TokenGrid, frames: list[int] | None = None,
                        max_tokens: int = 64, seed: int = 0,
                        source: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Query tokens at the object's location: the reference location on the target side, or the
    input mask's location with ``source=True`` (token indices then fall in the source half).

    Returns (token_idx, latent_frame) arrays, sorted by token index. Tokens
    are spread evenly over frames before subsampling so long hidden windows
    do not dominate.
    """
    frames = list(range(grid.f)) if frames is None else list(frames)
    per_frame = []
    for k in frames:
        ii, jj = np.nonzero(ref_grid[k])
        if len(ii):
            per_frame.append((k, np.array([grid.token(k, i, j, source) for i, j in zip(ii, jj)])))
    return _spread_over_frames(per_frame, max_tokens, seed)


def background_tokens(obj_grid: np.ndarray | None, grid: TokenGrid, frames: list[int] | None = None,
                      max_tokens: int = 16, seed: int = 0, source: bool = False,
                      stride: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Tokens on a ``stride`` grid that are not object in their frame, spread evenly over frames.

    They are the baseline an object token's attention is read against. With ``obj_grid=None`` every
    grid point qualifies, which is the fallback when a case has no mask.
    """
    frames = list(range(grid.f)) if frames is None else list(frames)
    per_frame = []
    for k in frames:
        toks = [grid.token(k, i, j, source)
                for i in range(stride // 2, grid.h, stride) for j in range(stride // 2, grid.w, stride)
                if obj_grid is None or not obj_grid[k, i, j]]
        if toks:
            per_frame.append((k, np.array(toks)))
    return _spread_over_frames(per_frame, max_tokens, seed)


def map_tokens(obj_grid: np.ndarray | None, grid: TokenGrid, n_object: int, n_background: int,
               seed: int = 0, source: bool = False,
               frames: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The single tokens whose attention maps are saved, on one side of the sequence.

    ``n_object`` tokens at the object's location, then ``n_background`` away from it, all in
    ``frames`` (latent frames; every frame if None). Without an object (no mask, or an empty one) all
    ``n_object + n_background`` are grid tokens. Returns (token_idx, latent_frame, kind), kind one of
    ``object`` / ``background`` / ``grid``; the latent frame counts within that token's own video,
    0-20 on either side.
    """
    rng = np.random.default_rng(seed + 1)   # the top-ups' own stream: the samplers' picks stay theirs
    if obj_grid is None or not obj_grid.any():
        n = n_object + n_background
        idx, fr = background_tokens(None, grid, frames, max_tokens=n, seed=seed, source=source)
        idx, fr = _top_up(idx, fr, _candidates(None, grid, source, frames, stride=4), n, rng)
        return idx, fr, np.full(len(idx), "grid")
    oi, of = select_query_tokens(obj_grid, grid, frames, max_tokens=n_object, seed=seed, source=source)
    oi, of = _top_up(oi, of, _candidates(obj_grid, grid, source, frames), n_object, rng)
    bi, bf = background_tokens(obj_grid, grid, frames, max_tokens=n_background, seed=seed, source=source)
    bi, bf = _top_up(bi, bf, _candidates(~obj_grid, grid, source, frames, stride=4), n_background, rng)
    kinds = np.array(["object"] * len(oi) + ["background"] * len(bi))
    return np.concatenate([oi, bi]), np.concatenate([of, bf]), kinds


def _candidates(where: np.ndarray | None, grid: TokenGrid, source: bool, frames: list[int] | None = None,
                stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Every token on a ``stride`` grid where ``where`` is true (everywhere if None), in ``frames``
    (all if None): (idx, frame)."""
    idx, fr = [], []
    for k in range(grid.f) if frames is None else frames:
        for i in range(stride // 2, grid.h, stride) if stride > 1 else range(grid.h):
            for j in range(stride // 2, grid.w, stride) if stride > 1 else range(grid.w):
                if where is None or where[k, i, j]:
                    idx.append(grid.token(k, i, j, source))
                    fr.append(k)
    return np.array(idx, dtype=np.int64), np.array(fr, dtype=np.int64)


def _top_up(idx: np.ndarray, frame: np.ndarray, candidates: tuple[np.ndarray, np.ndarray], wanted: int,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Fill a pick up to ``wanted`` from the candidates it did not take, sorted by token index.

    The per-frame quota of :func:`_spread_over_frames` rounds down (48 tokens over 21 frames is 2 each,
    42 in all), so a map run would otherwise get fewer tokens than it asked for.
    """
    short = wanted - len(idx)
    cand_idx, cand_frame = candidates
    spare = ~np.isin(cand_idx, idx)
    if short <= 0 or not spare.any():
        return idx, frame
    extra = rng.choice(np.flatnonzero(spare), min(short, int(spare.sum())), replace=False)
    idx = np.concatenate([idx, cand_idx[extra]])
    frame = np.concatenate([frame, cand_frame[extra]])
    order = np.argsort(idx)
    return idx[order], frame[order]


def _spread_over_frames(per_frame: list[tuple[int, np.ndarray]], max_tokens: int,
                        seed: int) -> tuple[np.ndarray, np.ndarray]:
    """At most ``max_tokens`` of the candidates, an equal quota per frame, sorted by token index."""
    if not per_frame:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    quota = max(1, max_tokens // len(per_frame))
    idx, fr = [], []
    for k, toks in per_frame:
        take = toks if len(toks) <= quota else rng.choice(toks, quota, replace=False)
        idx.extend(take.tolist())
        fr.extend([k] * len(take))
    order = np.argsort(idx)
    idx, fr = np.array(idx)[order], np.array(fr)[order]
    if len(idx) > max_tokens:
        keep = np.sort(rng.choice(len(idx), max_tokens, replace=False))
        idx, fr = idx[keep], fr[keep]
    return idx.astype(np.int64), fr.astype(np.int64)


def grid_query_tokens(grid: TokenGrid, frames: list[int] | None = None,
                      stride: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Fallback queries when no reference mask is available: a sparse grid."""
    frames = list(range(grid.f)) if frames is None else list(frames)
    idx, fr = [], []
    for k in frames:
        for i in range(stride // 2, grid.h, stride):
            for j in range(stride // 2, grid.w, stride):
                idx.append(grid.token(k, i, j))
                fr.append(k)
    return np.array(idx, dtype=np.int64), np.array(fr, dtype=np.int64)


def source_object_key_mask(src_grid: np.ndarray, grid: TokenGrid) -> np.ndarray:
    """(F, h, w) source object mask -> bool over the full token sequence."""
    full = np.zeros(grid.seq_len, dtype=bool)
    full[grid.f * grid.per_frame:] = src_grid.reshape(-1)
    return full


def knockout_keys(src_grid: np.ndarray, grid: TokenGrid, kind: str = "input_object", seed: int = 0) -> np.ndarray:
    """Input-video key tokens for ``mask_object_attention``, from the input mask only (AGENTS.md rule 12).

    ``input_object``: every token of the input's object, in every frame that shows it. ``random_input``: the
    control - in each input frame, as many tokens as the object has there, drawn from that frame's other tokens.
    """
    obj = np.asarray(src_grid, dtype=bool).reshape(grid.f, grid.per_frame)
    offset = grid.f * grid.per_frame
    rng = np.random.default_rng(seed)
    parts = []
    for t in range(grid.f):
        where = np.flatnonzero(obj[t])
        if kind == "random_input":
            where = np.sort(rng.choice(np.flatnonzero(~obj[t]), size=len(where), replace=False))
        elif kind != "input_object":
            raise ValueError(f"knockout keys must be input_object or random_input, got {kind!r}")
        parts.append(offset + t * grid.per_frame + where)
    out = np.concatenate(parts).astype(np.int64)
    if out.size == 0:
        raise ValueError("the input mask has no object tokens: nothing to knock out")
    return out


# ----------------------------------------------------------------- token groups
GROUP_KINDS = ("object", "near", "background")
VIDEOS = ("generated", "input")


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """(F, h, w) bool -> the mask grown by ``radius`` tokens within each frame (a square neighbourhood)."""
    if radius <= 0:
        return mask.copy()
    F, h, w = mask.shape
    padded = np.pad(mask, ((0, 0), (radius, radius), (radius, radius)))
    out = np.zeros_like(mask)
    for di in range(2 * radius + 1):
        for dj in range(2 * radius + 1):
            out |= padded[:, di:di + h, dj:dj + w]
    return out


def token_groups(gen_object: np.ndarray | None, input_object: np.ndarray | None, grid: TokenGrid,
                 near_radius: int = 2) -> np.ndarray:
    """The group of every token in the sequence (generated video first, then input), as one id:
    ``video * F * 3 + frame * 3 + kind``, kind 0 ``object``, 1 ``near`` (within ``near_radius`` tokens of
    the object, not on it), 2 ``background``. A missing mask makes that video's tokens background."""
    F = grid.f
    out = np.empty(grid.seq_len, dtype=np.int16)
    for video, obj in enumerate((gen_object, input_object)):
        obj = np.zeros((F, grid.h, grid.w), dtype=bool) if obj is None else obj.astype(bool)
        kind = np.full(obj.shape, 2, dtype=np.int16)
        kind[dilate(obj, near_radius) & ~obj] = 1
        kind[obj] = 0
        ids = video * F * 3 + np.arange(F, dtype=np.int16)[:, None, None] * 3 + kind
        out[video * F * grid.per_frame:(video + 1) * F * grid.per_frame] = ids.reshape(-1)
    return out


def steer_token_sets(src_grid: np.ndarray, grid: TokenGrid, hidden_latent: list[int],
                     near_radius: int = 2) -> dict[str, np.ndarray]:
    """Token sets for ``steer_direction`` (:mod:`vmem.models.steering`), from the input view only (AGENTS.md
    rule 12): the hidden latent frames (input-view visibility) and the input mask. Never the reference mask.

    * ``edit``: every generated-video token of the hidden latent frames - what the steering changes;
    * ``object``: the input video's object tokens;
    * ``near``: the input's near ring (the mask grown by ``near_radius`` tokens, minus the mask), in the input
      frames that show the object;
    * ``background``: the input's other tokens in those frames;
    * ``input``: every input-video token, whose spread along the direction bounds an amplification.

    ``object``, ``near`` and ``background`` are the groups :func:`token_groups` gives the input video, so the
    directions are the ones ``vmem.analysis.object_direction`` measured (object or near minus background,
    token-weighted over the input frames that show the object).
    """
    if not hidden_latent:
        raise ValueError("steer_direction needs hidden_frames: there is nothing to steer")
    obj = np.asarray(src_grid, dtype=bool)
    showing = np.flatnonzero(obj.reshape(grid.f, -1).any(1))
    if showing.size == 0:
        raise ValueError("the input mask has no object tokens: there is no direction to steer along")
    offset = grid.f * grid.per_frame
    kinds = token_groups(None, obj, grid, near_radius=near_radius)[offset:] % 3      # 0 object, 1 near, 2 bg
    frames = np.repeat(np.arange(grid.f), grid.per_frame)
    in_view = np.isin(frames, showing)

    def pick(kind: int) -> np.ndarray:
        return (offset + np.flatnonzero(in_view & (kinds == kind))).astype(np.int64)

    edit = np.concatenate([np.arange(k * grid.per_frame, (k + 1) * grid.per_frame) for k in hidden_latent])
    out = {"edit": edit.astype(np.int64), "object": pick(0), "near": pick(1), "background": pick(2),
           "input": np.arange(offset, 2 * offset, dtype=np.int64)}
    for name in ("near", "background"):
        if out[name].size == 0:
            raise ValueError(f"the input has no {name} tokens next to the object: cannot build the directions")
    return out


def group_labels(num_frames: int) -> list[str]:
    """``video/fNN/kind`` for every group id of :func:`token_groups`, in id order."""
    return [f"{video}/f{frame:02d}/{kind}" for video in VIDEOS for frame in range(num_frames)
            for kind in GROUP_KINDS]


def sample_group_queries(groups: np.ndarray, max_per_group: int, seed: int = 0) -> np.ndarray:
    """Query tokens for group-level attention: all of a group's tokens up to ``max_per_group``, a seeded
    random subset beyond that (a big background group needs no more to have a stable mean). Sorted."""
    rng = np.random.default_rng(seed)
    picks = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        if len(members) > max_per_group:
            members = rng.choice(members, max_per_group, replace=False)
        picks.append(members)
    return np.sort(np.concatenate(picks)).astype(np.int64)
