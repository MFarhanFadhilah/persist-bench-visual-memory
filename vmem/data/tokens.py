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
                        max_tokens: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Target-side query tokens at the object's reference location.

    Returns (token_idx, latent_frame) arrays, sorted by token index. Tokens
    are spread evenly over frames before subsampling so long hidden windows
    do not dominate.
    """
    frames = list(range(grid.f)) if frames is None else list(frames)
    per_frame = []
    for k in frames:
        ii, jj = np.nonzero(ref_grid[k])
        if len(ii):
            per_frame.append((k, np.array([grid.token(k, i, j) for i, j in zip(ii, jj)])))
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
