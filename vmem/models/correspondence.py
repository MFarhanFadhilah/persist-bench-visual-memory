"""Where generated tokens look in the input video, block by block (E3O, prereg/E3O.md); and per-token states.

``hooks.correspondence`` logs, for the generated tokens of chosen latent frames, each head's attention restricted to
the input video's tokens of the SAME latent frame (the same moment seen by the input camera): the mass on them, and the
attention-weighted mean position (column x, row y, in tokens) among them. A camera shift should move that position
by an amount set by each point's depth; a block that uses depth moves near points more than far ones.

``hooks.token_states`` saves the residual stream (each block's output) of the INPUT video's tokens of chosen latent
frames at one denoising step, so a probe can ask from which block depth can be read out.

Both only observe (logging, AGENTS.md rule 12 is not engaged); both run in one CFG branch (default cond).

Sequence layout (vmem.data.tokens): the generated video's F x (H x W) tokens first, then the input video's.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

CORRESPONDENCE_KEYS = {"steps", "blocks", "frames", "branch"}
STATES_KEYS = {"step", "blocks", "frames", "branch"}


def _frames(spec, num_frames: int) -> list[int]:
    frames = [int(f) for f in spec]
    if not frames or any(not 0 <= f < num_frames for f in frames) or len(set(frames)) != len(frames):
        raise ValueError(f"frames must be distinct latent frames in 0..{num_frames - 1}, got {spec!r}")
    return frames


def correspondence_settings(cfg: Mapping, num_frames: int) -> dict:
    if set(cfg) - CORRESPONDENCE_KEYS:
        raise ValueError(f"hooks.correspondence takes {sorted(CORRESPONDENCE_KEYS)}, got {sorted(cfg)}")
    if "frames" not in cfg or "steps" not in cfg:
        raise ValueError("hooks.correspondence needs frames and steps")
    branch = cfg.get("branch", "cond")
    if branch not in ("cond", "uncond"):
        raise ValueError(f"hooks.correspondence.branch must be cond or uncond, got {branch!r}")
    return {"steps": cfg["steps"], "blocks": cfg.get("blocks", "all"), "frames": _frames(cfg["frames"], num_frames),
            "branch": branch}


def states_settings(cfg: Mapping, num_frames: int) -> dict:
    if set(cfg) - STATES_KEYS:
        raise ValueError(f"hooks.token_states takes {sorted(STATES_KEYS)}, got {sorted(cfg)}")
    if "frames" not in cfg or "step" not in cfg:
        raise ValueError("hooks.token_states needs frames and step")
    if isinstance(cfg["step"], bool) or not isinstance(cfg["step"], int) or cfg["step"] < 0:
        raise ValueError(f"hooks.token_states.step must be one step number, got {cfg['step']!r}")
    branch = cfg.get("branch", "cond")
    if branch not in ("cond", "uncond"):
        raise ValueError(f"hooks.token_states.branch must be cond or uncond, got {branch!r}")
    return {"step": int(cfg["step"]), "blocks": cfg.get("blocks", "all"),
            "frames": _frames(cfg["frames"], num_frames), "branch": branch}


def token_index(frames: list[int], per_frame: int, num_frames: int, video: str) -> np.ndarray:
    """Sequence indices of the tokens of ``frames`` in the generated (first) or the input (second) video."""
    base = 0 if video == "generated" else num_frames * per_frame
    return np.concatenate([base + f * per_frame + np.arange(per_frame) for f in frames])


def key_columns(frames: list[int], num_frames: int, height: int, width: int):
    """(S, 3 x len(frames)) per-key columns, three per frame f: the indicator of the input video's tokens of frame
    f, and the indicator times their column x and their row y (token units)."""
    import torch

    per = height * width
    S = 2 * num_frames * per
    cols = torch.zeros(S, 3 * len(frames))
    ys, xs = np.divmod(np.arange(per), width)
    for i, f in enumerate(frames):
        idx = torch.as_tensor(num_frames * per + f * per + np.arange(per))
        cols[idx, 3 * i] = 1.0
        cols[idx, 3 * i + 1] = torch.as_tensor(xs, dtype=torch.float32)
        cols[idx, 3 * i + 2] = torch.as_tensor(ys, dtype=torch.float32)
    return cols


def frame_correspondence(module, x, freqs, *, rope_apply, frames: list[int], num_frames: int, height: int,
                         width: int) -> np.ndarray:
    """(heads, len(frames) x H x W, 3) float32 for the generated tokens of ``frames``, in that order: each head's
    softmax mass on the input tokens of the query's own latent frame, and the attention-weighted mean column x and
    row y among them (renormalised to that mass). Exact softmax over every key; no queries x keys matrix is held
    (vmem.models.attention_groups.key_attention, per head)."""
    import torch

    from vmem.models.attention_groups import key_attention

    per = height * width
    cols = key_columns(frames, num_frames, height, width).to(x.device)
    with torch.no_grad():
        out = key_attention(module, x, freqs, columns=cols, rope_apply=rope_apply, per_head=True)  # (h, S, 3 n)
    res = []
    for i, f in enumerate(frames):
        q = slice(f * per, (f + 1) * per)                               # the generated tokens of frame f
        m = out[:, q, 3 * i]
        safe = m.clamp_min(1e-12)
        res.append(np.stack([m.cpu().numpy(), (out[:, q, 3 * i + 1] / safe).cpu().numpy(),
                             (out[:, q, 3 * i + 2] / safe).cpu().numpy()], -1))
    return np.concatenate(res, 1).astype(np.float32)
