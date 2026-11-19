"""Steering along a direction in the residual stream (``hooks.ablation.mode: steer_direction``, E3D).

``vmem.analysis.object_direction`` found that the input object's direction, ``u = mean(input object) -
mean(input background)`` in the residual stream after a block, is still carried by the generated video in the
frames where the input no longer shows the object (``docs/object_direction/``). Carrying is not using; this mode
changes how much of that direction the hidden frames hold and lets the clip show what follows.

After each chosen block, at every call the ablation selection allows (``blocks``, ``steps``, ``branches``), for
every generated token ``x`` of the hidden latent frames::

    d = u / |u|                     # recomputed from this call's own input tokens
    s = (x - mean(input background)) . d
    x <- x + (s' - s) d,            s' = gain * s + add * mean_s(input object)

so only the component along ``d``, measured from the background, changes. ``gain: 0`` mutes it (the token
looks like background along ``d``), ``gain: 1`` with ``add: 0`` changes nothing, ``gain: 2`` doubles the
contrast. ``add`` injects a multiple of the input object's own mean contrast, for tokens that carry none.

**Clamp.** An amplification compounds: the next block reads the amplified stream and is amplified again, so
``gain: 2`` over 12 blocks could reach ``2**12`` and break the clip for a reason that has nothing to do with
memory. With ``clamp: [lo, hi]`` (percentiles), an amplified ``s'`` is bounded by the spread of *every input
token's* ``s`` at the same block and step - "at most as object-like as the input's most object-like tokens" -
and never pulled back past the token's own ``s``: ``s' <- clip(s', min(p_lo, s), max(p_hi, s))``. The clamp
applies only when ``gain > 1`` or ``add != 0``; a mute is exact.

**Directions.** ``object`` (the measured one); ``near`` (the input's near ring minus background, the same
construction for the ring around the object); ``random`` (a fixed unit direction per block, seeded). All three
are centred on the same background mean, so the controls differ from ``object`` only in ``d``.

**Rule 12.** Every token set comes from the input view (``vmem.data.tokens.steer_token_sets``): the hidden
frames from input-view visibility, the directions and the clamp from input tokens and the input mask.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DIRECTIONS = ("object", "near", "random")
# The keys steer_direction reads from hooks.ablation; other modes refuse them.
SETTING_KEYS = ("direction", "gain", "add", "clamp", "near_radius")
QUANTILE_CHUNK = 8192   # input tokens projected per chunk when the clamp needs their spread


@dataclass(frozen=True)
class SteerSettings:
    direction: str = "object"
    gain: float = 1.0
    add: float = 0.0
    clamp: tuple[float, float] | None = (1.0, 99.0)   # percentiles of the input tokens' s
    near_radius: int = 2
    seed: int = 0                                      # the random direction's

    @property
    def amplifies(self) -> bool:
        return self.gain > 1.0 or self.add != 0.0


def settings(ablation: dict) -> SteerSettings:
    """Validated settings from a ``hooks.ablation`` block whose mode is ``steer_direction``."""
    direction = ablation.get("direction", "object")
    if direction not in DIRECTIONS:
        raise ValueError(f"steer_direction: direction must be one of {DIRECTIONS}, got {direction!r}")
    gain, add = float(ablation.get("gain", 1.0)), float(ablation.get("add", 0.0))
    if gain < 0:
        raise ValueError(f"steer_direction: gain must be >= 0 (0 mutes, 1 leaves alone), got {gain}")
    if gain == 1.0 and add == 0.0:
        raise ValueError("steer_direction with gain 1 and add 0 changes nothing: that would silently be a baseline run")
    clamp = ablation.get("clamp", [1.0, 99.0])
    if clamp is not None:
        if not isinstance(clamp, (list, tuple)) or len(clamp) != 2:
            raise ValueError(f"steer_direction: clamp must be [low, high] percentiles or null, got {clamp!r}")
        clamp = (float(clamp[0]), float(clamp[1]))
        if not 0.0 <= clamp[0] < clamp[1] <= 100.0:
            raise ValueError(f"steer_direction: clamp percentiles must satisfy 0 <= low < high <= 100, got {clamp}")
    near_radius = int(ablation.get("near_radius", 2))
    if near_radius < 1:
        raise ValueError("steer_direction: near_radius must be >= 1 (the near ring would be empty)")
    return SteerSettings(direction=direction, gain=gain, add=add, clamp=clamp, near_radius=near_radius,
                         seed=int(ablation.get("seed", 0)))


def random_direction(width: int, seed: int, block: int) -> Any:
    """The ``random`` control's unit direction for ``block``: fixed across steps, branches and clips."""
    import torch

    generator = torch.Generator().manual_seed(int(seed) * 1000 + int(block))
    r = torch.randn(width, generator=generator, dtype=torch.float64)
    return (r / r.norm()).float()


def _project(rows: Any, centre: Any, d: Any, chunk: int = QUANTILE_CHUNK) -> Any:
    """``(rows - centre) . d`` in float32, a chunk at a time so a 32,760-token input is never copied whole."""
    import torch

    return torch.cat([(rows[i:i + chunk].float() - centre) @ d for i in range(0, rows.shape[0], chunk)])


def steer(x: Any, tokens: dict, s: SteerSettings, random_dir: Any = None) -> tuple[Any, list[dict]]:
    """Steer ``x`` (``[batch, tokens, width]``, a block's output) along the chosen direction.

    ``tokens``: index tensors on ``x``'s device for ``edit``, ``object``, ``near``, ``background`` and ``input``
    (:func:`vmem.data.tokens.steer_token_sets`). ``random_dir``: a unit vector, for ``direction: random``.
    Returns the new tensor (``x`` itself is not modified) and one record per batch element: mean ``s`` of the
    edited tokens before and after, the input object's mean ``s``, the share of edited tokens the clamp
    bounded, and ``|u|``. A batch element whose direction is degenerate (``|u| = 0``) is left alone.
    """
    import torch

    out = x.clone()
    records = []
    with torch.no_grad():
        for b in range(x.shape[0]):
            xb = x[b]
            bg = xb[tokens["background"]].float().mean(0)
            if s.direction == "random":
                if random_dir is None:
                    raise ValueError("direction 'random' needs random_dir")
                u = random_dir.to(device=x.device, dtype=torch.float32)
            else:
                u = xb[tokens[s.direction]].float().mean(0) - bg
            norm = float(u.norm())
            if norm == 0.0:
                records.append({"u_norm": 0.0})
                continue
            d = u / norm
            h = xb[tokens["edit"]].float()
            proj = (h - bg) @ d
            s_object = float(_project(xb[tokens["object"]], bg, d).mean())
            target = s.gain * proj + s.add * s_object
            clamped = 0.0
            if s.clamp is not None and s.amplifies:
                spread = _project(xb[tokens["input"]], bg, d)
                q = torch.tensor([s.clamp[0] / 100.0, s.clamp[1] / 100.0], device=spread.device)
                lo, hi = torch.quantile(spread, q)
                bounded = torch.maximum(torch.minimum(target, torch.maximum(hi, proj)), torch.minimum(lo, proj))
                clamped = float((bounded != target).float().mean())
                target = bounded
            out[b, tokens["edit"]] = (h + (target - proj)[:, None] * d).to(x.dtype)
            records.append({"s_before": float(proj.mean()), "s_after": float(target.mean()),
                            "s_object": s_object, "clamped": clamped, "u_norm": norm})
    return out, records
