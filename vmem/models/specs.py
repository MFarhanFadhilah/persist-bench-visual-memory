"""Which denoising steps and DiT blocks a ``hooks:`` entry selects.

Pure Python, so the dry-run pre-flight can size what a hook will write without importing torch.
:mod:`vmem.models.hooks` re-exports both.
"""
from __future__ import annotations

import math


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
