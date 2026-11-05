"""Ablation sweeps as conditions, and the disk pre-flight that has to pass before one starts.

``docs/ablation_plan.md`` sweeps **one block per run** over all 30 blocks, because the question is
which block's self-attention carries the memory. The team's first screen (``prereg/E1.md``) sweeps
**groups of three**, which is the same thing at a coarser resolution and a third of the cost. Both
are expressed here as generated conditions, so ``vmem.experiments.run`` expands either from one
``sweep:`` block::

    sweep:
      type: blocks            # or block_groups
      num_blocks: 30
      group_size: 1           # block_groups only
      prefix: ablate
      variant: 5c5d5e         # the plan's name; fills ablation.mode
      ablation: {steps: all, branches: [cond, uncond]}

A variant is the plan's name for a rung of the sub-block ladder (section 3); ``variant`` and an
explicit ``ablation.mode`` are the same setting written two ways, so giving both and disagreeing is
an error rather than a silent preference.

**Why a disk pre-flight.** A sweep that fills a disk half way has already spent the GPU hours it
took to get there. :func:`disk_shortfalls` projects what the sweep will write to each filesystem
and says at which run it would fill up. On a pod the clips go to the volume and PersistBench's
scoring directories to the container disk; on a laptop both are one filesystem, so the roots are
grouped by device and a shared filesystem is checked once against the total.
"""
from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

from vmem.models.ablation import PLAN_VARIANTS, warn_if_cautioned
from vmem.models.seams import NUM_BLOCKS

VARIANTS = tuple(PLAN_VARIANTS)
SWEEP_TYPES = ("blocks", "block_groups")

# Bytes per pixel of a saved PNG frame, measured over a real PersistBench run's input and
# prediction frames (1.16 B/px). Generated frames are usually smoother than filmed ones, so this
# errs high, which is what a disk pre-flight should do.
PNG_BYTES_PER_PIXEL = 1.16
# A clip's own output: the mp4 plus the bundled arrays. The mp4 is the rough half.
MP4_BYTES_PER_CLIP = 8 * 1024**2


def condition_name(prefix: str, blocks: list[int]) -> str:
    """``ablate_b07`` for one block, ``ablate_b00-02`` for a group: the name that reaches
    ``outputs/<experiment>/<condition>/`` and every results table."""
    if len(blocks) == 1:
        return f"{prefix}_b{blocks[0]:02d}"
    return f"{prefix}_b{blocks[0]:02d}-{blocks[-1]:02d}"


def resolve_mode(sweep: dict) -> str:
    """The ablation mode of a sweep, from ``variant`` and/or ``ablation.mode``."""
    ablation = dict(sweep.get("ablation") or {})
    variant = sweep.get("variant")
    mode = ablation.get("mode")
    if variant is not None:
        if variant not in PLAN_VARIANTS:
            raise ValueError(f"sweep.variant must be one of {VARIANTS}, got {variant!r}")
        from_variant = PLAN_VARIANTS[variant]
        if mode is not None and mode != from_variant:
            raise ValueError(
                f"sweep.variant {variant!r} means mode {from_variant!r}, but sweep.ablation.mode is "
                f"{mode!r}; give one or the other"
            )
        return from_variant
    from vmem.models.ablation import PRIMARY_MODE, check_mode

    return check_mode(mode or PRIMARY_MODE)


def block_sets(sweep: dict) -> list[list[int]]:
    """The block sets one sweep covers, in order."""
    kind = sweep.get("type")
    if kind not in SWEEP_TYPES:
        raise ValueError(f"unknown sweep type {kind!r}; known: {SWEEP_TYPES}")
    total = int(sweep.get("num_blocks", NUM_BLOCKS))
    size = 1 if kind == "blocks" else int(sweep["group_size"])
    if size < 1:
        raise ValueError(f"sweep.group_size must be >= 1, got {size}")
    only = sweep.get("blocks")
    if only is not None:
        from vmem.models.patching import parse_layers

        indices = parse_layers(only, total)
        return [indices[i:i + size] for i in range(0, len(indices), size)]
    return [list(range(start, min(start + size, total))) for start in range(0, total, size)]


def sweep_conditions(sweep: dict) -> list[dict]:
    """``[{name, override}]`` for ``vmem.experiments.run.expand_conditions``.

    One warning for the whole sweep, before 30 runs are queued, rather than one per run.
    """
    mode = resolve_mode(sweep)
    sets = block_sets(sweep)
    prefix = sweep.get("prefix", "ablate")
    label = f"the {prefix!r} sweep ({len(sets)} condition{'s' if len(sets) != 1 else ''})"
    warn_if_cautioned(mode, label, stacklevel=3)
    base = {k: v for k, v in (sweep.get("ablation") or {}).items() if k != "mode"}
    return [
        {"name": condition_name(prefix, blocks),
         "override": {"hooks": {"ablation": {**base, "mode": mode, "blocks": blocks}}}}
        for blocks in sets
    ]


# ----------------------------------------------------------------- disk pre-flight
def projected_output_bytes(clips: int, tweedie_steps: int, *, latent_frames: int = 21,
                           height: int = 480, width: int = 832, score: bool = False,
                           attention_map_bytes: Sequence[int] = ()) -> dict[str, int]:
    """Bytes the sweep writes, per destination, because on a pod those are different filesystems.

    * ``clips``: ``video.mp4`` plus ``logs.npz`` per generated clip, under ``paths.persist_root`` -
      the **volume** on RunPod, so they outlive the pod. ``logs.npz`` is dominated by the Tweedie
      latents, which are exact: ``16 x F x H/8 x W/8`` float16 per kept step. Attention maps
      (``attention_map_bytes``, one entry per clip, :func:`vmem.models.attention_maps.projected_bytes`)
      are separate files in the same folder.
    * ``staging``: the largest clip's attention maps on the **container disk** (``paths.stage_root``),
      where a clip is written before it is copied to the volume. Zero without maps: the rest is small.
    * ``scoring``: the ``input/`` and ``prediction/`` frames ``persistbench infer`` stages, under
      ``paths.metrics_root`` - the **container disk**, because PersistBench's run directories need
      POSIX locks the network volume does not have. Only projected when ``score`` is set.
    """
    latents = tweedie_steps * 16 * latent_frames * (height // 8) * (width // 8) * 2
    frames = 2 * 81 * height * width * PNG_BYTES_PER_PIXEL
    maps = [int(b) for b in attention_map_bytes]
    return {
        "clips": int(clips * (MP4_BYTES_PER_CLIP + latents) + sum(maps)),
        "staging": max(maps, default=0),
        "scoring": int(clips * frames) if score else 0,
    }


def measurable_ancestor(root: str | Path) -> Path | None:
    """The nearest existing directory at or above ``root``, or None if none can be read.

    The output directory usually does not exist yet, and a pre-flight must not create it: this runs
    under ``--dry-run``, where nothing may be written, and on a laptop ``paths.persist_root`` is
    ``/workspace``, which is not ours to make. The nearest existing ancestor is on the same
    filesystem the data would land on, so it is what gets measured.
    """
    root = Path(root)
    for candidate in [root, *root.parents]:
        try:
            if candidate.is_dir():
                shutil.disk_usage(candidate)
                return candidate
        except OSError:  # unreadable (e.g. someone else's /workspace); try further up
            continue
    return None


def disk_shortfalls(roots: dict[str, str | Path], runs: int, projected: dict[str, int]) -> list[dict]:
    """One entry per filesystem that will not hold its share; empty when the sweep fits.

    ``roots`` maps each key of ``projected`` to where that data goes. Keys projected at 0 bytes are
    ignored, so a sweep that is not going to be scored is not asked to make room for scoring. A root
    whose filesystem cannot be read at all is skipped: refusing to run because a volume is not
    mounted yet would be a worse failure than the one it is guarding against.
    """
    by_device: dict[int, dict] = {}
    for kind, root in roots.items():
        if not projected.get(kind):
            continue
        measured = measurable_ancestor(root)
        if measured is None:
            continue
        entry = by_device.setdefault(
            measured.stat().st_dev,
            {"kinds": [], "where": str(measured), "needed": 0,
             "free": shutil.disk_usage(measured).free},
        )
        entry["kinds"].append(kind)
        entry["needed"] += projected[kind]
    short = []
    for entry in by_device.values():
        if entry["needed"] <= entry["free"]:
            continue
        per_run = entry["needed"] / max(runs, 1)
        short.append({
            "what": " + ".join(entry["kinds"]),
            "where": entry["where"],
            "needed_gib": round(entry["needed"] / 1024**3, 1),
            "free_gib": round(entry["free"] / 1024**3, 1),
            "per_run_gib": round(per_run / 1024**3, 2),
            "fills_at_run": int(entry["free"] / per_run) + 1 if per_run else runs,
            "runs": runs,
        })
    return short
