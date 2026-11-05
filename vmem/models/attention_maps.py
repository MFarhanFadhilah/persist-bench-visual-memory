"""Full 3D attention maps between the input video and the video being denoised, for single tokens.

ReCamMaster's self-attention runs over both videos at once: the denoised (target) frames first, then
the input (source) frames (:mod:`vmem.data.tokens`), 2 x 21 x 30 x 52 = 65,520 tokens. Of that
matrix this keeps the two blocks between the videos, but only for chosen query tokens, because one
block of one head at one step is already 32,760 x 32,760 values:

* ``generated_to_input``: queries in the video being denoised, keys in the input video. Where the
  generated frames read from the input; where a memory of the object would show.
* ``input_to_generated``: queries in the input video, keys in the video being denoised.

Each query token keeps its whole row over the *other* video, as a (21, 30, 52) map, per head (or
head-averaged), at every logged step and block. The softmax is over all 65,520 keys, exactly as the
model computes it, so a map's total is the share of that token's attention that crosses to the other
video.

Values are stored as ``probability x keys in the other video`` (32,760), in float16: 1.0 is a uniform
share. The raw probabilities, around 1/65,520, sit in float16's subnormal range and would lose most of
their precision; scaled, they keep about three significant digits.

Files, written straight into the clip's folder as the steps run, so a 150 GB clip never sits in RAM:

* ``attn_map_<direction>.npy``: float16 ``(steps, blocks, tokens, heads, 21, 30, 52)``, a plain
  ``.npy`` that ``np.load(..., mmap_mode="r")`` opens without reading it;
* the index (token indices, their frame and kind, steps, blocks, which (step, block) cells were
  written, the scale) goes into the clip's ``logs.npz`` as ``attn_map_*`` arrays.

The settings and the size arithmetic here import nothing heavy, so the disk pre-flight can use them
before a model is loaded.
"""
from __future__ import annotations

import errno
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from vmem.models import seams
from vmem.models.specs import resolve_blocks, resolve_steps

DIRECTIONS = ("generated_to_input", "input_to_generated")
FLOAT16_MAX = 65504.0


def settings(cfg: Mapping | None) -> dict:
    """``hooks.attention_maps`` with every default filled in."""
    cfg = dict(cfg or {})
    tokens = dict(cfg.get("tokens") or {})
    out = {
        "blocks": cfg.get("blocks", "all"),
        "steps": cfg.get("steps", "all"),
        "branch": cfg.get("branch", "cond"),
        "heads": cfg.get("heads", "all"),
        "directions": list(cfg.get("directions") or DIRECTIONS),
        "tokens": {"object": int(tokens.get("object", 48)), "background": int(tokens.get("background", 16)),
                   "seed": int(tokens.get("seed", 0)), "frames": tokens.get("frames", "all")},
        "key_chunk": int(cfg.get("key_chunk", 8192)),
    }
    unknown = sorted(set(out["directions"]) - set(DIRECTIONS))
    if unknown:
        raise ValueError(f"attention_maps.directions: unknown {unknown}; choose from {list(DIRECTIONS)}")
    if out["heads"] not in ("all", "mean"):
        raise ValueError(f"attention_maps.heads must be 'all' or 'mean', got {out['heads']!r}")
    if out["branch"] not in ("cond", "uncond"):
        raise ValueError(f"attention_maps.branch must be 'cond' or 'uncond', got {out['branch']!r}")
    if out["tokens"]["object"] + out["tokens"]["background"] < 1:
        raise ValueError("attention_maps.tokens asks for no tokens; set object and/or background above 0")
    if out["tokens"]["frames"] not in ("all", "hidden"):
        raise ValueError(f"attention_maps.tokens.frames must be 'all' or 'hidden', got {out['tokens']['frames']!r}")
    return out


def file_name(direction: str) -> str:
    return f"attn_map_{direction}.npy"


def projected_bytes(cfg: Mapping | None, num_steps: int, *, latent_frames: int = 21, per_frame: int = 1560,
                    num_blocks: int = seams.NUM_BLOCKS, num_heads: int = seams.NUM_HEADS) -> int:
    """Bytes one clip's maps take, from the configured token counts (an upper bound: an object smaller
    than the number of object tokens asked for yields fewer)."""
    s = settings(cfg)
    steps = len(resolve_steps(s["steps"], num_steps))
    blocks = len(resolve_blocks(s["blocks"], num_blocks))
    heads = num_heads if s["heads"] == "all" else 1
    tokens = len(s["directions"]) * (s["tokens"]["object"] + s["tokens"]["background"])
    return steps * blocks * tokens * heads * latent_frames * per_frame * 2


def _reserve(path: Path) -> None:
    """Allocate the file's blocks now. ``open_memmap`` makes a sparse file, so without this a disk
    that fills mid-clip surfaces as SIGBUS on a page write - the process dies with no ``except`` or
    ``finally`` run and no manifest record - instead of this ``OSError``, before any GPU work."""
    if not hasattr(os, "posix_fallocate"):   # macOS: stays sparse; the pre-flight is the only guard
        return
    with open(path, "r+b") as fh:
        try:
            os.posix_fallocate(fh.fileno(), 0, os.fstat(fh.fileno()).st_size)
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                raise OSError(errno.ENOSPC, f"no room for {path.name} "
                                            f"({os.fstat(fh.fileno()).st_size / 1024**3:.1f} GiB)") from exc
            # a filesystem without fallocate: the file stays sparse, as on macOS


class ReservedFiles:
    """Arrays a clip writes as it runs, as ``.npy`` memmaps in its folder: space reserved when they are
    created, flushed by :meth:`_flush` when the clip finishes, deleted by :meth:`close` if it never
    did and by :meth:`discard` if it failed afterwards. ``paths`` and ``arrays`` share their keys."""

    def _open(self, specs: Mapping[str, tuple[Path, tuple, type]]) -> None:
        self.paths = {key: path for key, (path, _, _) in specs.items()}
        self.arrays = {}
        self.finished = False
        try:
            for key, (path, shape, dtype) in specs.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                self.arrays[key] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
                _reserve(path)
        except BaseException:
            self.discard()
            raise

    def _flush(self) -> None:
        for array in self.arrays.values():
            array.flush()
        self.arrays.clear()
        self.finished = True

    def close(self) -> None:
        """Delete the files of a clip that never finished: on the pod disk they can be tens of GB, and
        a failed clip's partial arrays would only fill the disk the next clip needs."""
        if not self.finished:
            self.discard()
        self.arrays.clear()

    def discard(self) -> None:
        """Delete the files, finished or not: for a clip that failed after export (writing
        ``meta.json``, copying to the volume), whose folder is not cleaned up for it."""
        self.arrays.clear()
        for path in self.paths.values():
            path.unlink(missing_ok=True)

    def nbytes(self) -> int:
        return int(sum(p.stat().st_size for p in self.paths.values() if p.exists()))


class MapWriter(ReservedFiles):
    """Owns the map files of one clip: creates them, fills one (step, block) cell per call, and
    either finishes them (index for ``logs.npz``) or deletes them if the clip never finished."""

    def __init__(self, out_dir: str | Path, steps: list[int], blocks: list[int],
                 tokens: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]], *, num_heads: int,
                 head_mode: str, num_frames: int, height: int, width: int):
        self.out_dir = Path(out_dir)
        self.steps, self.blocks = list(steps), list(blocks)
        self.tokens = dict(tokens)
        self.num_heads, self.head_mode = num_heads, head_mode
        self.num_frames, self.height, self.width = num_frames, height, width
        self.scale = float(num_frames * height * width)   # keys in the other video
        if self.scale > FLOAT16_MAX:
            raise ValueError(f"{int(self.scale)} keys per video: probability x keys would overflow float16")
        stored_heads = num_heads if head_mode == "all" else 1
        self.written = np.zeros((len(self.steps), len(self.blocks)), dtype=bool)
        self._open({d: (self.out_dir / file_name(d),
                        (len(self.steps), len(self.blocks), len(idx), stored_heads, num_frames, height, width),
                        np.float16)
                    for d, (idx, _, _) in self.tokens.items()})

    def query_index(self) -> np.ndarray:
        """Every query token, all directions concatenated in ``self.tokens`` order."""
        return np.concatenate([idx for idx, _, _ in self.tokens.values()])

    def write(self, step: int, block: int, probs) -> None:
        """``probs``: (heads, queries, all keys) softmax rows for :meth:`query_index`'s queries."""
        per_video = self.num_frames * self.height * self.width
        si, bi = self.steps.index(step), self.blocks.index(block)
        start = 0
        for direction, (idx, _, _) in self.tokens.items():
            rows = probs[:, start:start + len(idx)]
            start += len(idx)
            keys = rows[..., per_video:] if direction == "generated_to_input" else rows[..., :per_video]
            if self.head_mode == "mean":
                keys = keys.mean(0, keepdim=True)
            maps = (keys * self.scale).clamp(max=FLOAT16_MAX).transpose(0, 1)        # (queries, heads, keys)
            self.arrays[direction][si, bi] = maps.reshape(
                len(idx), -1, self.num_frames, self.height, self.width).half().cpu().numpy()
        self.written[si, bi] = True

    def finish(self) -> dict[str, np.ndarray]:
        """Flush the files; the index arrays, for ``logs.npz``.

        Refuses if nothing was written - e.g. ``branch: uncond`` with ``cfg_scale: 1``, where the
        unconditional pass never runs - rather than keep 150 GB of zeros as a finished clip.
        """
        if not self.written.any():
            raise ValueError("attention_maps wrote nothing: no selected step reached the selected blocks "
                             "in the selected CFG branch (branch 'uncond' with cfg_scale 1?)")
        self._flush()
        out = {"attn_map_steps": np.array(self.steps), "attn_map_blocks": np.array(self.blocks),
               "attn_map_written": self.written, "attn_map_scale": np.array(self.scale),
               "attn_map_heads": np.array(self.head_mode), "attn_map_directions": np.array(list(self.tokens))}
        for direction, (idx, frame, kind) in self.tokens.items():
            out[f"attn_map_{direction}_tokens"] = idx
            out[f"attn_map_{direction}_frames"] = frame
            out[f"attn_map_{direction}_kinds"] = kind
        return out

    def describe(self) -> dict:
        return {
            "directions": {d: {"tokens": int(len(idx)),
                               **{k: int((kind == k).sum()) for k in ("object", "background", "grid")},
                               "file": file_name(d)}
                           for d, (idx, _, kind) in self.tokens.items()},
            "steps": self.steps, "blocks": self.blocks, "heads": self.head_mode,
            "num_heads": self.num_heads, "scale": self.scale, "dtype": "float16",
            "bytes": self.nbytes(),
        }
