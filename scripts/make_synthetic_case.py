#!/usr/bin/env python3
"""Write the case media ``configs/rehearse.yaml`` expects, so the sweep runs with no downloads.

    python scripts/make_synthetic_case.py --out /tmp/vmem-rehearsal

Produces, under ``<out>/data/synthetic/rehearsal_case_0000/``:

* ``source.mp4``   - 81 frames at 480x832 with a bright square that drifts out of frame, so there
                     is something an ablation can visibly damage;
* ``target_c2w.npy`` - a (21, 12) relative camera embedding, the shape ``vmem.data.inputs.load_camera``
                     takes as already-relative, so no ReCamMaster checkout is needed;
* ``source_mask.npz`` / ``reference_mask.npz`` - the square's mask, so token selection and masked
                     ablation have something to select.

This is **not** a PersistBench case and it is not data. It exists so that every part of a run can be
exercised on a laptop; nothing measured on it means anything about ReCamMaster. ``hidden_frames``
below is simply the second half of the clip.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

UID = "rehearsal_case_0000"
SUBSET = "synthetic"
FRAMES, HEIGHT, WIDTH = 81, 480, 832
LATENT_FRAMES = (FRAMES - 1) // 4 + 1
HIDDEN_FROM = 41  # the square has left the frame by here; "41-80" in the case table
SQUARE = 96


def square_boxes() -> list[tuple[int, int]]:
    """Top-left corner of the square in each frame: it drifts right and off the edge."""
    out = []
    for t in range(FRAMES):
        x = int(80 + t * (WIDTH - 80) / (FRAMES * 0.55))
        out.append((HEIGHT // 2 - SQUARE // 2, x))
    return out


def frames_and_masks() -> tuple[np.ndarray, np.ndarray]:
    video = np.zeros((FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    mask = np.zeros((FRAMES, HEIGHT, WIDTH), dtype=bool)
    # A gradient background, so the frames are not degenerate for PSNR/SSIM.
    background = np.linspace(20, 90, WIDTH, dtype=np.uint8)[None, :, None]
    video[:] = background
    for t, (top, left) in enumerate(square_boxes()):
        right = min(left + SQUARE, WIDTH)
        if left >= WIDTH:
            continue
        video[t, top:top + SQUARE, left:right] = (240, 180, 60)
        mask[t, top:top + SQUARE, left:right] = True
    return video, mask


def write_video(path: Path, video: np.ndarray, fps: int = 30) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=fps, macro_block_size=1)
    try:
        for frame in video:
            writer.append_data(frame)
    finally:
        writer.close()


def write_camera(path: Path) -> None:
    """A (21, 12) already-relative embedding: a slow pan, identity at frame 0."""
    poses = np.zeros((LATENT_FRAMES, 3, 4), dtype=np.float32)
    for k in range(LATENT_FRAMES):
        angle = np.deg2rad(75.0 * k / (LATENT_FRAMES - 1))
        c, s = np.cos(angle), np.sin(angle)
        poses[k, :3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
        poses[k, :3, 3] = [0.01 * k, 0.0, 0.0]
    np.save(path, poses.reshape(LATENT_FRAMES, 12))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/vmem-rehearsal",
                    help="paths.persist_root of configs/rehearse.yaml (media go under <out>/data)")
    args = ap.parse_args(argv)

    case = Path(args.out) / "data" / SUBSET / UID
    case.mkdir(parents=True, exist_ok=True)
    video, mask = frames_and_masks()
    write_video(case / "source.mp4", video)
    write_camera(case / "target_c2w.npy")
    np.savez_compressed(case / "source_mask.npz", mask=mask)
    np.savez_compressed(case / "reference_mask.npz", mask=mask)
    print(f"wrote {case}")
    print("now: python -m vmem.experiments.run --config configs/rehearse.yaml --yes"
          + (f" --set paths.persist_root={args.out} paths.data_root={args.out}/data"
             if args.out != "/tmp/vmem-rehearsal" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
