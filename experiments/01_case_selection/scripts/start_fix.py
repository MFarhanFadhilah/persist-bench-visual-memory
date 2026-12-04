"""hans_e1 S1: make ReCamMaster start at the requested first view, by rotating what it is given (training-free).

ReCamMaster copies its source video's frame 0 (E2 diagnostic), but the requested camera starts turned 1-12 degrees
away from the input camera (start check: the shift is 0 in every archive case, only a rotation). A pure rotation
moves the image by a homography, H = K R K^-1, so no depth is needed: the input can be turned to the requested
start view exactly, apart from a thin border (filled by repeating the edge pixels).

Two variants, both using only the input video, its masks and cameras, and the requested camera (AGENTS.md rule 12):
  frame0   warp only the source's frame 0 (and its mask) to the requested start view; cameras unchanged.
  rotate   warp EVERY source frame (and mask) by the same rotation, and rotate the input cameras to match
           (c2w_i @ R), so the requested path, seen from the new input start, begins with no turn at all - the way
           ReCamMaster's training paths begin.
Writes a complete case folder per variant (the reference files are copied unchanged, for evaluation only).

    python experiments/01_case_selection/scripts/start_fix.py --case-dir <data>/static/<uid> --out <data>/s1/<variant>/<uid> \
        --variant rotate
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

VARIANTS = ("frame0", "rotate")
COPIED = ("reference.mp4", "reference_mask.npz", "target_c2w.npy", "visibility_dict.npy")


def start_rotation(input_c2w: np.ndarray, target_c2w: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Rotation of the requested first camera in the input's first camera's axes, its angle (deg), and the shift."""
    rel = np.linalg.inv(input_c2w[0]) @ target_c2w[0]
    angle = math.degrees(math.acos(float(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1))))
    return rel[:3, :3], angle, float(np.linalg.norm(rel[:3, 3]))


def homography(k: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Maps a pixel of the ROTATED camera (new axes = r in the old camera's axes) to the old camera's pixel."""
    return k @ r @ np.linalg.inv(k)


def warp(img: np.ndarray, h: np.ndarray, nearest: bool = False) -> np.ndarray:
    import cv2

    flags = (cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
    return cv2.warpPerspective(img, h, (img.shape[1], img.shape[0]), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def border_share(shape: tuple[int, int], h: np.ndarray) -> float:
    """Share of the new image that falls outside the old one (filled by repeating edges)."""
    import cv2

    ones = np.ones(shape, np.uint8)
    inside = cv2.warpPerspective(ones, h, (shape[1], shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(1 - inside.mean())


def _read_video(path: Path) -> tuple[np.ndarray, float]:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    fps = float(r.get_meta_data().get("fps", 16))
    frames = np.stack([np.asarray(f)[..., :3] for f in r])
    r.close()
    return frames, fps


def fix_case(case_dir: Path, out: Path, variant: str) -> dict:
    from vmem.data.prepare import write_video

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    case_dir, out = Path(case_dir), Path(out)
    info = json.loads((case_dir / "case.json").read_text())
    k = np.asarray(info["intrinsic"], dtype=np.float64)
    inp, tgt = np.load(case_dir / "input_c2w.npy"), np.load(case_dir / "target_c2w.npy")
    r, angle, shift = start_rotation(inp, tgt)
    frames, fps = _read_video(case_dir / "source.mp4")
    h_px, w_px = frames.shape[1:3]
    if not (0.4 * w_px < k[0, 2] < 0.6 * w_px and 0.4 * h_px < k[1, 2] < 0.6 * h_px):
        raise ValueError(f"{case_dir.name}: intrinsic principal point {k[:2, 2]} does not fit a {w_px}x{h_px} video")
    with np.load(case_dir / "source_mask.npz") as z:
        key = z.files[0]
        masks = z[key].astype(bool)
    if masks.shape[1:] != (h_px, w_px):
        raise ValueError(f"{case_dir.name}: masks {masks.shape[1:]} vs video {(h_px, w_px)}")
    hm = homography(k, r)
    which = range(len(frames)) if variant == "rotate" else [0]
    for i in which:
        frames[i] = warp(frames[i], hm)
        masks[i] = warp(masks[i].astype(np.uint8), hm, nearest=True).astype(bool)
    out.mkdir(parents=True, exist_ok=True)
    write_video(out / "source.mp4", frames, fps)
    np.savez_compressed(out / "source_mask.npz", **{key: masks})
    new_inp = inp.copy()
    if variant == "rotate":
        r4 = np.eye(4)
        r4[:3, :3] = r
        new_inp = inp @ r4                                   # each input camera turned about its own centre
    np.save(out / "input_c2w.npy", new_inp)
    for f in COPIED:
        if (case_dir / f).exists():
            shutil.copyfile(case_dir / f, out / f)
    record = {"variant": variant, "start_turn_deg": angle, "start_shift": shift,
              "border_share": border_share((h_px, w_px), hm), "from": str(case_dir)}
    (out / "case.json").write_text(json.dumps({**info, "start_fix": record}, indent=1, default=float))
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    a = ap.parse_args(argv)
    rec = fix_case(a.case_dir, a.out, a.variant)
    print(f"{a.case_dir.name} {a.variant}: start turn {rec['start_turn_deg']:.2f} deg, shift {rec['start_shift']:.3g},"
          f" border {rec['border_share']:.1%} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
