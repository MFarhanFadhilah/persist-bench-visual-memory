"""Check 1 (CPU): does a generated clip follow the target camera? Put it next to the reference view.

    python side_by_side.py --generated <video.mp4> --reference ~/pb_prepared/static/<uid>/reference.mp4 \
        --hidden 60-80 --out ~/camera_look/<uid>

Writes <out>_side_by_side.mp4 (generated | reference, frame number burned in, hidden frames marked)
and <out>_sheet.png (frames 0, 20, 40, 60, 70, 80 in two rows). The reference is resized to cover
the generated size and centre-cropped, the way ReCamMaster's script prepares its input, so both
panels show the same field of view. Read-only on its inputs.

What to look at, per case (the E0 camera check): does the generated view start where the reference
starts, turn the same way, and end looking at the same place? Is the tracked object there in the
reference over the hidden frames, and in the generated clip?
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read(path: Path) -> np.ndarray:
    import imageio.v2 as imageio
    r = imageio.get_reader(str(path))
    try:
        return np.stack([np.asarray(f)[..., :3] for f in r])
    finally:
        r.close()


def cover_crop(frames: np.ndarray, h: int, w: int) -> np.ndarray:
    from PIL import Image
    fh, fw = frames.shape[1:3]
    s = max(h / fh, w / fw)
    nh, nw = round(fh * s), round(fw * s)
    top, left = (nh - h) // 2, (nw - w) // 2
    out = [np.asarray(Image.fromarray(f).resize((nw, nh), Image.BICUBIC))[top:top + h, left:left + w] for f in frames]
    return np.stack(out)


def label(frame: np.ndarray, text: str, hidden: bool) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(frame.copy())
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 230, 22], fill=(200, 30, 30) if hidden else (0, 0, 0))
    d.text((6, 5), text, fill=(255, 255, 255))
    return np.asarray(im)


def parse_range(s: str | None) -> set[int]:
    out = set()
    for part in (s or "").split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--hidden", help="hidden_frames from data/cases/dev.csv, e.g. 60-80")
    ap.add_argument("--out", required=True, type=Path, help="output path prefix")
    ap.add_argument("--fps", type=float, default=10.0, help="slow playback so the turn is easy to follow")
    a = ap.parse_args()
    import imageio.v2 as imageio

    gen, ref = read(a.generated), read(a.reference)
    n = min(len(gen), len(ref))
    if len(gen) != len(ref):
        print(f"NOTE: generated has {len(gen)} frames, reference {len(ref)}; using the first {n}")
    ref = cover_crop(ref[:n], *gen.shape[1:3])
    hidden = parse_range(a.hidden)
    both = [np.concatenate([label(gen[i], f"generated  frame {i}" + ("  HIDDEN" if i in hidden else ""), i in hidden),
                            label(ref[i], f"reference  frame {i}", i in hidden)], axis=1) for i in range(n)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(a.out) + "_side_by_side.mp4", fps=a.fps, macro_block_size=1)
    for f in both:
        w.append_data(f)
    w.close()
    picks = [i for i in (0, 20, 40, 60, 70, 80) if i < n]
    sheet = np.concatenate([np.concatenate([gen[i] for i in picks], axis=1),
                            np.concatenate([ref[i] for i in picks], axis=1)], axis=0)
    from PIL import Image
    Image.fromarray(sheet).save(str(a.out) + "_sheet.png")
    print(f"wrote {a.out}_side_by_side.mp4 and {a.out}_sheet.png (frames {picks}; top row generated, bottom reference)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
