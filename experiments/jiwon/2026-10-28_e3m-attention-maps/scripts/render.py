"""Montages of saved attention maps over the frames the model saw, to look at them directly.

    python render.py <out.png> <step> <query kind: object|near|background> <query frame> [head]
Rows: blocks; columns: input latent frames, then (head-averaged only) generated frames. Both cases stacked.
"""
import sys

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np
from PIL import Image, ImageDraw

from vmem.analysis.e3m import Clip  # noqa: E402
from vmem.data.inputs import load_source_video  # noqa: E402
from vmem.data.tokens import TokenGrid  # noqa: E402

OUT = str(_paths.OUT) + "/"
MEDIA = str(_paths.MEDIA / "static") + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
GRID = TokenGrid()
F, H, W = 21, 30, 52
TW, TH = 156, 90                        # tile size: 3 px per token
BLOCKS = [3, 8, 12, 15, 18, 22, 25, 28]
INPUT_FRAMES = [0, 3, 6, 9, 12, 15, 18, 20]
GEN_FRAMES = [0, 6, 12, 18]
KIND = {"object": 0, "near": 1, "background": 2}
_frames = {}


def frames(path):
    if path not in _frames:
        v = load_source_video(path, GRID)
        _frames[path] = ((v.permute(1, 2, 3, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return _frames[path]


def tile(img, values, outline, query=None, vmax=100.0):
    base = Image.fromarray(img).resize((TW, TH), Image.BILINEAR).convert("RGB")
    a = np.asarray(base, np.float32) * 0.55
    if values is not None:
        v = np.clip(np.log10(np.maximum(values, 1)) / np.log10(vmax), 0, 1)        # (30, 52)
        alpha = np.where(values > 1, 0.15 + 0.8 * v, 0).repeat(3, 0).repeat(3, 1)[..., None]
        a = a * (1 - alpha) + np.array([255, 230, 40], np.float32) * alpha
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for mask, color in ((outline, (255, 255, 255)), (query, (0, 255, 255))):
        if mask is None:
            continue
        for r in range(H):
            for c in range(W):
                if not mask[r, c]:
                    continue
                x0, y0 = c * 3, r * 3
                if r == 0 or not mask[r - 1, c]: d.line([(x0, y0), (x0 + 3, y0)], fill=color)
                if r == H - 1 or not mask[r + 1, c]: d.line([(x0, y0 + 3), (x0 + 3, y0 + 3)], fill=color)
                if c == 0 or not mask[r, c - 1]: d.line([(x0, y0), (x0, y0 + 3)], fill=color)
                if c == W - 1 or not mask[r, c + 1]: d.line([(x0 + 3, y0), (x0 + 3, y0 + 3)], fill=color)
    return im


def main(out, step, kind, qframe, head=None):
    step, qframe = int(step), int(qframe)
    rows = []
    for name, uid in CASES.items():
        c = Clip.load(OUT + uid + "_s0")
        gen_obj, inp_obj = c.object_grids()
        g = c.gid(0, qframe, KIND[kind])
        qmask = (c.token_group[:F * H * W] == g).reshape(F, H, W)[qframe]
        src, gen = frames(MEDIA + uid + "/source.mp4"), frames(OUT + uid + "_s0/video.mp4")
        if head is None:
            maps = c.array("maps")[c.steps["maps"].index(step)]
        else:
            hm = c.array("head_maps")[c.steps["head_maps"].index(step)]
            hmg = [int(x) for x in np.load(str(c.path / "logs.npz"))["attn_groups_head_map_groups"]]
        for b in BLOCKS:
            if head is None:
                m = np.asarray(maps[b, g], np.float64)                      # (42, 30, 52)
                inp, gm = m[F:], m[:F]
            else:
                inp, gm = np.asarray(hm[b, hmg.index(g), int(head)], np.float64), None
            tiles = [tile(src[0 if t == 0 else 4 * t], inp[t], inp_obj[t]) for t in INPUT_FRAMES]
            if gm is not None:
                tiles += [tile(gen[0 if t == 0 else 4 * t], gm[t], gen_obj[t], qmask if t == qframe else None)
                          for t in GEN_FRAMES]
            row = Image.new("RGB", (60 + len(tiles) * (TW + 2), TH + 2), (20, 20, 20))
            ImageDraw.Draw(row).text((4, TH // 2 - 6), f"{name[0].upper()} b{b}", fill=(255, 255, 255))
            for k, t in enumerate(tiles):
                row.paste(t, (60 + k * (TW + 2) + (8 if k >= len(INPUT_FRAMES) else 0), 1))
            rows.append(row)
        rows.append(Image.new("RGB", (rows[-1].width, 8), (0, 0, 0)))
    width = max(r.width for r in rows) + 8
    head_row = Image.new("RGB", (width, 16), (0, 0, 0))
    d = ImageDraw.Draw(head_row)
    labels = [f"in f{t}" for t in INPUT_FRAMES] + ([f"gen f{t}" for t in GEN_FRAMES] if head is None else [])
    for k, lab in enumerate(labels):
        d.text((60 + k * (TW + 2) + (8 if k >= len(INPUT_FRAMES) else 0) + 4, 2), lab, fill=(200, 200, 200))
    canvas = Image.new("RGB", (width, 16 + sum(r.height for r in rows)), (0, 0, 0))
    canvas.paste(head_row, (0, 0))
    y = 16
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    canvas.save(out)
    print("wrote", out, canvas.size)


if __name__ == "__main__":
    main(*sys.argv[1:])
