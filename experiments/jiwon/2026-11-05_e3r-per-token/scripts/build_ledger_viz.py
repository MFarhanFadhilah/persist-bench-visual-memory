"""Sprites and masks for the ledger's Visualizer tab (Data 1, 2, 3 per token, the X1 tile scheme).

Data 1 / Data 2: the E3R one-hop sprites (site/e3r/<case>_key_s<step>.png: rows = blocks, columns = generated
frames 0-20 then input frames 0-20, log-encoded) are copied as they are. Data 3: new sprites from E3M's maps for kept
and lost: for every block, the head-averaged attention of the requested-spot object region over both videos, one row
for the mean over the hidden frames and one row per hidden frame, scaled to x even over all tokens (E3M's maps are
x even over one video's keys, so x 2) and log-encoded the same way. Masks per frame (drawn object, reference
footprint, input object) are packed for the outlines. Writes site/ledger/*.png and analysis/ledger_viz.json.
"""
import base64
import json
import shutil

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

from vmem.analysis.e3m import OBJECT, Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "Ll9U": "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "YMZw": "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"}
E3R = _paths.RESULTS / "outputs" / "E3R" / "baseline"
SITE = _paths.SITE / "ledger"
KEY_STEPS = (0, 10, 30)
D3_STEPS = (0, 10)                     # step 30 agrees with 10 (finding 31); the sprites are 3-4 MB each
DECADES, TO_EVEN = 3.3, 2.0


def enc(v):
    v = np.nan_to_num(np.asarray(v, np.float64))
    return np.where(v <= 1, 0, np.clip(np.round(1 + 254 * np.log10(np.maximum(v, 1)) / DECADES), 1, 255)).astype(np.uint8)


def packed(grid):
    return base64.b64encode(np.packbits(np.asarray(grid, bool).reshape(-1))).decode()


SITE.mkdir(parents=True, exist_ok=True)
out = {"keySteps": list(KEY_STEPS), "d3Steps": list(D3_STEPS), "decades": DECADES, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(E3R / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
    F, h, w = c.frames, c.height, c.width
    ref, inp = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    for step in KEY_STEPS:                                           # Data 1 / 2 sprites, as built for the E3R page
        shutil.copy(_paths.SITE / "e3r" / f"{name}_key_s{step}.png", SITE / f"{name}_key_s{step}.png")
    case = out["cases"][name] = {"hidden": hidden, "masks": {"drawn": packed(drawn), "ref": packed(ref), "input": packed(inp)},
                                 "tokens": {"drawn": drawn.reshape(F, -1).sum(1).tolist(), "input": inp.reshape(F, -1).sum(1).tolist()},
                                 "d3": None}
    e3m = _paths.OUT / f"{uid}_s0"
    if not (e3m / "attn_groups_maps.npy").exists():
        continue
    m = Clip.load(str(e3m))
    maps = m.array("maps")
    q_frames = [f for f in m.hidden if m.sizes[m.gid(0, f, OBJECT)] > 0]
    rows_per_block = 1 + len(q_frames)
    best_input = {}
    for step in D3_STEPS:
        si = m.steps["maps"].index(step)
        rows = []
        best_input[str(step)] = []
        for b in range(30):
            per = [np.asarray(maps[si, b, m.gid(0, f, OBJECT)], np.float64) * TO_EVEN for f in q_frames]   # (42, h, w) each
            mean = np.mean(per, 0)
            share = mean[F:].sum((1, 2)); share = share / share.sum()                          # by input frame
            best_input[str(step)].append({"frame": int(share.argmax()), "share": float(share.max())})
            for grid in [mean] + per:
                rows.append(np.concatenate([enc(grid[t]) for t in range(2 * F)], 1))
        imageio.imwrite(SITE / f"{name}_d3_s{step}.png", np.concatenate(rows, 0))
    tg = m.token_group[:F * h * w].reshape(F, h, w)
    case["d3"] = {"queryFrames": q_frames, "rowsPerBlock": rows_per_block, "bestInputFrame": best_input,
                  "footprint": {str(f): packed(tg[f] == m.gid(0, f, OBJECT)) for f in q_frames},
                  "footprintUnion": packed(np.any([tg[f] == m.gid(0, f, OBJECT) for f in q_frames], 0))}
    print(f"{name}: Data 3 sprites for {len(q_frames)} hidden query frames, {rows_per_block} rows per block")

(_paths.ANALYSIS / "ledger_viz.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "ledger_viz.json", "and sprites in", SITE)
