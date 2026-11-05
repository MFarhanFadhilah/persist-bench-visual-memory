"""E3R, frame by frame: does the input object's information land where the output actually draws the object?

The reference footprint (the case mask, where the requested view has the object) is not where the lost output draws
its tower (finding 17: it slides right and leaves the frame by latent frame ~15). So for the two E3M cases this script
reads the one-hop key map (every token's attention on the input's object) and the hop maps at three regions of every
generated frame: the reference footprint, the drawn object (the SAM2 track of the output, output_masks/<case>.npz),
and the rest of the frame; also where the frame's top 1% tokens sit, the x-centre of the frame's reading against the
drawn and the reference centres, and the hop-count profile of the drawn object in the hidden frames.
Writes analysis/e3r_frames.json and prints the tables.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
STEPS = (10, 30)
BLOCKS = (3, 6, 10, 15, 18, 22, 25)
HOPS = 8

out = {"steps": list(STEPS), "blocks": list(BLOCKS), "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
    F, h, w = c.frames, c.height, c.width
    ref, _ = c.object_grids()                                                   # (F, h, w) reference footprint
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]                       # (F, h, w) the output's object
    km, hm = c.array("key_maps"), c.array("hop_maps")
    ys, xs = np.mgrid[0:h, 0:w]
    case = out["cases"][name] = {"hidden": hidden, "byStep": {}}
    print(f"\n===== {name}: tokens per frame, reference {ref.reshape(F, -1).sum(1).tolist()}")
    print(f"                        drawn     {drawn.reshape(F, -1).sum(1).tolist()}")
    for step in STEPS:
        si = c.steps["key_maps"].index(step)
        res = case["byStep"][str(step)] = {"frames": {}}
        print(f"\n-- step {step}. Per frame: one-hop value (x even) on the reference footprint / the drawn object / the "
              f"rest; top-1% tokens in ref|drawn|neither; x-centre of the reading vs drawn vs reference")
        hdr = "frame | " + " | ".join(f"blk {b:2d}: ref drawn rest  top(r/d/n)" for b in BLOCKS)
        print(hdr)
        for f in range(F):
            r, d = ref[f], drawn[f]
            rest = ~(r | d)
            cells, rec = [], []
            for b in BLOCKS:
                g = np.asarray(km[si, b, 0, f], np.float64)                      # generated frame f, (h, w)
                vals = [g[m].mean() if m.any() else float("nan") for m in (r, d, rest)]
                top = g >= np.quantile(g, 0.99)
                tr, td = (top & r).sum() / top.sum(), (top & d & ~r).sum() / top.sum()
                xc = (g * xs).sum() / g.sum()
                rec.append({"block": b, "ref": vals[0], "drawn": vals[1], "rest": vals[2],
                            "top": [float(tr), float(td), float(1 - tr - td)], "x_centre": float(xc)})
                cells.append(f"{vals[0]:5.2f} {vals[1]:5.2f} {vals[2]:4.2f}  {tr:.2f}/{td:.2f}/{1 - tr - td:.2f}")
            xd = xs[d].mean() if d.any() else float("nan")
            xr = xs[r].mean() if r.any() else float("nan")
            res["frames"][str(f)] = {"records": rec, "x_drawn": float(xd), "x_ref": float(xr)}
            tag = " <- hidden" if f in hidden else ""
            print(f"  {f:2d}  | " + " | ".join(cells) + " | x: " + " ".join(f"{q['x_centre']:4.1f}" for q in rec)
                  + f" drawn {xd:4.1f} ref {xr:4.1f}{tag}")
        # hop-count profile after block 29: the drawn object in the hidden frames vs the reference footprint there
        sel_d = np.zeros((2 * F, h, w), bool)
        sel_r = np.zeros((2 * F, h, w), bool)
        for f in hidden:
            sel_d[f], sel_r[f] = drawn[f], ref[f]
        prof = {}
        for lab, m in (("drawn", sel_d), ("reference", sel_r)):
            if not m.any():
                continue
            prof[lab] = [float(np.nanmean(np.asarray(hm[si, 29, k], np.float32)[m])) for k in range(HOPS)]
            via = [float(np.nanmean(np.asarray(hm[si, 29, 30 + j], np.float32)[m])) for j in range(5)]
            prof[lab + "_via"] = via
            print(f"hidden frames, {lab} object ({int(m.sum())} tokens), exactly k hops after block 29 (x even): "
                  + " ".join(f"{k + 1}:{v:.2f}" for k, v in enumerate(prof[lab]))
                  + "   2-hop via [vis gen obj, hid gen obj, gen rest, in obj, in rest]: "
                  + " ".join(f"{v:.2f}" for v in via))
        res["hops_hidden"] = prof

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_frames.json").write_text(json.dumps(out))
print("\nwrote", _paths.ANALYSIS / "e3r_frames.json")
