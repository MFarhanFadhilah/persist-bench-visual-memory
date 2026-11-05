"""At which block do the readers of the input object move from the input object's own position to the output's?

From E3R's one-hop key maps (query = every token, key = the input object), per case, block and step: over the
generated frames where the drawn, input and requested positions differ by at least SEP tokens, the mean distance
(tokens) from the x-centre of the frame's strongest readers (top 10%) to the drawn object, to the input object in
the same frame, and to the requested position; and which of the three is nearest. Also the IoU of the frame's top-N
readers (N = the larger of the drawn and input footprints) with the drawn footprint and with the input object's
footprint, and with the requested footprint, mean over the same frames. Writes analysis/e3r_depth.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "Ll9U": "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "YMZw": "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
STEPS = (0, 10, 30)
SEP, TOP, PRESENT = 3, 0.9, 30

out = {"steps": list(STEPS), "sep": SEP, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    F, h, w = c.frames, c.height, c.width
    ref, inp = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    km = c.array("key_maps")
    ys, xs = np.mgrid[0:h, 0:w]
    xd = [float(xs[drawn[f]].mean()) if drawn[f].sum() >= PRESENT else None for f in range(F)]
    xi = [float(xs[inp[f]].mean()) if inp[f].any() else None for f in range(F)]
    xr = [float(xs[ref[f]].mean()) if ref[f].any() else None for f in range(F)]
    frames = [f for f in range(F) if xd[f] is not None and xi[f] is not None and xr[f] is not None
              and abs(xd[f] - xi[f]) >= SEP and abs(xd[f] - xr[f]) >= SEP]
    case = out["cases"][name] = {"frames": frames, "x": {"drawn": xd, "input": xi, "requested": xr}, "byStep": {}}
    for step in STEPS:
        si = c.steps["key_maps"].index(step)
        rows = []
        for b in range(30):
            dd = di = dr = jd = ji = jr = 0.0
            per_frame = {}
            for f in frames:
                g = np.nan_to_num(np.asarray(km[si, b, 0, f], np.float64))
                top = g >= np.quantile(g, TOP)
                wg = g * top
                x = (wg * xs).sum() / wg.sum()
                dd += abs(x - xd[f]); di += abs(x - xi[f]); dr += abs(x - xr[f])
                N = int(max(drawn[f].sum(), inp[f].sum()))
                topN = g >= np.sort(g.reshape(-1))[::-1][N - 1]
                jd += (topN & drawn[f]).sum() / max(1, (topN | drawn[f]).sum())
                ji += (topN & inp[f]).sum() / max(1, (topN | inp[f]).sum())
                jr += (topN & ref[f]).sum() / max(1, (topN | ref[f]).sum())
                per_frame[str(f)] = {"drawn": float((topN & drawn[f]).sum() / max(1, (topN | drawn[f]).sum())),
                                     "input": float((topN & inp[f]).sum() / max(1, (topN | inp[f]).sum())),
                                     "requested": float((topN & ref[f]).sum() / max(1, (topN | ref[f]).sum()))}
            n = max(1, len(frames))
            d = {"drawn": dd / n, "input": di / n, "requested": dr / n, "iouDrawn": jd / n, "iouInput": ji / n, "iouRequested": jr / n}
            d["nearest"] = min(("drawn", "input", "requested"), key=d.get)
            d["perFrame"] = per_frame
            rows.append(d)
        case["byStep"][str(step)] = rows
    s0 = case["byStep"]["0"]
    print(f"{name}: frames {frames}; step 0 nearest by block: " + " ".join(f"{b}:{s0[b]['nearest'][0]}" for b in range(30)))

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_depth.json").write_text(json.dumps(out))
print("wrote", _paths.ANALYSIS / "e3r_depth.json")
