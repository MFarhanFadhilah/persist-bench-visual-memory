"""Where each generated frame's region sends its attention, as a share of all its attention over both videos:
the input's object at the same moment, in the +-2 neighbouring frames, in frames further away; the rest of the
input; the generated video. Every generated frame, a few blocks and steps, object and background regions."""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402

OUT = str(_paths.OUT) + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
F, SCALE = 21, 32760.0
STEPS, BLOCKS = [0, 10, 30], [3, 12, 15, 18, 22, 25, 28]
PARTS = ["object, same moment", "object, ±2 frames", "object, further frames", "rest of the input", "generated video"]
res = {"steps": STEPS, "blocks": BLOCKS, "parts": PARTS, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(OUT + uid + "_s0")
    _, inp_obj = c.object_grids()
    maps = c.array("maps")
    out = {"hidden": c.hidden, "objectShare": float(inp_obj.sum() / (F * 1560)), "regions": {}}
    for kind, label in ((OBJECT, "object"), (BACKGROUND, "background")):
        arr = np.full((len(STEPS), len(BLOCKS), F, len(PARTS)), np.nan)
        for i, s in enumerate(STEPS):
            si = c.steps["maps"].index(s)
            for j, b in enumerate(BLOCKS):
                for f in range(F):
                    g = c.gid(0, f, kind)
                    if c.sizes[g] == 0:
                        continue
                    x = np.asarray(maps[si, b, g], np.float64) / SCALE
                    gen, inp = x[:F], x[F:]
                    on = [inp[t][inp_obj[t]].sum() for t in range(F)]
                    same = on[f]
                    near = sum(on[t] for t in range(max(0, f - 2), min(F, f + 3)) if t != f)
                    further = sum(on) - same - near
                    arr[i, j, f] = [same, near, further, inp.sum() - sum(on), gen.sum()]
        out["regions"][label] = np.round(arr, 4).tolist()
    res["cases"][name] = out

    a = np.array(out["regions"]["object"])[STEPS.index(10), BLOCKS.index(18)]
    print(f"\n{name}, block 18, step 10, object region (% of all its attention). Input object = {100 * out['objectShare']:.1f}% of input patches")
    print("  gen frame        | " + " | ".join(PARTS) + " | all on the input object")
    for f in (2, 6, 10, 14, 16, 18, 20):
        r = a[f]
        print(f"  {f:2d} {'(hidden) ' if f in c.hidden else '(visible)'}   | " + " | ".join(f"{100 * v:5.1f}%" for v in r) + f" | {100 * r[:3].sum():5.1f}%")
    med = np.nanmedian(np.array(out["regions"]["object"])[STEPS.index(10), BLOCKS.index(15):BLOCKS.index(25) + 1], 0)
    vis = [f for f in range(F) if f not in c.hidden]
    print(f"  median of blocks 15-25: visible frames on the input object {100 * np.nanmean(med[vis, :3].sum(1)):.1f}%, "
          f"hidden {100 * np.nanmean(med[c.hidden, :3].sum(1)):.1f}%")


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


json.dump(clean(res), open(_paths.ANALYSIS / "breakdown.json", "w"))
