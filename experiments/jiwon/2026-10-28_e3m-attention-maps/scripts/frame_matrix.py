"""Which input frames each generated frame's object (or background) region reads, and whether it lands on the
object there: (generated frame x input frame) matrices from the head-averaged maps. Prints a summary and writes
frame_matrix.json for the figures."""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402

OUT = str(_paths.OUT) + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
F, H, W = 21, 30, 52
STEPS, BLOCKS = [0, 10, 30], [3, 12, 15, 18, 22, 25, 28]
result = {"steps": STEPS, "blocks": BLOCKS, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(OUT + uid + "_s0")
    gen_obj, inp_obj = c.object_grids()
    vis = [t for t in c.input_visible if inp_obj[t].sum() >= 4]
    maps = c.array("maps")
    cr = {"hidden": c.hidden, "inputVisible": vis, "frame": {}, "onObject": {}}
    for kind, label in ((OBJECT, "object"), (BACKGROUND, "background")):
        frame = np.full((len(STEPS), len(BLOCKS), F, F), np.nan)      # share of input-side attention per input frame
        onobj = np.full((len(STEPS), len(BLOCKS), F, F), np.nan)      # within an input frame, attention on its object x area
        for i, step in enumerate(STEPS):
            si = c.steps["maps"].index(step)
            for j, b in enumerate(BLOCKS):
                for f in range(F):
                    g = c.gid(0, f, kind)
                    if c.sizes[g] == 0:
                        continue
                    x = np.asarray(maps[si, b, g, F:], np.float64)          # (21, 30, 52)
                    per = x.reshape(F, -1).sum(1)
                    frame[i, j, f] = per / per.sum()
                    for t in vis:
                        onobj[i, j, f, t] = (x[t][inp_obj[t]].sum() / per[t]) / (inp_obj[t].sum() / (H * W))
        cr["frame"][label] = np.round(frame, 4).tolist()
        cr["onObject"][label] = np.round(onobj, 3).tolist()
    result["cases"][name] = cr

    # ---- summary: visible-frame object queries vs hidden-frame object queries
    print(f"\n===== {name}: input shows the object in frames {vis[0]}-{vis[-1]}; hidden generated frames {c.hidden[0]}-{c.hidden[-1]}")
    fr = np.array(cr["frame"]["object"]); oo = np.array(cr["onObject"]["object"])
    fb = np.array(cr["frame"]["background"]); ob = np.array(cr["onObject"]["background"])
    visq = [f for f in range(F) if f in vis and f not in c.hidden]
    for i, step in enumerate(STEPS):
        for j, b in enumerate(BLOCKS):
            def stats(fm, om, rows):
                same = np.nanmean([fm[f, f] for f in rows])                       # share in the same-time input frame
                near = np.nanmean([fm[f, max(0, f - 2):f + 3].sum() for f in rows])  # within +-2 frames
                mean_off = np.nanmean([fm[f] @ (np.arange(F) - f) for f in rows])  # attention-weighted (t - f)
                on_same = np.nanmean([om[f, f] for f in rows if f in vis])  # noqa: B023 - used within the same iteration
                on_other = np.nanmean([np.nanmean([om[f, t] for t in vis if t != f]) for f in rows])  # noqa: B023 - used within the same iteration
                return same, near, mean_off, on_same, on_other
            sv = stats(fr[i, j], oo[i, j], visq); sh = stats(fr[i, j], oo[i, j], c.hidden); sb = stats(fb[i, j], ob[i, j], visq)
            if b in (3, 18, 28) or (b == 15 and step == 10) or (b == 22 and step == 10):
                print(f"  step {step:2d} block {b:2d} | visible-frame object: same-time frame {sv[0]:.2f} (even 0.05), +-2 frames {sv[1]:.2f}, "
                      f"mean offset {sv[2]:+.1f} frames, on object in same-time frame {sv[3]:.1f}x vs in other frames {sv[4]:.1f}x"
                      f" | hidden-frame object: mean offset {sh[2]:+.1f}, on object in object frames {sh[4]:.1f}x"
                      f" | visible-frame background: same-time {sb[0]:.2f}, on object {sb[3]:.1f}x")
json.dump(result, open(_paths.ANALYSIS / "frame_matrix.json", "w"))
