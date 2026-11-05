"""The attention seen from the key side: with the input video's object as the key, which query regions of both videos
draw on it, i.e. where the object's information goes. From the region-to-region attention (head-averaged): for every
query region q (object, near ring, background of every frame of both videos), the share of q's attention that lands on
the input's object (all input frames that show it), as

    enrichment  = that share / the same for an average token of the sequence (1 = an average token)
    share       = q's tokens x that share / the attention the input object receives from all tokens

Also each frame's near-ring tokens (the object masks are in the explorer data), so the page can paint every token
with its region's value. The saved data has this direction per region, not per token. Writes analysis/key_view.json.
"""
import base64
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import OBJECT, Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
STEPS = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49)   # the steps the maps were saved at, as in the X1 viewer
NEAR = 1
sig = lambda a: [None if not np.isfinite(x) else float(f"{x:.3g}") for x in np.ravel(a)]

out = {"steps": list(STEPS), "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(_paths.OUT / f"{uid}_s0"))
    mass, F, n = c.array("mass"), c.frames, c.sizes.astype(np.float64)
    keys = c.groups(1, range(F), OBJECT)
    case = out["cases"][name] = {"hidden": c.hidden, "inputVisible": c.input_visible, "sizes": n.astype(int).tolist(),
                                 "enrichment": {}, "share": {}}
    tg = c.token_group.reshape(2 * F, c.height * c.width)                           # generated frames 0-20, then input 0-20
    case["near"] = [base64.b64encode(np.packbits(row % 3 == NEAR).tobytes()).decode() for row in tg]
    for step in STEPS:
        m = np.asarray(mass[c.steps["masses"].index(step)], np.float64).mean(1)      # (blocks, G, G), heads averaged
        on = m[:, :, keys].sum(-1)                                                   # (blocks, G): share on the key
        on[:, n == 0] = np.nan
        given = np.nansum(on * n, 1, keepdims=True)                                  # attention the key receives
        enrich = on / (given / n.sum())
        share = on * n / given
        case["enrichment"][step], case["share"][step] = sig(enrich), sig(share)
        gen = slice(0, 3 * F)
        for b in (3, 18):
            top = np.argsort(np.nan_to_num(enrich[b], nan=-1))[::-1][:4]
            label = lambda g, F=F: f"{'gen' if g < 3 * F else 'inp'} f{(g % (3 * F)) // 3} {['obj', 'near', 'bg'][g % 3]}"
            hid = [c.gid(0, f, OBJECT) for f in c.hidden]
            print(f"{name} step {step:2d} block {b:2d}: to the generated video {np.nansum(share[b, gen]):.0%}, its object regions "
                  f"{np.nansum(share[b, 0:3 * F:3]):.0%}, hidden object {np.nansum(share[b, hid]):.1%} "
                  f"(x {np.nanmean(enrich[b, hid]):.1f}) | top: " + ", ".join(f"{label(g)} {enrich[b, g]:.1f}x" for g in top))
(_paths.ANALYSIS / "key_view.json").write_text(json.dumps(out, separators=(",", ":")))
