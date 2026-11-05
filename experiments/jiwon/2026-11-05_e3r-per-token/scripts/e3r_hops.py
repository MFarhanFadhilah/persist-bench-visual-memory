"""The hop maps by region: how much of the input object's marker reached each region in exactly k hops.

From E3R's hop maps (the marker starts on the input object's tokens; a hop is one block's attention carrying it from
the keys a token reads to that token; T_k after n blocks is the mean over the C(n, k) choices of k blocks; values are
multiples of the seed's share of the tokens). Per case and step, after the last block: the mean over each region's
tokens for k = 1..30, and the two-hop amount split by where the first hop landed; and, for the hidden drawn object
and the reference footprint, the two-hop split after every block (which routes are open at which depth).
Regions: drawn object in the hidden / visible frames, the reference footprint in the hidden frames, the rest of the
generated video, the input object, its near ring, the input background. Writes analysis/e3r_hops.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "Ll9U": "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "YMZw": "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
STEPS = (0, 10, 30, 49)
VIA = ["via the generated object, visible frames", "via the generated object, hidden frames", "via the generated rest",
       "via the input object", "via the input rest"]
REGIONS = ["drawn, hidden", "reference, hidden", "drawn, visible", "generated rest", "input object", "input near", "input background"]
PRESENT = 30


def nanmean(v, m):
    return float(np.nanmean(v[m])) if m.any() else None


out = {"steps": list(STEPS), "via": VIA, "regions": REGIONS, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
        seed_size = int(z["attn_groups_hop_seed_size"])
    F, h, w = c.frames, c.height, c.width
    S, P = 2 * F * h * w, F * h * w
    ref, _ = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    tg = c.token_group
    video, frame, kind = tg // (3 * F), (tg // 3) % F, tg % 3
    D = np.zeros(S, bool); D[:P] = drawn.reshape(-1)
    R = np.zeros(S, bool); R[:P] = ref.reshape(-1)
    present = np.isin(frame, [f for f in range(F) if drawn[f].sum() >= PRESENT]) & (video == 0)
    hid = np.isin(frame, hidden) & (video == 0)
    regions = {"drawn, hidden": D & hid & present, "reference, hidden": R & hid, "drawn, visible": D & ~hid & present,
               "generated rest": (video == 0) & ~D & ~R, "input object": (video == 1) & (kind == 0),
               "input near": (video == 1) & (kind == 1), "input background": (video == 1) & (kind == 2)}
    hm = c.array("hop_maps")
    case = out["cases"][name] = {"hidden": hidden, "seedTokens": seed_size, "tokens": {k: int(m.sum()) for k, m in regions.items()}, "byStep": {}}
    for step in STEPS:
        si = c.steps["key_maps"].index(step)          # hop maps share the key maps' steps (config)
        H = np.asarray(hm[si, 29], np.float32).reshape(35, S)
        res = case["byStep"][str(step)] = {"hops": {}, "via": {}, "viaByBlock": {}}
        res["folded"] = {}
        for lab, m in regions.items():
            res["hops"][lab] = [nanmean(H[k], m) for k in range(30)]
            res["via"][lab] = [nanmean(H[30 + j], m) for j in range(5)]
            # Folded: a two-hop path whose first hop stayed on the input object (pooling) ends with the same edge the
            # one-hop count uses, so it is counted as part of the direct read; k = 2 keeps the four other routes.
            h1, h2, pooled = res["hops"][lab][0], res["hops"][lab][1], res["via"][lab][3]
            res["folded"][lab] = (None if h1 is None else
                                  [h1 + pooled, h2 - pooled] + res["hops"][lab][2:])
        for lab in ("drawn, hidden", "reference, hidden"):
            m = regions[lab]
            res["viaByBlock"][lab] = [[nanmean(np.asarray(hm[si, b, 30 + j], np.float32).reshape(S), m) if b >= 1 else None
                                       for j in range(5)] for b in range(30)]
        for lab in ("drawn, hidden", "reference, hidden"):
            f, v = res["folded"][lab], res["via"][lab]
            if f is not None:
                print(f"{name} step {step:2d} {lab}: direct read {f[0]:.2f} (1 hop {res['hops'][lab][0]:.2f} + pooled {v[3]:.2f}); "
                      f"two-hop routes {f[1]:.2f} = vis obj {v[0]:.2f} + hid obj {v[1]:.2f} + gen rest {v[2]:.2f} + input rest {v[4]:.2f}; "
                      f"3 hops {f[2]:.2f}")

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_hops.json").write_text(json.dumps(out))
print("wrote", _paths.ANALYSIS / "e3r_hops.json")
