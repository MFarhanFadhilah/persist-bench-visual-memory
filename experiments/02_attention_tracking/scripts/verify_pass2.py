"""Checks of the second-pass claims (when / where / step 0 / stability), each with a control that could refute it.

V1  When:     share of input-side attention in early object frames, from the region-to-region masses (A), a
              different saved array than the maps (B1) the claim came from; object vs background queries; uniform.
V2  Tracking: in frame t, enrichment on the object's position in frame t vs on its position in frames t' whose mask
              barely overlaps (IoU < 0.2): matched / mismatched > 1 means attention follows the object.
              Control: the same for hidden-frame background and near queries (object salience would make them track too).
V3  Position: attention on the query's own (h, w) positions in the input frames, per block, vs on the object.
V4  Stability: per-block frame profiles, step 0 vs later steps, from A (27 steps), not B1.

Also writes the per-block numbers behind V1, V3 and V4 to analysis/blocks.json for the results page.
"""

import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import BACKGROUND, NEAR, OBJECT, Clip  # noqa: E402

OUT = str(_paths.OUT) + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
F, H, W = 21, 30, 52
MID = list(range(15, 26))
EDGE = [3, 8, 28]
SAVED = {}
for name, uid in CASES.items():
    saved = SAVED[name] = {"early": {}, "profileCorr": {}, "spot": {}, "onObject": {}}
    c = Clip.load(OUT + uid + "_s0")
    gen_obj, inp_obj = c.object_grids()
    vis = [t for t in c.input_visible if inp_obj[t].sum() >= 4]
    early = [t for t in vis if t <= max(vis) - 4]
    mass = c.array("mass")
    sizes = c.sizes
    print(f"\n================ {name}: visible input frames {vis[0]}-{vis[-1]}, hidden {c.hidden}")

    # ---------------- V1 from A: input-side mass per input frame (all three kinds of the frame)
    def frame_profile(m_step, kind):
        x = np.asarray(m_step, np.float64).mean(1)                   # head mean (30, 126, 126)
        q = [c.gid(0, f, kind) for f in c.hidden]  # noqa: B023 - used within the same iteration
        per = np.stack([x[:, q][:, :, [c.gid(1, t, k) for k in range(3)]].sum(-1) for t in range(F)], -1)  # (30, nq, 21)  # noqa: B023 - used within the same iteration
        per = np.nanmean(per, 1)
        return per / per.sum(-1, keepdims=True)                     # (30 blocks, 21 frames)
    uniform = len(early) / F
    print(f"V1 (from A) early-frame share, uniform = {uniform:.2f} (early = frames {early[0]}-{early[-1]})")
    steps_m = c.steps["masses"]
    prof = {}
    for step in steps_m:
        prof[step] = {k: frame_profile(mass[steps_m.index(step)], k) for k in (OBJECT, BACKGROUND)}
    for step in (0, 10, 20, 30, 49):
        po, pb = prof[step][OBJECT][:, early].sum(1), prof[step][BACKGROUND][:, early].sum(1)
        print(f"   step {step:2d}: blocks 15-25 object {po[MID].min():.2f}-{po[MID].max():.2f} (median {np.median(po[MID]):.2f}), "
              f"background median {np.median(pb[MID]):.2f}; object > background in {int((po[MID] > pb[MID]).sum())}/11 blocks; "
              f"block 18 object {po[18]:.2f}")

    # ---------------- V4 stability from A
    saved["earlySteps"], saved["earlyFrames"] = steps_m, early
    saved["early"] = {"object": [prof[s][OBJECT][:, early].sum(1).tolist() for s in steps_m],
                      "background": [prof[s][BACKGROUND][:, early].sum(1).tolist() for s in steps_m], "uniform": uniform}
    for step in (10, 30, 49):
        r = [np.corrcoef(prof[0][OBJECT][b], prof[step][OBJECT][b])[0, 1] for b in range(30)]
        saved["profileCorr"][step] = r
        print(f"V4 (from A) frame profile step 0 vs {step}: median r {np.median(r):.2f}, blocks below 0.5: "
              f"{[b for b in range(30) if r[b] < 0.5]}")

    # ---------------- V2 tracking and V3 position, from B1
    maps = c.array("maps")
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    pairs = [(t, u) for t in vis for u in vis if t != u and iou(inp_obj[t], inp_obj[u]) < 0.2]
    print(f"V2 frame pairs with object masks overlapping < 0.2 IoU: {len(pairs)} (object moves "
          f"{np.mean([np.linalg.norm(np.argwhere(inp_obj[t]).mean(0) - np.argwhere(inp_obj[vis[0]]).mean(0)) for t in vis]):.1f} tokens on average from frame {vis[0]})")
    for step in (0, 10, 30):
        si = c.steps["maps"].index(step)
        line = {}
        for kind, label in ((OBJECT, "object"), (NEAR, "near"), (BACKGROUND, "background")):
            ratios = np.full(30, np.nan)
            spot = np.full(30, np.nan)
            onobj = np.full(30, np.nan)
            for b in range(30):
                rr, ss, oo = [], [], []
                for f in c.hidden:
                    g = c.gid(0, f, kind)
                    if sizes[g] == 0:
                        continue
                    x = np.asarray(maps[si, b, g, F:], np.float64)
                    a = x / x.reshape(F, -1).sum(1)[:, None, None]       # within-frame distribution
                    enr = lambda t, m: a[t][m].sum() / (m.sum() / (H * W))  # noqa: B023 - used within the same iteration
                    if pairs:
                        rr.append(np.mean([enr(t, inp_obj[t]) for t, _ in pairs]) / np.mean([enr(t, inp_obj[u]) for t, u in pairs]))
                    qspot = (c.token_group[:F * H * W] == g).reshape(F, H, W)[f]
                    ss.append(np.mean([enr(t, qspot & ~inp_obj[t]) if (qspot & ~inp_obj[t]).any() else np.nan for t in vis]))
                    oo.append(np.mean([enr(t, inp_obj[t]) for t in vis]))
                ratios[b], spot[b], onobj[b] = np.nanmean(rr), np.nanmean(ss), np.nanmean(oo)
            line[label] = (ratios, spot, onobj)
        o, n, bg = line["object"], line["near"], line["background"]
        saved["spot"][step], saved["onObject"][step] = o[1].tolist(), o[2].tolist()
        print(f"V2 step {step:2d} matched/mismatched (>1 = follows the object), blocks 15-25 median: object queries "
              f"{np.nanmedian(o[0][MID]):.2f}, near {np.nanmedian(n[0][MID]):.2f}, background {np.nanmedian(bg[0][MID]):.2f}; "
              f"block 18: {o[0][18]:.2f} / {n[0][18]:.2f} / {bg[0][18]:.2f}")
        print(f"V3 step {step:2d} object queries, x area: on the query's own spot (object excluded) blocks 3/8/28 "
              f"{np.round(o[1][EDGE], 1)}, blocks 15-25 median {np.nanmedian(o[1][MID]):.1f}; on the object blocks 3/8/28 "
              f"{np.round(o[2][EDGE], 1)}, blocks 15-25 median {np.nanmedian(o[2][MID]):.1f}")
(_paths.ANALYSIS / "blocks.json").write_text(json.dumps(SAVED, separators=(",", ":")))
