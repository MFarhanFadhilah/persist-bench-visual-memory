"""Does the hidden-frame object look back, and at what? Shares of its attention (both videos) by destination,
against a uniform share and against the background queries of the same frames; tracking in the generated video;
and the best single heads on the input side. Prints, and writes looking_back.json for the figures."""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402

OUT = str(_paths.OUT) + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
F, H, W, N = 21, 30, 52, 65520
result = {}
for name, uid in CASES.items():
    c = Clip.load(OUT + uid + "_s0")
    gen_obj, inp_obj = c.object_grids()
    vis_in = [t for t in c.input_visible]                       # input frames showing the object
    past_gen = [f for f in range(F) if f < min(c.hidden) and gen_obj[f].any()]   # generated frames before the hidden ones
    novis = [t for t in range(F) if t not in vis_in]
    # destination sets as boolean masks over the 42 frames x 30 x 52 tokens (generated first)
    dest = {}
    z = np.zeros((2 * F, H, W), bool)
    d = z.copy(); d[F:][vis_in] = inp_obj[vis_in]; dest["input object (frames showing it)"] = d
    d = z.copy(); d[F:][vis_in] = ~inp_obj[vis_in]; dest["input, rest of those frames"] = d
    d = z.copy(); d[F:][novis] = True; dest["input frames without the object"] = d
    d = z.copy(); d[:F][past_gen] = gen_obj[past_gen]; dest["generated object, earlier frames"] = d
    d = z.copy(); d[:F][past_gen] = ~gen_obj[past_gen]; dest["generated, rest of earlier frames"] = d
    d = z.copy(); d[:F][min(c.hidden):] = True; dest["generated hidden frames (its own time)"] = d
    other = [f for f in range(F) if f not in past_gen and f < min(c.hidden)]
    if other:
        d = z.copy(); d[:F][other] = True; dest["generated, other frames"] = d
    assert sum(m.sum() for m in dest.values()) == N
    maps = c.array("maps"); scale = 32760.0
    out = {"destinations": list(dest), "uniform": [float(m.sum() / N) for m in dest.values()], "steps": c.steps["maps"],
           "share": {}}
    for kind, label in ((OBJECT, "object"), (BACKGROUND, "background")):
        arr = np.zeros((len(c.steps["maps"]), 30, len(dest)))
        for si in range(len(c.steps["maps"])):
            for b in range(30):
                x = np.mean([np.asarray(maps[si, b, c.gid(0, f, kind)], np.float64) for f in c.hidden], 0) / scale
                arr[si, b] = [x[m].sum() for m in dest.values()]
        out["share"][label] = arr.round(5).tolist()
    # tracking inside the generated video: same-frame object position vs the object's positions from other frames
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    pairs = [(t, u) for t in past_gen for u in past_gen if t != u and iou(gen_obj[t], gen_obj[u]) < 0.2]
    gtrack = {}
    for kind, label in ((OBJECT, "object"), (BACKGROUND, "background")):
        tr = np.full((len(c.steps["maps"]), 30), np.nan)
        if pairs:
            for si in range(len(c.steps["maps"])):
                for b in range(30):
                    rr = []
                    for f in c.hidden:
                        x = np.asarray(maps[si, b, c.gid(0, f, kind), :F], np.float64)
                        a = x / x.reshape(F, -1).sum(1)[:, None, None]
                        enr = lambda t, m: a[t][m].sum() / (m.sum() / (H * W))  # noqa: B023 - used within the same iteration
                        rr.append(np.mean([enr(t, gen_obj[t]) for t, _ in pairs]) / np.mean([enr(t, gen_obj[u]) for t, u in pairs]))
                    tr[si, b] = np.mean(rr)
        gtrack[label] = tr.round(3).tolist()
    out["generatedTracking"], out["generatedPairs"] = gtrack, len(pairs)
    # single heads, input side (per-head maps exist for the hidden-frame object at 6 steps)
    hm = c.array("head_maps")
    hmg = [int(g) for g in np.load(str(c.path / "logs.npz"))["attn_groups_head_map_groups"]]
    heads = np.zeros((len(c.steps["head_maps"]), 30, 12))
    for si in range(len(c.steps["head_maps"])):
        for b in range(30):
            x = np.mean([np.asarray(hm[si, b, hmg.index(c.gid(0, f, OBJECT))], np.float64) for f in c.hidden], 0)  # (12, 21, 30, 52)
            p = x / x.reshape(12, -1).sum(1)[:, None, None, None]                                                  # input side
            on = p[:, vis_in][:, inp_obj[vis_in]].sum(-1)                                                          # (12,)
            heads[si, b] = on / (inp_obj[vis_in].sum() / (F * H * W))
    out["headEnrichment"], out["headSteps"] = heads.round(3).tolist(), c.steps["head_maps"]
    out["meta"] = {"hidden": c.hidden, "inputVisible": vis_in, "pastGenerated": past_gen}
    result[name] = out

    # ---- print the answer
    si = c.steps["maps"].index(10)
    U = np.array(out["uniform"])
    print(f"\n===== {name}: hidden {c.hidden}, input frames with the object {vis_in[0]}-{vis_in[-1]}, earlier generated frames {past_gen[0]}-{past_gen[-1]}")
    print("   destination                              uniform | object queries, blocks 15-25 median (x uniform) | background queries | block 18 object")
    so, sb = np.array(out["share"]["object"])[si], np.array(out["share"]["background"])[si]
    for k, dname in enumerate(dest):
        print(f"   {dname:40s} {U[k]:.3f}  | {np.median(so[15:26, k]):.3f} ({np.median(so[15:26, k]) / U[k]:.2f}x) | "
              f"{np.median(sb[15:26, k]):.3f} ({np.median(sb[15:26, k]) / U[k]:.2f}x) | {so[18, k]:.3f} ({so[18, k] / U[k]:.2f}x)")
    tro = np.array(gtrack["object"])[si]; trb = np.array(gtrack["background"])[si]
    if pairs:
        print(f"   tracking in the generated video ({len(pairs)} pairs): object queries blocks 15-25 median {np.nanmedian(tro[15:26]):.2f}, "
              f"block 18 {tro[18]:.2f}; background {np.nanmedian(trb[15:26]):.2f}")
    else:
        print("   tracking in the generated video: not testable (the object hardly moves in the target view: no frame pairs with IoU < 0.2)")
    hs = c.steps["head_maps"].index(10); he = heads[hs]
    top = np.dstack(np.unravel_index(np.argsort(-he.ravel())[:6], he.shape))[0]
    print(f"   single heads, step 10, attention on the input object x its area: max {he.max():.1f}; heads above 2x: {int((he > 2).sum())} of 360; "
          f"top: " + ", ".join(f"b{b}h{h} {he[b, h]:.1f}" for b, h in top))
json.dump(result, open(_paths.ANALYSIS / "looking_back.json", "w"))
