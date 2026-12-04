"""Do early blocks anchor each region to its own spot at the start of the input?

From the saved head-averaged maps (all 63 generated-side regions, steps 0/10/30): for every block, generated frame and
region (object, background), how the region's attention to the input at its own screen position (its footprint, minus
the input's object) is spread over the 21 input frames - its centre of mass and its share in the first three input
frames, both per token so that the spot's changing size (the object moving through it) does not weigh in - next to the
same for the input's object. The background region of the same frame has the same rotary
distances to every input frame, so it is the control for "the first input frames are simply the nearest".
Also the strips for the page (generated frame 18's object region at blocks 3, 4 and 18, step 10) and, from the E3K
tracks, how far the object's position moves under each cut. Writes analysis/early_blocks.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
STEPS = (0, 10, 30)
STRIP_BLOCKS = (3, 4, 18)
TO_EVEN_SHARE, DECADES = 2.0, 3.3          # as in build_explorer.py
START = (0, 1, 2)


def enc(v):
    return np.where(v <= 1, 0, np.clip(np.round(1 + 254 * np.log10(np.maximum(v, 1)) / DECADES), 1, 255)).astype(np.uint8)


out = {"steps": list(STEPS), "stripBlocks": list(STRIP_BLOCKS), "start": list(START), "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(_paths.OUT / f"{uid}_s0"))
    maps, F = c.array("maps"), c.frames
    gen_obj, inp_obj = c.object_grids()
    tg = c.token_group[:F * c.height * c.width].reshape(F, c.height, c.width)
    case = out["cases"][name] = {"hidden": c.hidden, "inputVisible": c.input_visible, "byStep": {}}
    for step in STEPS:
        si = c.steps["maps"].index(step)
        res = {}
        for kind, label in ((OBJECT, "object"), (BACKGROUND, "background")):
            com = np.full((30, F), np.nan)           # [block, generated frame]: centre of mass over input frames
            start = np.full((30, F), np.nan)          # share of the own-spot reading in input frames 0-2
            com_obj = np.full((30, F), np.nan)        # the same for the reading of the input's object
            for f in range(F):
                g = c.gid(0, f, kind)
                if c.sizes[g] == 0:
                    continue
                spot = tg[f] == g                                        # the region's footprint on screen
                own = spot[None] & ~inp_obj                              # (21, h, w) per input frame
                a = np.asarray(maps[si, :, g, F:], np.float64)           # (30 blocks, 21 input frames, h, w)
                n_own, n_obj = own.sum((-1, -2)), inp_obj.sum((-1, -2))
                w_own = (a * own[None]).sum((-1, -2)) / np.maximum(n_own, 1)       # (30, 21) attention per token
                w_own[:, n_own == 0] = 0
                w_obj = (a * inp_obj[None]).sum((-1, -2)) / np.maximum(n_obj, 1)
                w_obj[:, n_obj == 0] = 0
                t = np.arange(F)
                com[:, f] = (w_own * t).sum(1) / w_own.sum(1)
                start[:, f] = w_own[:, list(START)].sum(1) / w_own.sum(1)
                if w_obj.sum() > 0:
                    com_obj[:, f] = (w_obj * t).sum(1) / np.maximum(w_obj.sum(1), 1e-12)
            res[label] = {"com": com.tolist(), "start": start.tolist(), "comObject": com_obj.tolist()}
        # hidden frame 18's object region: per input frame, attention on its own spot and on the object (x area read)
        g = c.gid(0, 18, OBJECT)
        spot = tg[18] == g
        a = TO_EVEN_SHARE * np.asarray(maps[si, :, g, F:], np.float64)
        tot = a.sum((-1, -2))
        own = spot[None] & ~inp_obj
        area = c.height * c.width
        res["frame18"] = {
            "own": ((a * own[None]).sum((-1, -2)) / tot / np.maximum(own.sum((-1, -2)), 1)[None] * area).tolist(),
            "object": np.where(inp_obj.sum((-1, -2))[None] > 0, (a * inp_obj[None]).sum((-1, -2)) / tot
                               / np.maximum(inp_obj.sum((-1, -2)), 1)[None] * area, np.nan).tolist(),
            "shareOwn": ((a * own[None]).sum((-1, -2)) / tot.sum(1, keepdims=True)).tolist(),
        }
        if step == 10:
            res["strip"] = {str(b): [__import__("base64").b64encode(enc(a[b, t]).tobytes()).decode() for t in range(F)]
                            for b in STRIP_BLOCKS}
            res["footprint"] = __import__("base64").b64encode(np.packbits(spot.reshape(-1)).tobytes()).decode()
        case["byStep"][step] = res
        o, b = res["object"], res["background"]
        for blk in (3, 4, 18):
            print(f"{name} step {step:2d} block {blk:2d}: own-spot reading, centre over input frames - object region "
                  f"{np.nanmean(o['com'][blk]):.1f} (frame 18: {o['com'][blk][18]:.1f}), background {np.nanmean(b['com'][blk]):.1f}; "
                  f"share in input frames 0-2: object {np.nanmean(o['start'][blk]):.2f}, background {np.nanmean(b['start'][blk]):.2f} "
                  f"(even spread {len(START) / F:.2f})")

# E3K: does the object's position move when the middle blocks are cut?
U = CASES["kept"]
cent = {}
for cond in ("baseline", "cut_b18", "cut_b15_25", "random_b15_25"):
    z = np.load(_paths.MASKS / f"e3k_{cond}.npz")
    m = np.unpackbits(z["masks"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    frames = [int(f) for f in z["tracked_video_frames"]]
    cent[cond] = [(np.argwhere(m[f]).mean(0) if m[f].any() else np.full(2, np.nan)) for f in frames]
    if cond == "baseline":
        base_masks = [m[f] for f in frames]
    else:
        cent[cond + "_iou"] = [float((m[f] & base_masks[i]).sum() / max(1, (m[f] | base_masks[i]).sum())) for i, f in enumerate(frames)]
shift = {cond: [float(np.linalg.norm(cent[cond][i] - cent["baseline"][i])) for i in range(len(frames))]
         for cond in ("cut_b18", "cut_b15_25", "random_b15_25")}
out["e3k"] = {"frames": frames, "shiftPx": shift, "iou": {k: cent[k + "_iou"] for k in shift},
              "baselineCentroid": [list(map(float, x)) for x in cent["baseline"]]}
for cond, s in shift.items():
    hid = s[16:21]
    print(f"E3K {cond}: object centre moved {np.mean(hid):.1f} px on average in hidden frames (max {np.max(hid):.1f}); "
          f"overlap with the baseline's object {np.mean(out['e3k']['iou'][cond][16:21]):.2f}")
(_paths.ANALYSIS / "early_blocks.json").write_text(json.dumps(out, separators=(",", ":")).replace("NaN", "null"))
