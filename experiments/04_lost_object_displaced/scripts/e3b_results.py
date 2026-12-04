"""E3B results: each boosted clip of the lost case against the unboosted baseline (E3R).

Per clip (whichever of E3B's conditions has landed and been tracked with track_output_object.py):
  track    per latent frame: drawn tokens, IoU of the drawn object with the requested footprint, x-centres; the
           pre-registered outcomes (mean IoU over latent frames 4-14, hidden frames 15-20 with >= 30 drawn tokens)
  data2    per block at step 0 (and 10, 30): IoU of the frame's top-N readers of the input object with the requested
           / the clip's own drawn / the input object's footprint (the ledger's Data 2, for this clip)
  data1    per block and step: the mean reading of the input object by the generated frame-0 tokens at the input
           object's position (test 1's queries) and by the requested footprint in frames 1-14 and 15-20
  frames   per frame at blocks 1, 2, 3, 6, 9, 18 (step 10): value at the frame-0 position / requested footprint, and
           the IoU of the top readers with the requested footprint - baseline and boosted side by side
Writes analysis/e3b_results.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

LOST = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
CLIPS = {"baseline": ("E3R/baseline", "lost"), "boost1": ("E3B/boost_b1_t3.5", "lost_boost1"),
         "boost2": ("E3B/localize_b23_t7", "lost_boost2")}
STEPS = (0, 10, 30)
BLOCKS = (1, 2, 3, 6, 9, 18)
VISIBLE, HIDDEN = list(range(4, 15)), list(range(15, 21))


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


out = {"steps": list(STEPS), "blocks": list(BLOCKS), "clips": {}}
for name, (run, mask_name) in CLIPS.items():
    path = _paths.RESULTS / "outputs" / run / f"{LOST}_s0"
    mask_file = _paths.MASKS / f"{mask_name}.npz"
    if not path.exists() or not mask_file.exists():
        print(f"{name}: not available yet ({path.exists()=}, {mask_file.exists()=})")
        continue
    c = Clip.load(str(path))
    hidden = list(c.hidden)                       # from the head-map groups (hop_maps' own key is only in E3R's logs)
    F, h, w = c.frames, c.height, c.width
    ref, inp = c.object_grids()
    drawn = np.load(mask_file)["grid"]
    km = c.array("key_maps")
    steps = c.steps["key_maps"]
    ys, xs = np.mgrid[0:h, 0:w]
    q1 = inp[0]
    track = []
    for f in range(F):
        d, r = drawn[f], ref[f]
        track.append({"frame": f, "drawn": int(d.sum()), "iouRequested": iou(d, r),
                      "xDrawn": float(xs[d].mean()) if d.any() else None, "xRequested": float(xs[r].mean()) if r.any() else None})
    clip = out["clips"][name] = {
        "hidden": hidden, "track": track,
        "outcome": {"iouVisible": float(np.mean([track[f]["iouRequested"] for f in VISIBLE])),
                    "hiddenWithObject": int(sum(track[f]["drawn"] >= 30 for f in HIDDEN)),
                    "lastFrameDrawn": max([f for f in range(F) if track[f]["drawn"] >= 30], default=None)},
        "data2": {}, "data1": {}, "frames": {}}
    for step in STEPS:
        if step not in steps:
            continue
        si = steps.index(step)
        rows = []
        for b in range(30):
            jr = jd = ji = 0.0
            n = 0
            for f in range(1, F):
                g = np.nan_to_num(np.asarray(km[si, b, 0, f], np.float64))
                N = int(max(drawn[f].sum(), inp[f].sum(), ref[f].sum()))
                if N == 0:
                    continue
                top = g >= np.sort(g.reshape(-1))[::-1][N - 1]
                jr += iou(top, ref[f]); jd += iou(top, drawn[f]); ji += iou(top, inp[f]); n += 1
            rows.append({"requested": jr / n, "drawn": jd / n, "input": ji / n})
        clip["data2"][str(step)] = rows
        d1 = []
        for b in range(30):
            v0 = np.nan_to_num(np.asarray(km[si, b, 0, 0], np.float64))
            vis = [np.nan_to_num(np.asarray(km[si, b, 0, f], np.float64))[ref[f]].mean() for f in range(1, 15) if ref[f].any()]
            hid = [np.nan_to_num(np.asarray(km[si, b, 0, f], np.float64))[ref[f]].mean() for f in hidden if ref[f].any()]
            d1.append({"frame0AtPos": float(v0[q1].mean()), "requestedVisible": float(np.mean(vis)), "requestedHidden": float(np.mean(hid))})
        clip["data1"][str(step)] = d1
        if step == 10:
            per = {}
            for b in BLOCKS:
                rows = []
                for f in range(F):
                    g = np.nan_to_num(np.asarray(km[si, b, 0, f], np.float64))
                    N = int(max(ref[f].sum(), q1.sum()))
                    top = g >= np.sort(g.reshape(-1))[::-1][N - 1]
                    rows.append({"atPos": float(g[q1].mean()), "atRequested": float(g[ref[f]].mean()) if ref[f].any() else None,
                                 "iouRequested": iou(top, ref[f]), "peak": float(g.max())})
                per[str(b)] = rows
            clip["frames"] = per
    o = clip["outcome"]
    print(f"{name}: IoU(visible 4-14) {o['iouVisible']:.3f}, hidden frames with the object {o['hiddenWithObject']}/6, "
          f"last frame drawn {o['lastFrameDrawn']}; block 18 Data 2 (step 0) requested/drawn/input "
          + "/".join(f"{clip['data2']['0'][18][k]:.2f}" for k in ("requested", "drawn", "input")))

(_paths.ANALYSIS / "e3b_results.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3b_results.json")
