"""What E3B's two interventions would touch, computed on the E3R maps (before any boosted clip exists).

Test 1 (`boost_b1_t3.5`): queries = generated frame-0 tokens at the input object's frame-0 position; at block 1 their
head-averaged mass on the input object's keys is read off the E3R one-hop map (value x the keys' share), the per-query
factor s = m*(1-p)/(p(1-m*)) that lifts it to the target mass is computed, and the lifted values are reported.
Test 2 (`localize_b23_t7`): on every generated frame 1-20 at blocks 2 and 3, the real selection
(`contiguous_queries_per_frame`: seeds >= max(0.5 x peak, 0.5 x even), growth >= 0.2 x peak, the heaviest
seed-containing 8-connected structure) is run on the map, the common factor per structure (`_common_scale`) that
lifts its mean to 7 x even is computed, and the frame's other tokens above even are the lowered set. Masks of the
chosen, lowered and untouched tokens per frame are packed for the page; also kept, for comparison, and the per-frame
numbers that step 1 of the page shows. Uses the head-averaged map as p (the run uses per-head p; the factors here are
the head-averaged approximation). Steps 0 and 10 (test 2 acts at steps 0-9; 10 is the nearest logged step outside).
Writes analysis/e3b_plan.json.
"""
import base64
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np
import torch

from vmem.analysis.e3m import Clip  # noqa: E402
from vmem.models.attention_scale import _common_scale, contiguous_queries_per_frame  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
STEPS = (0, 10)
T1 = {"block": 1, "target_ratio": 3.5}
T2 = {"blocks": (2, 3), "target_ratio": 7.0, "rest_ratio": 1.0, "high": 0.5, "low": 0.2, "floor_ratio": 1.0,
      "min_structure_ratio": 1.0}


def packed(mask):
    return base64.b64encode(np.packbits(np.asarray(mask, bool).reshape(-1))).decode()


def lifted(p, s):
    return s * p / (s * p + 1 - p)


out = {"steps": list(STEPS), "test1": T1, "test2": T2, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
        set_sizes = z["attn_groups_key_set_sizes"]
    F, h, w = c.frames, c.height, c.width
    P, S = F * h * w, 2 * F * h * w
    ref, inp = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    km = c.array("key_maps")
    share = int(set_sizes[0]) / S
    even = share
    case = out["cases"][name] = {"hidden": hidden, "keys": int(set_sizes[0]), "share": share,
                                 "masks": {"ref": packed(ref), "drawn": packed(drawn), "input": packed(inp)}, "byStep": {}}
    q1 = inp[0]                                                              # test 1's queries: frame 0, input object's position
    for step in STEPS:
        si = c.steps["key_maps"].index(step)
        res = case["byStep"][str(step)] = {}
        # ---- test 1: block 1, generated frame 0
        v = np.nan_to_num(np.asarray(km[si, T1["block"], 0, 0], np.float64))            # (h, w), x even
        p = np.clip(v * share, 1e-6, 1 - 1e-6)
        m_star = T1["target_ratio"] * share
        s = np.maximum(1.0, m_star * (1 - p) / (p * (1 - m_star)))
        after = lifted(p, s)
        res["test1"] = {"queryMask": packed(q1), "numQueries": int(q1.sum()), "targetMass": m_star,
                        "before": {"massMean": float(p[q1].mean()), "ratioMean": float(v[q1].mean()), "ratioRest": float(v[~q1].mean())},
                        "after": {"massMean": float(after[q1].mean()), "ratioMean": float(after[q1].mean() / share)},
                        "sMedian": float(np.median(s[q1])), "sMax": float(s[q1].max()),
                        "alreadyAbove": int((p[q1] >= m_star).sum())}
        # per-frame numbers for step 1 of the page (block 1): value at the frame-0 position, contrast, IoU of top readers
        rows = []
        for f in range(F):
            g = np.nan_to_num(np.asarray(km[si, T1["block"], 0, f], np.float64)); N = int(q1.sum())
            top = g >= np.sort(g.reshape(-1))[::-1][N - 1]
            rows.append({"frame": f, "atPos": float(g[q1].mean()), "rest": float(g[~q1].mean()),
                         "iouPos": float((top & q1).sum() / max(1, (top | q1).sum())), "peak": float(g.max())})
        res["test1"]["frames"] = rows
        # ---- test 2: blocks 2 and 3, generated frames 1-20
        res["test2"] = {}
        for b in T2["blocks"]:
            V = np.nan_to_num(np.asarray(km[si, b, 0, :F], np.float64))                 # (F, h, w), x even
            cand = torch.arange(h * w, F * h * w)
            mass = torch.as_tensor((V * share).reshape(-1), dtype=torch.float32)[cand]     # aligned with the candidates
            chosen, frames_of, rest = contiguous_queries_per_frame(
                mass, cand, h * w, h, w, high=T2["high"], low=T2["low"], floor=T2["floor_ratio"] * even,
                rest_above=T2["rest_ratio"] * even, min_mean=T2["min_structure_ratio"] * even)
            chosen_mask = np.zeros(P, bool); chosen_mask[chosen.numpy()] = True
            rest_mask = np.zeros(P, bool); rest_mask[rest.numpy()] = True
            per_frame = []
            m_star = T2["target_ratio"] * share
            for f in range(1, F):
                sel = chosen_mask.reshape(F, -1)[f]; low = rest_mask.reshape(F, -1)[f]
                g = V[f].reshape(-1); pf = np.clip(g * share, 1e-6, 1 - 1e-6)
                rec = {"frame": f, "peak": float(g.max()), "chosen": int(sel.sum()), "lowered": int(low.sum()),
                       "untouched": int(h * w - sel.sum() - low.sum())}
                if sel.any():
                    s_f = float(_common_scale(torch.as_tensor(pf[sel], dtype=torch.float64)[None], m_star)[0, 0])
                    rec.update({"s": s_f, "before": float(g[sel].mean()), "after": float(lifted(pf[sel], s_f).mean() / share),
                                "restBefore": float(g[low].mean()) if low.any() else None,
                                "restAfter": float(min(T2["rest_ratio"], g[low].mean())) if low.any() else None,
                                "iouRequested": float((sel & ref[f].reshape(-1)).sum() / max(1, (sel | ref[f].reshape(-1)).sum())),
                                "iouDrawn": float((sel & drawn[f].reshape(-1)).sum() / max(1, (sel | drawn[f].reshape(-1)).sum()))})
                per_frame.append(rec)
            res["test2"][str(b)] = {"chosen": packed(chosen_mask.reshape(F, h, w)), "lowered": packed(rest_mask.reshape(F, h, w)),
                                   "frames": per_frame, "targetMass": m_star, "restMass": T2["rest_ratio"] * even}
            n_sel = sum(r["chosen"] > 0 for r in per_frame)
            print(f"{name} step {step:2d} block {b}: {n_sel}/{F - 1} frames get a structure; chosen tokens/frame "
                  f"{np.mean([r['chosen'] for r in per_frame]):.0f}, lowered {np.mean([r['lowered'] for r in per_frame]):.0f}; "
                  f"structure before→after (x even) " + " ".join(f"{r['before']:.1f}→{r['after']:.1f}" for r in per_frame if r["chosen"] and r["frame"] in (1, 4, 8, 12, 16, 20)))
        t1 = res["test1"]
        print(f"{name} step {step:2d} test 1: {t1['numQueries']} queries, mass {t1['before']['massMean']:.3f} -> {t1['after']['massMean']:.3f} "
              f"(x even {t1['before']['ratioMean']:.2f} -> {t1['after']['ratioMean']:.2f}), s median {t1['sMedian']:.1f}, already above {t1['alreadyAbove']}")

(_paths.ANALYSIS / "e3b_plan.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3b_plan.json")
