"""What the E3G oracle would touch, computed on the E3R maps before any oracle clip exists.

E3G: at blocks 18 (and 15-22), every step, the generated tokens where the REQUESTED view has the object (the
reference mask - an oracle, AGENTS.md rule 12 deliberately broken for a sanity check) have their attention on the
input object's keys lifted to a target mass; the frame's other tokens that read the input object above even are
lowered to even (the replace term). Per block and step this script reports, for the lost case:
  - the oracle queries per frame, their current head-averaged mass on the keys (from the one-hop key map, value x the
    keys' share), the factor s each needs, and how many already reach the target;
  - the rest set: tokens above even outside the footprint, their mass before and after, and how much of it is the
    wrongly-drawn tower (SAM2 track of the E3R lost clip);
and, for the target, kept's own mass at its requested footprint at the same blocks (kept is the reference level).
The run uses per-head masses; the head-averaged numbers here approximate the factors. Writes analysis/e3g_plan.json.
"""
import base64
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
BLOCKS = tuple(range(15, 23))
STEPS = (0, 10, 30)
REST_RATIO = 1.0


def packed(mask):
    return base64.b64encode(np.packbits(np.asarray(mask, bool).reshape(-1))).decode()


out = {"blocks": list(BLOCKS), "steps": list(STEPS), "restRatio": REST_RATIO, "cases": {}}
level = {}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    F, h, w = c.frames, c.height, c.width
    with np.load(c.path / "logs.npz") as z:
        keys = int(z["attn_groups_key_set_sizes"][0])
    share = keys / (2 * F * h * w)
    ref, _ = c.object_grids()
    km = c.array("key_maps")
    level[name] = {}
    for step in STEPS:
        si = c.steps["key_maps"].index(step)
        for b in BLOCKS:
            V = np.nan_to_num(np.asarray(km[si, b, 0, :F], np.float64))          # (F, h, w) x even
            level[name][(step, b)] = float((V[ref] * share).mean())                # mean mass at the footprint
    out["cases"][name] = {"keys": keys, "share": share, "refTokens": ref.reshape(F, -1).sum(1).tolist(),
                          "massAtFootprint": {f"{s}_{b}": level[name][(s, b)] for s in STEPS for b in BLOCKS}}

# the target: kept's own mass at its requested footprint at block 18 (mean over the three steps)
target_mass = float(np.mean([level["kept"][(s, 18)] for s in STEPS]))
lost = out["cases"]["lost"]
lost_share = lost["share"]
target_ratio = target_mass / lost_share
out["target"] = {"mass": target_mass, "ratioForLost": target_ratio,
                 "keptAt18": {str(s): level["kept"][(s, 18)] for s in STEPS}}
print(f"kept's mass at its requested footprint, block 18, steps {STEPS}: "
      + " ".join(f"{level['kept'][(s, 18)]:.3f}" for s in STEPS) + f" -> target mass {target_mass:.3f} "
      f"= {target_ratio:.2f}x even for lost (share {lost_share:.4f})")

c = Clip.load(str(OUT / f"{CASES['lost']}_s0"))
F, h, w = c.frames, c.height, c.width
ref, _ = c.object_grids()
drawn = np.load(_paths.MASKS / "lost.npz")["grid"]
km = c.array("key_maps")
rest_mass = REST_RATIO * lost_share
lost["byStep"] = {}
for step in STEPS:
    si = c.steps["key_maps"].index(step)
    rows = {}
    for b in BLOCKS:
        V = np.nan_to_num(np.asarray(km[si, b, 0, :F], np.float64))
        p = np.clip(V * lost_share, 1e-6, 1 - 1e-6)
        s = np.maximum(1.0, target_mass * (1 - p) / (p * (1 - target_mass)))
        rest = (~ref) & (p > rest_mass)
        frames = []
        for f in range(F):
            q = ref[f]
            r = rest[f]
            frames.append({"frame": f, "queries": int(q.sum()), "before": float(p[f][q].mean()) if q.any() else None,
                           "sMedian": float(np.median(s[f][q])) if q.any() else None,
                           "alreadyAbove": int((p[f][q] >= target_mass).sum()),
                           "rest": int(r.sum()), "restBefore": float(p[f][r].mean()) if r.any() else None,
                           "restOnDrawn": int((r & drawn[f]).sum())})
        rows[str(b)] = {"frames": frames, "rest": packed(rest), "queriesBefore": float(p[ref].mean()),
                        "sMedian": float(np.median(s[ref])), "sMax": float(s[ref].max()),
                        "restCount": int(rest.sum()), "restBefore": float(p[rest].mean()) if rest.any() else None,
                        "restOnDrawnShare": float((rest & drawn).sum() / max(1, rest.sum()))}
        if b in (15, 18, 22):
            R = rows[str(b)]
            print(f"lost step {step:2d} block {b}: {int(ref.sum())} oracle queries, mass {R['queriesBefore']:.3f} -> "
                  f"{target_mass:.3f} (factor median {R['sMedian']:.1f}, max {R['sMax']:.0f}); rest lowered: "
                  f"{R['restCount']} tokens at {R['restBefore'] or 0:.3f} -> {rest_mass:.3f}, "
                  f"{100 * R['restOnDrawnShare']:.0f}% of them on the drawn (wrong) tower")
    lost["byStep"][str(step)] = rows
lost["masks"] = {"ref": packed(ref), "drawn": packed(drawn)}
(_paths.ANALYSIS / "e3g_plan.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3g_plan.json")
