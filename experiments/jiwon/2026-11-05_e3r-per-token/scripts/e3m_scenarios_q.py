"""The failure scenarios in the other direction, from E3M's maps: query = the generated object region at the
requested position (the reference footprint), keys = every token of both videos. Kept and lost only (E3S saved no maps).

Per generated frame with object tokens, from the region's head-averaged map over the input video:
  share on input      how much of the region's attention goes to the input video at all
  on object           share on the input object's tokens (all input frames) and its enrichment over the tokens' share
  focus               share of the input-half mass in its top 5% of tokens (0.05 = flat; localised if >= FOCUS)
  distance            mass-weighted distance (tokens) from the per-input-frame centre of the attention to the input
                      object's centre in that frame, over the input frames that show the object; and the share of the
                      input-half mass in input frames that do not show the object
  own spot            share on the region's own screen footprint across the input frames (minus the input object) and
                      its enrichment (the position-matched reading of finding 24)
  frames              share by input frame: the first three, the same-time frame, the last three that show the object
Classes: NONE (not on the object, not localised), ON-OBJECT (enrichment >= AT, within NEAR tokens of the object),
ON-OBJECT-WEAK (also under WEAK x kept's enrichment), OWN-SPOT (localised at the region's own position instead),
ELSEWHERE (localised, neither), DIFFUSE. Writes analysis/e3m_scenarios_q.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import OBJECT, Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
STEPS = (0, 10, 30)
BLOCKS = tuple(range(30))
FOCUS, AT, NEAR, WEAK = 0.25, 3.0, 5.0, 1 / 3


def score(a_in: np.ndarray, inp_obj: np.ndarray, spot: np.ndarray, f: int, visible: list[int], total: float, ys, xs) -> dict:
    """a_in: (F, h, w) the region's attention over the input video; inp_obj: (F, h, w) the input object; spot: (h, w)."""
    F = a_in.shape[0]
    m_in = a_in.sum()
    on_obj = (a_in * inp_obj).sum()
    n_keys = 2 * a_in.size
    top = np.sort(a_in.reshape(-1))[::-1]
    focus = float(top[:int(0.05 * a_in.size)].sum() / m_in)
    dist, wsum, off = 0.0, 0.0, 0.0
    for t in range(F):
        m = a_in[t].sum()
        if inp_obj[t].any():
            cy, cx = (a_in[t] * ys).sum() / m, (a_in[t] * xs).sum() / m
            dist += m * np.hypot(cy - ys[inp_obj[t]].mean(), cx - xs[inp_obj[t]].mean()); wsum += m
        else:
            off += m
    own = spot[None] & ~inp_obj
    own_share = (a_in * own).sum() / m_in
    by_frame = a_in.sum((1, 2)) / m_in
    return {"shareInput": float(m_in / total), "onObject": float(on_obj / m_in),
            "onObjectEnrich": float((on_obj / total) / (inp_obj.sum() / n_keys)),
            "focus": focus, "dist": float(dist / wsum) if wsum else None, "offObjectFrames": float(off / m_in),
            "ownShare": float(own_share), "ownEnrich": float(own_share / (own.sum() / a_in.size)),
            "start": float(by_frame[:3].sum()), "sameTime": float(by_frame[f]) if f < F else None,
            "last": float(by_frame[visible[-3:]].sum())}


def classify(s: dict, kept_enrich: float | None) -> str:
    on = s["onObjectEnrich"] >= AT and s["dist"] is not None and s["dist"] <= NEAR
    if on:
        return "ON-OBJECT-WEAK" if (kept_enrich and s["onObjectEnrich"] < WEAK * kept_enrich) else "ON-OBJECT"
    if s["focus"] >= FOCUS:
        return "OWN-SPOT" if s["ownEnrich"] >= AT else "ELSEWHERE"
    return "NONE" if s["onObjectEnrich"] < 2 else "DIFFUSE"


out = {"steps": list(STEPS), "blocks": list(BLOCKS), "cases": {}}
scores = {}
for name, uid in CASES.items():
    c = Clip.load(str(_paths.OUT / f"{uid}_s0"))
    F, h, w = c.frames, c.height, c.width
    _, inp_obj = c.object_grids()
    tg = c.token_group[:F * h * w].reshape(F, h, w)
    maps = c.array("maps")
    ys, xs = np.mgrid[0:h, 0:w]
    visible = [t for t in range(F) if inp_obj[t].any()]
    frames = [f for f in range(F) if c.sizes[c.gid(0, f, OBJECT)] > 0]
    scores[name] = {"hidden": [f for f in c.hidden if f in frames], "visible": [f for f in frames if f not in c.hidden], "s": {}}
    for step in STEPS:
        si = c.steps["maps"].index(step)
        for b in BLOCKS:
            d = {}
            for f in frames:
                g = c.gid(0, f, OBJECT)
                a = np.asarray(maps[si, b, g], np.float64)
                d[f] = score(a[F:], inp_obj, tg[f] == g, f, visible, a.sum(), ys, xs)
            scores[name]["s"][(step, b)] = d

for name in CASES:
    S = scores[name]
    case = out["cases"][name] = {"hidden": S["hidden"], "visible": S["visible"], "byStep": {}}
    print(f"\n===== {name} (query = object region at the requested position; keys = all tokens): hidden {S['hidden']}, visible {S['visible'][0]}-{S['visible'][-1]}")
    for step in STEPS:
        rows = case["byStep"][str(step)] = []
        print(f"-- step {step}: classes | share on input | on input object (share, enrich) | focus | dist | off-object frames | own spot enrich | start / same / last")
        for b in BLOCKS:
            rec = {"block": b}
            line = f"  block {b:2d}:"
            for lab in ("hidden", "visible"):
                fs = S[lab]
                sc = [S["s"][(step, b)][f] for f in fs]
                kept_vals = [scores["kept"]["s"][(step, b)][f]["onObjectEnrich"] for f in scores["kept"][lab]]
                kept_enrich = float(np.mean(kept_vals)) if kept_vals else None
                cls = [classify(s, kept_enrich) for s in sc]
                counts = {k: cls.count(k) for k in ("ON-OBJECT", "ON-OBJECT-WEAK", "OWN-SPOT", "ELSEWHERE", "DIFFUSE", "NONE") if cls.count(k)}

                def mean(k, sc=sc):
                    vals = [s[k] for s in sc if s[k] is not None]
                    return float(np.mean(vals)) if vals else float("nan")
                r = rec[lab] = {"classes": counts, **{k: mean(k) for k in sc[0]}}
                tags = "/".join(f"{k.replace('ON-OBJECT', 'OBJ')[:8]}{v}" for k, v in counts.items())
                line += (f"  {lab[:3]}: {tags:<22} {r['shareInput']:.2f} | "
                         f"{r['onObject']:.2f} {r['onObjectEnrich']:5.1f}x | {r['focus']:.2f} | {r['dist']:4.1f} | {r['offObjectFrames']:.2f} | "
                         f"{r['ownEnrich']:4.1f}x | {r['start']:.2f} {r['sameTime']:.2f} {r['last']:.2f} ||")
            rows.append(rec)
            print(line)

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3m_scenarios_q.json").write_text(json.dumps(out))
print("\nwrote", _paths.ANALYSIS / "e3m_scenarios_q.json")
