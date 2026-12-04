"""Which failure scenario does each failing case match, block by block?

For every generated frame, the one-hop map (who reads the input object, x an average token) is scored as a signal:
  peak        the frame's largest value (no signal if below NONE x even)
  focus       the share of the frame's mass in its top 5% of tokens (0.05 = flat; localised if >= FOCUS)
  at right    the mean over the requested position (the reference footprint) and its enrichment over the frame mean;
              the distance from the map's mass centre to the footprint centre (tokens)
  at drawn    the same for where the output drew the object (the SAM2 track)
and classified: NONE (no signal anywhere), RIGHT (localised at the requested position), RIGHT-WEAK (at the requested
position but under WEAK x the kept case's value at that block and frame set), DRAWN (localised where the output
drew it instead), ELSEWHERE (localised, neither). Hidden frames and visible frames separately; steps 10 and 30; the
retrieving blocks and the early blocks of the tracking hypothesis. Writes analysis/e3r_scenarios.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "Ll9U": "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "YMZw": "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
STEPS = (0, 10, 30)
BLOCKS = tuple(range(30))
NONE, FOCUS, AT, NEAR, WEAK = 3.0, 0.25, 2.0, 5.0, 1 / 3


def score(v: np.ndarray, ref: np.ndarray, drawn: np.ndarray, ys, xs) -> dict:
    v = np.nan_to_num(v.astype(np.float64))
    tot = v.sum()
    top = np.sort(v.reshape(-1))[::-1]
    focus = float(top[:int(0.05 * v.size)].sum() / tot) if tot > 0 else 0.0
    cy, cx = (v * ys).sum() / tot, (v * xs).sum() / tot
    out = {"peak": float(v.max()), "focus": focus}
    for lab, m in (("ref", ref), ("drawn", drawn)):
        if m.any():
            out[lab] = float(v[m].mean()); out[lab + "Enrich"] = float(v[m].mean() / v.mean())
            out[lab + "Dist"] = float(np.hypot(cy - ys[m].mean(), cx - xs[m].mean()))
        else:
            out[lab] = out[lab + "Enrich"] = out[lab + "Dist"] = None
    return out


def classify(s: dict, kept_ref: float | None) -> str:
    if s["peak"] < NONE:
        return "NONE"
    localised = s["focus"] >= FOCUS
    at_ref = s["refEnrich"] is not None and s["refEnrich"] >= AT and s["refDist"] <= NEAR
    at_drawn = s["drawnEnrich"] is not None and s["drawnEnrich"] >= AT and s["drawnDist"] <= NEAR
    if at_ref:
        return "RIGHT-WEAK" if (kept_ref and s["ref"] < WEAK * kept_ref) else "RIGHT"
    if at_drawn:
        return "DRAWN"
    return "ELSEWHERE" if localised else "DIFFUSE"


out = {"steps": list(STEPS), "blocks": list(BLOCKS), "thresholds": {"none": NONE, "focus": FOCUS, "at": AT, "near": NEAR, "weak": WEAK},
       "cases": {}}
scores = {}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
        set_sizes = z["attn_groups_key_set_sizes"]
    F, h, w = c.frames, c.height, c.width
    ref, _ = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    km = c.array("key_maps")
    ys, xs = np.mgrid[0:h, 0:w]
    visible = [f for f in range(F) if f not in hidden and set_sizes[1 + f] > 0]
    scores[name] = {"hidden": hidden, "visible": visible, "s": {}}
    for step in STEPS:
        si = c.steps["key_maps"].index(step)
        for b in BLOCKS:
            K = np.asarray(km[si, b, 0], np.float32).reshape(2 * F, h, w)
            scores[name]["s"][(step, b)] = [score(K[f], ref[f], drawn[f], ys, xs) for f in range(F)]

for name in CASES:
    S = scores[name]
    case = out["cases"][name] = {"hidden": S["hidden"], "visible": S["visible"], "byStep": {}}
    print(f"\n===== {name}: hidden {S['hidden']}, visible (object in input) {S['visible'][0]}-{S['visible'][-1]}")
    for step in STEPS:
        rows = case["byStep"][str(step)] = []
        print(f"-- step {step}.  per frame set: classes | peak | focus | at requested spot (x even, enrich, dist) | at drawn spot")
        for b in BLOCKS:
            line = f"  block {b:2d}:"
            rec = {"block": b}
            for lab, frames in (("hidden", S["hidden"]), ("visible", S["visible"])):
                fs = [f for f in frames if f < 21]
                sc = [S["s"][(step, b)][f] for f in fs]
                kept_vals = [scores["kept"]["s"][(step, b)][f]["ref"] for f in (scores["kept"]["hidden"] if lab == "hidden" else scores["kept"]["visible"])]
                kept_ref = float(np.mean(kept_vals)) if kept_vals else None
                cls = [classify(s, kept_ref) for s in sc]
                counts = {k: cls.count(k) for k in ("RIGHT", "RIGHT-WEAK", "DRAWN", "ELSEWHERE", "DIFFUSE", "NONE") if cls.count(k)}
                def mean(k, sc=sc):
                    vals = [s[k] for s in sc if s[k] is not None]
                    return float(np.mean(vals)) if vals else float("nan")
                rec[lab] = {"classes": counts, "peak": mean("peak"), "focus": mean("focus"), "ref": mean("ref"), "refEnrich": mean("refEnrich"),
                            "refDist": mean("refDist"), "drawn": mean("drawn"), "drawnEnrich": mean("drawnEnrich"), "drawnDist": mean("drawnDist")}
                r = rec[lab]
                line += (f"  {lab[:3]}: {'/'.join(f'{k[:5]}{v}' for k, v in counts.items()):<24} pk {r['peak']:5.1f} fo {r['focus']:.2f} | "
                         f"{r['ref']:5.2f} {r['refEnrich']:4.1f}x {r['refDist']:4.1f} | {r['drawn']:5.2f} {r['drawnEnrich']:4.1f}x {r['drawnDist']:4.1f} ||")
            rows.append(rec)
            print(line)

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_scenarios.json").write_text(json.dumps(out))
print("\nwrote", _paths.ANALYSIS / "e3r_scenarios.json")
