"""The block ledger: one row per DiT block, three measurements, and the conclusion each row supports on its own.

Reads analysis/e3r_page.json (reading of the input object by the drawn object / at the requested spot, step 10),
analysis/e3r_depth.json (where the readers sit at step 0: input position, drawn position or requested position) and
analysis/e3m_scenarios_q.json (what the requested spot reads in E3M's maps: own spot, input object, which frames).
Writes analysis/ledger.json and site/ledger/index.html (ledger_template.html with the data inlined).
"""
import json
import statistics as _st
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)

A = _paths.ANALYSIS
page = json.load(open(A / "e3r_page.json"))
depth = json.load(open(A / "e3r_depth.json"))
qdir = json.load(open(A / "e3m_scenarios_q.json"))
hops = json.load(open(A / "e3r_hops.json"))
viz = json.load(open(A / "ledger_viz.json"))
plan = json.load(open(A / "e3b_plan.json"))
results = json.load(open(A / "e3b_results.json")) if (A / "e3b_results.json").exists() else {"clips": {}}
plan["clips"] = ([{"test": 1, "file": "lost_boost1.mp4", "title": "test 1: boosted at block 1",
                   "note": "the first read lifted to 3.5x even; same seed and prompt"}] if "boost1" in results["clips"] else []) + \
                ([{"test": 2, "file": "lost_boost2.mp4", "title": "test 2: localised and lifted at blocks 2-3",
                   "note": "one structure per frame lifted to 7x even, steps 0-9"}] if "boost2" in results["clips"] else [])
plan["results"] = results
# the boost audits (before/after mass per boosted call) from each condition's meta.json

OUTB = _paths.RESULTS / "outputs" / "E3B"
audits = {}
for cond, key in (("boost_b1_audit_s0", "boost1"), ("localize_b23_t7", "boost2")):
    mf = OUTB / cond / "Film_Animation_vwTFMeeFads_0000017_obj_0003_s0" / "meta.json"
    if not mf.exists():
        continue
    rec = json.load(open(mf))["record"]
    b = rec["hooks"]["ablation"]["boost"]; a = [e for e in (b.get("audit") or []) if not e.get("skipped")]
    if not a:
        continue
    audits[key] = {"condition": cond, "minutes": rec["minutes"], "commit": rec["git_commit"][:7], "earlyStop": rec.get("early_stop_step"),
                   "targetMass": b["target_mass"], "calls": len(a), "skipped": len(b["audit"]) - len(a),
                   "chosenBefore": _st.mean(e["chosen_before"] for e in a), "chosenAfter": _st.mean(e["chosen_after"] for e in a),
                   "afterMin": min(e["chosen_after_min"] for e in a), "afterMax": max(e["chosen_after_max"] for e in a),
                   "nChosen": [min(e["n_chosen"] for e in a), max(e["n_chosen"] for e in a)],
                   "restBefore": (_st.mean(e["rest_before"] for e in a if "rest_before" in e) if any("rest_before" in e for e in a) else None),
                   "restAfter": (_st.mean(e["rest_after"] for e in a if "rest_after" in e) if any("rest_after" in e for e in a) else None),
                   "restMass": b.get("selection", {}).get("rest_mass"),
                   "structures": (_st.mean(e["n_structures"] for e in a if "n_structures" in e) if any("n_structures" in e for e in a) else None),
                   "perCall": [{k: e.get(k) for k in ("step", "branch", "block", "n_chosen", "n_rest", "n_structures", "chosen_before", "chosen_after", "rest_before", "rest_after")} for e in a]}
plan["audits"] = audits
plan["psnr"] = json.load(open(A / "e3b_psnr.json")) if (A / "e3b_psnr.json").exists() else None
STEP = 10
CASES = ["kept", "lost", "Ll9U", "YMZw"]
FAIL = ["lost", "Ll9U", "YMZw"]


MARGIN = 0.05   # IoU: the two overlaps must differ by more than this to call a side


def side(d: dict) -> str:
    """'moved' when the frame's top-N readers overlap the drawn (output) footprint clearly more than the input object's
    own footprint - a camera-dependent placement has been applied; 'input' when the reverse; 'tie' otherwise."""
    if d["iouDrawn"] > d["iouInput"] + MARGIN:
        return "moved"
    if d["iouInput"] > d["iouDrawn"] + MARGIN:
        return "input"
    return "tie"


rows = []
for b in range(30):
    d1 = {c: page["cases"][c]["blocks"][page["cases"][c]["steps"].index(STEP)][b] for c in CASES}
    d2 = {c: depth["cases"][c]["byStep"]["0"][b] for c in CASES}
    d3 = {c: qdir["cases"][c]["byStep"][str(STEP)][b]["hidden"] for c in ("kept", "lost")}
    read = {c: d1[c]["drawnVis"] for c in CASES}
    at_req = {c: d1[c]["refHid"] for c in ("kept", "lost")}
    sides = {c: side(d2[c]) for c in CASES}
    n_moved = sum(s == "moved" for s in sides.values())
    own = {c: d3[c]["ownEnrich"] for c in ("kept", "lost")}
    onobj = {c: d3[c]["onObjectEnrich"] for c in ("kept", "lost")}
    start = {c: d3[c]["start"] for c in ("kept", "lost")}
    # ---- the conclusion this row supports on its own
    strength = ("strong" if read["kept"] >= 8 else "moderate" if read["kept"] >= 3 else "weak")
    lo, hi = min(read[c] for c in FAIL), max(read[c] for c in FAIL)
    # one short sentence: the read, the readers, and the requested spot's role when it has one
    if strength == "weak":
        s1 = f"hardly reads the input object ({read['kept']:.1f}× kept)"
    else:
        s1 = f"kept reads the input object {read['kept']:.1f}×, failures {lo:.1f}–{hi:.1f}×"
    POS = {"moved": "the final drawn position", "input": "the input object's screen position", "tie": "split between the two"}
    if n_moved == 3:
        s2 = "the generated tokens that read the input object sit at the final drawn position in all three failures"
    elif all(s == "input" for s in sides.values()):
        s2 = "the generated tokens that read the input object still sit at the input object's screen position in all three failures"
    else:
        s2 = "the generated tokens that read the input object sit at " + "; ".join(f"{POS[sides[c]]} in {c}" for c in FAIL)
    s3 = ""
    if own["kept"] >= 3:
        s3 = f"; requested spot reads its own screen position ({own['kept']:.1f}× vs {own['lost']:.1f}× lost)"
    elif onobj["kept"] >= 3:
        s3 = f"; requested spot reads the input object ({onobj['kept']:.1f}× vs {onobj['lost']:.1f}× lost)"
    parts = [s1[0].upper() + s1[1:] + "; " + s2 + s3 + "."]
    same = b in (0, 8, 27, 28)
    role = ("same-position" if same else "retrieval" if read["kept"] >= 8 else "anchoring" if own["kept"] >= 3
            else "placement" if b in (6, 9, 15) else "")
    # evidence: the frames where the maps show this row's claim most clearly
    fk, fl = page["cases"]["kept"]["frames"]["10"], page["cases"]["lost"]["frames"]["10"]
    vis = [f for f in range(1, 21) if f not in page["cases"]["kept"]["hidden"] and f not in page["cases"]["lost"]["hidden"]
           and fk[f]["drawn"][b] is not None and fl[f]["drawn"][b] is not None]
    f_vis = max(vis, key=lambda f: (fk[f]["drawn"][b] or 0) - (fl[f]["drawn"][b] or 0))
    f_hid = max(page["cases"]["kept"]["hidden"], key=lambda f: fk[f]["ref"][b] or 0)
    pf = depth["cases"]["lost"]["byStep"]["0"][b].get("perFrame", {})
    f_d2 = (max(pf, key=lambda f: abs(pf[f]["drawn"] - pf[f]["input"])) if pf else None)
    pk = depth["cases"]["kept"]["byStep"]["0"][b].get("perFrame", {})
    f_k2 = (max(pk, key=lambda f: pk[f]["drawn"]) if pk else None)
    evidence = {"d1": {"visibleFrame": f_vis, "keptVisible": fk[f_vis]["drawn"][b], "lostVisible": fl[f_vis]["drawn"][b],
                       "hiddenFrame": f_hid, "keptHidden": fk[f_hid]["ref"][b],
                       "lostHidden": (fl[f_hid]["ref"][b] if f_hid < 21 else None)},
                "d2": ({"frame": int(f_d2), **pf[f_d2]} if f_d2 else None),
                "d2kept": ({"frame": int(f_k2), **pk[f_k2]} if f_k2 else None),
                "d3": {c: viz["cases"][c]["d3"]["bestInputFrame"]["10"][b] for c in ("kept", "lost") if viz["cases"][c]["d3"]}}
    rows.append({"block": b, "read": read, "atRequested": at_req, "side": sides, "evidence": evidence,
                 "dist": {c: {k: d2[c][k] for k in ("drawn", "input", "requested")} for c in CASES},
                 "iou": {c: {"drawn": d2[c]["iouDrawn"], "input": d2[c]["iouInput"], "requested": d2[c]["iouRequested"]} for c in CASES},
                 "own": own, "onObject": onobj, "start": start, "sameTime": {c: d3[c]["sameTime"] for c in ("kept", "lost")},
                 "role": role, "conclusion": " ".join(parts)})

# hand-written conclusions where the numbers carry a sharper point than the template
OVERRIDE = {
    0: "First block: the generated tokens that read the input object sit at the input object's screen position; almost nothing is read yet.",
    3: "The anchoring block: kept's requested spot reads its own screen position in input frame 0 ({own_k:.1f}×, 0.66 on frames 0–2); lost's is weaker ({own_l:.1f}×) and smeared over all input frames. The generated tokens that read the input object sit at the requested spot in both kept and lost (IoU with the requested footprint 0.2–0.5 in every frame, hidden frames included); the failures have not gone wrong yet.",
    6: "Where lost goes wrong: its generated readers leave the requested spot (IoU 0.3–0.6 at blocks 1–5 → 0.1 here) for the position the clip will wrongly draw; kept's stay. Split in lost, at the drawn position in YMZw, still at the input object's position in Ll9U. Kept reads the input object {read_k:.1f}×, failures 1.5–2.8×.",
    8: "Same-position block: the generated tokens that read the input object are back at the input object's screen position in every failure, and the read collapses ({read_k:.1f}× kept).",
    10: "First strong read into the drawn object (kept {read_k:.1f}×, lost {read_l:.1f}×); the generated readers sit at the final drawn position in lost and YMZw (from blocks 9 and 10), in Ll9U still at the input object's screen position.",
    11: "Kept reads {read_k:.1f}×, lost {read_l:.1f}×; the generated readers sit at the final drawn position in lost and YMZw, split in Ll9U (until block 15).",
    18: "The retrieval block: kept {read_k:.1f}× into the drawn object, {req_k:.1f}× at the requested spot; lost {read_l:.1f}× into its drawn tower, {req_l:.1f}× at the requested spot, whose own reading lands 14 tokens from the input object. Normal strength, wrong target.",
    27: "Same-position block: the generated readers are back at the input object's screen position in lost and Ll9U (YMZw stays at the drawn position), read {read_k:.1f}× kept.",
    28: "Same-position block, weakest read of the second half ({read_k:.1f}× kept).",
}
for b, text in OVERRIDE.items():
    r = rows[b]
    rows[b]["conclusion"] = text.format(own_k=r["own"]["kept"], own_l=r["own"]["lost"], read_k=r["read"]["kept"], read_l=r["read"]["lost"],
                                        req_k=r["atRequested"]["kept"], req_l=r["atRequested"]["lost"],
                                        onobj_k=r["onObject"]["kept"], onobj_l=r["onObject"]["lost"])

ledger = {"step": STEP, "cases": CASES, "rows": rows, "depthFrames": {c: depth["cases"][c]["frames"] for c in CASES}, "hops": hops, "viz": viz, "plan": plan}
(A / "ledger.json").write_text(json.dumps(ledger, separators=(",", ":")))
site = _paths.SITE / "ledger"
site.mkdir(parents=True, exist_ok=True)
template = Path(__file__).with_name("ledger_template.html")
if template.exists():
    (site / "index.html").write_text(template.read_text().replace("/*DATA*/", json.dumps(ledger, separators=(",", ":")).replace("</", "<\\/")))
for r in rows:
    print(f"{r['block']:2d} | read k/l/L/Y {r['read']['kept']:5.1f} {r['read']['lost']:5.1f} {r['read']['Ll9U']:5.1f} {r['read']['YMZw']:5.1f} | "
          f"req k/l {r['atRequested']['kept']:5.1f} {r['atRequested']['lost']:5.1f} | side {' '.join(r['side'][c][0] for c in FAIL)} | "
          f"own k/l {r['own']['kept']:4.1f} {r['own']['lost']:4.1f} | obj k/l {r['onObject']['kept']:4.1f} {r['onObject']['lost']:4.1f} | start {r['start']['kept']:.2f} {r['start']['lost']:.2f}")
    print("     ", r["conclusion"])
print("wrote", A / "ledger.json", "and", site)
