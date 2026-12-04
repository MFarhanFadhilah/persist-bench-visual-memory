"""hans_e1 Phase 6 read-out: the registered rule (PREREG.md "Phase 6: depth-matched camera scale + masked-start
guidance, confirmation on PersistBench"), through p3_read.py's own functions.

Inputs: PersistBench's per-case results for each arm (vmem.metrics.results.load_run on
<persist_root>/metrics/<run_name(hans_e1_ttm_p6, arm, 0)>), each clip's meta.json (for its session id, `pod_id`),
tower.py's checks (p6_<arm>_<uid>_s0.json) and the committed slots (p6_slots.csv: the 20 cases in use). Every
number is tier A (qwen3vl-8b-local, bf16 on the A100): compare only the two Phase 6 arms, never with Phase 3, tier B or
the paper.

The rule, as registered (p3_read.py's case_means / paired / wilcoxon_greater / bootstrap_ci / verdict, with arms
x1.0 and ttm_masked_scale and seed 0, N = 20):
  - primary = hidden-frame motion continuity, a missing value (no track) counted as 0;
  - CONFIRMED if the per-case difference ttm_masked_scale - x1.0 is > 0 by a one-sided Wilcoxon signed-rank test at
    alpha 0.05 (zero differences dropped) AND its mean is > 0;
  - NO HARM if the mean per-case difference of visible-frame motion continuity, object permanence and appearance
    preservation is each >= -0.05 (a guardrail missing for a case in one arm: averaged over the cases with both,
    count reported);
  - verdict: confirmed + no harm -> "ttm_masked_scale confirmed"; confirmed + a guardrail fails -> "helps hidden
    frames, harms visible ones" (which); otherwise "not confirmed" (effect and 95% bootstrap interval).
Registered sensitivity analysis (reported next to the verdict, not part of it): the primary test repeated on the
same-session pairs only (both clips with one pod_id); the pairs from different sessions are listed. The GPU type of
every clip (meta.json gpu_type) is listed; any clip not on the main type is named (amendment of 27 Nov 2026).
Secondary (reported, no verdict): hidden-frame permanence and appearance; camera-follow labels from tower.py and
their changes x1.0 -> ttm_masked_scale; the primary difference by path stratum, by category and by factor
(15 / Z_input > 1: camera moves enlarged; < 1: shrunk).

    python experiments/08_scaling_ablations/scripts/p6/p6_read.py --metrics <persist_root>/metrics --outputs <persist_root>/outputs \
        --checks <tower checks dir> [--out <dir>/p6_verdict.txt]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HANS_E1 = HERE.parent
SLOTS = HERE / "p6_slots.csv"
EXPERIMENT = "hans_e1_ttm_p6"
ARMS = ("x1.0", "ttm_masked_scale")
SEEDS = (0,)
N_CASES = 20
CALL = "ttm_masked_scale confirmed"


def _p3_read():
    """A private copy of p3_read.py with Phase 6's experiment, arms, seed and check names: its functions, unchanged,
    then run on Phase 6's runs (p3_read itself is left as it is)."""
    spec = importlib.util.spec_from_file_location("hans_e1_p3_read_for_p6", HANS_E1 / "p3_read.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.EXPERIMENT, m.ARMS, m.SEEDS, m.N_CASES = EXPERIMENT, ARMS, SEEDS, N_CASES
    m.check_name = lambda arm, uid, seed: f"p6_{arm}_{uid}_s{seed}"
    return m


P3 = _p3_read()


def cases(slots: Path = SLOTS) -> pd.DataFrame:
    """The 20 cases in use: uid, slot, block, category, path_stratum, factor_side (> 1 / < 1)."""
    t = pd.read_csv(slots, dtype={"uid": str})
    t = t[t["slot"] <= N_CASES].sort_values("slot").reset_index(drop=True)
    if len(t) != N_CASES or not t["uid"].is_unique:
        raise ValueError(f"{len(t)} cases in use in {slots}, expected {N_CASES} distinct")
    t["factor_side"] = ["> 1 (camera moves enlarged)" if f > 1 else "< 1 (shrunk)" for f in t["factor"]]
    return t[["uid", "slot", "block", "category", "path_stratum", "factor", "factor_side"]]


def phase6_text(text: str) -> str:
    """p3_read.verdict's wording, named for Phase 6 (the numbers and the rule are untouched)."""
    return (text.replace("Time-to-Move confirmed", CALL).replace("ttm_3_7 - x1.0", "ttm_masked_scale - x1.0")
            .replace("case means over seeds", "seed 0").replace("Registered Phase 3 verdict",
                                                               "Registered Phase 6 verdict"))


# ------------------------------------------------------------------ sessions
def sessions(outputs: Path, uids) -> pd.DataFrame:
    """Per case: the pod_id (session id) of each arm's clip, from its meta.json; same_session if both are known and
    equal."""
    rows = []
    for u in uids:
        row = {"uid": u}
        for a in ARMS:
            f = Path(outputs) / EXPERIMENT / a / f"{u}_s0" / "meta.json"
            rec = json.loads(f.read_text())["record"] if f.is_file() else {}
            row[a], row[f"gpu {a}"] = rec.get("pod_id"), rec.get("gpu_type")
        row["same_session"] = bool(row[ARMS[0]]) and row[ARMS[0]] == row[ARMS[1]]
        rows.append(row)
    return pd.DataFrame(rows)


def gpu_types(ses: pd.DataFrame) -> str:
    """The GPU type of every clip (amendment of 27 Nov 2026: one A100 type for all 40); any other type is named."""
    g = pd.concat([ses[["uid", f"gpu {a}"]].rename(columns={f"gpu {a}": "gpu"}).assign(arm=a) for a in ARMS])
    counts = g["gpu"].fillna("unknown").value_counts()
    line = "GPU types (one type registered for all clips): " + ", ".join(f"{k} x{v}" for k, v in counts.items())
    if len(counts) <= 1:
        return line
    main = counts.index[0]
    odd = g[g["gpu"].fillna("unknown") != main]
    return line + "\n  clips not on " + main + ": " + ", ".join(f"{r.arm}/{r.uid}" for r in odd.itertuples())


def same_session_primary(m: pd.DataFrame, ses: pd.DataFrame) -> tuple[str, dict]:
    d = P3.paired(m, P3.PRIMARY)
    keep = set(ses.loc[ses["same_session"], "uid"])
    ds = d[d.index.isin(keep)]
    cross = ses.loc[~ses["same_session"], "uid"].tolist()
    p, ci = P3.wilcoxon_greater(ds), P3.bootstrap_ci(ds)
    mean = float(ds.mean()) if len(ds) else float("nan")
    lines = ["Registered sensitivity analysis (same-session pairs only; not part of the verdict):"]
    if not cross:
        lines.append(f"  every pair's two clips come from one session ({len(ses)} pairs): this is the primary analysis")
    else:
        lines.append(f"  {len(cross)} pair(s) from different sessions (or a missing meta.json), left out: "
                     + ", ".join(cross))
    lines.append(f"  primary, ttm_masked_scale - x1.0, over {len(ds)} same-session cases: mean {mean:+.3f}, 95% "
                 f"bootstrap [{ci[0]:+.3f}, {ci[1]:+.3f}], {int((ds > 0).sum())} up / {int((ds < 0).sum())} down / "
                 f"{int((ds == 0).sum())} tied; one-sided Wilcoxon p = {p:.4f}")
    return "\n".join(lines), {"n": len(ds), "mean": mean, "ci": ci, "p": p, "cross": cross}


# ------------------------------------------------------------------ report
def report(m: pd.DataFrame, missing: list[str], cs: pd.DataFrame, ses: pd.DataFrame,
           cam: pd.DataFrame | None) -> str:
    text, _ = P3.verdict(m, missing)
    out = [phase6_text(text), "", same_session_primary(m, ses)[0], "", gpu_types(ses), "",
           "Secondary (not part of the verdict):"]
    for s in P3.SECONDARY:
        ds = P3.paired(m, s)
        out.append(f"  {s}: mean difference {ds.mean():+.3f} over {len(ds)} cases with both arms")
    d = P3.paired(m, P3.PRIMARY).rename("primary_diff")
    split = cs.set_index("uid").join(d)
    for col in ("path_stratum", "category", "factor_side"):
        g = split.groupby(col)["primary_diff"].agg(["count", "mean"])
        out.append(f"\n  primary difference by {col}:\n" + g.round(3).to_string())
    if cam is not None and len(cam):
        out.append("\n  camera-follow labels per clip (x1.0 rows -> ttm_masked_scale columns):")
        out.append(pd.crosstab(cam[ARMS[0]], cam[ARMS[1]]).to_string())
    out.append("\n  sessions (pod_id per arm):")
    out.append(ses.to_string(index=False))
    out.append("\n  per-case values (x1.0 | ttm_masked_scale):")
    out.append(m.unstack("arm").round(3).to_string())
    out.append("\nAll scores tier A (qwen3vl-8b-local, bf16 on the A100): compare only these two arms; never with "
               "Phase 3, tier B or the paper's numbers.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics", type=Path, required=True, help="<persist_root>/metrics")
    ap.add_argument("--outputs", type=Path, required=True, help="<persist_root>/outputs (clips' meta.json)")
    ap.add_argument("--checks", type=Path, help="tower.py checks (p6_<arm>_<uid>_s0.json)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cs = cases()
    m, missing = P3.case_means(P3.load_scores(a.metrics), cs["uid"])
    ses = sessions(a.outputs, cs["uid"])
    cam = P3.camera_table(a.checks, cs["uid"]) if a.checks else None
    text = report(m, missing, cs, ses, cam)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
