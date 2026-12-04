"""hans_e1 Time-to-Move Phase 3 read-out: the registered confirmation rule (PREREG.md "Time-to-Move Phase 3").

Inputs: PersistBench's per-case results for each arm and seed (vmem.metrics.results.load_run on
<persist_root>/metrics/<run_name(EXPERIMENT, arm, seed)>), tower.py's checks (p3_<arm>_<uid>_s<seed>.json) and the
committed case tables (p3_selection.csv, p3_replacements.csv). Every number is tier A (qwen3vl-8b-local): never
compare it with tier B or the paper.

The rule, as registered:
  - unit = the case: each metric averaged over seeds {0, 1} for that case and arm;
  - primary = hidden-frame motion continuity, a missing value (no track) counted as 0;
  - CONFIRMED if the per-case difference ttm_3_7 - x1.0 of the primary is > 0 by a one-sided Wilcoxon
    signed-rank test at alpha 0.05 (zero differences dropped) AND its mean is > 0;
  - NO HARM if the mean per-case difference of visible-frame motion continuity, object permanence and appearance
    preservation is each >= -0.05;
  - verdict: confirmed + no harm -> "Time-to-Move confirmed"; confirmed + a guardrail fails -> "helps hidden
    frames, harms visible ones"; otherwise "not confirmed" (with the effect and a 95% bootstrap interval).
Secondary (reported, no verdict): hidden-frame permanence and appearance, the camera-follow labels from tower.py
and their changes x1.0 -> ttm_3_7, and the split by dev/spare and archive stratum.

Not registered, decided here (before any Phase 3 clip): a guardrail metric that is missing for a case in one arm
(e.g. no visible-frame track) is averaged over the cases where both arms have it; the count is printed.

    python experiments/08_scaling_ablations/scripts/p3_read.py --metrics <persist_root>/metrics --checks <tower checks dir> \
        [--out <dir>/p3_verdict.txt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT = "hans_e1_ttm_p3"
ARMS = ("x1.0", "ttm_3_7")
SEEDS = (0, 1)
N_CASES = 24
ALPHA = 0.05
SLACK = -0.05
PRIMARY = "motion_continuity_invisible"
GUARDRAILS = ("motion_continuity_visible", "object_permanence_visible", "appearance_preservation_visible")
SECONDARY = ("object_permanence_invisible", "appearance_preservation_invisible")
METRICS = (PRIMARY, *GUARDRAILS, *SECONDARY)
PRESENT, IOU, FOLLOW = 0.5, 0.15, 0.3            # tower.py: in place / camera follows the requested view
BOOT, BOOT_SEED = 10000, 5787
HERE = Path(__file__).parent


def check_name(arm: str, uid: str, seed: int) -> str:
    return f"p3_{arm}_{uid}_s{seed}"


def cases(selection: Path = HERE / "p3_selection.csv",
          replacements: Path = HERE / "p3_replacements.csv") -> pd.DataFrame:
    """The 24 Phase 3 cases (drawn + dev, with rule-(a/b/c) replacements applied): uid, source, stratum."""
    sel = pd.read_csv(selection, dtype=str, keep_default_na=False)
    rep = pd.read_csv(replacements, dtype=str, keep_default_na=False) if Path(replacements).exists() else None
    chosen = sel[(sel["source"] == "dev") | (sel["role"] == "drawn")].copy()
    if rep is not None and len(rep):
        for r in rep.itertuples():
            if r.uid not in set(chosen["uid"]):
                raise ValueError(f"replacement of {r.uid}, which is not a Phase 3 case")
            new = sel[sel["uid"] == r.replaced_by]
            if len(new) != 1:
                raise ValueError(f"replacement {r.replaced_by} is not in the selection table")
            chosen = pd.concat([chosen[chosen["uid"] != r.uid], new])
    chosen = chosen.drop_duplicates("uid")
    if len(chosen) != N_CASES:
        raise ValueError(f"{len(chosen)} Phase 3 cases, expected {N_CASES}")
    return chosen[["uid", "source", "stratum"]].reset_index(drop=True)


def load_scores(metrics_dir: Path) -> pd.DataFrame:
    """One row per (arm, seed, uid) with the six metrics; a run that is missing gives no rows."""
    from vmem.metrics.pipeline import run_name
    from vmem.metrics.results import load_run

    frames = []
    for arm in ARMS:
        for seed in SEEDS:
            d = Path(metrics_dir) / run_name(EXPERIMENT, arm, seed)
            if not d.exists():
                continue
            t = load_run(d)
            tiers = set(t["scorer_tier"].dropna()) if "scorer_tier" in t else set()
            if tiers - {"A"}:
                raise ValueError(f"{d}: scorer tier {tiers}, Phase 3 is registered as tier A")
            frames.append(t.assign(arm=arm, seed=seed)[["arm", "seed", "uid", *METRICS]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["arm", "seed", "uid", *METRICS])


def case_means(scores: pd.DataFrame, uids) -> tuple[pd.DataFrame, list[str]]:
    """Per (uid, arm): seed means; the primary's missing values count as 0 first. Also the list of missing clips."""
    s = scores.copy()
    s[PRIMARY] = s[PRIMARY].fillna(0.0)
    have = set(zip(s["arm"], s["seed"], s["uid"]))
    missing = [f"{a}/s{k}/{u}" for a in ARMS for k in SEEDS for u in uids if (a, k, u) not in have]
    m = s[s["uid"].isin(list(uids))].groupby(["uid", "arm"])[list(METRICS)].mean()
    return m, missing


def paired(m: pd.DataFrame, metric: str) -> pd.Series:
    """ttm_3_7 - x1.0 per case, over cases where both arms have the metric."""
    w = m[metric].unstack("arm")
    if not set(ARMS) <= set(w.columns):
        return pd.Series(dtype=float)
    return (w[ARMS[1]] - w[ARMS[0]]).dropna()


def wilcoxon_greater(d: pd.Series) -> float:
    from scipy.stats import wilcoxon

    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz, alternative="greater", zero_method="wilcox").pvalue)


def bootstrap_ci(d: pd.Series, n: int = BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    v = d.to_numpy()
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def verdict(m: pd.DataFrame, missing: list[str]) -> tuple[str, dict]:
    d = paired(m, PRIMARY)
    p, mean, ci = wilcoxon_greater(d), float(d.mean()) if len(d) else float("nan"), bootstrap_ci(d)
    confirmed = p < ALPHA and mean > 0
    guards, lines = {}, []
    for g in GUARDRAILS:
        dg = paired(m, g)
        ok = len(dg) > 0 and float(dg.mean()) >= SLACK
        guards[g] = {"mean": float(dg.mean()) if len(dg) else float("nan"), "n": len(dg), "ok": ok}
    harmless = all(v["ok"] for v in guards.values())
    if confirmed and harmless:
        call = "Time-to-Move confirmed"
    elif confirmed:
        failed = ", ".join(g for g, v in guards.items() if not v["ok"])
        call = f"helps hidden frames, harms visible ones ({failed})"
    else:
        call = "not confirmed"
    if missing:
        lines.append(f"MISSING {len(missing)} clip scores (verdict not final): " + ", ".join(missing[:8])
                     + (" ..." if len(missing) > 8 else ""))
    lines.append(f"primary ({PRIMARY}, no track = 0), case means over seeds, ttm_3_7 - x1.0: mean {mean:+.3f}, "
                 f"95% bootstrap [{ci[0]:+.3f}, {ci[1]:+.3f}], n = {len(d)} cases, "
                 f"{int((d > 0).sum())} up / {int((d < 0).sum())} down / {int((d == 0).sum())} tied; "
                 f"one-sided Wilcoxon p = {p:.4f} (needs < {ALPHA}) -> {'CONFIRMED' if confirmed else 'not confirmed'}")
    for g, v in guards.items():
        lines.append(f"guardrail {g}: mean difference {v['mean']:+.3f} over {v['n']} cases (needs >= {SLACK}) -> "
                     f"{'ok' if v['ok'] else 'FAIL'}")
    lines.append(f"\nRegistered Phase 3 verdict: {call}." + (" (Incomplete: see MISSING.)" if missing else ""))
    return "\n".join(lines), {"call": call, "p": p, "mean": mean, "ci": ci, "guards": guards, "n": len(d)}


def camera_label(check: dict) -> str:
    placed = (check.get("present_hidden") or 0) >= PRESENT and (check.get("iou_hidden") or 0) >= IOU
    if placed:
        return "kept"
    return "camera failure" if (check.get("iou_visible") or 0) < FOLLOW else "lost"


def camera_table(checks_dir: Path, uids) -> pd.DataFrame:
    rows = []
    for u in uids:
        for k in SEEDS:
            labels = {}
            for a in ARMS:
                f = Path(checks_dir) / f"{check_name(a, u, k)}.json"
                labels[a] = camera_label(json.loads(f.read_text())) if f.exists() else "missing"
            rows.append({"uid": u, "seed": k, **labels})
    return pd.DataFrame(rows)


def report(m: pd.DataFrame, missing: list[str], cs: pd.DataFrame, cam: pd.DataFrame | None) -> str:
    text, _ = verdict(m, missing)
    out = [text, "", "Secondary (not part of the verdict):"]
    for s in SECONDARY:
        ds = paired(m, s)
        out.append(f"  {s}: mean difference {ds.mean():+.3f} over {len(ds)} cases with both arms")
    d = paired(m, PRIMARY).rename("primary_diff")
    split = cs.set_index("uid").join(d)
    for col in ("source", "stratum"):
        g = split.groupby(col)["primary_diff"].agg(["count", "mean"])
        out.append(f"\n  primary difference by {col}:\n" + g.round(3).to_string())
    if cam is not None and len(cam):
        out.append("\n  camera-follow labels per clip (x1.0 rows -> ttm_3_7 columns):")
        out.append(pd.crosstab(cam[ARMS[0]], cam[ARMS[1]]).to_string())
    out.append("\n  per-case means (x1.0 | ttm_3_7):")
    out.append(m.unstack("arm").round(3).to_string())
    out.append("\nAll scores tier A (qwen3vl-8b-local); never compare with tier B or the paper's numbers.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics", type=Path, required=True, help="<persist_root>/metrics")
    ap.add_argument("--checks", type=Path, help="tower.py checks (p3_<arm>_<uid>_s<seed>.json)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cs = cases()
    m, missing = case_means(load_scores(a.metrics), cs["uid"])
    cam = camera_table(a.checks, cs["uid"]) if a.checks else None
    text = report(m, missing, cs, cam)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
