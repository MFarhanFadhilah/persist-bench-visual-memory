"""hans_e2 E2-S read-out (drafts/E2-S.md; NOT registered yet): Phase 6's rule, through p3_read.py's own functions.

Two comparisons, each against x1.0 on the same cases, each at one-sided alpha 0.025 (Bonferroni over the two):
  A. shrink_15_over_Z - x1.0         B. ttm_masked_shrink - x1.0
Primary population: the SHRINK side (Z_input > 15, factor < 1), where the scale changes the camera. On the unchanged
side (Z_input <= 15) the shrink arm IS the x1.0 clip by construction (factor 1, same inputs, seed and session), so its
scores are copied from x1.0 there; B on that side is Time-to-Move with masked start alone, reported as secondary.
Per comparison (p3_read.verdict, unchanged): CONFIRMED if the one-sided Wilcoxon p < 0.025 and the mean difference
> 0 (primary = hidden motion continuity, no track = 0); NO HARM if the mean differences of visible motion continuity,
visible permanence and visible appearance are each >= -0.05. Secondary: the same on all cases, by path stratum, by
factor side; hidden permanence and appearance. Tier A only (qwen3vl-8b-local): compare only E2-S's own arms.

Two-arm variant (drafts/E2-S.md, "Variant E2-S2"): --two-arm reads only B (ttm_masked_shrink - x1.0) at one-sided
alpha 0.05, primary population the shrink side, the same guardrails and secondaries.

    python notebooks/hans_e2/e2s/e2s_read.py --metrics <persist_root>/metrics [--two-arm] [--out <dir>/e2s_verdict.txt]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HANS_E1 = HERE.parents[1] / "hans_e1"
SLOTS = HERE / "e2s_slots.csv"
EXPERIMENT = "hans_e2_e2s"
X1, SHRINK, TTM = "x1.0", "shrink_15_over_Z", "ttm_masked_shrink"
ALPHA = 0.025
SEEDS = (0,)


def p3(arms: tuple[str, str], n_cases: int, alpha: float | None = None):
    """A private copy of hans_e1/p3_read.py set to E2-S's experiment, one comparison and alpha (p3_read unchanged)."""
    spec = importlib.util.spec_from_file_location(f"hans_e1_p3_read_e2s_{arms[1]}", HANS_E1 / "p3_read.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.EXPERIMENT, m.ARMS, m.SEEDS, m.N_CASES, m.ALPHA = EXPERIMENT, arms, SEEDS, n_cases, alpha or ALPHA
    return m


def cases(slots: Path = SLOTS) -> pd.DataFrame:
    t = pd.read_csv(slots, dtype={"uid": str})
    t = t[t["block"].notna()].sort_values("slot").reset_index(drop=True)
    return t[["uid", "slot", "block", "category", "path_stratum", "factor_side", "factor"]]


def with_copied_shrink(scores: pd.DataFrame, cs: pd.DataFrame) -> pd.DataFrame:
    """Unchanged-side cases: the shrink arm's scores are the x1.0 clip's (factor 1: the same clip by construction)."""
    unchanged = set(cs.loc[cs.factor_side == "unchanged", "uid"])
    if set(scores.loc[scores.arm == SHRINK, "uid"]) & unchanged:
        raise ValueError("a shrink clip was generated for a factor-1 case: the runbook should not do that")
    copy = scores[(scores.arm == X1) & scores.uid.isin(unchanged)].assign(arm=SHRINK)
    return pd.concat([scores, copy], ignore_index=True)


def comparison(scores: pd.DataFrame, cs: pd.DataFrame, arm: str, subset: str, alpha: float | None = None
               ) -> tuple[str, dict]:
    use = cs if subset == "all" else cs[cs.factor_side == subset]
    m = p3((X1, arm), len(use), alpha)
    mm, missing = m.case_means(scores[scores.arm.isin([X1, arm])], use["uid"])
    text, info = m.verdict(mm, missing)
    call = info["call"].replace("Time-to-Move confirmed", f"{arm} confirmed")
    text = text.replace("ttm_3_7 - x1.0", f"{arm} - x1.0").replace("case means over seeds", "seed 0") \
        .replace("Registered Phase 3 verdict", f"E2-S verdict ({arm}, {subset} side)") \
        .replace("Time-to-Move confirmed", f"{arm} confirmed")
    return text, {**info, "call": call}


def report(scores: pd.DataFrame, cs: pd.DataFrame, two_arm: bool = False) -> str:
    s = scores if two_arm else with_copied_shrink(scores, cs)
    arms, alpha = ((TTM,), 0.05) if two_arm else ((SHRINK, TTM), ALPHA)
    out = [f"E2-S{'2 (two arms)' if two_arm else ''} read-out, experiment {EXPERIMENT}, seed 0, tier A; one-sided "
           f"alpha {alpha} per comparison", ""]
    for arm in arms:
        text, _ = comparison(s, cs, arm, "shrink", alpha)
        out += [f"== PRIMARY: {arm} vs x1.0, shrink side (Z_input > 15)", text, ""]
    out.append("== Secondary (no verdict)")
    for arm in arms:
        for subset in ("all", "unchanged"):
            if arm == SHRINK and subset == "unchanged":
                continue                                   # identical clips by construction
            text, info = comparison(s, cs, arm, subset, alpha)
            out.append(f"{arm}, {subset}: mean {info['mean']:+.3f} [{info['ci'][0]:+.3f}, {info['ci'][1]:+.3f}], "
                       f"n {info['n']}, p {info['p']:.4f}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--two-arm", action="store_true", help="variant E2-S2: x1.0 vs ttm_masked_shrink only, alpha 0.05")
    a = ap.parse_args(argv)
    cs = cases()
    loader = p3((X1, SHRINK), len(cs))
    loader.ARMS = (X1, TTM) if a.two_arm else (X1, SHRINK, TTM)
    text = report(loader.load_scores(a.metrics), cs, a.two_arm)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
