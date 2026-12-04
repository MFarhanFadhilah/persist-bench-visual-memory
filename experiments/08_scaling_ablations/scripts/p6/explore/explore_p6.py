"""hans_e1 Phase 6, exploratory (decided after the result; not part of the registered verdict).

1. Proxy check: tower.py's hidden-frame placement (iou_hidden, present_hidden, in-place rule present_hidden >= 0.5 and
   iou_hidden >= 0.15) against PersistBench's motion_continuity_invisible (MC_inv, no track = 0), per clip (40) and per
   paired difference (20, ttm_masked_scale - x1.0).
2. Power: bootstrap simulation from the 20 paired MC_inv differences (and from the 11 factor < 1 cases alone): draw n
   differences with replacement, apply the registered rule (one-sided Wilcoxon p < 0.05 AND mean > 0), 2,000 draws,
   seed 0, at n = 20, 30, 40, 60.

Scores are loaded and paired with p6_read.py's own functions (and so p3_read.py's). Prints aggregate numbers only.
Tier A: compare only the two Phase 6 arms.

    python experiments/08_scaling_ablations/scripts/p6/explore/explore_p6.py --metrics ~/e3m_results/p6/pod/p6/metrics \
        --checks ~/e3m_results/p6/pod/p6/checks
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P6_DIR = Path(__file__).resolve().parent.parent
NS = (20, 30, 40, 60)
DRAWS = 2000
SEED = 0
ALPHA = 0.05


def _p6_read():
    spec = importlib.util.spec_from_file_location("hans_e1_p6_read_for_explore", P6_DIR / "p6_read.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P6 = _p6_read()
P3 = P6.P3


def tower(checks: Path, uids) -> pd.DataFrame:
    """Per (uid, arm): iou_hidden and present_hidden (never tracked -> 0, as the primary's no track = 0), in_place."""
    rows = []
    for arm in P6.ARMS:
        for uid in uids:
            c = json.loads((checks / f"{P3.check_name(arm, uid, 0)}.json").read_text())
            iou = c.get("iou_hidden")
            pres = c.get("present_hidden")
            iou = 0.0 if iou is None or not np.isfinite(iou) else float(iou)
            pres = 0.0 if pres is None or not np.isfinite(pres) else float(pres)
            rows.append(
                {
                    "uid": uid,
                    "arm": arm,
                    "iou_hidden": iou,
                    "present_hidden": pres,
                    "in_place": pres >= 0.5 and iou >= 0.15,
                }
            )
    return pd.DataFrame(rows).set_index(["uid", "arm"])


def confirms(d: np.ndarray) -> bool:
    return d.mean() > 0 and P3.wilcoxon_greater(pd.Series(d)) < ALPHA


def power(d: pd.Series, n: int, rng: np.random.Generator) -> float:
    v = d.to_numpy()
    return float(np.mean([confirms(rng.choice(v, size=n, replace=True)) for _ in range(DRAWS)]))


def report(m: pd.DataFrame, tw: pd.DataFrame, cs: pd.DataFrame) -> str:
    j = tw.join(m[P3.PRIMARY].rename("mc_inv"), how="inner")
    out = [f"Proxy check ({len(j)} clips; tower iou_hidden/present_hidden NaN -> 0):"]
    r, p = spearmanr(j["iou_hidden"], j["mc_inv"])
    out.append(f"  Spearman(iou_hidden, MC_inv) over {len(j)} clips: rho = {r:+.3f} (p = {p:.3g})")
    g = j.groupby("in_place")["mc_inv"].agg(["count", "mean"])
    out.append(
        "  MC_inv by in-place rule: "
        + "; ".join(
            f"{'in place' if k else 'not in place'} n = {int(v['count'])}, mean {v['mean']:.3f}"
            for k, v in g.iterrows()
        )
    )
    w = j.unstack("arm")
    a0, a1 = P6.ARMS
    dt = w["iou_hidden"][a1] - w["iou_hidden"][a0]
    dm = w["mc_inv"][a1] - w["mc_inv"][a0]
    r2, p2 = spearmanr(dt, dm)
    both = (dt != 0) & (dm != 0)
    agree = (np.sign(dt) == np.sign(dm))[both]
    out.append(
        f"  paired differences ({a1} - {a0}, {len(dt)} cases): Spearman(d iou_hidden, d MC_inv) = {r2:+.3f} "
        f"(p = {p2:.3g}); same sign in {int(agree.sum())}/{int(both.sum())} = {agree.mean():.0%} "
        f"(cases with a zero difference in either excluded: {int((~both).sum())})"
    )
    d = P3.paired(m, P3.PRIMARY)
    shrunk = d[d.index.isin(cs.loc[cs["factor"] < 1, "uid"])]
    out.append(
        f"\nPower (bootstrap from the observed differences; rule: one-sided Wilcoxon p < {ALPHA} and mean > 0; "
        f"{DRAWS} draws, seed {SEED}):"
    )
    for label, src in (
        (f"all {len(d)} cases (mean {d.mean():+.3f})", d),
        (f"factor < 1 only, {len(shrunk)} cases (mean {shrunk.mean():+.3f})", shrunk),
    ):
        rng = np.random.default_rng(SEED)
        out.append(f"  {label}: " + ", ".join(f"n = {n}: {power(src, n, rng):.2f}" for n in NS))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--checks", type=Path, required=True)
    a = ap.parse_args(argv)
    cs = P6.cases()
    m, missing = P3.case_means(P3.load_scores(a.metrics), cs["uid"])
    if missing:
        raise SystemExit(f"missing clips: {missing}")
    print(report(m, tower(a.checks, cs["uid"]), cs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
