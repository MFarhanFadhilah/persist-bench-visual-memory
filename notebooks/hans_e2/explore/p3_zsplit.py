"""EXPLORATORY, NOT pre-registered (28 Nov 2026, after Phase 3's and Phase 6's results): Phase 3's primary difference
split by Z_input (> 15 vs <= 15).

Why: Phase 6's exploratory split found its arm (Time-to-Move + 15/Z scale) helped where the scale shrank the camera
(Z_input > 15) and not where it enlarged it. Phase 3's arm (Time-to-Move, NO scale) lets us ask whether that split
follows depth itself rather than the scale: if Time-to-Move alone also helps only far objects, the Phase 6 split may
be about depth, not about shrinking.

Reads (aggregates printed only): Phase 3's tier-A results through hans_e1/p3_read.py's own functions (case means
over seeds 0-1, no track = 0), and Z_input from $E3M_RESULTS/p4/input_depth_all.csv (input-only, Phase 6's measure).
Tier A: compare only within Phase 3.

    python notebooks/hans_e2/explore/p3_zsplit.py --metrics ~/hans_e1_runpod/p3/metrics
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1 import load  # noqa: E402

P3 = load("p3_read.py")
D = 15.0


def main(argv=None) -> int:
    res = Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--depth", type=Path, default=res / "p4" / "input_depth_all.csv")
    a = ap.parse_args(argv)
    cs = P3.cases()
    m, missing = P3.case_means(P3.load_scores(a.metrics), cs.uid)
    if missing:
        raise SystemExit(f"missing clips: {missing}")
    z = pd.read_csv(a.depth, usecols=["uid", "Z_input", "s_in_range", "scale_at_edge", "frame0_state"])
    t = cs.merge(z, on="uid", how="left")
    t["side"] = t.Z_input.map(lambda v: "no Z_input" if pd.isna(v) else ("Z > 15" if v > D else "Z <= 15"))
    t["ok_like_p6"] = t.s_in_range.astype(str).eq("True") & ~t.scale_at_edge.astype(str).eq("True") \
        & t.frame0_state.eq("ok")
    out = [f"Phase 3 (tier A, ttm_3_7 - x1.0, case means over seeds 0-1), split by Z_input; n = {len(t)} cases", ""]
    groups = (("all Phase 3 cases", t), ("cases that would pass Phase 6's s / frame-0 filters", t[t.ok_like_p6]))
    for name, rows in groups:
        out.append(f"{name}:")
        for side, g in rows.groupby("side"):
            for metric in (P3.PRIMARY, "appearance_preservation_visible", "object_permanence_visible"):
                d = P3.paired(m, metric)
                d = d[d.index.isin(g.uid)]
                lo, hi = P3.bootstrap_ci(d)
                out.append(f"  {side:10s} {metric:34s} n {len(d):2d}  mean {d.mean():+.3f}  95% [{lo:+.3f}, {hi:+.3f}]"
                           + (f"  up/down/tied {int((d > 0).sum())}/{int((d < 0).sum())}/{int((d == 0).sum())}"
                              if metric == P3.PRIMARY else ""))
        out.append("")
    text = "\n".join(out)
    print(text)
    (Path(__file__).with_name("p3_zsplit.txt")).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
