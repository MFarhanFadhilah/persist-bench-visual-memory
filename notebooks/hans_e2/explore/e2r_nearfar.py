"""EXPLORATORY, NOT pre-registered (28 Nov 2026, after E2-R's result): split E2-R's two-sided depth term into its
near side and far side.

E2-R's registered two-sided term |log depth0 - log 15| treats near and far the same. Here the same registered model
(scripts/e2r_analyse.py: primary terms + one depth term set) gets two terms instead:
  near = max(0, log 15 - log depth0)   (depth0 < 15)      far = max(0, log depth0 - log 15)   (depth0 > 15)
on the same 360 reliable-depth cases, tier B, video bootstrap 2,000, seed 0. Aggregates only.

    python notebooks/hans_e2/explore/e2r_nearfar.py --scores data/raw/per_case_scores.csv
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import e2r_analyse as ea  # noqa: E402
from e1 import REPO  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=REPO / "data" / "raw" / "per_case_scores.csv")
    a = ap.parse_args(argv)
    c, _ = ea.cohort(ea.assemble(a.scores))
    med = float(np.median(np.log(c.path)))                  # the same centring as the registered run
    rel = c[c.reliable & c.depth0.gt(0)].copy()
    lz = np.log(rel.depth0) - math.log(ea.D_ASSUMED)
    rel["near_log15"] = np.maximum(0.0, -lz)
    rel["far_log15"] = np.maximum(0.0, lz)
    m = ea.logit_model(rel, "rcm_op_inv", med, extra=["near_log15", "far_log15"])
    lines = ["E2-R near/far split (EXPLORATORY, after E2-R's result; tier B, video bootstrap 2,000, seed 0)",
             f"n {m['n']} ({m['lost']} lost, {m['videos']} videos); depth0 < 15: {int((lz < 0).sum())}, "
             f"> 15: {int((lz > 0).sum())}; fit {m['fit']}"]
    for j, name in ((5, "near (log 15 - log depth0, depth0 < 15)"), (6, "far (log depth0 - log 15, depth0 > 15)")):
        ci = m["CI"][f"b_extra_{j}"]
        lines.append(f"  {name}: {m[f'b_extra_{j}']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] -> "
                     f"{m.get(f'reading_extra_{j}', '-')}")
    text = "\n".join(lines)
    print(text)
    Path(__file__).with_name("e2r_nearfar.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
