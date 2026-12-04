"""Phase 4, step 4: camera distributions on the primary eligible cohort, and the two bucket thresholds.

Reads only p4/analysis/eligible.csv, distance_limit_cases.csv and object_depth.csv (cameras and masks; no score).
Buckets (guide step 4):
  has_long_displacement   path > 10 pose units (provisional, near ReCamMaster's training range)
  has_drastic_rotation    max_target_turn_deg > 30 (the requested camera's own turning)
If fewer than 10% of the cohort falls on either side of a cut-off, that bucket switches to the top quartile.
Histograms -> p4/analysis/hist_<column>.png.

    python experiments/08_scaling_ablations/scripts/p4/scripts/camera_distributions.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

P4 = Path(__file__).resolve().parents[1]
QUANTILES = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
COLUMNS = ["path", "max_target_turn_deg", "M_15_deg", "P_deg", "offcentre0_deg"]
BUCKETS = {"has_long_displacement": ("path", 10.0), "has_drastic_rotation": ("max_target_turn_deg", 30.0)}
MIN_SIDE = 0.10


def bucket_threshold(x: pd.Series, cut: float, min_side: float = MIN_SIDE) -> dict:
    """The fixed cut-off, or the top quartile if fewer than `min_side` of the cases fall on either side."""
    above = float((x > cut).mean())
    switched = above < min_side or above > 1 - min_side
    thr = float(x.quantile(0.75)) if switched else cut
    return {"cut": cut, "share_above_cut": above, "switched_to_top_quartile": switched, "threshold": thr,
            "share_in_bucket": float((x > thr).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=P4 / "analysis")
    a = ap.parse_args()
    e = pd.read_csv(a.analysis / "eligible.csv", usecols=["subset", "uid", "eligible", "dir_primary", "dir_dominant"])
    g = pd.read_csv(a.analysis / "distance_limit_cases.csv",
                    usecols=["subset", "uid", "path", "max_target_turn_deg", "M_15_deg", "P_deg", "offcentre0_deg"])
    d = pd.read_csv(a.analysis / "object_depth.csv", usecols=["subset", "uid", "depth0", "reliable"])
    t = e[e.eligible].merge(g, on=["subset", "uid"]).merge(d, on=["subset", "uid"], how="left")
    t["depth0_reliable"] = t.depth0.where(t.reliable.fillna(False).astype(bool))
    print(f"primary eligible cohort: {len(t)} cases ({int(t.depth0_reliable.notna().sum())} with reliable depth)\n")
    cols = COLUMNS + ["depth0_reliable"]
    q = t[cols].quantile(QUANTILES)
    q.index = [f"{int(x * 100)}%" for x in QUANTILES]
    print(q.round(3).to_string(), "\n")
    for name, (col, cut) in BUCKETS.items():
        b = bucket_threshold(t[col], cut)
        print(f"{name}: {col} > {cut:g}: {b['share_above_cut']:.1%} of cases; "
              + (f"SWITCHED to top quartile ({col} > {b['threshold']:.3g}, {b['share_in_bucket']:.1%})"
                 if b["switched_to_top_quartile"] else "kept"))
    print("\ndir_primary:", t.dir_primary.value_counts().to_dict())
    print("dir_dominant:", t.dir_dominant.value_counts().to_dict())
    print(pd.crosstab(t.dir_primary, t.dir_dominant, margins=True).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for col in cols:
        x = t[col].dropna()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        logx = col in ("path", "depth0_reliable")
        bins = np.geomspace(max(x.min(), 1e-3), x.max(), 40) if logx else 40
        ax.hist(x, bins=bins, color="#4a6fa5")
        if logx:
            ax.set_xscale("log")
        for name, (bcol, cut) in BUCKETS.items():
            if bcol == col:
                ax.axvline(cut, color="#c0392b", lw=1, label=f"{name} cut {cut:g}")
                ax.legend(fontsize=8)
        ax.set_xlabel(col + (" (pose units)" if col in ("path", "depth0_reliable") else ""))
        ax.set_ylabel("cases")
        ax.set_title(f"{col}: primary eligible cohort (n = {len(x)})", fontsize=9)
        fig.tight_layout()
        fig.savefig(a.analysis / f"hist_{col}.png", dpi=110)
        plt.close(fig)
    print(f"\nhistograms: {a.analysis}/hist_<column>.png")


if __name__ == "__main__":
    main()
