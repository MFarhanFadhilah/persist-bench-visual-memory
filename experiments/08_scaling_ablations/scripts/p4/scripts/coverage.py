"""Phase 4, steps 3d-3e: reliable-depth coverage and the gate inputs, per cohort (cameras and masks only).

Reads p4/analysis/eligible.csv, distance_limit_cases.csv and object_depth.csv; no score file. The loss rates are the
published overall static rates from experiments/06_path_length_archive/scripts/archive_check_summary.txt (1 - rcm_success by direction),
written here as constants, never computed from scores.

    python experiments/08_scaling_ablations/scripts/p4/scripts/coverage.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

P4 = Path(__file__).resolve().parents[1]
LOSS = {"forward": 1 - 0.631, "backward": 1 - 0.819}     # archive_check_summary.txt, static, by direction
CONDITIONS = ["constrained", "in_front", "angle_ge_5_noise", "reproj_lt_2", "cond_lt_1e+06", "stable_10px_x1.5"]
COHORTS = {  # name: (eligibility column, depth variant suffix, parallax column)
    "primary": ("eligible", "", "P_deg"),
    "incl_border": ("eligible_incl_border", "_incl_border", "P_deg_incl_border"),
    "with_pose_jump": ("eligible_with_pose_jump", "", "P_deg"),
}


def iqr_log(v: pd.Series) -> float:
    return float(np.subtract(*np.quantile(np.log(v), [0.75, 0.25]))) if len(v) else np.nan


def gate_inputs(c: pd.DataFrame, dep: str) -> pd.DataFrame:
    rows = []
    for dr in ("forward", "backward"):
        x = c[c.dir_primary == dr]
        r = x[x.rel]
        rows.append({"dir": dr, "n_eligible": len(x), "n_reliable": len(r), "coverage": round(len(r) / len(x), 3),
                     "videos": r.video.nunique(), "IQR_log_path": round(iqr_log(r.path), 3),
                     "IQR_log_depth": round(iqr_log(r[dep]), 3), "exp_lost": round(len(r) * LOSS[dr], 1),
                     "exp_kept": round(len(r) * (1 - LOSS[dr]), 1), "depth_lt_15": int((r[dep] < 15).sum()),
                     "depth_gt_30": int((r[dep] > 30).sum()), "median_depth": round(float(r[dep].median()), 1)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=P4 / "analysis")
    a = ap.parse_args()
    e = pd.read_csv(a.analysis / "eligible.csv").drop(columns=["P_deg", "P_deg_incl_border"])
    g = pd.read_csv(a.analysis / "distance_limit_cases.csv", usecols=["subset", "uid", "P_deg", "P_deg_incl_border"])
    d = pd.read_csv(a.analysis / "object_depth.csv").drop(columns=["hidden_frames"])
    t = e.merge(g, on=["subset", "uid"]).merge(d, on=["subset", "uid"], how="left")
    print(f"loss rates used: {', '.join(f'{k} {v:.3f}' for k, v in LOSS.items())} (archive_check_summary.txt)")
    for name, (elig, sfx, P) in COHORTS.items():
        dep = f"depth0{sfx}"
        c = t[t[elig]].copy()
        missing = c[f"status{sfx}"].isna().sum()
        if missing:
            raise SystemExit(f"{name}: {missing} eligible cases have no object_depth row: rerun object_depth.py")
        c["rel"] = c[f"reliable{sfx}"].astype(bool)
        for col, src in (("P_t", P), ("path_t", "path"), ("area_t", "frame0_area_frac")):
            c[col] = pd.qcut(c[src], 3, labels=["low", "mid", "high"])
        print(f"\n=== {name}: {len(c)} eligible, {int(c.rel.sum())} reliable = {c.rel.mean():.1%}")
        print("  pass rate per condition: "
              + ", ".join(f"{k} {c[k + sfx].astype(bool).mean():.0%}" for k in CONDITIONS))
        for by in ("dir_primary", "dir_dominant", "P_t", "path_t", "area_t"):
            s = c.groupby(by, observed=True).rel.agg(["size", "sum", "mean"])
            print(f"  by {by}: " + "; ".join(f"{i} {int(r['sum'])}/{int(r['size'])} ({r['mean']:.0%})"
                                             for i, r in s.iterrows()))
        print(f"  tercile edges: P {np.round(c[P].quantile([1/3, 2/3]).values, 2)}, "
              f"path {np.round(c.path.quantile([1/3, 2/3]).values, 2)}, "
              f"area {np.round(c.frame0_area_frac.quantile([1/3, 2/3]).values, 3)}")
        print("  step 3e gate inputs:")
        print(gate_inputs(c, dep).to_string(index=False))


if __name__ == "__main__":
    main()
