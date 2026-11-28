"""E2-R (PREREG.md, "E2-R: rotation axis"): exactly the registered analysis. Anything else is labelled EXPLORATORY.

Inputs, joined in memory on uid (nothing per case is written):
  hans_e1/p4/analysis/eligible.csv, distance_limit_cases.csv, object_depth.csv   Phase 4 cohorts, cameras, depth
  notebooks/hans_e2/t3/rotation_cases.csv                                         the input-rotation measure
  per_case_scores.csv (--scores)                                                  tier B (Qwen/Qwen3.8-27B) only
Phase 4's own helpers are used unchanged (hans_e1/p4/scripts/analyse.py: load_scores with its duplicate-row check,
fit_logit with the registered ridge fallback, the video bootstrap, pct). Outputs: t3/e2r_results.{md,json}.

    python notebooks/hans_e2/scripts/e2r_analyse.py --scores data/raw/per_case_scores.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1 import HANS_E1, REPO, load  # noqa: E402

an = load("p4/scripts/analyse.py")
HERE = Path(__file__).resolve().parents[1]
P4 = HANS_E1 / "p4" / "analysis"
ROT_TABLE = HERE / "t3" / "rotation_cases.csv"
OUT = HERE / "t3"

N_BOOT, SEED = an.N_BOOT, an.SEED                # 2,000, seed 0
LOST_BELOW = an.LOST_BELOW                        # lost = Y < 0.5
MIN_EACH = an.MIN_EACH                            # fewer than 50 lost (or kept) -> no claim
INVALID_MAX = an.INVALID_MAX                      # > 10% invalid resamples -> unstable
D_ASSUMED = 15.0
ROT_UNIT = 10.0                                   # input-rotation motion per 10 degrees
SMALL_CELL = 10


# ------------------------------------------------------------------ data
def assemble(scores: Path | None, p4: Path = P4, rot: Path = ROT_TABLE) -> pd.DataFrame:
    e = pd.read_csv(p4 / "eligible.csv")
    g = pd.read_csv(p4 / "distance_limit_cases.csv", usecols=["uid", "net_forward", "offcentre0_deg"])
    d = pd.read_csv(p4 / "object_depth.csv", usecols=["uid", "depth0", "reliable"])
    r = pd.read_csv(rot)
    t = e.merge(g, on="uid").merge(r.drop(columns="subset"), on="uid").merge(d, on="uid", how="left")
    t["reliable"] = t.reliable.fillna(False).astype(bool)
    if scores is not None:
        t = t.merge(an.load_scores(scores), on=["subset", "uid"], how="left")
    return t


def cohort(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Phase 4's primary A/B cohort (eligible, not pilot), minus cases without the measure (input frame 0 unusable)."""
    ab = t[t.eligible.astype(bool) & ~t.pilot.astype(bool)]
    c = ab[ab.in_rot_mean_deg.notna()].copy()
    return c, {"phase4_AB": len(ab), "no_measure (input frame-0 mask not ok)": int(ab.in_rot_mean_deg.isna().sum()),
               "cohort": len(c), "videos": int(c.video.nunique())}


def design(df: pd.DataFrame, med_log_path: float, rot_col: str = "in_rot_mean_deg", extra: list[str] = ()
           ) -> tuple[np.ndarray, list[str]]:
    """[c(log path), forward, rot10, offcentre0, c(log path) x rot10, *extra]."""
    cl = np.log(df.path.to_numpy(float)) - med_log_path
    rot = df[rot_col].to_numpy(float) / ROT_UNIT
    cols = [cl, (df.dir_primary == "forward").to_numpy(float), rot, df.offcentre0_deg.to_numpy(float), cl * rot]
    names = ["c_log_path", "forward", "rot10", "offcentre0_deg", "c_log_path_x_rot10"]
    for x in extra:
        cols.append(df[x].to_numpy(float))
        names.append(x)
    return np.column_stack(cols), names


def effects(predict, n_feat: int, extra_idx: list[int] = ()) -> dict:
    """Model-agnostic effects from any fitted linear predictor (plain or ridge): rotation at the median path,
    the interaction, and each extra term (difference of the linear predictor for a unit step)."""
    base = np.zeros((1, n_feat))

    def lp(**kv):
        x = base.copy()
        for k, v in kv.items():
            x[0, int(k)] = v
        return float(np.ravel(predict(x))[0])

    b_rot = lp(**{"2": 1.0}) - lp()
    b_int = (lp(**{"0": 1.0, "2": 1.0, "4": 1.0}) - lp(**{"0": 1.0})) - b_rot
    out = {"b_rot10": b_rot, "b_path_x_rot10": b_int, "b_log_path": lp(**{"0": 1.0}) - lp()}
    for j in extra_idx:
        out[f"b_extra_{j}"] = lp(**{str(j): 1.0}) - lp()
    return out


def rule(ci: list[float]) -> str:
    lo, hi = ci
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "not computable"
    return "raises loss" if lo > 0 else ("lowers loss" if hi < 0 else "not established")


# ------------------------------------------------------------------ logit (permanence)
def logit_model(df: pd.DataFrame, ycol: str, med: float, rot_col: str = "in_rot_mean_deg", extra: list[str] = (),
                n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = df.dropna(subset=[ycol, rot_col, "offcentre0_deg", *extra])
    y = (x[ycol] < LOST_BELOW).astype(int).to_numpy()
    X, names = design(x, med, rot_col, list(extra))
    ex = list(range(5, X.shape[1]))
    fit = an.fit_logit(X, y)
    out = {"n": len(x), "lost": int(y.sum()), "kept": int((1 - y).sum()), "videos": int(x.video.nunique()),
           "fit": fit.kind, "note": fit.note, "terms": names}
    if fit.kind == "invalid":
        out["status"] = "fit invalid"
        return out
    out.update(effects(fit.logit, X.shape[1], ex))
    if fit.kind == "plain":
        out["coef"] = dict(zip(["const", *names], map(float, fit.params)))
        p = fit.prob(X)
        out["aic"] = float(-2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 2 * (X.shape[1] + 1))
    boot, invalid, kinds = [], 0, []
    for i in an.bootstrap_indices(x.video.to_numpy(), n_boot, seed):
        f = an.fit_logit(X[i], y[i])
        if f.kind == "invalid":
            invalid += 1
            boot.append(None)                     # kept in place: resample j of two models is the same draw
            continue
        kinds.append(f.kind)
        boot.append(effects(f.logit, X.shape[1], ex))
    good = [b for b in boot if b is not None]
    keys = list(good[0]) if good else []
    out["CI"] = {k: [an.pct([b[k] for b in good], 0.025), an.pct([b[k] for b in good], 0.975)] for k in keys}
    out["invalid_share"] = invalid / n_boot
    out["ridge_share"] = float(np.mean([k == "ridge" for k in kinds])) if kinds else float("nan")
    if out["lost"] < MIN_EACH or out["kept"] < MIN_EACH:
        out["status"] = "no claim (fewer than 50 lost or 50 kept)"
    elif out["invalid_share"] > INVALID_MAX:
        out["status"] = "unstable (> 10% invalid resamples)"
    else:
        out["status"] = "ok"
    if out["status"] == "ok":
        out["reading_rot"] = rule(out["CI"]["b_rot10"])
        out["reading_interaction"] = rule(out["CI"]["b_path_x_rot10"])
        for j in ex:
            out[f"reading_extra_{j}"] = rule(out["CI"][f"b_extra_{j}"])
    out["_boot"] = boot
    return out


# ------------------------------------------------------------------ OLS (motion continuity)
def ols_model(df: pd.DataFrame, ycol: str, med: float, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = df.dropna(subset=[ycol, "in_rot_mean_deg", "offcentre0_deg"])
    X, names = design(x, med)
    y = x[ycol].to_numpy(float)
    A = np.column_stack([np.ones(len(X)), X])

    def fit(i):
        b, *_ = np.linalg.lstsq(A[i], y[i], rcond=None)
        return b

    b0 = fit(np.arange(len(y)))
    eff = lambda b: {"b_rot10": float(b[3]), "b_path_x_rot10": float(b[5]), "b_log_path": float(b[1])}  # noqa: E731
    boot = [eff(fit(i)) for i in an.bootstrap_indices(x.video.to_numpy(), n_boot, seed)]
    ci = {k: [an.pct([b[k] for b in boot], 0.025), an.pct([b[k] for b in boot], 0.975)] for k in boot[0]}
    out = {"n": len(x), "videos": int(x.video.nunique()), **eff(b0), "CI": ci}

    def say(c):
        lo, hi = c
        return "raises the score" if lo > 0 else ("lowers the score" if hi < 0 else "not established")

    out["reading_rot"] = say(ci["b_rot10"])
    out["reading_interaction"] = say(ci["b_path_x_rot10"])
    return out


# ------------------------------------------------------------------ three-way (11/22)
def three_way(df: pd.DataFrame, ycol: str, zcol: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = df.dropna(subset=[ycol, zcol]).copy()
    lost = (x[ycol] < LOST_BELOW).astype(float).to_numpy()
    hi = {c: (x[c] > x[c].median()).to_numpy() for c in ("path", "in_rot_mean_deg", zcol)}
    keys = [(a, b, c) for a in (True, False) for b in (True, False) for c in (True, False)]
    cell = np.array([hi["path"], hi["in_rot_mean_deg"], hi[zcol]]).T
    cells = {}
    for k in keys:
        m = np.all(cell == np.array(k), axis=1)
        cells["".join("H" if v else "L" for v in k)] = {"n": int(m.sum()),
                                                       "loss_rate": float(lost[m].mean()) if m.any() else np.nan}
    hhh = np.all(cell, axis=1)
    rates = {k: v["loss_rate"] for k, v in cells.items()}
    highest = max((k for k in rates if np.isfinite(rates[k])), key=lambda k: rates[k])
    diff = float(lost[hhh].mean() - lost[~hhh].mean()) if hhh.any() and (~hhh).any() else np.nan
    boot = []
    for i in an.bootstrap_indices(x.video.to_numpy(), n_boot, seed):
        h, lo_ = hhh[i], lost[i]
        if h.any() and (~h).any():
            boot.append(lo_[h].mean() - lo_[~h].mean())
    ci = [an.pct(boot, 0.025), an.pct(boot, 0.975)]
    supported = highest == "HHH" and np.isfinite(ci[0]) and ci[0] > 0
    return {"n": len(x), "lost": int(lost.sum()), "split": "medians within this subset", "cells": cells,
            "highest_cell": highest, "HHH_minus_rest": diff, "HHH_minus_rest_CI": ci,
            "small_cells": [k for k, v in cells.items() if v["n"] < SMALL_CELL],
            "reading": "loss highest when all three are high" if supported else "not established"}


# ------------------------------------------------------------------ run
def run(t: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    c, sizes = cohort(t)
    med = float(np.median(np.log(c.path)))
    c["log_depth0"] = np.log(c.depth0.where(c.reliable))
    c["abs_log_depth_minus_log15"] = (c.log_depth0 - math.log(D_ASSUMED)).abs()
    c["resid10"] = c.in_resid_mean_deg / ROT_UNIT
    rel = c[c.reliable & c.depth0.gt(0)]
    R: dict = {"judge": an.JUDGE, "n_boot": n_boot, "seed": SEED, "sizes": sizes,
               "median_path": float(np.exp(med)), "rot_unit_deg": ROT_UNIT}
    R["primary_rcm"] = logit_model(c, "rcm_op_inv", med, n_boot=n_boot)
    R["control_gen3c"] = logit_model(c, "gen3c_op_inv", med, n_boot=n_boot)
    both = [b for b in zip(R["primary_rcm"].get("_boot", []), R["control_gen3c"].get("_boot", []))]
    # paired difference: same rows (checked) and the same video bootstrap seed, so resample j is the same draw
    same_rows = (R["primary_rcm"]["n"] == R["control_gen3c"]["n"]
                 and c.rcm_op_inv.notna().equals(c.gen3c_op_inv.notna()))
    if same_rows and both:
        dd = [a["b_rot10"] - b["b_rot10"] for a, b in both if a is not None and b is not None]
        R["rcm_minus_gen3c_b_rot10"] = {"value": R["primary_rcm"]["b_rot10"] - R["control_gen3c"]["b_rot10"],
                                        "CI": [an.pct(dd, 0.025), an.pct(dd, 0.975)]}
    base = c.copy()
    base["mc0"] = base.rcm_mc_inv.fillna(0.0)
    R["mc_rcm"] = {"no_track_0": ols_model(base, "mc0", med, n_boot),
                   "no_track_excluded": ols_model(base, "rcm_mc_inv", med, n_boot),
                   "n_no_track": int(base.rcm_mc_inv.isna().sum())}
    R["sensitivity"] = {
        "rot_max": logit_model(c, "rcm_op_inv", med, rot_col="in_rot_max_deg", n_boot=n_boot),
        "input_turn_max": logit_model(c, "rcm_op_inv", med, rot_col="in_turn_max_deg", n_boot=n_boot),
        "with_residual": logit_model(c, "rcm_op_inv", med, extra=["resid10"], n_boot=n_boot),
    }
    R["depth_rcm"] = {"n_reliable": len(rel),
                      "one_sided_log_depth0": logit_model(rel, "rcm_op_inv", med, extra=["log_depth0"], n_boot=n_boot),
                      "two_sided_abs_log_depth_minus_log15": logit_model(rel, "rcm_op_inv", med,
                                                                         extra=["abs_log_depth_minus_log15"],
                                                                         n_boot=n_boot)}
    R["three_way_rcm"] = {"depth0": three_way(rel, "rcm_op_inv", "depth0", n_boot),
                          "abs_log_depth_minus_log15": three_way(rel, "rcm_op_inv", "abs_log_depth_minus_log15",
                                                                 n_boot)}
    R["three_way_gen3c"] = {"depth0": three_way(rel, "gen3c_op_inv", "depth0", n_boot)}
    # descriptive, registered: by direction
    R["by_direction_rcm"] = {d: logit_model(c[c.dir_primary == d], "rcm_op_inv", med, n_boot=n_boot)
                             for d in ("forward", "backward")}
    return R


# ------------------------------------------------------------------ report
def _f(v, k=3):
    if v is None:
        return "-"
    if isinstance(v, (float, np.floating)):
        return "nan" if math.isnan(v) else ("inf" if math.isinf(v) else f"{v:+.{k}f}")
    return str(v)


def _ci(c):
    return f"[{_f(c[0])}, {_f(c[1])}]" if c else "-"


def _logit_line(name: str, m: dict) -> str:
    if m.get("status") in (None, "fit invalid"):
        return f"- {name}: {m.get('status')} (n {m.get('n')})"
    ci = m.get("CI", {})
    s = (f"- {name}: n {m['n']} ({m['lost']} lost, {m['videos']} videos), fit {m['fit']}; rotation (per 10°, at the "
         f"median path) {_f(m['b_rot10'])} {_ci(ci.get('b_rot10'))}; path x rotation {_f(m['b_path_x_rot10'])} "
         f"{_ci(ci.get('b_path_x_rot10'))}; log path {_f(m['b_log_path'])} {_ci(ci.get('b_log_path'))}")
    for k in m:
        if k.startswith("b_extra_"):
            j = int(k.rsplit("_", 1)[1])
            s += f"; {m['terms'][j]} {_f(m[k])} {_ci(ci.get(k))} -> {m.get(f'reading_extra_{j}', '-')}"
    s += (f"; status {m['status']}" + (f": rotation {m['reading_rot']}, interaction {m['reading_interaction']}"
                                       if m["status"] == "ok" else "")
          + f"; invalid {m.get('invalid_share', 0):.3f}, ridge {m.get('ridge_share', float('nan')):.3f}"
          + (f"; AIC {m['aic']:.1f}" if "aic" in m else ""))
    return s


def report(R: dict) -> str:
    s = R["sizes"]
    L = [f"# E2-R results (judge {R['judge']}, tier B; video bootstrap {R['n_boot']}, seed {R['seed']})", "",
         f"Cohort: Phase 4 A/B {s['phase4_AB']} -> {s['no_measure (input frame-0 mask not ok)']} without the measure "
         f"-> {s['cohort']} cases ({s['videos']} videos); median path {R['median_path']:.2f}; rotation unit "
         f"{R['rot_unit_deg']:.0f}°.", "",
         "## Primary (registered): logit P(lost) on c(log path), forward, rot10, offcentre0, c(log path) x rot10", "",
         _logit_line("ReCamMaster", R["primary_rcm"]),
         _logit_line("GEN3C (negative control)", R["control_gen3c"])]
    if "rcm_minus_gen3c_b_rot10" in R:
        d = R["rcm_minus_gen3c_b_rot10"]
        L.append(f"- ReCamMaster - GEN3C, rotation term: {_f(d['value'])} {_ci(d['CI'])}")
    L += ["", "## Secondary (registered): hidden motion continuity, OLS on the same terms", ""]
    for k in ("no_track_0", "no_track_excluded"):
        m = R["mc_rcm"][k]
        L.append(f"- {k}: n {m['n']}; rotation {_f(m['b_rot10'])} {_ci(m['CI']['b_rot10'])} -> {m['reading_rot']}; "
                 f"path x rotation {_f(m['b_path_x_rot10'])} {_ci(m['CI']['b_path_x_rot10'])} -> "
                 f"{m['reading_interaction']}; log path {_f(m['b_log_path'])} {_ci(m['CI']['b_log_path'])}")
    L.append(f"- cases without a hidden track: {R['mc_rcm']['n_no_track']}")
    L += ["", "## Depth, H1 two-sided (registered; reliable depth only)", "",
          f"n reliable {R['depth_rcm']['n_reliable']}",
          _logit_line("+ log depth0 (one-sided)", R["depth_rcm"]["one_sided_log_depth0"]),
          _logit_line("+ |log depth0 - log 15| (two-sided)", R["depth_rcm"]["two_sided_abs_log_depth_minus_log15"]),
          "", "## Three-way (registered, 11/22): median splits of path, input-rotation motion and depth", ""]
    for name, tw in [*(("ReCamMaster, " + k, v) for k, v in R["three_way_rcm"].items()),
                     *(("GEN3C, " + k, v) for k, v in R["three_way_gen3c"].items())]:
        cells = ", ".join(f"{k} {v['loss_rate']:.2f} (n {v['n']})" for k, v in tw["cells"].items())
        L.append(f"- {name}: n {tw['n']} ({tw['lost']} lost); cells (path, rotation, depth term) {cells}; highest "
                 f"{tw['highest_cell']}; HHH - rest {_f(tw['HHH_minus_rest'])} {_ci(tw['HHH_minus_rest_CI'])}; "
                 f"cells with n < 10: {tw['small_cells'] or 'none'} -> {tw['reading']}")
    L += ["", "## Sensitivity and by direction (registered, descriptive)", ""]
    L += [_logit_line(k, v) for k, v in R["sensitivity"].items()]
    L += [_logit_line(f"{k} only", v) for k, v in R["by_direction_rcm"].items()]
    return "\n".join(L) + "\n"


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_boot"}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=REPO / "data" / "raw" / "per_case_scores.csv")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    R = run(assemble(a.scores), a.n_boot)
    text = report(R)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e2r_results.md").write_text(text)
    (a.out / "e2r_results.json").write_text(json.dumps(strip(R), indent=1, default=str))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
