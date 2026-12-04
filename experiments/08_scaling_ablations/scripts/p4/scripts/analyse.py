"""Phase 4 analysis: exactly the registered section "Phase 4: translation-distance limit" of prereg/hans_e1_PREREG.md
(registered at a780aa7, scripts at b22360b). Anything not in that section is labelled EXPLORATORY.

Inputs (joined IN MEMORY on (subset, uid); nothing per-case is written):
  p4/analysis/eligible.csv, distance_limit_cases.csv, object_depth.csv   cameras, masks, cohorts (no scores)
  per_case_scores.csv (--scores)                                         ReCamMaster and GEN3C, judge JUDGE only
Outputs (aggregates and figures only): p4/analysis/phase4_results.md, phase4_results.json, fig_*.png.

    python experiments/08_scaling_ablations/scripts/p4/scripts/analyse.py --scores data/raw/per_case_scores.csv
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import spearmanr

P4 = Path(__file__).resolve().parents[1]
REPO = P4.parents[3]

# ------------------------------------------------------------------ registered constants
JUDGE = "Qwen/Qwen3.8-27B"                      # tier B
MODELS = {"rcm": "ReCamMaster", "gen3c": "GEN3C"}
N_BOOT, SEED = 2000, 0
MARGIN = 0.05                                   # part A: G >= 0.05
LOST_BELOW = 0.5                                # lost = Y < 0.5
EPS_M = 0.1                                     # degrees, floor before log M(15)
Z_VALUES = (5, 15, 50, 200)                     # part C, pose units
SUPPORT_HALF, SUPPORT_MIN = 0.5, 20             # joint support: |log Z_i - log Z| <= 0.5, >= 20 cases, T50 in p10-p90
MIN_EACH = 50                                   # fewer than 50 lost or 50 kept -> no limit claimed
INVALID_MAX = 0.10                              # > 10% invalid resamples -> "unstable"
RIDGE_C = 1.0
ZERO_PATH = 0.01
D_ASSUMED = 15.0                                # geometric check: assumed depth
LOG_LO, LOG_HI = math.log(1e-3), math.log(1e5)  # root-finding bracket (log units)


# ------------------------------------------------------------------ data
def assert_unique(scores: pd.DataFrame) -> None:
    dup = scores.duplicated(["subset", "uid", "model", "judge"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate score rows per (subset, uid, model, judge): stop")


def load_scores(path: Path, judge: str = JUDGE) -> pd.DataFrame:
    s = pd.read_csv(path)
    s = s[(s.judge == judge) & s.model.isin(MODELS.values())]
    assert_unique(s)
    out = None
    for key, name in MODELS.items():
        m = s[s.model == name].set_index(["subset", "uid"])
        m = m[["object_permanence_invisible", "object_permanence_visible", "motion_continuity_invisible"]]
        m.columns = [f"{key}_op_inv", f"{key}_op_vis", f"{key}_mc_inv"]
        out = m if out is None else out.join(m, how="outer")
    return out.reset_index()


def assemble(analysis: Path, scores: Path, judge: str = JUDGE) -> pd.DataFrame:
    e = pd.read_csv(analysis / "eligible.csv")
    g = pd.read_csv(analysis / "distance_limit_cases.csv")
    gcols = ["subset", "uid", "net_forward", "start_turn_deg", "offcentre0_deg", "offcentre_hidden_deg",
             *[c for c in g.columns if c.startswith("M_")]]
    d = pd.read_csv(analysis / "object_depth.csv",
                    usecols=["subset", "uid", "depth0", "reliable", "depth0_incl_border", "reliable_incl_border"])
    t = e.merge(g[gcols], on=["subset", "uid"]).merge(d, on=["subset", "uid"], how="left")
    t = t.merge(load_scores(scores, judge), on=["subset", "uid"], how="left")
    for c in ("reliable", "reliable_incl_border"):
        t[c] = t[c].fillna(False).astype(bool)
    return t


# ------------------------------------------------------------------ resampling
def _groups(clusters: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(clusters, return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]


def bootstrap_indices(clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    """Yield index arrays of cluster bootstrap resamples (clusters = video ids; use arange(n) for case-level)."""
    groups = _groups(np.asarray(clusters))
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        yield np.concatenate([groups[k] for k in pick])


def pct(a, q) -> float:
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return float(np.quantile(a, q, method="inverted_cdf")) if len(a) else float("nan")


def rho(x, y) -> float:
    return float(spearmanr(x, y).statistic)


def gain(path, m, y) -> tuple[float, float, float]:
    rp, rm = rho(path, y), rho(m, y)
    return rp, rm, rp - rm


# ------------------------------------------------------------------ logistic fits
@dataclass
class Fit:
    kind: str                                   # "plain", "ridge" or "invalid"
    params: np.ndarray | None = None            # plain: [const, b1, ...]
    pipe: object = None
    note: str = ""

    def logit(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.kind == "plain":
            return self.params[0] + X @ self.params[1:]
        if self.kind == "ridge":
            return self.pipe.decision_function(X)
        raise ValueError("invalid fit")

    def prob(self, X) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(X)))


def fit_logit(X: np.ndarray, y: np.ndarray) -> Fit:
    """Unpenalised logit; on complete/quasi-complete separation or non-convergence, the registered only fallback:
    ridge (L2) logistic regression, C = 1.0, standardised predictors. Invalid = technical failure of both."""
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    if y.min() == y.max():
        return Fit("invalid", note="one class only")
    note = ""
    try:
        with warnings.catch_warnings():
            for w in (PerfectSeparationWarning, ConvergenceWarning, RuntimeWarning):
                warnings.simplefilter("error", w)
            r = sm.Logit(y, sm.add_constant(X, has_constant="add")).fit(disp=0, maxiter=200)
        lin = sm.add_constant(X, has_constant="add") @ r.params
        if r.mle_retvals.get("converged", True) and np.all(np.isfinite(r.params)) and np.abs(lin).max() < 30:
            return Fit("plain", params=np.asarray(r.params))
        note = "quasi-separation or no convergence"
    except Exception as ex:                      # separation / convergence: fall back
        note = type(ex).__name__
    from sklearn.exceptions import ConvergenceWarning as SkConv
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SkConv)
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=RIDGE_C, max_iter=5000)).fit(X, y)
        return Fit("ridge", pipe=pipe, note=f"ridge fallback ({note})")
    except Exception as ex:
        return Fit("invalid", note=f"ridge failed: {type(ex).__name__}")


def feats_b(log_m) -> np.ndarray:
    return np.column_stack([np.ravel(log_m)])


def feats_c(log_t, log_z, sq: bool) -> np.ndarray:
    lt, lz = np.ravel(log_t).astype(float), np.ravel(log_z).astype(float)
    cols = [lt, lz, lt * lz] + ([lz * lz] if sq else [])
    return np.column_stack(cols)


def slope_b(fit: Fit) -> float:
    return float(fit.logit(feats_b([1.0]))[0] - fit.logit(feats_b([0.0]))[0])


def m50(fit: Fit) -> float:
    f = lambda lm: float(fit.logit(feats_b([lm]))[0])       # noqa: E731
    a, b = f(LOG_LO), f(LOG_HI)
    return float(np.exp(brentq(f, LOG_LO, LOG_HI, xtol=1e-12))) if a * b < 0 else float("inf")


def slope_c(fit: Fit, z: float, sq: bool) -> float:
    """d logit / d log T at depth z, from the fitted pipeline on the original scale (logit is linear in log T)."""
    lz = math.log(z)
    return float(fit.logit(feats_c([1.0], [lz], sq))[0] - fit.logit(feats_c([0.0], [lz], sq))[0])


def t50(fit: Fit, z: float, sq: bool) -> float:
    """Path where the fitted pipeline predicts P(lost) = 0.5 at depth z, by root-finding over log T; inf if none."""
    lz = math.log(z)
    f = lambda lt: float(fit.logit(feats_c([lt], [lz], sq))[0])  # noqa: E731
    a, b = f(LOG_LO), f(LOG_HI)
    return float(np.exp(brentq(f, LOG_LO, LOG_HI, xtol=1e-12))) if a * b < 0 else float("inf")


def t50_closed_form(params: np.ndarray, z: float) -> float:
    b0, b1, b2, b3 = params[:4]
    lz = math.log(z)
    return float(np.exp(-(b0 + b2 * lz) / (b1 + b3 * lz)))


# ------------------------------------------------------------------ part A
def part_a(df: pd.DataFrame, ycol: str, mcol: str, n_boot: int = N_BOOT, seed: int = SEED,
           secondaries: bool = True) -> dict:
    x = df.dropna(subset=[ycol, mcol, "path"])
    path, m, y, vid = x.path.to_numpy(), x[mcol].to_numpy(), x[ycol].to_numpy(), x.video.to_numpy()
    rp, rm, g = gain(path, m, y)
    boot = np.array([gain(path[i], m[i], y[i]) for i in bootstrap_indices(vid, n_boot, seed)])
    out = {"n": len(x), "videos": int(len(np.unique(vid))), "rho_path": rp, "rho_M15": rm, "G": g,
           "G_p2.5": pct(boot[:, 2], 0.025), "G_p97.5": pct(boot[:, 2], 0.975),
           "rho_M15_CI": [pct(boot[:, 1], 0.025), pct(boot[:, 1], 0.975)],
           "rho_path_CI": [pct(boot[:, 0], 0.025), pct(boot[:, 0], 0.975)]}
    out["pass"] = bool(rm < 0 and g >= MARGIN and out["G_p2.5"] > 0)
    out["conditions"] = {"rho_M15<0": bool(rm < 0), "G>=0.05": bool(g >= MARGIN), "G_p2.5>0": bool(out["G_p2.5"] > 0)}
    if secondaries:
        cb = np.array([gain(path[i], m[i], y[i])[2] for i in bootstrap_indices(np.arange(len(x)), n_boot, seed)])
        out["case_boot_G_CI"] = [pct(cb, 0.025), pct(cb, 0.975)]
        lo = [gain(path[vid != v], m[vid != v], y[vid != v])[2] for v in np.unique(vid)]
        out["lovo_G_range"] = [float(np.min(lo)), float(np.max(lo))]
    return out


# ------------------------------------------------------------------ parts B and C
def status_from(slope_ci: tuple[float, float], n_lost: int, n_kept: int, invalid: float, finite_in_support: bool):
    if n_lost < MIN_EACH or n_kept < MIN_EACH:
        return "no limit claimed (fewer than 50 lost or 50 kept)"
    if invalid > INVALID_MAX:
        return "unstable (> 10% invalid resamples)"
    lo, hi = slope_ci
    if not lo > 0:
        return "contradicts the hypothesis" if hi < 0 else "increasing loss not established"
    if not finite_in_support:
        return "extrapolation (no limit)"
    return "limit"


def part_b(df: pd.DataFrame, ycol: str, mcol: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = df.dropna(subset=[ycol, mcol])
    lost = (x[ycol] < LOST_BELOW).astype(int).to_numpy()
    lm = np.log(np.maximum(x[mcol].to_numpy(), EPS_M))
    vid = x.video.to_numpy()
    fit = fit_logit(feats_b(lm), lost)
    lo_obs, hi_obs = float(x[mcol].min()), float(x[mcol].max())
    out = {"n": len(x), "lost": int(lost.sum()), "kept": int((1 - lost).sum()), "fit": fit.kind, "note": fit.note}
    if fit.kind == "invalid":
        out["status"] = "fit invalid"
        return out
    s0, m0 = slope_b(fit), m50(fit)
    if fit.kind == "plain":
        out["coef"] = {"b0": float(fit.params[0]), "b1": float(fit.params[1])}
    slopes, m50s, invalid, kinds = [], [], 0, []
    for i in bootstrap_indices(vid, n_boot, seed):
        f = fit_logit(feats_b(lm[i]), lost[i])
        if f.kind == "invalid":
            invalid += 1
            continue
        kinds.append(f.kind)
        s = slope_b(f)
        mm = m50(f)
        slopes.append(s)
        m50s.append(mm if (s > 0 and lo_obs <= mm <= hi_obs) else np.inf)     # analogue of the T50 = inf rule
    inv = invalid / n_boot
    in_range = bool(s0 > 0 and lo_obs <= m0 <= hi_obs)
    ci = (pct(slopes, 0.025), pct(slopes, 0.975))
    out.update({"slope": s0, "slope_CI": list(ci), "M50": m0, "M50_CI": [pct(m50s, 0.025), pct(m50s, 0.975)],
                "observed_M15_range": [lo_obs, hi_obs], "invalid_share": inv,
                "infinite_share": float(np.mean(np.isinf(m50s))) if m50s else float("nan"),
                "ridge_share": float(np.mean([k == "ridge" for k in kinds])) if kinds else float("nan"),
                "status": status_from(ci, out["lost"], out["kept"], inv, in_range)})
    # exploratory: the 10%-loss point
    lp10 = math.log(0.1 / 0.9)
    f10 = lambda v: float(fit.logit(feats_b([v]))[0]) - lp10                 # noqa: E731
    out["M10_exploratory"] = (float(np.exp(brentq(f10, LOG_LO, LOG_HI))) if f10(LOG_LO) * f10(LOG_HI) < 0
                              else float("inf"))
    return out


def joint_support(log_z: np.ndarray, path: np.ndarray, z: float) -> dict:
    sel = np.abs(log_z - math.log(z)) <= SUPPORT_HALF
    if sel.sum() == 0:
        return {"n_bin": 0, "p10": float("nan"), "p90": float("nan")}
    return {"n_bin": int(sel.sum()), "p10": float(np.quantile(path[sel], 0.10)),
            "p90": float(np.quantile(path[sel], 0.90))}


def in_support(t: float, sup: dict) -> bool:
    return bool(sup["n_bin"] >= SUPPORT_MIN and np.isfinite(t) and sup["p10"] <= t <= sup["p90"])


def part_c(df: pd.DataFrame, ycol: str, depth_col: str, sq: bool, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = df.dropna(subset=[ycol, depth_col])
    n_zero = int((x.path < ZERO_PATH).sum())
    x = x[x.path >= ZERO_PATH]
    lost = (x[ycol] < LOST_BELOW).astype(int).to_numpy()
    lt, lz = np.log(x.path.to_numpy()), np.log(x[depth_col].to_numpy())
    vid, path = x.video.to_numpy(), x.path.to_numpy()
    X = feats_c(lt, lz, sq)
    fit = fit_logit(X, lost)
    out = {"n": len(x), "zero_path_excluded": n_zero, "lost": int(lost.sum()), "kept": int((1 - lost).sum()),
           "videos": int(len(np.unique(vid))), "sq_term": sq, "fit": fit.kind, "note": fit.note}
    if fit.kind == "invalid":
        out["status"] = "fit invalid"
        return out
    if fit.kind == "plain":
        names = ["b0", "b1_logT", "b2_logZ", "b3_logTlogZ"] + (["b4_logZ2"] if sq else [])
        out["coef"] = dict(zip(names, map(float, fit.params)))
    sup = {z: joint_support(lz, path, z) for z in Z_VALUES}
    boot_s = {z: [] for z in Z_VALUES}
    boot_t = {z: [] for z in Z_VALUES}
    boot_b4, invalid, kinds = [], 0, []
    for i in bootstrap_indices(vid, n_boot, seed):
        f = fit_logit(X[i], lost[i])
        if f.kind == "invalid":
            invalid += 1
            continue
        kinds.append(f.kind)
        if sq and f.kind == "plain":
            boot_b4.append(float(f.params[4]))
        for z in Z_VALUES:
            s = slope_c(f, z, sq)
            t = t50(f, z, sq)
            boot_s[z].append(s)
            boot_t[z].append(t if (s > 0 and in_support(t, sup[z])) else np.inf)
    inv = invalid / n_boot
    out.update({"invalid_share": inv, "ridge_share": float(np.mean([k == "ridge" for k in kinds])) if kinds else 0})
    per_z = {}
    for z in Z_VALUES:
        s0, t0 = slope_c(fit, z, sq), t50(fit, z, sq)
        ci = (pct(boot_s[z], 0.025), pct(boot_s[z], 0.975))
        ok = bool(s0 > 0 and in_support(t0, sup[z]))
        st = status_from(ci, out["lost"], out["kept"], inv, ok)
        per_z[z] = {"s": s0, "s_CI": list(ci), "T50": t0 if st == "limit" else None, "T50_point_raw": t0,
                    "T50_CI": [pct(boot_t[z], 0.025), pct(boot_t[z], 0.975)] if st == "limit" else None,
                    "infinite_share": float(np.mean(np.isinf(boot_t[z]))) if boot_t[z] else float("nan"),
                    "support": sup[z], "status": st}
    out["per_Z"] = per_z
    if sq and fit.kind == "plain":                                            # part D (exploratory)
        b = fit.params
        med_lt = float(np.median(lt))
        zgrid = np.linspace(math.log(2), math.log(300), 400)
        p = fit.prob(feats_c(np.full_like(zgrid, med_lt), zgrid, sq))
        k = int(np.argmin(p))
        out["partD_exploratory"] = {"b4": float(b[4]), "b4_CI": [pct(boot_b4, 0.025), pct(boot_b4, 0.975)],
                                    "min_loss_Z_at_median_path": float(np.exp(zgrid[k])),
                                    "interior_minimum": bool(0 < k < len(zgrid) - 1),
                                    "median_path": float(np.exp(med_lt))}
    return out


def geometric_first_crossing(z: float, thr_deg: float, d: float = D_ASSUMED) -> float | None:
    """First T where |atan(T/d) - atan(T/z)| (degrees) reaches thr_deg; None if the peak (at sqrt(d z)) is below."""
    if not np.isfinite(thr_deg):
        return None
    t = np.geomspace(1e-3, 1e5, 200001)
    err = np.degrees(np.abs(np.arctan(t / d) - np.arctan(t / z)))
    hit = np.flatnonzero(err >= thr_deg)
    return float(t[hit[0]]) if len(hit) else None


# ------------------------------------------------------------------ cohorts
def cohorts(t: pd.DataFrame) -> dict:
    """name -> (rows, M suffix, depth suffix). Pilot handling is per part."""
    return {
        "primary": (t[t.eligible], "", ""),
        "incl_border": (t[t.eligible_incl_border], "_incl_border", "_incl_border"),
        "path_le_100": (t[t.eligible & ~t.path_gt_100], "", ""),
        "with_pose_jump": (t[t.eligible_with_pose_jump], "", ""),
    }


def run(t: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    R: dict = {"judge": JUDGE, "n_boot": n_boot, "seed": SEED}
    C = cohorts(t)
    # ---- part A (confirmatory) and its registered secondaries / sensitivities
    prim = C["primary"][0]
    R["A"] = {"primary": part_a(prim[~prim.pilot], "rcm_op_inv", "M_15_deg", n_boot)}
    R["A"]["with_pilot"] = part_a(prim, "rcm_op_inv", "M_15_deg", n_boot)
    for name in ("incl_border", "path_le_100", "with_pose_jump"):
        rows, msfx, _ = C[name]
        R["A"][name] = part_a(rows[~rows.pilot], "rcm_op_inv", f"M_15_deg{msfx}", n_boot)
    base = prim[~prim.pilot].copy()
    base["mc0"] = base.rcm_mc_inv.fillna(0.0)
    R["A_secondary_mc"] = {"no_track_0": part_a(base, "mc0", "M_15_deg", n_boot),
                           "no_track_excluded": part_a(base, "rcm_mc_inv", "M_15_deg", n_boot),
                           "n_no_track": int(base.rcm_mc_inv.isna().sum())}
    # ---- part B (secondary), per direction, pilots excluded
    R["B"] = {}
    for name, (rows, msfx, _) in {**C, "with_pilot": (prim, "", "")}.items():
        rr = rows if name == "with_pilot" else rows[~rows.pilot]
        R["B"][name] = {d: part_b(rr[rr.dir_primary == d], "rcm_op_inv", f"M_15_deg{msfx}", n_boot)
                        for d in ("forward", "backward")}
    # ---- part C (exploratory per the gate), reliable depth, pilots included
    R["C"] = {}
    for name, (rows, _, dsfx) in C.items():
        rel = rows[rows[f"reliable{dsfx}"]]
        unrel = rows[~rows[f"reliable{dsfx}"]].dropna(subset=["rcm_op_inv"])
        R["C"][name] = {}
        for d in ("forward", "backward"):
            res = part_c(rel[rel.dir_primary == d], "rcm_op_inv", f"depth0{dsfx}", sq=True, n_boot=n_boot)
            u = unrel[unrel.dir_primary == d]
            r_ = rel[rel.dir_primary == d].dropna(subset=["rcm_op_inv"])
            res["unconstrained_group"] = {"n": len(u), "loss_rate": float((u.rcm_op_inv < LOST_BELOW).mean()),
                                          "reliable_loss_rate": float((r_.rcm_op_inv < LOST_BELOW).mean())}
            R["C"][name][d] = res
    # geometric first-crossing check, threshold = part B's M50 per direction (primary)
    R["C_geometric"] = {}
    for d in ("forward", "backward"):
        thr = R["B"]["primary"][d].get("M50", float("nan"))
        R["C_geometric"][d] = {"threshold_deg (part B M50)": thr,
                               **{str(z): geometric_first_crossing(z, thr) for z in Z_VALUES}}
    # ---- part E: GEN3C, paired difference on common cases
    common = base.dropna(subset=["rcm_op_inv", "gen3c_op_inv", "M_15_deg"])
    path, m, vid = common.path.to_numpy(), common.M_15_deg.to_numpy(), common.video.to_numpy()
    yr, yg = common.rcm_op_inv.to_numpy(), common.gen3c_op_inv.to_numpy()
    gr, gg = gain(path, m, yr)[2], gain(path, m, yg)[2]
    bd = np.array([(gain(path[i], m[i], yr[i])[2], gain(path[i], m[i], yg[i])[2])
                   for i in bootstrap_indices(vid, n_boot)])
    R["E"] = {"n": len(common), "G_RCM": gr, "G_GEN3C": gg, "diff": gr - gg,
              "diff_CI": [pct(bd[:, 0] - bd[:, 1], 0.025), pct(bd[:, 0] - bd[:, 1], 0.975)],
              "G_GEN3C_CI": [pct(bd[:, 1], 0.025), pct(bd[:, 1], 0.975)],
              "rho_path_GEN3C": rho(path, yg), "rho_M15_GEN3C": rho(m, yg)}
    # ---- part F (exploratory)
    F: dict = {}
    F["rho_D_curve"] = {str(D): rho(base[f"M_{D}_deg"], base.rcm_op_inv) for D in (5, 10, 15, 20, 30, 50, 100)}
    F["rho_D_curve"]["P (D = inf)"] = rho(base.P_deg, base.rcm_op_inv)
    F["rho_D_curve"]["path"] = rho(base.path, base.rcm_op_inv)
    F["dir_dominant"] = {k: {"n": len(g), "loss_rate": float((g.rcm_op_inv < LOST_BELOW).mean()),
                             "rho_path": rho(g.path, g.rcm_op_inv) if len(g) > 5 else None}
                         for k, g in base.groupby("dir_dominant")}
    F["visible_permanence"] = {"rho_path": rho(base.path, base.rcm_op_vis),
                               "rho_M15": rho(base.M_15_deg, base.rcm_op_vis)}
    xf = base.dropna(subset=["offcentre0_deg", "start_turn_deg"])
    Xf = np.column_stack([np.log(xf.path), (xf.dir_primary == "forward").astype(float), xf.start_turn_deg,
                          xf.offcentre0_deg])
    yf = (xf.rcm_op_inv < LOST_BELOW).astype(int).to_numpy()
    ff = fit_logit(Xf, yf)
    names = ["log_path", "forward", "start_turn_deg", "offcentre0_deg"]
    bo = [f.params[1:] for i in bootstrap_indices(xf.video.to_numpy(), n_boot)
          if (f := fit_logit(Xf[i], yf[i])).kind == "plain"]
    bo = np.array(bo)
    F["offcentre_multivariable"] = {"n": len(xf), "fit": ff.kind,
                                    "coef": dict(zip(names, map(float, ff.params[1:]))) if ff.kind == "plain" else None,
                                    "CI": {n: [pct(bo[:, k], 0.025), pct(bo[:, k], 0.975)]
                                           for k, n in enumerate(names)} if len(bo) else None}
    R["F_exploratory"] = F
    R["cohort_sizes"] = {n: {"cases": len(r), "with_Y": int(r.rcm_op_inv.notna().sum()),
                             "reliable_depth": int(r[f"reliable{ds}"].sum())} for n, (r, _, ds) in C.items()}
    return R


# ------------------------------------------------------------------ report
def _f(v, k=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "inf" if math.isinf(v) else ("nan" if math.isnan(v) else f"{v:.{k}f}")
    return str(v)


def _ci(c, k=3):
    return f"[{_f(c[0], k)}, {_f(c[1], k)}]" if c else "-"


def report(R: dict) -> str:
    L = [f"# Phase 4 results (registered a780aa7; judge {R['judge']}, tier B; bootstrap {R['n_boot']}, seed "
         f"{R['seed']})", "", "Cohort sizes: " + "; ".join(f"{k} {v}" for k, v in R["cohort_sizes"].items()), ""]
    L += ["## Part A (CONFIRMATORY): rule = rho(M15,Y) < 0 AND G >= 0.05 AND 2.5th pct of video bootstrap G > 0", "",
          "| analysis | n | videos | rho(path,Y) | rho(M15,Y) | G | video-boot 95% | PASS | case-boot 95% "
          "| LOVO range |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in R["A"].items():
        tag = "**primary (registered test)**" if k == "primary" else f"sensitivity: {k}"
        L.append(f"| {tag} | {a['n']} | {a['videos']} | {_f(a['rho_path'])} | {_f(a['rho_M15'])} | {_f(a['G'])} | "
                 f"[{_f(a['G_p2.5'])}, {_f(a['G_p97.5'])}] | {'PASS' if a['pass'] else 'FAIL'} "
                 f"{a['conditions']} | {_ci(a.get('case_boot_G_CI'))} | {_ci(a.get('lovo_G_range'))} |")
    L += ["", f"Registered secondary outcome, hidden motion continuity "
              f"({R['A_secondary_mc']['n_no_track']} cases without a track):", ""]
    for k in ("no_track_0", "no_track_excluded"):
        a = R["A_secondary_mc"][k]
        L.append(f"- {k}: n {a['n']}, rho(path) {_f(a['rho_path'])}, rho(M15) {_f(a['rho_M15'])}, G {_f(a['G'])} "
                 f"[{_f(a['G_p2.5'])}, {_f(a['G_p97.5'])}], same rule -> {'PASS' if a['pass'] else 'FAIL'}")
    L += ["", "## Part B (secondary): logit P(lost) = b0 + b1 log max(M15, 0.1°), by direction; limit only if "
              "slope 2.5th pct > 0, M50 inside the observed range, >= 50 lost and kept, <= 10% invalid", "",
          "| cohort | dir | n | lost/kept | fit | slope [95%] | M50 (deg) [95%] | inf share | invalid | status |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c, dd in R["B"].items():
        for d, b in dd.items():
            L.append(f"| {c} | {d} | {b['n']} | {b['lost']}/{b['kept']} | {b['fit']} | {_f(b.get('slope'))} "
                     f"{_ci(b.get('slope_CI'))} | {_f(b.get('M50'), 2)} {_ci(b.get('M50_CI'), 2)} | "
                     f"{_f(b.get('infinite_share'))} | {_f(b.get('invalid_share'))} | {b['status']} |")
    L += ["", "## Part C (EXPLORATORY in both directions, per the step 3e gate): logit = b0 + b1 logT + b2 logZ + "
              "b3 logT logZ + b4 (logZ)^2, reliable-depth cases", "",
          "| cohort | dir | n | lost/kept | fit | Z | s(Z) [95%] | T50 [95%] | support n (p10-p90) | inf share | "
          "status |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, dd in R["C"].items():
        for d, r in dd.items():
            for z, p in r.get("per_Z", {}).items():
                sp = p["support"]
                L.append(f"| {c} | {d} | {r['n']} | {r['lost']}/{r['kept']} | {r['fit']} | {z} | {_f(p['s'])} "
                         f"{_ci(p['s_CI'])} | {_f(p['T50'], 2)} {_ci(p['T50_CI'], 2)} "
                         f"(raw {_f(p['T50_point_raw'], 2)}) "
                         f"| {sp['n_bin']} ({_f(sp['p10'], 1)}-{_f(sp['p90'], 1)}) | {_f(p['infinite_share'])} | "
                         f"{p['status']} |")
    L += ["", "Unconstrained/unreliable-depth group vs reliable subset (loss rate; shows the samples differ, does not "
              "correct the bias):"]
    for c, dd in R["C"].items():
        for d, r in dd.items():
            u = r["unconstrained_group"]
            L.append(f"- {c} {d}: unconstrained n {u['n']}, loss {_f(u['loss_rate'])}; reliable loss "
                     f"{_f(u['reliable_loss_rate'])}; invalid {_f(r.get('invalid_share'))}, ridge share "
                     f"{_f(r.get('ridge_share'))}; coef {r.get('coef')}")
    L += ["", "Geometric first-crossing check (not an estimate; threshold = part B M50 per direction, an "
              "interpretation: the registration does not name the threshold):"]
    for d, g in R["C_geometric"].items():
        shown = (f"{k}: {_f(v, 2) if isinstance(v, float) else ('no solution' if v is None else v)}"
                 for k, v in g.items())
        L.append(f"- {d}: " + ", ".join(shown))
    L += ["", "## Part D (EXPLORATORY): (log Z)^2 term"]
    for c, dd in R["C"].items():
        for d, r in dd.items():
            if "partD_exploratory" in r:
                p = r["partD_exploratory"]
                L.append(f"- {c} {d}: b4 {_f(p['b4'])} {_ci(p['b4_CI'])}; loss minimal at Z = "
                         f"{_f(p['min_loss_Z_at_median_path'], 1)} (median path {_f(p['median_path'], 1)}), "
                         f"interior minimum: {p['interior_minimum']}")
    e = R["E"]
    L += ["", "## Part E (registered secondary, negative control): paired G_RCM - G_GEN3C on common cases", "",
          f"n {e['n']}: G_RCM {_f(e['G_RCM'])}, G_GEN3C {_f(e['G_GEN3C'])} {_ci(e['G_GEN3C_CI'])}, difference "
          f"{_f(e['diff'])} {_ci(e['diff_CI'])}; GEN3C rho(path) {_f(e['rho_path_GEN3C'])}, rho(M15) "
          f"{_f(e['rho_M15_GEN3C'])}"]
    F = R["F_exploratory"]
    L += ["", "## Part F (EXPLORATORY)", "",
          "rho(M(D), Y): " + ", ".join(f"{k} {_f(v)}" for k, v in F["rho_D_curve"].items()),
          "dir_dominant: " + "; ".join(f"{k} n {v['n']} loss {_f(v['loss_rate'])} rho(path) {_f(v['rho_path'])}"
                                       for k, v in F["dir_dominant"].items()),
          f"visible permanence: rho(path) {_f(F['visible_permanence']['rho_path'])}, rho(M15) "
          f"{_f(F['visible_permanence']['rho_M15'])}",
          f"off-centre multivariable (n {F['offcentre_multivariable']['n']}, {F['offcentre_multivariable']['fit']}): "
          + (", ".join(f"{k} {_f(v)} {_ci(F['offcentre_multivariable']['CI'][k])}"
                       for k, v in F["offcentre_multivariable"]["coef"].items())
             if F["offcentre_multivariable"]["coef"] else "-")]
    return "\n".join(L) + "\n"


def figures(R: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F = R["F_exploratory"]["rho_D_curve"]
    ds = [5, 10, 15, 20, 30, 50, 100]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(ds, [F[str(d)] for d in ds], "o-", color="#4a6fa5", label="rho(M(D), Y)")
    ax.axhline(F["path"], color="#c0392b", ls="--", lw=1, label="rho(path, Y)")
    ax.axhline(F["P (D = inf)"], color="grey", ls=":", lw=1, label="rho(P, Y)")
    ax.set_xscale("log")
    ax.set_xlabel("assumed depth D (pose units)")
    ax.set_ylabel("Spearman with hidden permanence")
    ax.set_title("Part F (exploratory): rho(D) curve, primary A/B cohort", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_rho_D_curve.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=REPO / "data" / "raw" / "per_case_scores.csv")
    ap.add_argument("--analysis", type=Path, default=P4 / "analysis")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    t = assemble(a.analysis, a.scores)
    R = run(t, a.n_boot)
    text = report(R)
    (a.analysis / "phase4_results.md").write_text(text)
    (a.analysis / "phase4_results.json").write_text(json.dumps(R, indent=1, default=lambda o: str(o)))
    figures(R, a.analysis)
    print(text)


if __name__ == "__main__":
    main()
