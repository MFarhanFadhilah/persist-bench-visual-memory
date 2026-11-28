"""E2-RT (PREREG.md, "E2-RT: the requested camera's turn"): exactly the registered analysis.

Does the REQUESTED camera's maximum turn raise ReCamMaster's hidden-object loss with log path and direction held
fixed? Phase 4's primary A/B cohort, tier B, video bootstrap 2,000 seed 0, Phase 4's fit_logit (ridge fallback) and
safeguards. Inputs joined in memory; aggregates only -> t3/e2rt_results.{md,json}.

  primary     logit P(lost) = b0 + b1 c(log path) + b2 forward + b3 turn10        lost = hidden permanence < 0.5
              turn10 = max_target_turn_deg / 10; c(log path) = log path - the cohort's median log path
  secondary   (a) the same with has_drastic_rotation (max_target_turn_deg > 30) instead of turn10;
              (b) hidden motion continuity, OLS on the primary terms, no track = 0 and no track excluded;
              (c) GEN3C, the primary model (negative control)
  sensitivity (d) + offcentre0_deg; (e) + c(log path) x turn10

    python notebooks/hans_e2/scripts/e2rt_analyse.py --scores data/raw/per_case_scores.csv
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
P4 = HANS_E1 / "p4" / "analysis"
OUT = Path(__file__).resolve().parents[1] / "t3"
N_BOOT, SEED = an.N_BOOT, an.SEED
TURN_UNIT, DRASTIC = 10.0, 30.0


def assemble(scores: Path | None, p4: Path = P4) -> pd.DataFrame:
    e = pd.read_csv(p4 / "eligible.csv")
    g = pd.read_csv(p4 / "distance_limit_cases.csv", usecols=["uid", "max_target_turn_deg", "offcentre0_deg"])
    t = e.merge(g, on="uid")
    if scores is not None:
        t = t.merge(an.load_scores(scores), on=["subset", "uid"], how="left")
    return t


def cohort(t: pd.DataFrame) -> pd.DataFrame:
    return t[t.eligible.astype(bool) & ~t.pilot.astype(bool)].dropna(subset=["max_target_turn_deg"]).copy()


def design(df: pd.DataFrame, med: float, term: str = "turn10", extra: tuple[str, ...] = ()) -> tuple[np.ndarray, list]:
    cl = np.log(df.path.to_numpy(float)) - med
    turn = df.max_target_turn_deg.to_numpy(float)
    x = turn / TURN_UNIT if term == "turn10" else (turn > DRASTIC).astype(float)
    cols, names = [cl, (df.dir_primary == "forward").to_numpy(float), x], ["c_log_path", "forward", term]
    for e in extra:
        cols.append(cl * x if e == "c_log_path_x_turn10" else df[e].to_numpy(float))
        names.append(e)
    return np.column_stack(cols), names


def effects(predict, n: int) -> dict:
    """Unit-step differences of the linear predictor (plain and ridge fits read the same way), every term at 0."""
    base = predict(np.zeros((1, n)))[0]
    return {j: float(predict(np.eye(n)[[j]])[0] - base) for j in range(n)}


def rule(ci, up="raises loss", down="lowers loss") -> str:
    lo, hi = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not computable"
    return up if lo > 0 else (down if hi < 0 else "not established")


def logit(df: pd.DataFrame, ycol: str, med: float, term: str = "turn10", extra=(), n_boot: int = N_BOOT) -> dict:
    x = df.dropna(subset=[ycol, *[e for e in extra if e in df]])
    y = (x[ycol] < an.LOST_BELOW).astype(int).to_numpy()
    X, names = design(x, med, term, tuple(extra))
    fit = an.fit_logit(X, y)
    out = {"n": len(x), "lost": int(y.sum()), "kept": int((1 - y).sum()), "videos": int(x.video.nunique()),
           "terms": names, "fit": fit.kind, "note": fit.note}
    if fit.kind == "invalid":
        out["status"] = "fit invalid"
        return out
    eff = effects(fit.logit, X.shape[1])
    out["coef"] = {names[j]: v for j, v in eff.items()}
    boot, invalid, kinds = [], 0, []
    for i in an.bootstrap_indices(x.video.to_numpy(), n_boot, SEED):
        f = an.fit_logit(X[i], y[i])
        if f.kind == "invalid":
            invalid += 1
            continue
        kinds.append(f.kind)
        boot.append(effects(f.logit, X.shape[1]))
    out["CI"] = {names[j]: [an.pct([b[j] for b in boot], 0.025), an.pct([b[j] for b in boot], 0.975)]
                 for j in range(len(names))}
    out["invalid_share"] = invalid / n_boot
    out["ridge_share"] = float(np.mean([k == "ridge" for k in kinds])) if kinds else float("nan")
    if out["lost"] < an.MIN_EACH or out["kept"] < an.MIN_EACH:
        out["status"] = "no claim (fewer than 50 lost or 50 kept)"
    elif out["invalid_share"] > an.INVALID_MAX:
        out["status"] = "unstable (> 10% invalid resamples)"
    else:
        out["status"] = "ok"
        out["reading"] = {k: rule(v) for k, v in out["CI"].items()}
    return out


def ols(df: pd.DataFrame, ycol: str, med: float, n_boot: int = N_BOOT) -> dict:
    x = df.dropna(subset=[ycol])
    X, names = design(x, med)
    A = np.column_stack([np.ones(len(X)), X])
    y = x[ycol].to_numpy(float)
    fit = lambda i: np.linalg.lstsq(A[i], y[i], rcond=None)[0]           # noqa: E731
    b0 = fit(np.arange(len(y)))
    boot = np.array([fit(i) for i in an.bootstrap_indices(x.video.to_numpy(), n_boot, SEED)])
    ci = {n: [an.pct(boot[:, j + 1], 0.025), an.pct(boot[:, j + 1], 0.975)] for j, n in enumerate(names)}
    return {"n": len(x), "videos": int(x.video.nunique()), "coef": {n: float(b0[j + 1]) for j, n in enumerate(names)},
            "CI": ci, "reading": {k: rule(v, "raises the score", "lowers the score") for k, v in ci.items()}}


def run(t: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    c = cohort(t)
    med = float(np.median(np.log(c.path)))
    base = c.assign(mc0=c.rcm_mc_inv.fillna(0.0))
    return {
        "judge": an.JUDGE, "n_boot": n_boot, "seed": SEED, "cohort": len(c), "videos": int(c.video.nunique()),
        "median_path": float(np.exp(med)), "share_drastic": float((c.max_target_turn_deg > DRASTIC).mean()),
        "primary_rcm": logit(c, "rcm_op_inv", med, n_boot=n_boot),
        "secondary_drastic_rcm": logit(c, "rcm_op_inv", med, term="drastic", n_boot=n_boot),
        "secondary_mc_rcm": {"no_track_0": ols(base, "mc0", med, n_boot),
                             "no_track_excluded": ols(base, "rcm_mc_inv", med, n_boot),
                             "n_no_track": int(base.rcm_mc_inv.isna().sum())},
        "control_gen3c": logit(c, "gen3c_op_inv", med, n_boot=n_boot),
        "sensitivity_offcentre0": logit(c, "rcm_op_inv", med, extra=("offcentre0_deg",), n_boot=n_boot),
        "sensitivity_interaction": logit(c, "rcm_op_inv", med, extra=("c_log_path_x_turn10",), n_boot=n_boot),
    }


def _f(v):
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.3f}"


def _line(name: str, m: dict, keys=None) -> str:
    if "coef" not in m:
        return f"- {name}: {m.get('status')} (n {m.get('n')})"
    keys = keys or m["coef"].keys()
    parts = [f"{k} {_f(m['coef'][k])} [{_f(m['CI'][k][0])}, {_f(m['CI'][k][1])}]"
             + (f" -> {m['reading'][k]}" if m.get("reading") else "") for k in keys]
    head = f"- {name}: n {m['n']}" + (f" ({m['lost']} lost)" if "lost" in m else "") + f", {m['videos']} videos"
    tail = f"; fit {m['fit']}, status {m['status']}" if "fit" in m else ""
    return head + "; " + "; ".join(parts) + tail


def report(R: dict) -> str:
    L = [f"# E2-RT results (judge {R['judge']}, tier B; video bootstrap {R['n_boot']}, seed {R['seed']})", "",
         f"Cohort: Phase 4 primary A/B, {R['cohort']} cases, {R['videos']} videos; median path {R['median_path']:.2f}; "
         f"share with max_target_turn_deg > 30: {R['share_drastic']:.3f}. Turn per 10 degrees.", "",
         "## Primary (registered): logit P(lost) on c(log path), forward, turn10", "",
         _line("ReCamMaster", R["primary_rcm"]), "", "## Registered secondary", "",
         _line("(a) has_drastic_rotation instead of turn10", R["secondary_drastic_rcm"]),
         _line("(b) hidden motion continuity, no track = 0 (OLS)", R["secondary_mc_rcm"]["no_track_0"]),
         _line("(b) hidden motion continuity, no track excluded (OLS)", R["secondary_mc_rcm"]["no_track_excluded"]),
         f"  cases without a hidden track: {R['secondary_mc_rcm']['n_no_track']}",
         _line("(c) GEN3C (negative control)", R["control_gen3c"]), "", "## Sensitivity (registered, descriptive)", "",
         _line("(d) + offcentre0_deg", R["sensitivity_offcentre0"]),
         _line("(e) + c(log path) x turn10", R["sensitivity_interaction"])]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=REPO / "data" / "raw" / "per_case_scores.csv")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    R = run(assemble(a.scores), a.n_boot)
    text = report(R)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e2rt_results.md").write_text(text)
    (a.out / "e2rt_results.json").write_text(json.dumps(R, indent=1, default=str))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
