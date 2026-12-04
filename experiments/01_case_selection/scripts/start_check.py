"""hans_e1 start check: does ReCamMaster lose points because it cannot START at the requested view?

E2's diagnostic found that ReCamMaster's first generated frame is a copy of the input's first frame (full 50-step
clips too), while the requested camera starts turned 1-12 degrees away from it. If the object is somewhere else in
the requested first view, a clip that starts at the input view has it off position from frame 0, whatever the model
remembers. This asks, across the archive, whether that start offset predicts ReCamMaster's failures beyond the camera
path, and whether it does so for ReCamMaster specifically (GEN3C renders from 3D and should not care).
Pre-registration: prereg/hans_e1_PREREG.md, "Start check".

  measure  (where the archive is; CPU, numpy only): per case, from the archive's own files,
           start_turn_deg / start_shift: the reference camera's first pose seen from the input camera's first pose;
           start_overlap: IoU of the input and reference object masks at frame 0, inside the band ReCamMaster sees
           (cover-resize to 832x480 + centre crop). That is the object overlap a clip gets at frame 0 if it starts
           exactly at the input view.
  compare  the registered analysis: logistic regression of success (inv >= 0.5) on log path, forward, subset and
           start_overlap, for each model; the ReCamMaster - GEN3C difference by paired bootstrap; success by bin.

    python experiments/01_case_selection/scripts/start_check.py measure --archive <archive> --out start_offsets.csv
    python experiments/01_case_selection/scripts/start_check.py compare --starts start_offsets.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parents[2] / "_shared") not in sys.path:      # archive_scores.py is in experiments/_shared/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_shared"))
from archive_scores import SCORES, with_scores  # noqa: E402

HERE = Path(__file__).parent
SUCCESS = 0.5                      # rcm_inv / gen3c_inv >= 0.5, as archive_check_summary.txt
N_BOOT, SEED = 2000, 0
BINS = [0.0, 0.1, 0.3, 0.5, 1.0001]
BIN_NAMES = ["<0.1", "0.1-0.3", "0.3-0.5", ">=0.5"]
LOW = 0.3                          # "low start overlap" for the prevalence figure and the stratified reporting


def _depth_check():
    spec = importlib.util.spec_from_file_location("hans_e1_depth_check", HERE.resolve().parents[1] / "_shared" / "depth_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def start_pose(input_c2w0: np.ndarray, reference_c2w0: np.ndarray) -> tuple[float, float]:
    """(rotation angle in degrees, translation length) of the reference's first pose in the input's first frame."""
    rel = np.linalg.inv(input_c2w0) @ reference_c2w0
    angle = math.degrees(math.acos(float(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1))))
    return angle, float(np.linalg.norm(rel[:3, 3]))


def start_overlap(input_mask0: np.ndarray, reference_mask0: np.ndarray) -> tuple[float, int, int]:
    """IoU of the two frame-0 masks inside ReCamMaster's band, and each mask's pixels there. NaN IoU when the input
    object is not in the band at frame 0 (nothing to compare)."""
    h, w = input_mask0.shape
    assert reference_mask0.shape == (h, w), (input_mask0.shape, reference_mask0.shape)
    rows, cols = _depth_check().model_band(w, h)
    a, b = input_mask0[rows, cols].astype(bool), reference_mask0[rows, cols].astype(bool)
    union = int((a | b).sum())
    iou = (a & b).sum() / union if a.any() and union else math.nan
    return float(iou), int(a.sum()), int(b.sum())


def measure(archive: Path, paths_csv: Path, out: Path) -> tuple[pd.DataFrame, list[str]]:
    from vmem.data.archive import load_camera, load_masks  # the team's readers for the archive's files

    cases = pd.read_csv(paths_csv, dtype=str)[["subset", "uid"]]
    rows, missing = [], []
    for subset, uid in cases.itertuples(index=False):
        d = Path(archive).expanduser() / subset / uid
        files = [d / v / f for v in ("input", "reference") for f in ("camera_params.npy", "masks.npz")]
        if not all(f.is_file() for f in files):
            missing.append(f"{subset}/{uid}")
            continue
        turn, shift = start_pose(load_camera(files[0])["cam_poses"][0], load_camera(files[2])["cam_poses"][0])
        iou, in_px, ref_px = start_overlap(load_masks(files[1])[0], load_masks(files[3])[0])
        rows.append({"subset": subset, "uid": uid, "start_turn_deg": round(turn, 3), "start_shift": round(shift, 5),
                     "start_overlap": round(iou, 4), "input_px_f0": in_px, "reference_px_f0": ref_px})
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df, missing


# ------------------------------------------------------------------ the registered analysis
def _design(t: pd.DataFrame) -> np.ndarray:
    """Columns: intercept, log path, forward, static (subset), start_overlap."""
    return np.column_stack([np.ones(len(t)), np.log(t["path"]), (t["net_forward"] > 0).astype(float),
                            (t["subset"] == "static").astype(float), t["start_overlap"]])


def logit_fit(x: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood logistic regression by Newton steps (no statsmodels needed): coefficients, std errors.
    Raises FloatingPointError when the fit does not converge (e.g. complete separation in a bootstrap sample)."""
    b = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ b)))
        wts = p * (1 - p)
        hess = x.T @ (x * wts[:, None])
        step = np.linalg.solve(hess, x.T @ (y - p))
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            cov = np.linalg.inv(hess)
            if np.max(np.abs(b)) > 50:
                raise FloatingPointError("separation")
            return b, np.sqrt(np.diag(cov))
    raise FloatingPointError("no convergence")


def bootstrap_diff(x: np.ndarray, y_rcm: np.ndarray, y_gen: np.ndarray, n_boot: int = N_BOOT,
                   seed: int = SEED) -> tuple[float, float, int]:
    """Paired bootstrap over cases of (ReCamMaster - GEN3C) start_overlap coefficient: 95% CI, and how many resamples
    were skipped because a fit did not converge."""
    rng = np.random.default_rng(seed)
    diffs, skipped = [], 0
    for _ in range(n_boot):
        i = rng.integers(0, len(y_rcm), len(y_rcm))
        try:
            diffs.append(logit_fit(x[i], y_rcm[i])[0][-1] - logit_fit(x[i], y_gen[i])[0][-1])
        except (FloatingPointError, np.linalg.LinAlgError):
            skipped += 1
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), skipped


def compare(paths_csv: Path, starts_csv: Path, n_boot: int = N_BOOT, scores_csv: Path | None = SCORES
            ) -> tuple[str, dict]:
    t = with_scores(pd.read_csv(paths_csv), scores_csv).merge(pd.read_csv(starts_csv), on=["subset", "uid"])
    n_joined = len(t)
    t = t[(t["path"] > 0) & t["start_overlap"].notna()].reset_index(drop=True)
    x = _design(t)
    y = {m: (t[f"{m}_inv"] >= SUCCESS).astype(float).to_numpy() for m in ("rcm", "gen3c")}
    fit = {m: logit_fit(x, y[m]) for m in y}
    coef = {m: (fit[m][0][-1], fit[m][0][-1] - 1.96 * fit[m][1][-1], fit[m][0][-1] + 1.96 * fit[m][1][-1])
            for m in y}
    lo, hi, skipped = bootstrap_diff(x, y["rcm"], y["gen3c"], n_boot)
    rcm_sig = coef["rcm"][1] > 0
    specific = rcm_sig and lo > 0
    verdict = ("CONFIRMED (ReCamMaster-specific)" if specific else
               "GENERAL (both models)" if rcm_sig else "NOT SUPPORTED")

    lines = [f"{n_joined} cases joined; {n_joined - len(t)} dropped (no input object in the band at frame 0, "
             f"or no path); {len(t)} analysed",
             f"start_turn_deg: median {t.start_turn_deg.median():.2f}, 5-95% {t.start_turn_deg.quantile(.05):.2f}"
             f"-{t.start_turn_deg.quantile(.95):.2f}; start_shift median {t.start_shift.median():.4g}",
             f"start_overlap: median {t.start_overlap.median():.2f}; share below {LOW}: "
             f"{(t.start_overlap < LOW).mean():.1%} (static {(t[t.subset == 'static'].start_overlap < LOW).mean():.1%},"
             f" dynamic {(t[t.subset == 'dynamic'].start_overlap < LOW).mean():.1%})",
             f"Spearman start_overlap with path {t.start_overlap.corr(t.path, method='spearman'):+.3f}, "
             f"with start_turn_deg {t.start_overlap.corr(t.start_turn_deg, method='spearman'):+.3f}", "",
             "Logistic regression of success (inv >= 0.5) on log path, forward, subset and start_overlap.",
             "start_overlap coefficient = log-odds from overlap 0 to overlap 1 (95% Wald CI):"]
    for m, name in (("rcm", "ReCamMaster"), ("gen3c", "GEN3C")):
        b, se = fit[m]
        lines.append(f"  {name:11s} start_overlap {coef[m][0]:+.2f} [{coef[m][1]:+.2f}, {coef[m][2]:+.2f}]   "
                     f"(log path {b[1]:+.2f}, forward {b[2]:+.2f}, static {b[3]:+.2f})")
    lines.append(f"  ReCamMaster - GEN3C: {coef['rcm'][0] - coef['gen3c'][0]:+.2f}, paired bootstrap 95% CI "
                 f"[{lo:+.2f}, {hi:+.2f}] ({n_boot} resamples, seed {SEED}, {skipped} skipped)")
    t["bin"] = pd.cut(t["start_overlap"], BINS, right=False, labels=BIN_NAMES)
    k = t.groupby(["subset", "bin"], observed=True)
    table = pd.DataFrame({"n": k.size(), "median_path": k.path.median(),
                          "rcm_success": k.rcm_inv.apply(lambda s: (s >= SUCCESS).mean()),
                          "gen3c_success": k.gen3c_inv.apply(lambda s: (s >= SUCCESS).mean())}).round(3)
    lines += ["", "Success by start overlap (median path shown: the bins must not just be path bins):",
              table.to_string(), "",
              "Registered rule: CONFIRMED if ReCamMaster's start_overlap coefficient has its 95% CI above 0 AND",
              "the ReCamMaster - GEN3C bootstrap CI is above 0; GENERAL if only the first holds; else NOT SUPPORTED.",
              f"Verdict: {verdict}"]
    return "\n".join(lines), {"verdict": verdict, "coef": coef, "diff_ci": (lo, hi), "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="per-case start offset from the archive (CPU)")
    m.add_argument("--archive", type=Path, required=True)
    m.add_argument("--paths", type=Path, default=HERE.resolve().parents[1] / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    m.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare", help="the pre-registered analysis")
    c.add_argument("--paths", type=Path, default=HERE.resolve().parents[1] / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    c.add_argument("--starts", type=Path, required=True)
    c.add_argument("--out", type=Path)
    c.add_argument("--n-boot", type=int, default=N_BOOT)
    c.add_argument("--scores", type=Path, default=SCORES, help="per_case_scores.csv (gitignored)")
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        df, missing = measure(a.archive, a.paths, a.out)
        print(f"measured {len(df)} cases -> {a.out}; missing files for {len(missing)}: {missing[:10]}")
        print(df.describe().round(3).to_string())
        return 0
    text, _ = compare(a.paths, a.starts, a.n_boot, a.scores)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
