"""hans_e1, exploratory (NOT pre-registered): does the benchmark's own POSITION metric punish a poor start?

The start check (PREREG.md) found that ReCamMaster's object permanence barely depends on start_overlap. Permanence is
VLM-judged. PersistBench's position metric is motion continuity: per frame exp(-centre distance / sqrt(mean
reference-mask area)), the object tracked by SAM2, null when there is no track (Jiwon, 16 Nov 2026). If a clip that
starts at the input view has its object off position, motion continuity should fall with start_overlap for
ReCamMaster, even though permanence does not. This reads Guangzhao's official tier-B scores (per_case_scores.csv,
not ours to publish: never commit it) next to start_offsets.csv and archive_camera_paths.csv. No GPU.

    python notebooks/hans_e1/start_motion.py --scores <per_case_scores.csv>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
MODELS = {"ReCamMaster": "rcm", "GEN3C": "gen3c"}
METRICS = {"motion_continuity_visible": "mc_vis", "motion_continuity_invisible": "mc_inv",
           "object_permanence_visible": "op_vis", "object_permanence_invisible": "op_inv"}
BINS = [0.0, 0.1, 0.3, 0.5, 1.0001]
BIN_NAMES = ["<0.1", "0.1-0.3", "0.3-0.5", ">=0.5"]


def joined(scores_csv: Path, paths_csv: Path, starts_csv: Path) -> pd.DataFrame:
    s = pd.read_csv(scores_csv)
    s = s[s["model"].isin(MODELS)]
    wide = None
    for model, short in MODELS.items():
        m = s[s["model"] == model][["subset", "uid", *METRICS]].rename(
            columns={k: f"{short}_{v}" for k, v in METRICS.items()})
        wide = m if wide is None else wide.merge(m, on=["subset", "uid"])
    paths = pd.read_csv(paths_csv)[["subset", "uid", "path", "net_forward"]]
    return paths.merge(pd.read_csv(starts_csv), on=["subset", "uid"]).merge(wide, on=["subset", "uid"])


def ols_overlap(t: pd.DataFrame, y: str) -> tuple[float, float, int]:
    """Coefficient of start_overlap (overlap 0 -> 1) in OLS of y on log path, forward, static, start_overlap, over
    rows where y is not null; 95% CI half-width; n."""
    d = t[t[y].notna() & (t["path"] > 0)]
    x = np.column_stack([np.ones(len(d)), np.log(d["path"]), (d["net_forward"] > 0).astype(float),
                         (d["subset"] == "static").astype(float), d["start_overlap"]])
    b, *_ = np.linalg.lstsq(x, d[y].to_numpy(float), rcond=None)
    resid = d[y].to_numpy(float) - x @ b
    sigma2 = resid @ resid / (len(d) - x.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(x.T @ x)))
    return float(b[-1]), float(1.96 * se[-1]), len(d)


def report(t: pd.DataFrame) -> str:
    lines = [f"{len(t)} cases joined (archive_camera_paths x start_offsets x both models' official scores)", "",
             "OLS of each score on log path, forward, subset and start_overlap (non-null rows only).",
             "start_overlap coefficient = change in the score from overlap 0 to overlap 1, 95% CI:"]
    for short, name in (("rcm", "ReCamMaster"), ("gen3c", "GEN3C")):
        for m in METRICS.values():
            b, h, n = ols_overlap(t, f"{short}_{m}")
            lines.append(f"  {name:11s} {m:6s} {b:+.3f} [{b - h:+.3f}, {b + h:+.3f}]  n={n}  "
                         f"null={t[f'{short}_{m}'].isna().mean():.1%}")
    t = t.assign(bin=pd.cut(t["start_overlap"], BINS, right=False, labels=BIN_NAMES))
    k = t.groupby(["subset", "bin"], observed=True)
    cols = {"n": k.size(), "median_path": k.path.median()}
    for short in MODELS.values():
        cols[f"{short}_mc_vis"] = k[f"{short}_mc_vis"].mean()
        cols[f"{short}_mc_inv"] = k[f"{short}_mc_inv"].mean()
        cols[f"{short}_mc_inv_null"] = k[f"{short}_mc_inv"].apply(lambda s: s.isna().mean())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        lines += ["", "Mean motion continuity by start overlap (null = no track; nulls left out of the means):",
                  pd.DataFrame(cols).round(3).to_string()]
    lines += ["", "Reading guide: if ReCamMaster's mc_vis drops with start overlap (positive coefficient) while its",
              "op_inv does not, the benchmark's position metric does punish the frame-0 copy, and tower.py's",
              "'in place' tracks motion continuity rather than permanence. Exploratory: no decision rule."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", type=Path, required=True, help="Guangzhao's per_case_scores.csv (do not commit)")
    ap.add_argument("--paths", type=Path, default=HERE / "archive_camera_paths.csv")
    ap.add_argument("--starts", type=Path, default=HERE / "start_offsets.csv")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    text = report(joined(a.scores, a.paths, a.starts))
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
