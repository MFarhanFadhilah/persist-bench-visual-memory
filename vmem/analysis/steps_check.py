"""Step-count check (H6, prereg/E0T.md): are 30 denoising steps as good as 50 for our question?

Running every later condition at 30 steps instead of 50 cuts the GPU time of a clip by about 40 %
(playbook §7, budget option 4), but only if it does not change what we measure. This compares the
6 E0 cases at 50 steps (E0, ``outputs/E0/baseline``) with the same cases, seed and prompt at 30
steps (``configs/e0t_steps.yaml``, ``outputs/E0T/steps30``):

    python -m vmem.analysis.steps_check --config configs/e0t_steps.yaml \\
        --baseline-results <E0 results dir> --results <E0T results dir> \\
        --seed-results <E0S seed 1 results dir> <E0S seed 2 results dir> --out <csv>

Per case: invisible and visible permanence at 50 and 30 steps, whether the verdict flips
(`vmem.analysis.stats.flip`, threshold 0.5), the change in all six official scores
(`vmem.metrics.results.compare_runs`), the pixel difference between the two clips on the whole clip
and from the frame the object leaves (`vmem.analysis.run_diff`), and the minutes each clip took
(from the run manifest). Nothing is re-implemented: scores, deltas and PSNR/SSIM come from the
modules that already compute them.

**Decision (fixed in prereg/E0T.md):** 30 steps may be used for later experiments only if

1. no verdict flips (0 of 6),
2. visible permanence stays >= 0.8 in all 6 cases at 30 steps, and
3. the largest change in invisible permanence is no larger than the seed-to-seed spread measured
   by E0-S (the largest max - min over seeds 0, 1, 2 on its 4 cases). A step-count change smaller
   than seed noise is not one we can see.

Without the E0-S results the third check is "pending" and so is the decision. The two runs must
have the same scorer tier (tier A and tier B are never compared).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from vmem.analysis.stats import flip
from vmem.config import load_config
from vmem.data.cases import load_cases
from vmem.runlog import make_run_id, manifest_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
SUCCESS = 0.5
VISIBLE_MIN = 0.8
INV, VIS = "object_permanence_invisible", "object_permanence_visible"


def seed_spread(results_dirs: list[str | Path]) -> pd.DataFrame:
    """Per case scored in at least two of the dirs: max - min invisible permanence over the seeds."""
    from vmem.metrics.results import load_case_results

    frames = [load_case_results(d)[["subset", "uid", INV]].assign(run=i) for i, d in enumerate(results_dirs)]
    t = pd.concat(frames, ignore_index=True)
    g = t.groupby(["subset", "uid"])[INV]
    out = pd.DataFrame({"seeds": g.count(), "spread": g.max() - g.min()}).reset_index()
    return out[out.seeds >= 2]


def manifest_minutes(persist_root: str | Path, experiment: str, condition: str, uids, seed: int) -> dict:
    """{uid: minutes} for the clips the run manifest records as done."""
    out = {}
    for uid in uids:
        p = manifest_dir(persist_root) / f"{make_run_id(experiment, condition, uid, seed)}.json"
        if p.is_file():
            rec = json.loads(p.read_text())
            if rec.get("status") == "done" and rec.get("minutes") is not None:
                out[uid] = float(rec["minutes"])
    return out


def case_table(baseline_results, results) -> pd.DataFrame:
    from vmem.metrics.results import compare_runs, load_run

    base = load_run(baseline_results)
    tiers = {str(base.scorer_tier.iloc[0]) if not base.empty else None,
             str(load_run(results).scorer_tier.iloc[0]) if not load_run(results).empty else None}
    if len(tiers) > 1:
        raise SystemExit(f"the two runs were scored by different tiers {sorted(map(str, tiers))}; "
                         "tier A and tier B are never compared")
    base = base.set_index("case_uid")
    t = compare_runs(baseline_results, results)
    t[f"{INV}_50"] = base.loc[t.case_uid, INV].astype(float).to_numpy()
    t[f"{VIS}_50"] = base.loc[t.case_uid, VIS].astype(float).to_numpy()
    t = t.rename(columns={INV: f"{INV}_30", VIS: f"{VIS}_30"})
    t["flip"] = [flip(b, a, SUCCESS) for b, a in zip(t[f"{INV}_50"], t[f"{INV}_30"])]
    return t


def decide(table: pd.DataFrame, spread: pd.DataFrame | None, n_expected: int) -> dict:
    flips = int((table.flip != 0).sum())
    low_visible = int((table[f"{VIS}_30"] < VISIBLE_MIN).sum())
    max_delta = float(table[f"delta_{INV}"].abs().max())
    checks = {
        "cases_scored_in_both": f"{len(table)} of {n_expected}",
        "1_no_verdict_flips": flips == 0,
        "2_visible_permanence_ok": low_visible == 0,
        "max_abs_delta_invisible": round(max_delta, 3),
    }
    if spread is None or spread.empty:
        checks["seed_spread"] = None
        checks["3_within_seed_noise"] = "pending"
    else:
        noise = float(spread.spread.max())
        checks["seed_spread"] = round(noise, 3)
        checks["3_within_seed_noise"] = max_delta <= noise
    if len(table) < n_expected:
        decision = "pending: not every case is scored in both runs"
    elif not (checks["1_no_verdict_flips"] and checks["2_visible_permanence_ok"]):
        decision = "keep 50 steps"
    elif checks["3_within_seed_noise"] == "pending":
        decision = "pending: needs the E0-S results (--seed-results)"
    else:
        decision = "30 steps allowed for later experiments" if checks["3_within_seed_noise"] else "keep 50 steps"
    checks["decision"] = decision
    return checks


def video_diff(cfg: dict, cases, uids) -> pd.DataFrame:
    """PSNR/SSIM of the 30-step clip against the 50-step clip: whole clip and memory segment."""
    from vmem.analysis.run_diff import compare_videos, exit_frames
    from vmem.experiments.clips import clips

    root = cfg["paths"]["persist_root"]
    a = clips(root, "E0", "baseline", uids, 0)
    b = clips(root, cfg["experiment"], "steps30", uids, 0)
    if not (set(a) & set(b)):
        return pd.DataFrame()
    whole = compare_videos(a, b)
    memory = compare_videos(a, b, start_frames=exit_frames(cases))
    return whole.merge(memory, on="uid", suffixes=("_clip", "_memory"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="30 vs 50 denoising steps on the E0 cases (prereg/E0T.md)")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/e0t_steps.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="dotted config overrides, e.g. paths.persist_root=…")
    ap.add_argument("--baseline-results", required=True, help="scored E0 run (50 steps, seed 0)")
    ap.add_argument("--results", required=True, help="scored E0T run (30 steps, seed 0)")
    ap.add_argument("--seed-results", nargs="*", default=[],
                    help="scored E0S runs (seeds 1 and 2); the E0 run is added as seed 0")
    ap.add_argument("--out", type=Path, help="write the per-case table here as CSV")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, a.set)
    uids = cfg["cases"]["uids"]
    cases = load_cases(REPO_ROOT / cfg["cases"]["table"], cfg["paths"]["data_root"], uids=uids)
    table = case_table(a.baseline_results, a.results)
    spread = seed_spread([a.baseline_results, *a.seed_results]) if a.seed_results else None

    root = cfg["paths"]["persist_root"]
    m50 = manifest_minutes(root, "E0", "baseline", uids, 0)
    m30 = manifest_minutes(root, cfg["experiment"], "steps30", uids, 0)
    table["minutes_50"] = table.uid.map(m50)
    table["minutes_30"] = table.uid.map(m30)
    diff = video_diff(cfg, cases, uids)
    if not diff.empty:
        table = table.merge(diff[["uid", "psnr_mean_clip", "ssim_mean_clip", "psnr_mean_memory", "ssim_mean_memory"]],
                            on="uid", how="left")

    cols = ["subset", "uid", f"{INV}_50", f"{INV}_30", "flip", f"{VIS}_50", f"{VIS}_30",
            *[c for c in table.columns if c.startswith("delta_")],
            *[c for c in ("minutes_50", "minutes_30", "psnr_mean_clip", "ssim_mean_clip",
                          "psnr_mean_memory", "ssim_mean_memory") if c in table.columns]]
    table = table[cols]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))
    print()
    if diff.empty:
        print("(clips not found under paths.persist_root: no PSNR/SSIM columns)")
    for k, v in decide(table, spread, len(uids)).items():
        print(f"{k:28s} {v}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
