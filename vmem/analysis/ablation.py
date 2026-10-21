"""Reading an ablation sweep: which block's removal moved the output, and which moved the metrics.

Two rankings, because ``docs/ablation_plan.md`` section 8 reads two different things:

* :func:`rank_blocks` - Stable Flow's criterion. The vital block is the one whose removal moves the
  output furthest from the unablated baseline (lowest PSNR). Needs only the clips, so it can be read
  the moment the sweep finishes: no judge, no dataset, no GPU.
* :func:`rank_by_metrics` - the project's criterion. A **memory** block is one whose removal drops
  the *invisible*-segment metrics more than the *visible*-segment ones, consistently across cases.
  Needs PersistBench scores (:mod:`vmem.metrics`), so it comes later.

Both are restricted to each case's own memory segment where that is meaningful: the object leaves
the input view at a different frame in every case, so a single global frame index would use the
wrong exit for every case but one.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from vmem.analysis.run_diff import compare_videos
from vmem.experiments.clips import clips

RANK_COLUMNS = ["condition", "blocks", "cases", "frames", "psnr_mean", "ssim_mean"]


def _score_keys() -> tuple[tuple[str, ...], tuple[str, ...], list[str]]:
    """(invisible, visible, all) score keys, imported on use.

    PersistBench is only needed to read *scores*; :func:`rank_blocks` reads clips. Importing it at
    module level would make the cheap half of the plan - generate, then rank - depend on the whole
    metric stack being installed, which on a pod it is not.
    """
    from vmem.metrics.persistbench import SCORE_KEYS

    invisible = tuple(k for k in SCORE_KEYS if k.endswith("_invisible"))
    visible = tuple(k for k in SCORE_KEYS if k.endswith("_visible"))
    return invisible, visible, list(SCORE_KEYS)


def _blocks_of(condition: str, prefix: str) -> list[int]:
    """``ablate_b00-02`` -> [0, 1, 2]; ``ablate_b07`` -> [7]."""
    tail = condition[len(prefix):].lstrip("_")
    if not tail.startswith("b"):
        raise ValueError(f"{condition!r} is not a {prefix!r} sweep condition")
    parts = tail[1:].split("-")
    if len(parts) == 1:
        return [int(parts[0])]
    return list(range(int(parts[0]), int(parts[1]) + 1))


def sweep_conditions_present(outputs_root: str | Path, experiment: str, prefix: str = "ablate") -> list[str]:
    """The sweep conditions that have an output folder, in block order."""
    root = Path(outputs_root) / "outputs" / experiment
    if not root.is_dir():
        return []
    found = []
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        try:
            found.append((_blocks_of(entry.name, prefix), entry.name))
        except ValueError:
            continue
    return [name for _, name in sorted(found)]


def rank_blocks(
    outputs_root: str | Path,
    experiment: str,
    uids,
    seed: int,
    *,
    baseline: str = "baseline",
    prefix: str = "ablate",
    conditions: list[str] | None = None,
    start_frames: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """One row per sweep condition: how far its ablation moved the output from ``baseline``.

    Sorted most-changed first, so the head of the table is the vital set. ``start_frames`` restricts
    each case to its own memory segment (``vmem.analysis.run_diff.exit_frames``), which is the
    reading the plan asks for; without it the whole clip is compared and camera and texture damage
    is mixed in with memory loss, so the column ``start_frame`` of the underlying tables is what
    says which was measured. Conditions with no clips yet are skipped and named in the ``missing``
    attribute of the result.
    """
    base = clips(outputs_root, experiment, baseline, uids, seed)
    if not base:
        raise FileNotFoundError(
            f"no baseline clips for experiment {experiment!r} condition {baseline!r} seed {seed}"
        )
    names = conditions if conditions is not None else sweep_conditions_present(outputs_root, experiment, prefix)
    rows, missing = [], []
    for name in names:
        ablated = clips(outputs_root, experiment, name, uids, seed)
        if not ablated:
            missing.append(name)
            continue
        table = compare_videos(base, ablated, start_frames=start_frames)
        if table.empty:
            missing.append(name)
            continue
        mean = table[table.uid == "mean"].iloc[0]
        rows.append({
            "condition": name,
            "blocks": _blocks_of(name, prefix),
            "cases": int(len(table) - 1),
            "frames": int(mean["frames"]),
            "psnr_mean": float(mean["psnr_mean"]),
            "ssim_mean": float(mean["ssim_mean"]),
        })
    result = pd.DataFrame(rows, columns=RANK_COLUMNS)
    if not result.empty:
        result = result.sort_values("psnr_mean").reset_index(drop=True)  # most changed first
    result.attrs["missing"] = missing
    return result


def rank_by_metrics(
    results_root: str | Path,
    baseline_run: str,
    sweep_runs: Mapping[str, str],
    *,
    prefix: str = "ablate",
) -> pd.DataFrame:
    """One row per sweep condition: the mean change in each official score, and the memory gap.

    ``sweep_runs`` maps a condition name to the run name its scores are filed under
    (``vmem.metrics.pipeline.run_name``). ``memory_gap`` is how much more the invisible segment
    dropped than the visible one: positive means the signature of a memory block. The three metrics
    are reported separately as well, because a block can carry appearance without carrying
    permanence.
    """
    from vmem.metrics.results import compare_runs

    invisible_keys, visible_keys, score_keys = _score_keys()
    root = Path(results_root)
    rows = []
    for condition, run in sweep_runs.items():
        table = compare_runs(root / baseline_run, root / run)
        row: dict = {"condition": condition, "run": run, "cases": int(len(table))}
        for key in score_keys:
            row[f"delta_{key}"] = float(table[f"delta_{key}"].mean())
        invisible = sum(row[f"delta_{key}"] for key in invisible_keys) / len(invisible_keys)
        visible = sum(row[f"delta_{key}"] for key in visible_keys) / len(visible_keys)
        row["delta_invisible_mean"] = invisible
        row["delta_visible_mean"] = visible
        row["memory_gap"] = visible - invisible  # invisible dropped further -> positive
        try:
            row["blocks"] = _blocks_of(condition, prefix)
        except ValueError:
            row["blocks"] = None
        rows.append(row)
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("memory_gap", ascending=False).reset_index(drop=True)
    return result


def main(argv=None) -> int:
    """``python -m vmem.analysis.ablation --config configs/e1_blocks.yaml``: rank the sweep's blocks.

    Reads only the clips, so it works the moment a sweep finishes.
    """
    import argparse

    from vmem.analysis.run_diff import exit_frames
    from vmem.config import load_config
    from vmem.data.cases import load_cases

    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--prefix", default="ablate")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--whole-clip", action="store_true",
                    help="compare every frame instead of each case's own memory segment")
    ap.add_argument("--out", help="write the table here as CSV")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    cases_cfg = cfg["cases"]
    cases = load_cases(repo_root / cases_cfg["table"], cfg["paths"]["data_root"],
                       uids=cases_cfg.get("uids"), splits=cases_cfg.get("splits"))
    seed = args.seed if args.seed is not None else int(cfg["sampling"]["seed"])
    starts = None if args.whole_clip else exit_frames(cases)
    table = rank_blocks(
        cfg["paths"]["persist_root"], cfg["experiment"], [c.uid for c in cases], seed,
        baseline=args.baseline, prefix=args.prefix, start_frames=starts,
    )
    segment = "the whole clip" if args.whole_clip else "each case's memory segment"
    print(f"Ablation sweep of {cfg['experiment']!r}, most changed first, over {segment}:\n")
    print(table.to_string(index=False) if not table.empty else "(no sweep conditions have clips yet)")
    missing = table.attrs.get("missing") or []
    if missing:
        print(f"\nnot generated yet ({len(missing)}): {', '.join(missing)}")
    print("\nLow PSNR = the output moved most = vital in Stable Flow's sense. Whether a block "
          "carries *memory* needs the scores: vmem.analysis.ablation.rank_by_metrics.")
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
