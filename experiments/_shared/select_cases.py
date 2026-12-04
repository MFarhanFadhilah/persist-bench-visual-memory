"""hans_e1: choose a clean case set for the next camera-size screen (deterministic; no GPU, no media).

Why: E2's hand-picked failures mixed three problems, and 3 of its 5 were decided by ReCamMaster's frame-0 copy of
the input (PREREG.md, "Start vs motion continuity"). From now on a screen uses cases whose requested start sits on
the input view (start_overlap >= 0.5). Within that, the cases span the two things that predict ReCamMaster's
failures in the archive: path length and forward motion (PREREG.md, depth check's exploratory regression).

  failures  rcm_inv < 0.5 (ReCamMaster lost the hidden object) and gen3c_inv >= 0.5 (another model kept it, so
            the case is solvable from the input), in each cell of path bin x direction;
  kept      rcm_inv >= 0.5 in the same cells: the do-no-harm checks, matched to the failures' cameras.
Only one case per source video, so the screen does not lean on a few scenes. Within a cell, cases are drawn at
random with the repo's selection seed (5787); alternates are listed in case a case's media cannot be prepared.

    python experiments/_shared/select_cases.py --starts experiments/01_case_selection/scripts/start_offsets.csv --out e3_cases.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parent) not in sys.path:      # archive_scores.py sits next to this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_scores import SCORES, with_scores  # noqa: E402

HERE = Path(__file__).parent
SEED = 5787
MIN_OVERLAP = 0.5
SUCCESS = 0.5
PATH_BINS = [0.0, 10.0, 25.0, np.inf]          # in range (<= 10, ReCamMaster's training maximum), long, very long
PATH_NAMES = ["<=10", "10-25", ">25"]
SUFFIX = re.compile(r"_\d{7}_obj_\d{4}$")
MINUTES_PER_CLIP = 9.5                          # E2: a step-10 clip on an L4, VAE included
UNITS_PER_HOUR = 1.94                           # Colab L4


def video_id(uid: str) -> str:
    return SUFFIX.sub("", uid)


def pool(paths_csv: Path, starts_csv: Path, subsets: list[str], exclude: set[str],
         scores_csv: Path | None = SCORES) -> pd.DataFrame:
    """Candidate cases. An excluded case removes its whole source video, so the set is new scenes, not just new
    objects in old scenes."""
    t = with_scores(pd.read_csv(paths_csv), scores_csv).merge(pd.read_csv(starts_csv), on=["subset", "uid"])
    gone = {video_id(u) for u in exclude}
    t = t[t["subset"].isin(subsets) & (t["start_overlap"] >= MIN_OVERLAP) & ~t["uid"].map(video_id).isin(gone)]
    t = t.copy()
    t["path_bin"] = pd.cut(t["path"], PATH_BINS, labels=PATH_NAMES)
    t["direction"] = np.where(t["net_forward"] > 0, "forward", "backward")
    t["role"] = np.select([(t["rcm_inv"] < SUCCESS) & (t["gen3c_inv"] >= SUCCESS), t["rcm_inv"] >= SUCCESS],
                          ["failure", "kept"], "other")
    t["video"] = t["uid"].map(video_id)
    return t[t["role"] != "other"]


def select(t: pd.DataFrame, failures_per_cell: int, kept_per_cell: int, alternates: int = 2,
           seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = t.iloc[rng.permutation(len(t))]                          # one shuffle, then deterministic picks
    used, rows = set(), []
    for role, n in (("failure", failures_per_cell), ("kept", kept_per_cell)):
        for (pb, d), cell in t[t["role"] == role].groupby(["path_bin", "direction"], observed=True, sort=True):
            k = 0
            for r in cell.itertuples(index=False):
                if r.video in used:
                    continue
                pick = "chosen" if k < n else "alternate" if k < n + alternates else None
                if pick is None:
                    break
                used.add(r.video)                                # alternates too: no video twice in the list
                rows.append({**r._asdict(), "pick": pick, "cell": f"{pb} {d}"})
                k += 1
    cols = ["pick", "role", "cell", "subset", "uid", "path", "net_forward", "start_overlap", "start_turn_deg",
            "rcm_inv", "gen3c_inv", "rcm_vis"]
    return pd.DataFrame(rows)[cols].sort_values(["pick", "role", "cell"], ascending=[True, True, True])


def cost(n_cases: int, settings: int, seeds: int) -> str:
    clips = n_cases * settings * seeds
    hours = clips * MINUTES_PER_CLIP / 60
    return f"{n_cases} cases x {settings} settings x {seeds} seeds = {clips} clips ~ {hours:.1f} h ~ " \
           f"{hours * UNITS_PER_HOUR:.0f} units"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paths", type=Path, default=HERE.resolve().parent / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    ap.add_argument("--starts", type=Path, default=HERE.resolve().parent / "01_case_selection" / "scripts" / "start_offsets.csv")
    ap.add_argument("--subsets", nargs="+", default=["static"], help="static only by default, as E2")
    ap.add_argument("--failures-per-cell", type=int, default=2)
    ap.add_argument("--kept-per-cell", type=int, default=1)
    ap.add_argument("--exclude", nargs="*", default=[], help="uids already used (e.g. the E2 six)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", type=Path, default=SCORES, help="per_case_scores.csv (gitignored)")
    a = ap.parse_args(argv)
    t = pool(a.paths, a.starts, a.subsets, set(a.exclude), a.scores)
    print(f"pool (start_overlap >= {MIN_OVERLAP}, {'/'.join(a.subsets)}): "
          f"{(t.role == 'failure').sum()} failures, {(t.role == 'kept').sum()} kept")
    print(t.groupby(["path_bin", "direction", "role"], observed=True).size().unstack("role").fillna(0)
          .astype(int).to_string(), "\n")
    s = select(t, a.failures_per_cell, a.kept_per_cell)
    s.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(s.round(3).to_string(index=False))
    n = int((s["pick"] == "chosen").sum())
    print(f"\nchosen {n} cases -> {a.out}")
    for settings, seeds in ((2, 2), (3, 2), (3, 3)):
        print("  " + cost(n, settings, seeds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
