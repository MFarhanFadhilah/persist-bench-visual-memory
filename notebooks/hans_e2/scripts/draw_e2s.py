"""E2-S (drafts/E2-S.md, NOT registered yet): draw fresh static cases for the shrink-only depth-scale confirmation.

Input-only, no score. Phase 6's draw (hans_e1/p6/draw_p6.py, loaded read-only) with three changes, all fixed in
the draft before any draw:
  1. filter 6 (used videos) excludes every video hans_e1 used, Phase 6's selection, spares and replacements
     included: notebooks/hans_e2/scripts/used_cases.py's collect() (uid columns and text only), plus data/cases'
     dev / smoke / request_46 tables, as Phase 6. Test videos (filter 5) as Phase 6;
  2. four strata, factor side x path: "shrink" (Z_input > 15, factor = min(1, 15 / Z_input) < 1) or "unchanged"
     (Z_input <= 15, factor 1), and "long" (path > 10) or "short"; N_PER_STRATUM cases and SPARES_PER_STRATUM
     spares each, category-balanced inside a stratum by draw_p6.stratified (water-filling); a stratum short of
     cases is filled from the other PATH stratum of the same factor side (logged), never across factor sides;
  3. seed SEED (7; Phase 6 used 6). Cases ranked by one seeded shuffle over all strata; spares likewise.
Filters 1-4b and 7 are draw_p6's, unchanged (including the border-mask fallback below 60 cases).

    python notebooks/hans_e2/scripts/draw_e2s.py --count-only   # pool sizes per stratum; no random generator
    python notebooks/hans_e2/scripts/draw_e2s.py                # THE DRAW: only after Hans registers E2-S
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1 import HANS_E1, load  # noqa: E402

dp = load("p6/draw_p6.py")
import used_cases  # noqa: E402

HERE = Path(__file__).resolve().parents[1] / "e2s"
SEED = 7
D_ASSUMED = 15.0
STRATA = (("shrink", "long"), ("shrink", "short"), ("unchanged", "long"), ("unchanged", "short"))
N_PER_STRATUM = {("shrink", "long"): 16, ("shrink", "short"): 16, ("unchanged", "long"): 4,
                 ("unchanged", "short"): 4}
SPARES_PER_STRATUM = {("shrink", "long"): 4, ("shrink", "short"): 4, ("unchanged", "long"): 2,
                      ("unchanged", "short"): 2}
COLS = ["uid", "category", "video_id", "path", "path_stratum", "factor_side", "s", "z_input", "factor", "mask_area"]


def factor_side(z: pd.Series) -> pd.Series:
    return pd.Series(np.where(z > D_ASSUMED, "shrink", "unchanged"), index=z.index)


def pool(depth: pd.DataFrame, cases: pd.DataFrame, used: set[str], test_videos: set[str]) -> tuple[pd.DataFrame, list]:
    """Filters 1-6 as draw_p6 (with its border-mask fallback decided from counts alone), plus the E2-S columns."""
    t, steps = dp._filters(depth, cases, used, test_videos, dp.FRAME0_STRICT)
    if t.video_id.nunique() < dp.MIN_AFTER_FRAME0:
        n = t.video_id.nunique()
        t, steps = dp._filters(depth, cases, used, test_videos, dp.FRAME0_FALLBACK)
        steps.append((f"note: with frame0_state ok only, {n} videos would remain (< {dp.MIN_AFTER_FRAME0}); "
                      "filter 4b fell back to allowing border masks", 0, 0, 0))
    t = t.assign(z_input=t.Z_input, factor=np.minimum(1.0, D_ASSUMED / t.Z_input), mask_area=t.mask_frac,
                 path_stratum=np.where(t.path > dp.PATH_CUT, "long", "short"))
    t["factor_side"] = factor_side(t.z_input)
    return t, steps


def counts(t: pd.DataFrame) -> pd.DataFrame:
    """Cases and videos per stratum before filter 7 (one case per video). Videos with cases in two strata are
    counted in both, so the video counts are upper bounds. No random generator is used."""
    g = t.groupby(["factor_side", "path_stratum"])
    return pd.DataFrame({"cases": g.size(), "videos (upper bound)": g.video_id.nunique()})


def draw(t: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    t = dp.one_per_video(t.sort_values("uid"), rng)
    notes, sels, spares = [], [], []
    avail = {k: t[(t.factor_side == k[0]) & (t.path_stratum == k[1])] for k in STRATA}
    want = dict(N_PER_STRATUM)
    for side in ("shrink", "unchanged"):                    # fill within a factor side only, never across
        a, b = (side, "long"), (side, "short")
        for x, y in ((a, b), (b, a)):
            gap = want[x] + SPARES_PER_STRATUM[x] - len(avail[x])     # cases + spares this stratum cannot give
            if gap > 0:
                move = min(gap, want[x])
                want[x] -= move
                want[y] += move
                notes.append(f"stratum {x} has {len(avail[x])} videos for {N_PER_STRATUM[x]} cases + "
                             f"{SPARES_PER_STRATUM[x]} spares: {move} cases moved to {y}")
    for k in STRATA:
        n_sel, n_sp = want[k], SPARES_PER_STRATUM[k]
        if n_sel + n_sp > len(avail[k]):
            raise SystemExit(f"stratum {k}: {len(avail[k])} cases for {n_sel} + {n_sp} spares")
        if n_sel:
            s, rest = dp.stratified(avail[k], n_sel, rng)
            sels.append(s)
        else:
            rest = None
        sp, _ = dp.stratified(avail[k], n_sp, rng, order=rest)
        spares.append(sp)

    def ranked(parts):
        d = pd.concat(parts, ignore_index=True).drop(columns="rank").sort_values("uid").reset_index(drop=True)
        d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
        d["rank"] = range(1, len(d) + 1)
        return d[[*COLS, "rank"]]

    return ranked(sels), ranked(spares), notes


def main(argv: list[str] | None = None) -> int:
    results = Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=Path, default=results / "p4" / "input_depth_all.csv")
    ap.add_argument("--count-only", action="store_true", help="pool sizes per stratum; no random generator")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    a = ap.parse_args(argv)
    log = a.depth.with_suffix(".log")
    problems = dp.completeness_problems(a.depth, log)
    if problems:
        print("REFUSING:\n  - " + "\n  - ".join(problems))
        return 2
    depth = dp.load_depth(a.depth)
    cases = pd.read_csv(dp.CASE_TABLE, usecols=dp.CASE_COLUMNS, dtype=str, keep_default_na=False)
    found, bare, test_videos = used_cases.collect(HANS_E1)
    used = {dp.parse_uid(u)[1] for u in found} | bare
    t, steps = pool(depth, cases, used, test_videos)
    lines = [f"E2-S pool ({'count only, no draw' if a.count_only else f'draw, seed {SEED}'}); used videos excluded: "
             f"{len(used)}; Test videos: {len(test_videos)}", "Filters (before -> removed -> after):"]
    lines += [f"  {n}" if n.startswith("note:") else f"  {n}: {b} -> -{r} -> {f}" for n, b, r, f in steps]
    lines += ["", "Per stratum before filter 7:", counts(t).to_string()]
    if a.count_only:
        print("\n".join(lines))
        return 0
    sel, spares, notes = draw(t)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.out_dir / "e2s_selection.csv", index=False, float_format="%.6g")
    spares.to_csv(a.out_dir / "e2s_spares.csv", index=False, float_format="%.6g")
    lines += [f"note: {n}" for n in notes]
    lines += ["", "Selection per stratum: " + sel.groupby(["factor_side", "path_stratum"]).size().to_string()]
    (a.out_dir / "e2s_draw_log.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
