"""hans_e1 Phase 6 (DRAFT, not registered yet: p6/PREREG_p6_draft.md): draw 20 fresh static cases + 6 ranked spares.

Input-only. Reads, from the input side of each case only:
  - $E3M_RESULTS/p4/input_depth_all.csv (p4/scripts/input_depth_all.py: s, scale_at_edge, mask_frac, Depth Pro
    median in the INPUT frame-0 mask, Z_input; no reference-view pixel, mask or camera) and its log;
  - p4/analysis/distance_limit_cases.csv, columns subset, uid, video, hidden_frames, n_hidden only (the official
    hidden window: frames after the last frame whose view_0_visibility is >= 0.3, as data/cases/README.md defines it);
  - uids of every earlier hans_e1 study and of the case tables under data/cases/ (the list of files is in the log).
No score is read: files that carry score columns are read for their `uid` column only (pandas usecols), and the
population tables (all cases, not a selection) are not read at all.

Filters, in this order, each logged with the count it removes:
  1. status ok             error column empty and s, mask_frac, dp_radial_median present
  2. static with hidden    subset == static, n_hidden >= 1 and a hidden_frames window, in the case table
  3. s in range, not edge  0.5 <= s <= 15 and scale_at_edge is False (the CSV's own edge flag)
  4. frame-0 mask usable   0.005 <= mask_frac <= 0.40, dp_radial_median finite, Z_input finite and > 0
  5. never used before     uid in no earlier hans_e1 list and in no data/cases case table
  6. not a Test video      no case from a video of data/cases/test_candidates.csv (as Phase 3: E4 stays untouched)
  7. one case per video    per YouTube id, one case kept by the seeded draw (never by a score)
Then the seeded draw (numpy default_rng(SEED)): 20 cases stratified as evenly as possible across the categories
present (the uid prefix; water-filling: every category gets the same count unless it runs out, the remainder goes to
categories in a seeded order), ranked by a seeded shuffle; then 6 spares drawn the same way from what is left.

Every random step uses the one generator, in a fixed order, over sorted inputs: rerunning gives the same files.

    python notebooks/hans_e1/p6/draw_p6.py            # E3M_RESULTS=~/e3m_results by default
    -> p6/p6_selection.csv, p6/p6_spares.csv, p6/p6_draw_log.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                 # notebooks/hans_e1/p6
HANS_E1 = HERE.parent
REPO = HANS_E1.parent.parent
CASE_TABLE = HANS_E1 / "p4" / "analysis" / "distance_limit_cases.csv"
CASE_COLUMNS = ["subset", "uid", "video", "hidden_frames", "n_hidden"]
DATA_CASES = REPO / "data" / "cases"

SEED = 6
N_CASES = 20
N_SPARES = 6
N_STATIC = 945                                         # rows input_depth_all.py writes for the distance-limit table
S_RANGE = (0.5, 15.0)
MASK_RANGE = (0.005, 0.40)
D_ASSUMED = 15.0                                       # factor = 15 / Z_input (Phase 5)
SUBSET = "static"

# Every CSV under notebooks/hans_e1/ (outside p6/) must be in exactly one of these three lists; draw_p6 refuses to
# run otherwise, so a new list of used cases cannot be missed silently.
CASE_LISTS = {                                         # uid lists of earlier studies: (file, uid columns)
    "p3_selection.csv": ["uid"], "p3_replacements.csv": ["uid", "replaced_by"], "p3_captions.csv": ["uid"],
    "p3_captions_standby.csv": ["uid"], "p5/p5_selection.csv": ["uid"], "p5/p5_cases.csv": ["uid"],
    "p5/p5_cases_scaled.csv": ["uid"], "e2c_cases.csv": ["uid"], "e2c_captions.csv": ["uid"],
    "step5_cases.csv": ["uid"], "step5b_cases.csv": ["uid"], "camera_paths.csv": ["uid"],
}
SCORED_UID_ONLY = [                                    # carry score columns: only `uid` is read (usecols)
    "e2c_selection.csv", "short_path_failures.csv", "step5_results/step5b_screen.csv",
]
NOT_READ = [                                           # population tables (every case) or scored: never read here
    "archive_camera_paths.csv", "start_offsets.csv", "p4/analysis/eligible.csv", "p4/analysis/object_depth.csv",
    "p4/analysis/distance_limit_cases.csv",            # read separately, CASE_COLUMNS only (the universe)
]
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".sh", ".txt", ".ipynb"}
TEXT_SKIP_DIRS = {"p6", "p4/analysis", "__pycache__"}  # p6: this phase's own files; p4/analysis: population results
DATA_CASE_TABLES = ["dev.csv", "test_candidates.csv", "smoke.csv"]
TEST_TABLE = "test_candidates.csv"

UID_RE = re.compile(r"^(?P<category>.+)_(?P<video_id>[A-Za-z0-9_-]{11})_(?P<clip>\d{7})_obj_(?P<obj>\d{4})$")
PROGRESS_RE = re.compile(r"^(\d+)/(\d+) done\b")
HEADER_RE = re.compile(r"\b(\d+) cases, (\d+) done, (\d+) to do\b")


# ------------------------------------------------------------------------------------------ identity
def parse_uid(uid: str) -> tuple[str, str]:
    """(category, YouTube id) from a uid such as Travel_Events_R_rM_y5P9KY_0000001_obj_0025 (ids may hold '_')."""
    m = UID_RE.match(uid)
    if not m:
        raise ValueError(f"not a case uid: {uid!r}")
    return m["category"], m["video_id"]


# ------------------------------------------------------------------------------------- completeness
def completeness_problems(depth_csv: Path, log: Path, n_expected: int = N_STATIC) -> list[str]:
    """Why the depth run cannot be drawn from yet (empty list = complete)."""
    problems = []
    if not depth_csv.is_file():
        return [f"no {depth_csv}"]
    uids = pd.read_csv(depth_csv, usecols=["uid"], dtype=str).uid
    if len(uids) < n_expected:
        problems.append(f"{depth_csv.name} has {len(uids)} rows, fewer than {n_expected}: the depth run is not done")
    if uids.duplicated().any():
        problems.append(f"{depth_csv.name} has {int(uids.duplicated().sum())} duplicated uids")
    if not log.is_file():
        problems.append(f"no log {log}: cannot tell that the run finished")
    elif not log_finished(log.read_text(errors="replace")):
        problems.append(f"{log.name} does not show the run finished (no final 'N/N done' or '0 to do' line)")
    return problems


def log_finished(text: str) -> bool:
    """input_depth_all.py's log shows a finished run if its LAST session ended with 'N/N done', or started with
    nothing left to do ('..., 0 to do'). A session that started and then stopped (crash, kill) shows neither."""
    last = None
    for line in text.splitlines():
        h = HEADER_RE.search(line)
        if h:
            last = ("header", int(h[3]))
            continue
        p = PROGRESS_RE.match(line.strip())
        if p:
            last = ("progress", int(p[1]) == int(p[2]))
    if last is None:
        return False
    kind, value = last
    return value == 0 if kind == "header" else bool(value)


# ------------------------------------------------------------------------------------------ used uids
def classify_csvs(root: Path) -> list[str]:
    """CSV files under root (outside p6/) that are in none of the three lists."""
    known = set(CASE_LISTS) | set(SCORED_UID_ONLY) | set(NOT_READ)
    found = {p.relative_to(root).as_posix() for p in root.rglob("*.csv")}
    return sorted(f for f in found if not f.startswith("p6/") and f not in known)


def _text_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or p.suffix not in TEXT_SUFFIXES:
            continue
        if any(rel == d or rel.startswith(d + "/") for d in TEXT_SKIP_DIRS) or "/__pycache__/" in rel:
            continue
        out.append(p)
    return out


def _notebook_sources(path: Path) -> str:
    """Cell sources only: outputs are not read (they may print tables)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(c.get("source", "")) for c in nb.get("cells", []))


def used_uids(universe: set[str], root: Path = HANS_E1, data_cases: Path = DATA_CASES
              ) -> tuple[set[str], list[tuple[str, int, int]], set[str]]:
    """(uids of the universe used before, [(file, uids found, of them in the universe)], Test videos).

    Lists are read by column; every other text file of root (sources of notebooks) is searched for each universe
    uid as a substring."""
    used: set[str] = set()
    report = []

    def add(name: str, found: set[str]) -> None:
        hit = found & universe
        used.update(hit)
        report.append((name, len(found), len(hit)))

    for rel, cols in CASE_LISTS.items():
        p = root / rel
        if p.is_file():
            t = pd.read_csv(p, usecols=cols, dtype=str, keep_default_na=False)
            add(f"notebooks/hans_e1/{rel} [{', '.join(cols)}]", {u for c in cols for u in t[c] if u})
    for rel in SCORED_UID_ONLY:
        p = root / rel
        if p.is_file():
            t = pd.read_csv(p, usecols=["uid"], dtype=str, keep_default_na=False)
            add(f"notebooks/hans_e1/{rel} [uid only: file has score columns]", set(t.uid) - {""})
    for p in _text_files(root):
        text = _notebook_sources(p) if p.suffix == ".ipynb" else p.read_text(encoding="utf-8", errors="replace")
        found = {u for u in universe if u in text}
        if found:
            kind = "text, cell sources" if p.suffix == ".ipynb" else "text"
            add(f"notebooks/hans_e1/{p.relative_to(root).as_posix()} [{kind}]", found)
    test_videos: set[str] = set()
    for name in DATA_CASE_TABLES:
        p = data_cases / name
        if p.is_file():
            t = pd.read_csv(p, usecols=["uid"], dtype=str, keep_default_na=False)
            add(f"data/cases/{name} [uid]", set(t.uid) - {""})
            if name == TEST_TABLE:
                test_videos = {parse_uid(u)[1] for u in t.uid if u}
    return used, report, test_videos


# ---------------------------------------------------------------------------------------------- draw
def water_fill(capacity: dict[str, int], n: int, rng: np.random.Generator) -> dict[str, int]:
    """Quotas as even as possible: the largest common level L with sum(min(cap, L)) <= n, then one more for the
    categories that still have room, in a seeded order (categories sorted first), until n is reached."""
    cats = sorted(capacity)
    total = sum(capacity.values())
    if total < n:
        raise SystemExit(f"only {total} eligible cases for {n} draws")
    level = 0
    while sum(min(capacity[c], level + 1) for c in cats) <= n:
        level += 1
        if level > max(capacity.values()):
            break
    quota = {c: min(capacity[c], level) for c in cats}
    rest = n - sum(quota.values())
    room = [c for c in cats if capacity[c] > quota[c]]
    for c in [room[i] for i in rng.permutation(len(room))][:rest]:
        quota[c] += 1
    assert sum(quota.values()) == n
    return quota


def one_per_video(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Per video (sorted), one case picked uniformly by the seeded generator among its sorted uids."""
    keep = []
    for _, g in sorted(df.groupby("video_id"), key=lambda kv: kv[0]):
        uids = sorted(g.uid)
        keep.append(uids[int(rng.integers(len(uids)))])
    return df[df.uid.isin(keep)].sort_values("uid").reset_index(drop=True)


def stratified(df: pd.DataFrame, n: int, rng: np.random.Generator, order: dict[str, list[str]] | None = None
               ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """n cases across categories by water_fill; within a category, a seeded shuffle of its sorted uids, taken in
    order. Returns the draw (ranked 1..n by a seeded shuffle) and the remaining shuffled order per category."""
    if order is None:
        order = {}
        for c in sorted(df.category.unique()):
            uids = sorted(df.uid[df.category == c])
            order[c] = [uids[i] for i in rng.permutation(len(uids))]
    quota = water_fill({c: len(v) for c, v in order.items()}, n, rng)
    picked = [u for c in sorted(order) for u in order[c][: quota[c]]]
    rest = {c: v[quota[c]:] for c, v in order.items() if len(v) > quota[c]}
    ranked = [picked[i] for i in rng.permutation(len(picked))]
    out = df.set_index("uid").loc[ranked].reset_index()
    out.insert(len(out.columns), "rank", range(1, len(out) + 1))
    return out, rest


# ------------------------------------------------------------------------------------------- pipeline
def load_depth(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, dtype={"uid": str, "error": str, "scale_at_edge": str}, keep_default_na=False,
                    na_values={"s": [""], "mask_frac": [""], "dp_radial_median": [""], "Z_input": [""]})
    for c in ("s", "mask_frac", "dp_radial_median", "Z_input"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t


def draw(depth: pd.DataFrame, cases: pd.DataFrame, used: set[str], test_videos: set[str],
         seed: int = SEED, n: int = N_CASES, n_spares: int = N_SPARES) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """(selection, spares, [(filter, before, removed, after)])."""
    steps = []
    t = depth.copy()

    def step(name: str, keep: pd.Series) -> None:
        nonlocal t
        before = len(t)
        t = t[keep.values].copy()
        steps.append((name, before, before - len(t), len(t)))

    step("1 status ok (no error; s, mask_frac, Depth Pro median present)",
         (t.error.fillna("").str.strip() == "") & t.s.notna() & t.mask_frac.notna())
    static = cases[(cases.subset == SUBSET) & (pd.to_numeric(cases.n_hidden, errors="coerce").fillna(0) >= 1)
                   & (cases.hidden_frames.fillna("").str.strip() != "")]
    step("2 static case with hidden frames (case table: subset static, n_hidden >= 1)", t.uid.isin(set(static.uid)))
    edge = t.scale_at_edge.astype(str).str.strip().str.lower().isin({"true", "1"})
    step(f"3 s in [{S_RANGE[0]}, {S_RANGE[1]}] and scale_at_edge False",
         t.s.between(*S_RANGE) & ~edge)
    z = t.Z_input
    step(f"4 frame-0 mask usable (area {MASK_RANGE[0]:.1%}-{MASK_RANGE[1]:.0%}, finite Depth Pro median, Z_input > 0)",
         t.mask_frac.between(*MASK_RANGE) & np.isfinite(t.dp_radial_median) & np.isfinite(z) & (z > 0))
    step("5 never used before (earlier hans_e1 lists, data/cases case tables)", ~t.uid.isin(used))
    parsed = t.uid.map(parse_uid)
    t["category"] = parsed.str[0]
    t["video_id"] = parsed.str[1]
    step("6 not from a Test video (data/cases/test_candidates.csv)", ~t.video_id.isin(test_videos))

    rng = np.random.default_rng(seed)
    before = len(t)
    t = one_per_video(t.sort_values("uid"), rng)
    steps.append(("7 one case per source video (seeded pick)", before, before - len(t), len(t)))

    t = t.assign(z_input=t.Z_input, factor=D_ASSUMED / t.Z_input, mask_area=t.mask_frac)
    cols = ["uid", "category", "video_id", "s", "z_input", "factor", "mask_area"]
    t = t[cols]
    sel, rest = stratified(t, n, rng)
    spares, _ = stratified(t, n_spares, rng, order=rest)
    assert not set(sel.uid) & set(spares.uid)
    return sel[[*cols, "rank"]], spares[[*cols, "rank"]], steps


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_category(t: pd.DataFrame) -> str:
    return ", ".join(f"{c} {k}" for c, k in t.category.value_counts().sort_index().items())


def write_log(path: Path, depth_csv: Path, n_rows: int, steps: list, report: list, test_videos: set[str],
              sel: pd.DataFrame, spares: pd.DataFrame, universe_n: int) -> None:
    lines = ["hans_e1 Phase 6 draw (draw_p6.py) -- input-only; no score read", "",
             f"depth table: {depth_csv.name} ({n_rows} rows, sha256 {sha256(depth_csv)[:16]})",
             f"case table: notebooks/hans_e1/{CASE_TABLE.relative_to(HANS_E1).as_posix()} "
             f"(columns {', '.join(CASE_COLUMNS)}; {universe_n} uids)",
             f"seed: numpy default_rng({SEED}); {N_CASES} cases + {N_SPARES} spares", "",
             "Filters (before -> removed -> after):"]
    lines += [f"  {name}: {b} -> -{r} -> {a}" for name, b, r, a in steps]
    lines += ["", "Files read for 'never used before' (uids found / of them in the 945 static cases):"]
    lines += [f"  {name}: {f} / {h}" for name, f, h in report]
    lines += [f"  Test videos (filter 6): {len(test_videos)}", "",
              "Not read: " + ", ".join(f"notebooks/hans_e1/{f}" for f in NOT_READ if "distance_limit" not in f)
              + " (population tables or score files)", "",
              "Selection by category: " + by_category(sel), "Spares by category: " + by_category(spares),
              f"factor 15/Z_input, selection: {sel.factor.min():.3f}-{sel.factor.max():.3f} "
              f"({int((sel.factor > 1).sum())} above 1)"]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    results = Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=Path, default=results / "p4" / "input_depth_all.csv")
    ap.add_argument("--log", type=Path, default=None, help="default: <depth>.log")
    ap.add_argument("--cases", type=Path, default=CASE_TABLE)
    ap.add_argument("--root", type=Path, default=HANS_E1, help="where earlier hans_e1 lists live")
    ap.add_argument("--data-cases", type=Path, default=DATA_CASES)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--n-expected", type=int, default=N_STATIC)
    a = ap.parse_args(argv)
    log = a.log or a.depth.with_suffix(".log")

    problems = completeness_problems(a.depth, log, a.n_expected)
    unknown = classify_csvs(a.root)
    if unknown:
        problems.append(f"CSV files not classified in draw_p6.py (CASE_LISTS / SCORED_UID_ONLY / NOT_READ): {unknown}")
    if problems:
        print("REFUSING to draw:\n  - " + "\n  - ".join(problems))
        return 2
    depth = load_depth(a.depth)
    cases = pd.read_csv(a.cases, usecols=CASE_COLUMNS, dtype=str, keep_default_na=False)
    universe = set(cases.uid[cases.subset == SUBSET])
    missing = universe - set(depth.uid)
    if missing:
        print(f"REFUSING to draw: {len(missing)} static cases have no row in {a.depth.name}")
        return 2
    used, report, test_videos = used_uids(universe, a.root, a.data_cases)
    sel, spares, steps = draw(depth, cases, used, test_videos)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.out_dir / "p6_selection.csv", index=False, float_format="%.6g")
    spares.to_csv(a.out_dir / "p6_spares.csv", index=False, float_format="%.6g")
    write_log(a.out_dir / "p6_draw_log.txt", a.depth, len(depth), steps, report, test_videos, sel, spares,
              len(universe))
    print((a.out_dir / "p6_draw_log.txt").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
