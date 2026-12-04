"""hans_e1 Phase 6 (registered in notebooks/hans_e1/PREREG.md): draw 20 fresh static cases + 6 ranked spares.

Input-only. Reads, from the input side of each case only:
  - $E3M_RESULTS/p4/input_depth_all.csv (p4/scripts/input_depth_all.py: s, scale_at_edge, mask_frac, Depth Pro
    median in the INPUT frame-0 mask, Z_input; no reference-view pixel, mask or camera) and its log;
  - p4/analysis/distance_limit_cases.csv, columns subset, uid, video, path, hidden_frames, n_hidden only (the official
    hidden window: frames after the last frame whose view_0_visibility is >= 0.3, as data/cases/README.md defines it;
    path = the REQUESTED camera's path over the 21 latent poses, a generation input, not the reference view);
  - the cases of every earlier hans_e1 study and of the case tables under data/cases/ (the files read are listed in
    the log), turned into the set of their source videos.
No score is read. The earlier lists that carry score columns are never opened here: draw_p6 reads only their
uid-only copies, p6/used_uids/<name>.txt, written once by p6/extract_used_uids.py (pandas usecols=["uid"]). The
population tables (all cases, not a selection) are not read at all.

Filters, in this order, each logged with the count it removes:
  1. status ok             error column empty and s, mask_frac, dp_radial_median present
  2. static with hidden    subset == static, n_hidden >= 1, a hidden_frames window and a finite path, in the case table
  3. s in range, not edge  0.5 <= s <= 15 and scale_at_edge is False (the CSV's own edge flag)
  4. frame-0 mask usable   0.005 <= mask_frac <= 0.40, dp_radial_median finite, Z_input finite and > 0
  4b. frame-0 mask inside  frame0_state == "ok" (the mask touches no image border; input_depth_all.py's `usable`
                           rule). Fallback, decided before any random step: if fewer than MIN_AFTER_FRAME0 (60) cases
                           would remain after all filters (filter 7 included: the number of distinct videos left),
                           border masks are allowed (frame0_state in {ok, border}) and the log says so
  5. not a Test video      no case from a video of data/cases/test_candidates.csv (as Phase 3: E4 stays untouched)
  6. no used video         no case from a source video (YouTube id) that has a case in any earlier hans_e1 study or
                           in data/cases/{dev,smoke,request_46}.csv: the whole video is excluded, not just the uid
  7. one case per video    per YouTube id, one case kept by the seeded draw (never by a score)
Then the seeded draw (numpy default_rng(SEED)), by path stratum (long: path > 10; short: path <= 10): 10 cases per
stratum, each stratified as evenly as possible across the categories present (the uid prefix; water-filling: every
category gets the same count unless it runs out, the remainder goes to categories in a seeded order); then 3 spares
per stratum drawn the same way from what is left. A stratum with too few cases is filled from the other (logged).
The 20 cases are ranked 1-20 by one seeded shuffle over both strata, the 6 spares 1-6 likewise.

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
CASE_COLUMNS = ["subset", "uid", "video", "path", "hidden_frames", "n_hidden"]   # path: requested camera only
DATA_CASES = REPO / "data" / "cases"

SEED = 6
N_CASES = 20
N_SPARES = 6
PATH_CUT = 10.0                                        # long stratum: path > 10 (Phase 4 / E2C cut)
N_STATIC = 945                                         # rows input_depth_all.py writes for the distance-limit table
S_RANGE = (0.5, 15.0)
MASK_RANGE = (0.005, 0.40)
D_ASSUMED = 15.0                                       # factor = 15 / Z_input (Phase 5)
SUBSET = "static"
MIN_AFTER_FRAME0 = 60                                  # filter 4b falls back to allowing border masks below this
FRAME0_STRICT = ("ok",)
FRAME0_FALLBACK = ("ok", "border")                     # tiny / empty masks stay out either way

# Every CSV under notebooks/hans_e1/ (outside p6/) must be in exactly one of these three lists; draw_p6 refuses to
# run otherwise, so a new list of used cases cannot be missed silently.
CASE_LISTS = {                                         # uid lists of earlier studies: (file, uid columns)
    "p3_selection.csv": ["uid"], "p3_replacements.csv": ["uid", "replaced_by"], "p3_captions.csv": ["uid"],
    "p3_captions_standby.csv": ["uid"], "p5/p5_selection.csv": ["uid"], "p5/p5_cases.csv": ["uid"],
    "p5/p5_cases_scaled.csv": ["uid"], "e2c_cases.csv": ["uid"], "e2c_captions.csv": ["uid"],
    "step5_cases.csv": ["uid"], "step5b_cases.csv": ["uid"], "camera_paths.csv": ["uid"],
}
USED_UID_LISTS = {                                     # score-bearing lists: only their uid-only copies are read,
    "e2c_selection.txt": "e2c_selection.csv",          # p6/used_uids/<txt>, written by p6/extract_used_uids.py
    "short_path_failures.txt": "short_path_failures.csv",
    "step5b_screen.txt": "step5_results/step5b_screen.csv",
}
NOT_READ = [                                           # population tables (every case) or scored: never read here
    "archive_camera_paths.csv", "start_offsets.csv", "p4/analysis/eligible.csv", "p4/analysis/object_depth.csv",
    *USED_UID_LISTS.values(),                          # read only through their uid-only copies
    "p4/analysis/distance_limit_cases.csv",            # read separately, CASE_COLUMNS only (the universe)
]
USED_UIDS_DIR = "p6/used_uids"                         # under the hans_e1 root
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".sh", ".txt", ".ipynb"}
TEXT_SKIP_DIRS = {"p6", "p4/analysis", "__pycache__"}  # p6: this phase's own files; p4/analysis: population results
# data/cases tables whose videos count as used: the Dev cases, the smoke case and request_46 (its static rows are the
# E3T pilot that suggested D = 15). test_candidates.csv is filter 5 (Test videos), counted on its own.
DATA_CASE_TABLES = ["dev.csv", "smoke.csv", "request_46.csv"]
TEST_TABLE = "test_candidates.csv"

VIDEO_IN_TEXT_RE = re.compile(r"([A-Za-z0-9_-]{11})_\d{7}_obj_\d{4}(?!\d)")   # the 11 chars before _clip_obj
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
    known = set(CASE_LISTS) | set(NOT_READ)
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


def videos_in(text: str) -> set[str]:
    """YouTube ids of every case uid written in a text, whatever precedes it (e.g. 'p5_ttm_masked_<uid>_s0')."""
    return set(VIDEO_IN_TEXT_RE.findall(text))


def missing_used_lists(root: Path) -> list[str]:
    return [f"{USED_UIDS_DIR}/{n}" for n in USED_UID_LISTS if not (root / USED_UIDS_DIR / n).is_file()]


def used_videos(universe_videos: set[str], root: Path = HANS_E1, data_cases: Path = DATA_CASES
                ) -> tuple[set[str], list[tuple[str, int, int]], set[str]]:
    """(source videos used before, [(file, videos found, of them among the static cases' videos)], Test videos).

    Every case named anywhere in an earlier hans_e1 list, in the hans_e1 code, configs, notes and notebook sources,
    or in data/cases/{dev,smoke,request_46}.csv, marks its whole video as used. Score-bearing lists are read only as
    their uid-only copies (USED_UIDS_DIR)."""
    used: set[str] = set()
    report = []

    def add(name: str, found: set[str]) -> None:
        used.update(found)
        report.append((name, len(found), len(found & universe_videos)))

    for rel, cols in CASE_LISTS.items():
        p = root / rel
        if p.is_file():
            t = pd.read_csv(p, usecols=cols, dtype=str, keep_default_na=False)
            text = "\n".join(t[c].str.cat(sep="\n") for c in cols)
            add(f"notebooks/hans_e1/{rel} [{', '.join(cols)}]", videos_in(text))
    for name, src in USED_UID_LISTS.items():
        p = root / USED_UIDS_DIR / name
        add(f"notebooks/hans_e1/{USED_UIDS_DIR}/{name} [uid-only copy of {src}]", videos_in(p.read_text()))
    for p in _text_files(root):
        text = _notebook_sources(p) if p.suffix == ".ipynb" else p.read_text(encoding="utf-8", errors="replace")
        found = videos_in(text)
        if found:
            kind = "text, cell sources" if p.suffix == ".ipynb" else "text"
            add(f"notebooks/hans_e1/{p.relative_to(root).as_posix()} [{kind}]", found)
    for name in DATA_CASE_TABLES:
        p = data_cases / name
        if p.is_file():
            t = pd.read_csv(p, usecols=["uid"], dtype=str, keep_default_na=False)
            add(f"data/cases/{name} [uid]", videos_in("\n".join(t.uid)))
    test_videos: set[str] = set()
    p = data_cases / TEST_TABLE
    if p.is_file():
        test_videos = videos_in("\n".join(pd.read_csv(p, usecols=["uid"], dtype=str, keep_default_na=False).uid))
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


def _filters(depth: pd.DataFrame, cases: pd.DataFrame, used_vids: set[str], test_videos: set[str],
             frame0_states: tuple[str, ...]) -> tuple[pd.DataFrame, list]:
    """Filters 1-6 (with 4b allowing frame0_states): (survivors, [(filter, before, removed, after)])."""
    steps = []
    t = depth.copy()

    def step(name: str, keep: pd.Series) -> None:
        nonlocal t
        before = len(t)
        t = t[keep.values].copy()
        steps.append((name, before, before - len(t), len(t)))

    step("1 status ok (no error; s, mask_frac, Depth Pro median present)",
         (t.error.fillna("").str.strip() == "") & t.s.notna() & t.mask_frac.notna())
    path = pd.to_numeric(cases.path, errors="coerce")
    static = cases[(cases.subset == SUBSET) & (pd.to_numeric(cases.n_hidden, errors="coerce").fillna(0) >= 1)
                   & (cases.hidden_frames.fillna("").str.strip() != "") & np.isfinite(path)]
    step("2 static case with hidden frames and a path (case table: subset static, n_hidden >= 1)",
         t.uid.isin(set(static.uid)))
    t["path"] = t.uid.map(dict(zip(static.uid, pd.to_numeric(static.path))))
    edge = t.scale_at_edge.astype(str).str.strip().str.lower().isin({"true", "1"})
    step(f"3 s in [{S_RANGE[0]}, {S_RANGE[1]}] and scale_at_edge False",
         t.s.between(*S_RANGE) & ~edge)
    z = t.Z_input
    step(f"4 frame-0 mask usable (area {MASK_RANGE[0]:.1%}-{MASK_RANGE[1]:.0%}, finite Depth Pro median, Z_input > 0)",
         t.mask_frac.between(*MASK_RANGE) & np.isfinite(t.dp_radial_median) & np.isfinite(z) & (z > 0))
    label = " or ".join(frame0_states)
    fallback = "" if tuple(frame0_states) == FRAME0_STRICT else " (FALLBACK: border masks allowed)"
    step(f"4b frame-0 mask state {label}{fallback}",
         t.frame0_state.astype(str).str.strip().isin(set(frame0_states)))
    parsed = t.uid.map(parse_uid)
    t["category"] = parsed.str[0]
    t["video_id"] = parsed.str[1]
    step("5 not from a Test video (data/cases/test_candidates.csv; as Phase 3)", ~t.video_id.isin(test_videos))
    step("6 not from a used video (any case of the video in an earlier hans_e1 study or data/cases table)",
         ~t.video_id.isin(used_vids))
    return t, steps


def draw(depth: pd.DataFrame, cases: pd.DataFrame, used_vids: set[str], test_videos: set[str],
         seed: int = SEED, n: int = N_CASES, n_spares: int = N_SPARES, min_after_frame0: int = MIN_AFTER_FRAME0
         ) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """(selection, spares, [(filter, before, removed, after)]). The 4b fallback is decided from counts alone (the
    videos left after filters 1-6 = the cases left after filter 7), before the generator is created."""
    t, steps = _filters(depth, cases, used_vids, test_videos, FRAME0_STRICT)
    if t.video_id.nunique() < min_after_frame0:
        strict_n = t.video_id.nunique()
        t, steps = _filters(depth, cases, used_vids, test_videos, FRAME0_FALLBACK)
        steps.append((f"note: with frame0_state ok only, {strict_n} cases would remain after filter 7 "
                      f"(< {min_after_frame0}); filter 4b fell back to allowing border masks", 0, 0, 0))

    rng = np.random.default_rng(seed)
    before = len(t)
    t = one_per_video(t.sort_values("uid"), rng)
    steps.append(("7 one case per source video (seeded pick)", before, before - len(t), len(t)))

    t = t.assign(z_input=t.Z_input, factor=D_ASSUMED / t.Z_input, mask_area=t.mask_frac,
                 path_stratum=np.where(t.path > PATH_CUT, "long", "short"))
    cols = ["uid", "category", "video_id", "path", "path_stratum", "s", "z_input", "factor", "mask_area"]
    t = t[cols]
    sel, spares, notes = by_path(t, n, n_spares, rng)
    steps += [(f"note: {x}", 0, 0, 0) for x in notes]
    assert not set(sel.uid) & set(spares.uid)
    return sel[[*cols, "rank"]], spares[[*cols, "rank"]], steps


def allocate(avail: dict[str, int], want: int) -> tuple[dict[str, int], list[str]]:
    """want split evenly over the strata (long first gets the smaller half if odd); a stratum short of its share
    gives the rest to the other. Returns (count per stratum, notes)."""
    share = {"long": want // 2, "short": want - want // 2}
    got = {k: min(share[k], avail[k]) for k in share}
    notes = []
    for k, other in (("long", "short"), ("short", "long")):
        gap = share[k] - min(share[k], avail[k])           # this stratum's own shortfall (never negative)
        if gap > 0:
            extra = min(gap, avail[other] - got[other])
            got[other] += extra
            notes.append(f"path stratum {k} has {avail[k]} cases for {share[k]}: {extra} filled from {other}")
    if sum(got.values()) < want:
        raise SystemExit(f"only {sum(avail.values())} eligible cases for {want} draws")
    return got, notes


def by_path(t: pd.DataFrame, n: int, n_spares: int, rng: np.random.Generator
            ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Selection and spares, half per path stratum (category-balanced within each), ranked over both strata."""
    strata = {k: t[t.path_stratum == k] for k in ("long", "short")}
    avail = {k: len(v) for k, v in strata.items()}
    n_sel, notes = allocate(avail, n)
    n_sp, notes_sp = allocate({k: avail[k] - n_sel[k] for k in avail}, n_spares)
    notes += [f"spares: {x}" for x in notes_sp]
    sels, spares = [], []
    for k in ("long", "short"):
        if n_sel[k] + n_sp[k] == 0:
            continue
        if n_sel[k]:
            sel_k, rest = stratified(strata[k], n_sel[k], rng)
            sels.append(sel_k)
        else:
            rest = None
        if n_sp[k]:
            sp_k, _ = stratified(strata[k], n_sp[k], rng, order=rest)
            spares.append(sp_k)

    def ranked(parts: list[pd.DataFrame]) -> pd.DataFrame:
        d = pd.concat(parts, ignore_index=True).drop(columns="rank").sort_values("uid").reset_index(drop=True)
        d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
        d["rank"] = range(1, len(d) + 1)
        return d

    return ranked(sels), ranked(spares), notes


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_stratum(t: pd.DataFrame) -> str:
    return ", ".join(f"{c} {k}" for c, k in t.path_stratum.value_counts().sort_index().items())


def by_category(t: pd.DataFrame) -> str:
    return ", ".join(f"{c} {k}" for c, k in t.category.value_counts().sort_index().items())


def write_log(path: Path, depth_csv: Path, n_rows: int, steps: list, report: list, test_videos: set[str],
              sel: pd.DataFrame, spares: pd.DataFrame, universe_n: int, used_n: int) -> None:
    lines = ["hans_e1 Phase 6 draw (draw_p6.py) -- input-only; no score read", "",
             f"depth table: {depth_csv.name} ({n_rows} rows, sha256 {sha256(depth_csv)[:16]})",
             f"case table: notebooks/hans_e1/{CASE_TABLE.relative_to(HANS_E1).as_posix()} "
             f"(columns {', '.join(CASE_COLUMNS)}; {universe_n} uids)",
             f"seed: numpy default_rng({SEED}); {N_CASES} cases + {N_SPARES} spares", "",
             "Filters (before -> removed -> after):"]
    lines += [f"  {name}" if name.startswith("note:") else f"  {name}: {b} -> -{r} -> {a}"
              for name, b, r, a in steps]
    lines += ["", "Files read for filter 6 (source videos found / of them among the static cases' videos):"]
    lines += [f"  {name}: {f} / {h}" for name, f, h in report]
    lines += [f"  used videos in all: {used_n} | Test videos (filter 5): {len(test_videos)}", "",
              "Not read: " + ", ".join(f"notebooks/hans_e1/{f}" for f in NOT_READ if "distance_limit" not in f)
              + " (population tables or score files)", "",
              "Selection by category: " + by_category(sel), "Spares by category: " + by_category(spares),
              "Selection by path stratum: " + by_stratum(sel), "Spares by path stratum: " + by_stratum(spares),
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
        problems.append(f"CSV files not classified in draw_p6.py (CASE_LISTS / NOT_READ): {unknown}")
    absent = missing_used_lists(a.root)
    if absent:
        problems.append(f"uid-only lists missing: {absent} (run p6/extract_used_uids.py once)")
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
    universe_videos = {parse_uid(u)[1] for u in universe}
    used, report, test_videos = used_videos(universe_videos, a.root, a.data_cases)
    sel, spares, steps = draw(depth, cases, used, test_videos)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.out_dir / "p6_selection.csv", index=False, float_format="%.6g")
    spares.to_csv(a.out_dir / "p6_spares.csv", index=False, float_format="%.6g")
    write_log(a.out_dir / "p6_draw_log.txt", a.depth, len(depth), steps, report, test_videos, sel, spares,
              len(universe), len(used))
    print((a.out_dir / "p6_draw_log.txt").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
