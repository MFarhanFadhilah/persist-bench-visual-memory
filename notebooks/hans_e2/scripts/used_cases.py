"""Every case and source video hans_e1 has used, so that a hans_e2 draw can exclude them. uid columns only.

Reuses hans_e1's Phase 6 machinery (`p6/draw_p6.py`, `p6/extract_used_uids.py`), loaded read-only through e1.py:
  - the uid lists of earlier studies (draw_p6.CASE_LISTS, uid columns only);
  - the score-bearing lists through their uid-only copies p6/used_uids/*.txt (draw_p6.USED_UID_LISTS), never the CSVs;
  - Phase 6's own lists (selection, spares, replacements, slots, case tables, captions; P6_LISTS below), which
    draw_p6 skipped because they did not exist yet;
  - every case uid written in hans_e1 code, configs, notes and notebook cell sources (outputs are not read);
  - data/cases/{dev,smoke,request_46}.csv (uid column), as Phase 6 filter 6.
Test videos (data/cases/test_candidates.csv) are reported separately (`test_video` column), as Phase 6 filter 5.

Refuses to run if any CSV under notebooks/hans_e1/ is in none of the known lists, so a new list cannot be missed.
No score column is loaded: every CSV is read with pandas usecols=<uid columns>.

    python notebooks/hans_e2/scripts/used_cases.py
    -> notebooks/hans_e2/used_cases.csv   (uid, video_id, n_sources, sources; uid empty = a video named without a uid)
       notebooks/hans_e2/used_videos.txt  (one YouTube id per line)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1 import HANS_E1, REPO, load  # noqa: E402

draw_p6 = load("p6/draw_p6.py")

HERE = Path(__file__).resolve().parents[1]           # notebooks/hans_e2
DATA_CASES = REPO / "data" / "cases"
P6_LISTS = {                                          # Phase 6's own uid lists (no score columns)
    "p6/p6_selection.csv": ["uid"], "p6/p6_spares.csv": ["uid"], "p6/p6_replacements.csv": ["uid", "replaced_by"],
    "p6/p6_slots.csv": ["uid", "replaces"], "p6/p6_cases.csv": ["uid"], "p6/p6_cases_scaled.csv": ["uid"],
    "p6/p6_smoke_cases_scaled.csv": ["uid"], "p6/p6_captions.csv": ["uid"], "p6/p6_captions_draft.csv": ["uid"],
}
TEXT_SKIP = {"p4/analysis", "__pycache__",           # population results (every static case), not a selection
             "p6/used_uids"}                          # read above as the uid-only lists
# A case uid inside free text: 1-2 capitalised category words, the 11-character YouTube id, clip, object.
UID_IN_TEXT_RE = re.compile(r"(?<![A-Za-z0-9])((?:[A-Z][a-z]+_){1,2}[A-Za-z0-9_-]{11}_\d{7}_obj_\d{4})(?!\d)")
CATEGORIES = {"Autos_Vehicles", "Comedy", "Education", "Entertainment", "Film_Animation", "Howto_Style",
              "News_Politics", "People_Blogs", "Pets_Animals", "Science_Technology", "Travel_Events", "Music",
              "Sports", "Gaming", "Nonprofits_Activism"}


def uids_in(text: str) -> set[str]:
    """Case uids written in a text, whatever precedes them (e.g. 'p5_ttm_masked_<uid>_s0')."""
    out = set()
    for u in UID_IN_TEXT_RE.findall(text):
        try:
            cat, _ = draw_p6.parse_uid(u)
        except ValueError:
            continue
        if cat in CATEGORIES:
            out.add(u)
        else:                                         # 'p5_Travel_Events_...' style prefixes: drop leading words
            parts = u.split("_")
            for i in range(1, len(parts)):
                v = "_".join(parts[i:])
                if draw_p6.UID_RE.match(v) and draw_p6.parse_uid(v)[0] in CATEGORIES:
                    out.add(v)
                    break
    return out


def unclassified_csvs(root: Path) -> list[str]:
    known = set(draw_p6.CASE_LISTS) | set(draw_p6.NOT_READ) | set(P6_LISTS)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.csv")
                  if p.relative_to(root).as_posix() not in known)


def _uid_column_text(path: Path, cols: list[str]) -> str:
    t = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
    return "\n".join(t[c].str.cat(sep="\n") for c in cols)


def text_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or p.suffix not in draw_p6.TEXT_SUFFIXES:
            continue
        if any(rel == d or rel.startswith(d + "/") for d in TEXT_SKIP) or "/__pycache__/" in rel:
            continue
        out.append(p)
    return out


def collect(root: Path = HANS_E1, data_cases: Path = DATA_CASES) -> tuple[dict[str, set[str]], set[str], set[str]]:
    """({uid: {source, ...}}, {video ids named without a full uid}, Test videos)."""
    found: dict[str, set[str]] = {}
    bare_videos: set[str] = set()

    def add(name: str, text: str) -> None:
        uids = uids_in(text)
        for u in uids:
            found.setdefault(u, set()).add(name)
        vids_with_uid = {draw_p6.parse_uid(u)[1] for u in uids}
        bare_videos.update(draw_p6.videos_in(text) - vids_with_uid)

    for rel, cols in {**draw_p6.CASE_LISTS, **P6_LISTS}.items():
        p = root / rel
        if p.is_file():
            add(f"hans_e1/{rel}", _uid_column_text(p, cols))
    for name, src in draw_p6.USED_UID_LISTS.items():
        p = root / draw_p6.USED_UIDS_DIR / name
        add(f"hans_e1/{draw_p6.USED_UIDS_DIR}/{name} (uid-only copy of {src})", p.read_text())
    for p in text_files(root):
        text = draw_p6._notebook_sources(p) if p.suffix == ".ipynb" else p.read_text(encoding="utf-8",
                                                                                      errors="replace")
        add(f"hans_e1/{p.relative_to(root).as_posix()}", text)
    for name in draw_p6.DATA_CASE_TABLES:
        p = data_cases / name
        if p.is_file():
            add(f"data/cases/{name}", _uid_column_text(p, ["uid"]))
    test_videos: set[str] = set()
    p = data_cases / draw_p6.TEST_TABLE
    if p.is_file():
        test_videos = draw_p6.videos_in(_uid_column_text(p, ["uid"]))
    bare_videos -= {draw_p6.parse_uid(u)[1] for u in found}
    bare_videos = {v for v in bare_videos if len(set(v)) > 1}   # synthetic test ids such as 'aaaaaaaaaaa'
    return found, bare_videos, test_videos


def table(found: dict[str, set[str]], bare_videos: set[str], test_videos: set[str]) -> pd.DataFrame:
    rows = [{"uid": u, "video_id": draw_p6.parse_uid(u)[1], "n_sources": len(s), "sources": "; ".join(sorted(s))}
            for u, s in found.items()]
    rows += [{"uid": "", "video_id": v, "n_sources": 1, "sources": "video id named without a uid"}
             for v in bare_videos]
    t = pd.DataFrame(rows, columns=["uid", "video_id", "n_sources", "sources"])
    t["test_video"] = t.video_id.isin(test_videos)
    return t.sort_values(["video_id", "uid"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HANS_E1)
    ap.add_argument("--data-cases", type=Path, default=DATA_CASES)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    a = ap.parse_args(argv)
    unknown = unclassified_csvs(a.root)
    missing = draw_p6.missing_used_lists(a.root)
    if unknown or missing:
        print("REFUSING: " + "; ".join(
            ([f"CSV files in no known list (add them to P6_LISTS or draw_p6's lists): {unknown}"] if unknown else [])
            + ([f"uid-only lists missing: {missing}"] if missing else [])))
        return 2
    found, bare, test_videos = collect(a.root, a.data_cases)
    t = table(found, bare, test_videos)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out_dir / "used_cases.csv", index=False)
    vids = sorted(set(t.video_id))
    (a.out_dir / "used_videos.txt").write_text("".join(f"{v}\n" for v in vids))
    n_uid = int((t.uid != "").sum())
    print(f"{n_uid} used case uids in {t.video_id[t.uid != ''].nunique()} videos; {len(bare)} more videos named "
          f"without a uid; {len(vids)} used videos in all ({int(t.test_video.sum())} rows from Test videos)")
    print(f"wrote {a.out_dir / 'used_cases.csv'} and {a.out_dir / 'used_videos.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
