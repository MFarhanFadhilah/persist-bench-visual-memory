"""notebooks/hans_e1/p6/draw_p6.py on synthetic tables only (no real data, no media, no GPU)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_draw_p6", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p6/draw_p6.py")
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)
_spec2 = importlib.util.spec_from_file_location("hans_e1_extract_used_uids",
                                                Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p6/extract_used_uids.py")
ex = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(ex)

COLUMNS = ["uid", "s", "scale_sharpness", "scale_at_edge", "s_in_range", "fx", "f_est", "mask_frac",
           "frame0_state", "dp_radial_median", "Z_input", "usable", "seconds", "error", "label"]
FINISHED_LOG = "[x] 10 cases, 0 done, 10 to do -> out.csv\nDepth Pro loaded\n5/10 done, 1 min\n10/10 done, 2 min\n"


def uid(cat: str, vid: int, clip: int = 1, obj: int = 0) -> str:
    return f"{cat}_v{vid:010d}_{clip:07d}_obj_{obj:04d}"


def row(u: str, s=2.0, edge=False, mask=0.05, rad=5.0, error="", state="ok") -> dict:
    r = dict.fromkeys(COLUMNS, "")
    if error:
        r.update(uid=u, error=error)
        return r
    r.update(uid=u, s=s, scale_sharpness=2.0, scale_at_edge=edge, s_in_range=dp.S_RANGE[0] <= s <= dp.S_RANGE[1],
             fx=500.0, f_est=500.0, mask_frac=mask, frame0_state=state, dp_radial_median=rad, Z_input=s * rad,
             usable=True, seconds=1.0, label="synthetic")
    return r


def world(tmp: Path, rows: list[dict], *, subset=None, hidden=None, path=None, log=FINISHED_LOG):
    """A depth CSV + log, a case table, an empty hans_e1 root and an empty data/cases folder."""
    depth = tmp / "res" / "input_depth_all.csv"
    depth.parent.mkdir(parents=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(depth, index=False)
    if log is not None:
        depth.with_suffix(".log").write_text(log)
    uids = [r["uid"] for r in rows]
    cases = pd.DataFrame({"subset": [(subset or {}).get(u, "static") for u in uids], "uid": uids,
                          "video": [u.rsplit("_", 3)[0] for u in uids],
                          "path": [(path or {}).get(u, 5.0) for u in uids],
                          "hidden_frames": [(hidden or {}).get(u, "60-80") for u in uids],
                          "n_hidden": [0 if (hidden or {}).get(u, "60-80") == "" else 21 for u in uids],
                          "P_deg": 1.0})                     # a column draw_p6 must not need
    table = tmp / "distance_limit_cases.csv"
    cases.to_csv(table, index=False)
    root, data_cases = tmp / "hans_e1", tmp / "data_cases"
    (root / dp.USED_UIDS_DIR).mkdir(parents=True)
    for name in dp.USED_UID_LISTS:
        (root / dp.USED_UIDS_DIR / name).write_text("")
    data_cases.mkdir()
    return depth, table, root, data_cases


def argv(depth, table, root, data_cases, out, n_expected):
    return ["--depth", str(depth), "--cases", str(table), "--root", str(root), "--data-cases", str(data_cases),
            "--out-dir", str(out), "--n-expected", str(n_expected)]


def pool(n_cats=4, per_cat=8):
    return [uid(f"Cat{chr(65 + c)}", c * 100 + i) for c in range(n_cats) for i in range(per_cat)]


# ------------------------------------------------------------------------------------------- identity
def test_parse_uid_keeps_underscores_inside_the_youtube_id():
    assert dp.parse_uid("Travel_Events_R_rM_y5P9KY_0000001_obj_0025") == ("Travel_Events", "R_rM_y5P9KY")
    assert dp.parse_uid("Film_Animation_-z6sQledZC0_0000022_obj_0022") == ("Film_Animation", "-z6sQledZC0")
    with pytest.raises(ValueError):
        dp.parse_uid("not_a_uid")


# --------------------------------------------------------------------------------------- incomplete
@pytest.mark.parametrize("text,finished", [
    (FINISHED_LOG, True),
    ("[x] 945 cases, 945 done, 0 to do -> out.csv\n", True),                       # rerun with nothing left
    ("[x] 945 cases, 3 done, 942 to do\n25/942 done\n250/942 done\n", False),      # still running / killed
    (FINISHED_LOG + "[x] 10 cases, 8 done, 2 to do\n1/2 done\n", False),           # a later session cut short
    ("[x] 10 cases, 0 done, 10 to do\n5/10 done\n[x] 10 cases, 5 done, 5 to do\n5/5 done\n", True),
    ("", False),
])
def test_log_finished(text, finished):
    assert dp.log_finished(text) is finished


def test_refuses_when_rows_are_missing_or_the_log_does_not_show_the_end(tmp_path):
    rows = [row(u) for u in pool(1, 5)]
    depth, table, root, dc = world(tmp_path, rows, log="[x] 10 cases, 0 done, 10 to do\n5/10 done\n")
    out = tmp_path / "out"
    assert dp.main(argv(depth, table, root, dc, out, 10)) == 2                  # 5 rows < 10, log unfinished
    problems = dp.completeness_problems(depth, depth.with_suffix(".log"), 10)
    assert len(problems) == 2 and "fewer than 10" in problems[0] and "does not show" in problems[1]
    assert not out.exists()                                                       # nothing written
    depth.with_suffix(".log").unlink()
    assert any("no log" in p for p in dp.completeness_problems(depth, depth.with_suffix(".log"), 5))


def test_refuses_an_unclassified_csv_under_hans_e1(tmp_path):
    rows = [row(u) for u in pool(4, 8)]
    depth, table, root, dc = world(tmp_path, rows)
    (root / "new_list.csv").write_text("uid\nx\n")
    (root / "p6" / "p6_selection.csv").write_text("uid\nx\n")                   # p6's own outputs are exempt
    assert dp.classify_csvs(root) == ["new_list.csv"]
    assert dp.main(argv(depth, table, root, dc, tmp_path / "out", len(rows))) == 2


# ------------------------------------------------------------------------------------------- filters
def test_each_filter_removes_exactly_its_cases(tmp_path):
    keep = pool(4, 8)
    bad = {
        "error": row(uid("CatA", 900), error="ValueError: boom"),
        "dynamic": row(uid("CatA", 901)),
        "no_hidden": row(uid("CatA", 902)),
        "s_low": row(uid("CatB", 903), s=0.49),
        "s_high": row(uid("CatB", 904), s=15.01),
        "edge": row(uid("CatB", 905), edge=True),
        "mask_small": row(uid("CatC", 906), mask=0.004),
        "mask_big": row(uid("CatC", 907), mask=0.41),
        "no_depth": row(uid("CatC", 908), rad=float("nan")),
        "border": row(uid("CatC", 913), state="border"),
        "used": row(uid("CatD", 909)),
        "test_video": row(uid("CatD", 910, clip=5)),
    }
    edges_ok = [row(uid("CatD", 911), s=0.5, mask=0.005), row(uid("CatD", 912), s=15.0, mask=0.40)]
    rows = [row(u) for u in keep] + list(bad.values()) + edges_ok
    subset = {bad["dynamic"]["uid"]: "dynamic"}
    hidden = {bad["no_hidden"]["uid"]: ""}
    depth, table, root, dc = world(tmp_path, rows, subset=subset, hidden=hidden)
    t = dp.load_depth(depth)
    cases = pd.read_csv(table, usecols=dp.CASE_COLUMNS, dtype=str, keep_default_na=False)
    test_vid = dp.parse_uid(bad["test_video"]["uid"])[1]
    used_vid = dp.parse_uid(bad["used"]["uid"])[1]
    sel, spares, steps = dp.draw(t, cases, {used_vid}, {test_vid}, min_after_frame0=0)
    steps = [x for x in steps if not x[0].startswith("note:")]
    removed = [r for _, _, r, _ in steps]
    assert removed == [1, 2, 3, 3, 1, 1, 1, 0]                                  # filters 1-4, 4b, 5-7 in order
    assert steps[4][0].startswith("4b") and "FALLBACK" not in steps[4][0]
    assert "Test video" in steps[5][0] and "used video" in steps[6][0]
    survivors = set(sel.uid) | set(spares.uid)
    assert not survivors & {r["uid"] for r in bad.values()}
    assert steps[-1][3] == len(keep) + len(edges_ok)                            # inclusive bounds kept
    assert np.allclose(sel.factor, 15 / sel.z_input) and list(sel.columns) == [
        "uid", "category", "video_id", "path", "path_stratum", "s", "z_input", "factor", "mask_area", "rank"]


def test_frame0_rule_keeps_only_ok_masks_and_falls_back_to_border_below_the_minimum(tmp_path):
    ok = pool(2, 5)                                                             # 10 videos, frame-0 mask ok
    border = [uid("CatA", 700 + i) for i in range(20)]                         # 20 more videos, masks at the border
    tiny = [uid("CatB", 800)]
    rows = [row(u) for u in ok] + [row(u, state="border") for u in border] + [row(u, state="tiny") for u in tiny]
    depth, table, root, dc = world(tmp_path, rows)
    t = dp.load_depth(depth)
    cases = pd.read_csv(table, usecols=dp.CASE_COLUMNS, dtype=str, keep_default_na=False)

    sel, sp, steps = dp.draw(t, cases, set(), set(), n=8, n_spares=2, min_after_frame0=10)   # 10 >= 10: strict
    assert set(sel.uid) | set(sp.uid) <= set(ok)
    assert steps[4][2] == 21 and "FALLBACK" not in steps[4][0]
    assert not any(name.startswith("note: with frame0_state") for name, *_ in steps)

    sel, sp, steps = dp.draw(t, cases, set(), set(), n=8, n_spares=2, min_after_frame0=11)   # 10 < 11: fallback
    assert "FALLBACK" in steps[4][0] and steps[4][2] == 1                       # only the tiny mask removed
    notes = [name for name, *_ in steps if name.startswith("note: with frame0_state")]
    assert len(notes) == 1 and "10 cases would remain" in notes[0]
    assert [x for x in steps if x[0].startswith("7")][0][3] == 30

    out = tmp_path / "out"                                                      # the log says so (default 60)
    assert dp.main(argv(depth, table, root, dc, out, len(rows))) == 0
    log = (out / "p6_draw_log.txt").read_text()
    assert "FALLBACK: border masks allowed" in log and "fell back to allowing border masks" in log


def _draw(tmp, rows, path, **kw):
    depth, table, root, dc = world(tmp, rows, path=path)
    cases = pd.read_csv(table, usecols=dp.CASE_COLUMNS, dtype=str, keep_default_na=False)
    return dp.draw(dp.load_depth(depth), cases, set(), set(), min_after_frame0=0, **kw)


def test_half_the_cases_and_spares_come_from_each_path_stratum_category_balanced(tmp_path):
    u = pool(4, 10)
    path = {x: (20.0 if i % 2 else 10.0) for i, x in enumerate(u)}            # 10.0 is short (path > 10 is long)
    sel, sp, steps = _draw(tmp_path, [row(x) for x in u], path)
    assert sel.path_stratum.value_counts().to_dict() == {"long": 10, "short": 10}
    assert sp.path_stratum.value_counts().to_dict() == {"long": 3, "short": 3}
    assert ((sel.path > 10) == (sel.path_stratum == "long")).all()
    for k in ("long", "short"):
        assert sorted(sel[sel.path_stratum == k].category.value_counts().tolist()) == [2, 2, 3, 3]
    assert sel["rank"].tolist() == list(range(1, 21)) and sp["rank"].tolist() == list(range(1, 7))
    assert set(sel.path_stratum[:10]) == {"long", "short"}                     # ranked over both strata, mixed
    assert not [n for n, *_ in steps if n.startswith("note: path") or n.startswith("note: spares")]


def test_a_short_stratum_is_filled_from_the_other_and_logged(tmp_path):
    u = pool(4, 10)
    path = {x: (30.0 if i < 5 else 2.0) for i, x in enumerate(u)}             # only 5 long cases
    sel, sp, steps = _draw(tmp_path, [row(x) for x in u], path)
    assert sel.path_stratum.value_counts().to_dict() == {"long": 5, "short": 15}
    assert sp.path_stratum.value_counts().to_dict() == {"short": 6}
    notes = [n for n, *_ in steps if n.startswith("note:")]
    assert any("long has 5 cases for 10: 5 filled from short" in n for n in notes)
    assert any(n.startswith("note: spares: path stratum long has 0 cases for 3") for n in notes)


def test_the_path_is_read_from_the_case_table_and_a_missing_path_drops_the_case(tmp_path):
    u = pool(4, 8)
    path = {u[0]: float("nan")}
    sel, sp, steps = _draw(tmp_path, [row(x) for x in u], path)
    assert steps[1][2] == 1 and u[0] not in set(sel.uid) | set(sp.uid)
    assert "path" in dp.CASE_COLUMNS and not {"P_deg", "M_15_deg"} & set(dp.CASE_COLUMNS)


def test_allocate_splits_evenly_and_refuses_when_both_strata_are_short():
    assert dp.allocate({"long": 50, "short": 50}, 20) == ({"long": 10, "short": 10}, [])
    got, notes = dp.allocate({"long": 2, "short": 50}, 6)
    assert got == {"long": 2, "short": 4} and len(notes) == 1
    with pytest.raises(SystemExit):
        dp.allocate({"long": 3, "short": 4}, 20)


# ------------------------------------------------------------------------------------------ exclusion
def test_used_videos_come_from_lists_uid_only_copies_text_and_notebook_sources_only(tmp_path):
    u = [uid("CatA", i) for i in range(10)]
    vid = [dp.parse_uid(x)[1] for x in u]
    root, dc = tmp_path / "root", tmp_path / "dc"
    for d in ("p5", "step5_results", "p4/analysis", dp.USED_UIDS_DIR):
        (root / d).mkdir(parents=True, exist_ok=True)
    dc.mkdir()
    repl = pd.DataFrame({"uid": [u[0]], "replaced_by": [u[1]], "reason": "x"})
    repl.to_csv(root / "p3_replacements.csv", index=False)
    pd.DataFrame({"rank": [1], "uid": [u[2]]}).to_csv(root / "p5" / "p5_selection.csv", index=False)
    # the score-bearing CSV itself names u[9]; only its uid-only copy (u[3]) may count
    pd.DataFrame({"uid": [u[9]], "rcm_inv": [0.1]}).to_csv(root / "short_path_failures.csv", index=False)
    for name in dp.USED_UID_LISTS:
        (root / dp.USED_UIDS_DIR / name).write_text(f"{u[3]}\n" if name == "short_path_failures.txt" else "")
    (root / "g1_track.py").write_text(f'DAM = "{u[4]}"\n')
    nb = {"cells": [{"cell_type": "code", "source": [f"x = 'p5_ttm_masked_{u[5]}_s0'"],          # prefixed name
                     "outputs": [{"output_type": "stream", "text": [u[6]]}]}]}          # outputs: not read
    (root / "nb.ipynb").write_text(json.dumps(nb))
    (root / "p4" / "analysis" / "phase4_results.md").write_text(u[7])                    # population results: skipped
    (root / "p6" / "notes.md").write_text(u[8])                                          # this phase's own files
    pd.DataFrame({"uid": [uid("Dyn", 55)]}).to_csv(dc / "request_46.csv", index=False)  # any case, static or not
    pd.DataFrame({"uid": [uid("Other", 77)]}).to_csv(dc / "test_candidates.csv", index=False)
    used, report, test_videos = dp.used_videos(set(vid), root, dc)
    assert used == set(vid[:6]) | {"v0000000055"}
    assert test_videos == {"v0000000077"}
    names = " ".join(n for n, _, _ in report)
    assert "uid-only copy of short_path_failures.csv" in names and "phase4_results" not in names
    assert "notes.md" not in names and "notebooks/hans_e1/short_path_failures.csv" not in names


def test_a_used_case_excludes_its_whole_video(tmp_path):
    u = pool(4, 8)
    siblings = [uid("CatA", 0, clip=c) for c in (2, 3)]              # same video as the used case u[0]
    other = uid("CatB", 100, clip=9)                                 # same video as the Dev case u[8]
    depth, table, root, dc = world(tmp_path, [row(x) for x in u + siblings + [other]])
    pd.DataFrame({"uid": [u[0]]}).to_csv(root / "p3_selection.csv", index=False)
    pd.DataFrame({"uid": [u[8]], "prompt": "p"}).to_csv(dc / "dev.csv", index=False)
    out = tmp_path / "out"
    assert dp.main(argv(depth, table, root, dc, out, len(u) + 3)) == 0
    drawn = set(pd.read_csv(out / "p6_selection.csv").uid) | set(pd.read_csv(out / "p6_spares.csv").uid)
    gone = {u[0], u[8], *siblings, other}
    assert len(drawn) == 26 and not drawn & gone
    log = (out / "p6_draw_log.txt").read_text()
    assert "p3_selection.csv [uid]: 1 / 1" in log and "data/cases/dev.csv [uid]: 1 / 1" in log
    assert "6 not from a used video" in log and ": 35 -> -5 -> 30" in log           # 3 + 2 cases of 2 videos


def test_refuses_when_a_uid_only_list_is_missing(tmp_path):
    u = pool(4, 8)
    depth, table, root, dc = world(tmp_path, [row(x) for x in u])
    (root / dp.USED_UIDS_DIR / "e2c_selection.txt").unlink()
    assert dp.main(argv(depth, table, root, dc, tmp_path / "out", len(u))) == 2


def test_extract_reads_only_the_uid_column(tmp_path, monkeypatch):
    assert {f"{n}.txt" for n in ex.SOURCES} == set(dp.USED_UID_LISTS)
    assert {ex.SOURCES[n[:-4]] for n in dp.USED_UID_LISTS} == set(dp.USED_UID_LISTS.values())
    root = tmp_path / "root"
    (root / "step5_results").mkdir(parents=True)
    for rel in ex.SOURCES.values():
        pd.DataFrame({"uid": ["b", "a", "b", ""], "rcm_inv": [0.9, 0.1, 0.2, 0.3]}).to_csv(root / rel, index=False)
    calls = []
    real = pd.read_csv

    def spy(*a, **k):
        calls.append(k.get("usecols"))
        return real(*a, **k)

    monkeypatch.setattr(ex.pd, "read_csv", spy)
    ex.main(root, root / "out")
    assert calls == [["uid"]] * len(ex.SOURCES)
    assert (root / "out" / "e2c_selection.txt").read_text() == "a\nb\n"


# ------------------------------------------------------------------------------------- one per video
def test_one_case_per_video_by_the_seeded_draw_independent_of_row_order():
    rows = [{"uid": uid("CatA", v, clip=c), "video_id": f"v{v:010d}"} for v in range(5) for c in range(1, 4)]
    df = pd.DataFrame(rows)
    a = dp.one_per_video(df, np.random.default_rng(6))
    b = dp.one_per_video(df.sample(frac=1, random_state=1), np.random.default_rng(6))
    assert a.video_id.is_unique and len(a) == 5
    assert a.uid.tolist() == b.uid.tolist()


# ---------------------------------------------------------------------------------- stratified draw
def test_water_fill_is_as_even_as_possible():
    rng = np.random.default_rng(6)
    q = dp.water_fill({"A": 10, "B": 10, "C": 10, "D": 2}, 20, rng)
    assert q["D"] == 2 and sorted([q["A"], q["B"], q["C"]]) == [6, 6, 6]
    q = dp.water_fill({"A": 10, "B": 10, "C": 10}, 20, np.random.default_rng(6))
    assert sorted(q.values()) == [6, 7, 7]                                      # remainder by the seeded order
    with pytest.raises(SystemExit):
        dp.water_fill({"A": 3}, 4, rng)


def test_selection_and_spares_are_stratified_disjoint_and_ranked(tmp_path):
    u = pool(5, 10)
    depth, table, root, dc = world(tmp_path, [row(x) for x in u])
    out = tmp_path / "out"
    assert dp.main(argv(depth, table, root, dc, out, len(u))) == 0
    sel, sp = pd.read_csv(out / "p6_selection.csv"), pd.read_csv(out / "p6_spares.csv")
    assert len(sel) == 20 and sel.category.value_counts().tolist() == [4] * 5
    assert len(sp) == 6 and sorted(sp.category.value_counts().tolist()) == [1, 1, 1, 1, 2]
    assert sel["rank"].tolist() == list(range(1, 21)) and sp["rank"].tolist() == list(range(1, 7))
    assert not set(sel.uid) & set(sp.uid) and sel.video_id.is_unique


# --------------------------------------------------------------------------------------- determinism
def test_rerun_gives_identical_files_even_with_rows_in_another_order(tmp_path):
    u = pool(4, 9)
    rows = [row(x, s=1 + i / 10) for i, x in enumerate(u)]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    da, ta, ra, ca = world(a, rows)
    db, tb, rb, cb = world(b, rows[::-1])
    for d, t, r, c in ((da, ta, ra, ca), (db, tb, rb, cb)):
        assert dp.main(argv(d, t, r, c, d.parent.parent / "out1", len(u))) == 0
    assert dp.main(argv(da, ta, ra, ca, a / "out2", len(u))) == 0
    for f in ("p6_selection.csv", "p6_spares.csv"):
        assert (a / "out1" / f).read_bytes() == (a / "out2" / f).read_bytes() == (b / "out1" / f).read_bytes()
    log1, log2 = (a / "out1" / "p6_draw_log.txt").read_text(), (a / "out2" / "p6_draw_log.txt").read_text()
    assert log1 == log2
