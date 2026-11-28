"""notebooks/hans_e2/scripts/used_cases.py on a synthetic hans_e1 tree (no real data)."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

_p = Path(__file__).resolve().parents[1] / "scripts" / "used_cases.py"
_spec = importlib.util.spec_from_file_location("hans_e2_used_cases", _p)
uc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uc)

A = "Travel_Events_R_rM_y5P9KY_0000001_obj_0025"
B = "Comedy_2bjmLGvR5BY_0000000_obj_0001"
C = "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"
D = "Film_Animation_vwTFMeeFads_0000017_obj_0003"


def test_uids_in_text_handles_prefixes_and_underscored_ids():
    text = f"p5_ttm_masked_{A}_s0 and {B}, also clip {C}.mp4 x"
    assert uc.uids_in(text) == {A, B, C}


def _tree(tmp: Path) -> tuple[Path, Path]:
    root, cases = tmp / "hans_e1", tmp / "cases"
    (root / "p6" / "used_uids").mkdir(parents=True)
    cases.mkdir()
    pd.DataFrame({"uid": [A], "prompt": ["x"]}).to_csv(root / "e2c_captions.csv", index=False)
    pd.DataFrame({"uid": [B], "category": ["Comedy"], "rank": [1]}).to_csv(root / "p6" / "p6_selection.csv",
                                                                         index=False)
    for name in uc.draw_p6.USED_UID_LISTS:
        (root / "p6" / "used_uids" / name).write_text("")
    (root / "notes.md").write_text(f"we looked at {C}\n")
    nb = {"cells": [{"source": [f"uid = '{D}'"], "outputs": [{"text": "Entertainment_aaaaaaaaaab_0000001_obj_0001"}]}]}
    (root / "nb.ipynb").write_text(json.dumps(nb))
    pd.DataFrame({"uid": [A]}).to_csv(cases / "dev.csv", index=False)
    pd.DataFrame({"uid": [D]}).to_csv(cases / "test_candidates.csv", index=False)
    return root, cases


def test_collect_reads_lists_text_and_notebook_sources_only(tmp_path):
    root, cases = _tree(tmp_path)
    found, bare, test_videos = uc.collect(root, cases)
    assert set(found) == {A, B, C, D}                # the notebook OUTPUT uid is not read
    assert "data/cases/dev.csv" in found[A] and "hans_e1/e2c_captions.csv" in found[A]
    assert test_videos == {"vwTFMeeFads"}
    t = uc.table(found, bare, test_videos)
    assert t.set_index("uid").loc[D, "test_video"]


def test_main_refuses_on_unclassified_csv(tmp_path, capsys):
    root, cases = _tree(tmp_path)
    pd.DataFrame({"uid": [A], "rcm_inv": [0.1]}).to_csv(root / "new_scored_list.csv", index=False)
    assert uc.main(["--root", str(root), "--data-cases", str(cases), "--out-dir", str(tmp_path / "o")]) == 2
    assert "new_scored_list.csv" in capsys.readouterr().out


def test_main_writes_tables(tmp_path):
    root, cases = _tree(tmp_path)
    assert uc.main(["--root", str(root), "--data-cases", str(cases), "--out-dir", str(tmp_path / "o")]) == 0
    vids = (tmp_path / "o" / "used_videos.txt").read_text().split()
    assert vids == sorted(["R_rM_y5P9KY", "2bjmLGvR5BY", "4AEMa_Zt4_4", "vwTFMeeFads"])
