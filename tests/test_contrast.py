"""Contrast cases (H7) on a synthetic per-case CSV: the 0-vs-1 filter, the Test-video exclusion,
the visible-permanence and tracked-but-rejected flags, and the shortlist order."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data import contrast  # noqa: E402
from vmem.metrics.schema import GUANGZHAO_COLUMNS  # noqa: E402

OTHERS = ["CUT3R", "4DGT", "CogNVS", "NeoVerse", "TrajectoryCrafter", "HyDRA", "ViewPoint", "Imagine360",
          "Argus", "CubeComposer"]


def row(subset, uid, model, vis, inv, cont=np.nan):
    return dict(zip(GUANGZHAO_COLUMNS, [subset, model.lower(), model, uid, "judge", vis, inv, 0.9, cont, 0.5,
                                        0.1 if inv else np.nan]))


def uid(cat_vid, clip=1, obj=0):
    return f"{cat_vid}_{clip:07d}_obj_{obj:04d}"


CASES = {   # name -> (subset, uid, rcm (vis, inv, cont), gen3c (vis, inv), other models succeeding)
    "dev_e0": ("dynamic", uid("A_aaaaaaaaaaa"), (1.0, 0.0, np.nan), (1.0, 1.0), 2),
    "dev_plain": ("dynamic", uid("B_bbbbbbbbbbb"), (1.0, 0.0, np.nan), (1.0, 1.0), 9),
    "spare_easy": ("dynamic", uid("C_ccccccccccc"), (1.0, 0.0, np.nan), (1.0, 1.0), 10),
    "spare_same_video": ("dynamic", uid("C_ccccccccccc", 2), (1.0, 0.0, np.nan), (1.0, 1.0), 10),
    "test_video": ("static", uid("D_ddddddddddd", 5), (1.0, 0.0, np.nan), (1.0, 1.0), 10),
    "blind": ("static", uid("E_eeeeeeeeeee"), (0.5, 0.0, np.nan), (1.0, 1.0), 10),
    "rejected": ("static", uid("F_fffffffffff"), (1.0, 0.0, 0.4), (1.0, 1.0), 10),
    "static_ok": ("static", uid("G_ggggggggggg"), (0.9, 0.0, np.nan), (1.0, 1.0), 3),
    "gen3c_fails": ("static", uid("H_hhhhhhhhhhh"), (1.0, 0.0, np.nan), (1.0, 0.0), 10),
    "rcm_partial": ("static", uid("I_iiiiiiiiiii"), (1.0, 0.5, 0.3), (1.0, 1.0), 10),
}


def raw():
    rows = []
    for s, u, (rv, ri, rc), (gv, gi), n_ok in CASES.values():
        rows.append(row(s, u, "ReCamMaster", rv, ri, rc))
        rows.append(row(s, u, "GEN3C", gv, gi))
        rows += [row(s, u, m, 1.0, 1.0 if i < n_ok else 0.0) for i, m in enumerate(OTHERS)]
    return pd.DataFrame(rows, columns=GUANGZHAO_COLUMNS)


def case_dir(tmp_path):
    d = tmp_path / "cases"
    d.mkdir()
    pd.DataFrame({"uid": [CASES["dev_e0"][1], CASES["dev_plain"][1]], "subset": "dynamic"}).to_csv(d / "dev.csv",
                                                                                                   index=False)
    pd.DataFrame({"uid": [uid("D_ddddddddddd", 9)], "subset": "static"}).to_csv(d / "test_candidates.csv", index=False)
    (d / "experiment_uids.yaml").write_text(yaml.safe_dump({"e0": [CASES["dev_e0"][1]], "seed": 5787,
                                                            "e3_neg_pending_match": [CASES["dev_plain"][1]]}))
    return d


def test_filter_flags_and_shortlist(tmp_path):
    t = contrast.shortlist(contrast.contrasts(raw(), case_dir(tmp_path))).set_index("uid")
    name = {v[1]: k for k, v in CASES.items()}
    t.index = t.index.map(name)
    assert set(t.index) == set(CASES) - {"gen3c_fails", "rcm_partial"}         # only 0 vs 1
    assert t.loc["test_video", "why_not"] == "test video"                       # same video as a Test case
    assert t.loc["blind", "why_not"] == "visible permanence < 0.8"
    assert t.loc["rejected", "why_not"] == "tracked but rejected"
    assert t.loc["dev_e0", "experiments"] == "e0" and t.loc["dev_plain", "experiments"] == ""   # reserves ignored
    assert t.loc["spare_easy", "split"] == "spare" and t.loc["spare_easy", "other_models_succeeding"] == 10
    dyn = t[(t.subset == "dynamic") & (t.shortlist != "")].shortlist.sort_values()
    assert dyn.index.tolist() == ["dev_e0", "dev_plain", "spare_easy"]          # run list, Dev, then spare
    assert "spare_same_video" not in dyn.index                                 # one case per video
    assert t[(t.subset == "static") & (t.shortlist != "")].index.tolist() == ["static_ok"]


def test_rerun_is_byte_identical(tmp_path):
    d = case_dir(tmp_path)
    a = contrast.shortlist(contrast.contrasts(raw(), d)).to_csv(index=False)
    b = contrast.shortlist(contrast.contrasts(raw(), d)).to_csv(index=False)
    assert a == b and a.splitlines()[0].split(",") == contrast.COLUMNS
