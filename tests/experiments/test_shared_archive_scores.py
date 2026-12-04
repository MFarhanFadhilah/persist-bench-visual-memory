"""archive_scores.with_scores on synthetic tables (no real scores)."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_archive_scores", Path(__file__).resolve().parents[2] / "experiments/_shared/archive_scores.py")
asc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asc)


def _scores(tmp: Path) -> Path:
    rows = []
    for uid, a, b in (("u1", 0.1, 0.9), ("u2", 0.7, 0.2)):
        rows += [{"subset": "static", "uid": uid, "model": "ReCamMaster", "judge": "j",
                  "object_permanence_invisible": a, "object_permanence_visible": 1.0},
                 {"subset": "static", "uid": uid, "model": "GEN3C", "judge": "j",
                  "object_permanence_invisible": b, "object_permanence_visible": 0.5},
                 {"subset": "static", "uid": uid, "model": "Other", "judge": "j",
                  "object_permanence_invisible": 0.0, "object_permanence_visible": 0.0}]
    p = tmp / "s.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_joins_the_four_columns(tmp_path):
    cams = pd.DataFrame({"subset": ["static"] * 3, "uid": ["u1", "u2", "u3"], "path": [1.0, 2.0, 3.0]})
    t = asc.with_scores(cams, _scores(tmp_path)).set_index("uid")
    assert list(t.index) == ["u1", "u2"]                     # inner join, as archive_check
    assert t.loc["u1", "rcm_inv"] == 0.1 and t.loc["u1", "gen3c_inv"] == 0.9 and t.loc["u2", "gen3c_vis"] == 0.5


def test_table_with_scores_is_unchanged_and_missing_file_stops(tmp_path):
    t = pd.DataFrame({"subset": ["static"], "uid": ["u1"], "rcm_inv": [0.3]})
    assert asc.with_scores(t, None) is t
    with pytest.raises(SystemExit):
        asc.with_scores(t.drop(columns="rcm_inv"), tmp_path / "absent.csv")


def test_duplicate_rows_stop(tmp_path):
    p = _scores(tmp_path)
    s = pd.read_csv(p)
    pd.concat([s, s.head(1)]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        asc.scores_wide(p)
