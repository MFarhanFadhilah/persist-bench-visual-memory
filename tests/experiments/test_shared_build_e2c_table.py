"""experiments/_shared/build_e2c_table.py: the E2C table from a selection, prepared case.json files and captions."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_build_e2c", Path(__file__).resolve().parents[2] / "experiments/_shared/build_e2c_table.py")
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


def _inputs(tmp_path, caption_b="A sunny street."):
    sel = pd.DataFrame({"pick": ["chosen", "chosen", "alternate"], "role": ["failure", "kept", "failure"],
                        "cell": ["<=10 forward"] * 3, "subset": ["static"] * 3, "uid": ["a", "b", "c"]})
    sel.to_csv(tmp_path / "sel.csv", index=False)
    for uid in ("a", "b"):
        d = tmp_path / "prep" / "static" / uid
        d.mkdir(parents=True)
        (d / "case.json").write_text(json.dumps({"hidden_frames": "60-80"}))
    pd.DataFrame({"uid": ["a", "b"], "prompt": ["A park.", caption_b]}).to_csv(tmp_path / "caps.csv", index=False)
    return tmp_path / "sel.csv", tmp_path / "prep", tmp_path / "caps.csv"


def test_builds_only_chosen_rows_with_relative_paths(tmp_path):
    t = bt.build(*_inputs(tmp_path))
    assert t["uid"].tolist() == ["a", "b"] and list(t.columns) == bt.COLUMNS
    assert t.loc[0, "camera"] == "static/a/target_c2w.npy" and t.loc[0, "hidden_frames"] == "60-80"
    assert t["role"].tolist() == ["failure", "kept"]


def test_refuses_a_missing_caption(tmp_path):
    with pytest.raises(SystemExit, match="b: no caption"):
        bt.build(*_inputs(tmp_path, caption_b=""))
