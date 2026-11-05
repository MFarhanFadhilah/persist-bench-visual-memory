"""The case table a run uses before H2's captions reach dev.csv: dev.csv's own rows, prompts filled."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from case_table_with_captions import with_captions  # noqa: E402

TABLE = pd.DataFrame({"uid": ["a", "b", "c"], "subset": ["static"] * 3, "prompt": ["", "", ""],
                      "source_video": ["static/a/source.mp4", "static/b/source.mp4", "static/c/source.mp4"]})
CAPTIONS = pd.DataFrame({"uid": ["a", "b", "c"], "caption_raw": ["raw a", "raw b", ""],
                         "caption_final": ["final a", None, None]})


def test_the_reviewed_caption_wins_and_the_raw_one_is_labelled():
    rows = with_captions(TABLE, CAPTIONS, ["b", "a"])
    assert list(rows.uid) == ["b", "a"]                         # in the order asked for
    assert list(rows.prompt) == ["raw b", "final a"]
    assert rows.prompt_source.iloc[0].startswith("caption_raw") and rows.prompt_source.iloc[1] == "caption_final"
    assert list(rows.source_video) == ["static/b/source.mp4", "static/a/source.mp4"]   # the table's own rows


def test_works_without_a_caption_final_column():
    rows = with_captions(TABLE, CAPTIONS.drop(columns="caption_final"), ["a"])
    assert rows.prompt.iloc[0] == "raw a"


@pytest.mark.parametrize("uids, match", [(["x"], "not in the case table"), (["c"], "empty")])
def test_refuses_rather_than_run_without_a_prompt(uids, match):
    with pytest.raises(ValueError, match=match):
        with_captions(TABLE, CAPTIONS, uids)


def test_refuses_a_case_with_no_caption_row():
    with pytest.raises(ValueError, match="no caption"):
        with_captions(TABLE, CAPTIONS[CAPTIONS.uid != "a"], ["a"])
