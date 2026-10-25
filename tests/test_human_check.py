"""Human check (H5): the clip list comes from the real E0 / E0-S configs, the sheets are blind and
shuffled, labels are validated, and agreement is computed with `stats.cohen_kappa`."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.analysis import human_check as hc  # noqa: E402

CONFIGS = [ROOT / "configs/e0_baseline.yaml", ROOT / "configs/e0s_seed_noise.yaml"]


@pytest.fixture
def clips():
    return hc.clip_list(CONFIGS, ["paths.persist_root=/clips", "paths.data_root=/media"])


def test_clip_list_is_the_14_runs(clips):
    assert len(clips) == 14
    assert clips.groupby("experiment").size().to_dict() == {"E0": 6, "E0S": 8}
    assert sorted(clips[clips.experiment == "E0S"].seed.unique()) == [1, 2]
    r = clips.iloc[0]
    assert r.clip_id == f"E0__baseline__{r.uid}__s0"
    assert r.video == f"outputs/E0/baseline/{r.uid}_s0/video.mp4"          # relative to persist_root
    assert r.reference == f"{r.subset}/{r.uid}/reference.mp4"               # relative to data_root


def test_sheets_are_blind_shuffled_and_never_overwritten(clips, tmp_path):
    caps = tmp_path / "captions.csv"
    pd.DataFrame({"subset": clips.subset, "uid": clips.uid, "object_name": "mug"}).drop_duplicates() \
        .to_csv(caps, index=False)
    out = tmp_path / "hc"
    paths = hc.make_sheets(clips, ["hans", "jiwon", "shifeng"], out, captions=caps)
    sheets = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    for s in sheets:
        assert list(s.columns) == hc.SHEET_COLUMNS
        assert not {"pool", "experiment", "seed", "object_permanence_invisible"} & set(s.columns)
        assert set(s.clip_id) == set(clips.clip_id) and (s.object_name == "mug").all()
        assert (s.present == "").all()
    assert len({tuple(s.clip_id) for s in sheets}) == 3                      # a different order each
    assert hc.make_sheets(clips, ["hans"], tmp_path / "again", captions=caps)[0].read_text() == paths[0].read_text()
    with pytest.raises(SystemExit):
        hc.make_sheets(clips, ["jiwon"], out, captions=caps)


def _fill(out: Path, name: str, present, identity):
    p = out / f"labels_{name}.csv"
    s = pd.read_csv(p, dtype=str, keep_default_na=False).sort_values("clip_id").reset_index(drop=True)
    s["present"], s["identity"] = present, identity
    s.sample(frac=1, random_state=1).to_csv(p, index=False)


def test_score_pairs_majority_and_metric(clips, tmp_path):
    out = tmp_path / "hc"
    hc.make_sheets(clips, ["a", "b", "c"], out, captions=tmp_path / "none.csv")
    n = len(clips)
    truth = ["y"] * 7 + ["n"] * 7
    _fill(out, "a", truth, truth)
    _fill(out, "b", ["Yes"] * 7 + ["no"] * 7, ["y"] * 7 + [""] * 7)       # spelled out; identity blank when absent
    _fill(out, "c", ["y"] * n, ["y"] * 7 + ["n"] * 7)                       # sees something, wrong object
    key = pd.read_csv(out / "clips.csv", dtype=str).sort_values("clip_id").reset_index(drop=True)
    metric = key[["experiment", "subset", "uid"]].assign(
        seed=key.seed.astype(int), object_permanence_invisible=[0.9] * 7 + [0.1] * 7)
    table = hc.score(hc.read_labels(out), key, metric, out)
    row = table.set_index(["question", "subset", "comparison"])
    assert row.loc[("verdict", "all", "a vs b"), "kappa"] == 1.0
    assert row.loc[("present", "all", "a vs c"), "agreement"] == 0.5
    assert row.loc[("verdict", "all", "a vs c"), "kappa"] == 1.0              # c's "present" are wrong objects
    assert row.loc[("verdict", "all", "majority vs metric"), "agreement"] == 1.0
    assert row.loc[("verdict", "all", "a vs b"), "n"] == n
    assert {"static", "dynamic"} <= set(table.subset)
    per = pd.read_csv(out / "per_clip.csv")
    assert len(per) == n and {"metric", "verdict_majority", "present_c"} <= set(per.columns)


def test_bad_labels_are_refused(clips, tmp_path):
    out = tmp_path / "hc"
    hc.make_sheets(clips, ["a", "b"], out, captions=tmp_path / "none.csv")
    _fill(out, "a", ["y"] * len(clips), ["y"] * len(clips))
    _fill(out, "b", ["y"] * len(clips), [""] * len(clips))                  # present but identity missing
    with pytest.raises(SystemExit, match="identity must be"):
        hc.read_labels(out)


def test_missing_metric_scores_are_refused(clips, tmp_path):
    out = tmp_path / "hc"
    hc.make_sheets(clips, ["a", "b"], out, captions=tmp_path / "none.csv")
    for name in "ab":
        _fill(out, name, ["n"] * len(clips), [""] * len(clips))
    key = pd.read_csv(out / "clips.csv", dtype=str)
    metric = key[["experiment", "subset", "uid"]].assign(seed=key.seed.astype(int), object_permanence_invisible=0.0)
    with pytest.raises(SystemExit, match="no score"):
        hc.score(hc.read_labels(out), key, metric.iloc[1:], out)


def test_metric_verdicts_tags_each_results_dir(monkeypatch):
    from vmem.metrics import results

    monkeypatch.setattr(results, "load_case_results", lambda d: pd.DataFrame(
        {"subset": ["static"], "uid": [f"u_{d}"], "object_permanence_invisible": [0.4]}))
    m = hc.metric_verdicts(["E0:0:r0", "E0S:1:r1"])
    assert m[["experiment", "seed", "uid"]].values.tolist() == [["E0", 0, "u_r0"], ["E0S", 1, "u_r1"]]
