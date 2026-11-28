"""The E2-G2 labelling kit end to end on synthetic case folders (tiny videos; no real data, no GPU)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


import g2_common as g2  # noqa: E402
import g2_fake_cases as fake  # noqa: E402
import g2_features as feats  # noqa: E402
import g2_ingest as ingest  # noqa: E402
import g2_read as read  # noqa: E402
import g2_sheets as sheets  # noqa: E402

N = fake.N
UIDS = fake.FAKE_UIDS
_video, _case = fake.video, fake.case


@pytest.fixture()
def kit(tmp_path):
    root = tmp_path / "from_guangzhao"
    _case(root, UIDS[0], 14.0)
    _case(root, UIDS[1], 3.0, models=("recammaster", "gen3c"))
    _case(root, UIDS[2], 6.0)
    bad = root / "Comedy_bbbbbbbbbbc_0000009_obj_0000"
    _video(bad / "input.mp4", N, 10)                           # no reference, cameras or clip
    work = tmp_path / "work"
    return root, work


def test_ingest_flags_missing_pieces_and_counts_frames(kit):
    root, work = kit
    assert ingest.main(["--root", str(root), "--visibility", str(root), "--out", str(work / "g2_manifest.csv")]) == 0
    man = pd.read_csv(work / "g2_manifest.csv", keep_default_na=False)
    assert len(man) == 5                                       # 1 + 2 models + 1 + the bad folder
    ok = man[man.ok.astype(str) == "True"]
    assert len(ok) == 4 and set(ok.generated_frames.astype(float)) == {81}
    assert set(ok.input_frames.astype(float)) == {N} and set(ok.n_hidden_model_frames.astype(float)) == {
        len(g2.hidden_model_frames(np.r_[np.ones(25), np.zeros(N - 25)]))}
    badrow = man[man.ok.astype(str) == "False"].iloc[0]
    assert "missing reference_video" in badrow.problems and "missing generated_video" in badrow.problems


def _phase4(tmp: Path) -> Path:
    p4 = tmp / "p4"
    p4.mkdir()
    pd.DataFrame([{"subset": "static", "uid": UIDS[2], "hidden_frames": "50-80", "path": 22.0, "net_forward": 5.0,
                   "dir_primary": "forward", "max_target_turn_deg": 40.0, "offcentre0_deg": 3.0,
                   "M_15_deg": 30.0}]).to_csv(p4 / "distance_limit_cases.csv", index=False)
    pd.DataFrame([{"subset": "static", "uid": UIDS[2], "depth0": 8.0, "reliable": True}]).to_csv(
        p4 / "object_depth.csv", index=False)
    return p4


def test_features_use_phase4_tables_or_phase4_geometry(kit, tmp_path):
    root, work = kit
    ingest.main(["--root", str(root), "--visibility", str(root), "--out", str(work / "g2_manifest.csv")])
    man = pd.read_csv(work / "g2_manifest.csv", keep_default_na=False)
    f = feats.features(man, root, p4=_phase4(tmp_path)).set_index("uid")
    assert (f.error == "").all()
    assert f.loc[UIDS[2], "source"] == "phase4" and f.loc[UIDS[2], "has_long_displacement"]
    assert f.loc[UIDS[2], "has_drastic_rotation"] and f.loc[UIDS[2], "abs_log_depth_minus_log15"] == pytest.approx(
        abs(np.log(8.0) - np.log(15.0)))
    a = f.loc[[UIDS[0]]].iloc[0]
    assert a.source == "computed" and a.dir_primary == "forward" and a.path > 10 and a.has_long_displacement
    b = f.loc[[UIDS[1]]]
    assert len(b) == 2 and not b.has_long_displacement.any()  # path ~3.2: short


def test_assignment_is_seeded_balanced_and_20_percent_double():
    ids = [f"case{i}::m" for i in range(23)]
    a1, a2 = sheets.order_and_assign(ids), sheets.order_and_assign(list(reversed(ids)))
    pd.testing.assert_frame_equal(a1, a2)                      # order of input does not matter
    assert (a1.second != "").sum() == 5                        # ceil(0.2 * 23)
    assert (a1.primary != a1.second).all()
    assert a1.primary.value_counts().max() - a1.primary.value_counts().min() <= 1
    assert list(a1.anon_id[:2]) == ["G2-001", "G2-002"]


def _fill(share: Path, cats: dict[str, str]) -> None:
    for p in share.glob("g2_label_template_*.csv"):
        t = pd.read_csv(p, dtype=str, keep_default_na=False)
        t["category"] = t.anon_id.map(cats)
        t["confidence"] = "2"
        t.to_csv(p, index=False)


def test_sheets_are_blind_and_read_refuses_until_filled(kit, tmp_path, monkeypatch):
    root, work = kit
    ingest.main(["--root", str(root), "--visibility", str(root), "--out", str(work / "g2_manifest.csv")])
    man = pd.read_csv(work / "g2_manifest.csv", keep_default_na=False)
    feats.features(man, root, p4=_phase4(tmp_path)).to_csv(work / "g2_features.csv", index=False)
    share = work / "share"
    assert sheets.main(["--manifest", str(work / "g2_manifest.csv"), "--visibility", str(root),
                        "--share", str(share), "--mp4"]) == 0
    pngs = sorted((share / "sheets").glob("*.png"))
    assert [p.stem for p in pngs] == ["G2-001", "G2-002", "G2-003", "G2-004"]
    assert len(list((share / "sheets").glob("*.mp4"))) == 4
    shared_text = "".join(p.read_text() for p in share.glob("*.csv")) + (share / "INSTRUCTIONS.md").read_text()
    for secret in [*UIDS, "recammaster", "gen3c", "path", "M_15"]:
        assert secret not in shared_text
    assert (work / "g2_key.csv").is_file() and not (share / "g2_key.csv").exists()

    out = tmp_path / "g2_stage1.md"
    assert read.main(["stage1", "--work", str(work), "--out", str(out)]) == 2     # nothing filled yet
    key = pd.read_csv(work / "g2_key.csv")
    cats = dict(zip(key.anon_id, ["correct", "disappeared", "camera_failure", "misplaced"]))
    _fill(share, cats)
    assert read.main(["stage1", "--work", str(work), "--out", str(out)]) == 0
    text = out.read_text()
    assert "## 1. Agreement" in text and "## 2. Labels by bucket" in text
    assert "- permanence (lost): n = 3 (1 = 1)" in text           # disappeared only
    assert "- position (not_in_place): n = 3 (2 = 1)" in text     # disappeared + misplaced

    scores = []
    for u in UIDS:
        for model in ("ReCamMaster", "GEN3C"):
            scores.append({"subset": "static", "uid": u, "model": model, "judge": read.JUDGE,
                           "object_permanence_invisible": 0.2, "object_permanence_visible": 1.0,
                           "motion_continuity_invisible": np.nan})
    sp = tmp_path / "scores.csv"
    pd.DataFrame(scores).to_csv(sp, index=False)
    args = ["stage2", "--work", str(work), "--out", str(out), "--scores", str(sp)]
    assert read.main(args) == 2                                                  # stage 1 not committed
    monkeypatch.setattr(read, "stage1_committed", lambda path=None: (True, "abc1234"))
    assert read.main(args) == 2                                                  # clips not confirmed
    assert read.main(args + ["--same-clips-confirmed"]) == 0


def test_two_fake_cases_partial_labels_give_a_preliminary_read(tmp_path):
    root, work = tmp_path / "cases", tmp_path / "work"
    assert fake.main(["--out", str(root), "--n", "2"]) == 0
    assert ingest.main(["--root", str(root), "--visibility", str(root), "--out", str(work / "g2_manifest.csv")]) == 0
    assert feats.main(["--manifest", str(work / "g2_manifest.csv"), "--visibility", str(root)]) == 0
    assert sheets.main(["--manifest", str(work / "g2_manifest.csv"), "--visibility", str(root)]) == 0
    share = work / "share"
    assign = pd.read_csv(share / "g2_assignment.csv", dtype=str, keep_default_na=False)
    first = assign.iloc[0]
    p = share / f"g2_label_template_{first.primary}.csv"          # one labeller fills one item only
    t = pd.read_csv(p, dtype=str, keep_default_na=False)
    t.loc[(t.anon_id == first.anon_id) & (t.role == "primary"), ["category", "confidence"]] = ["correct", "3"]
    t.to_csv(p, index=False)
    out = tmp_path / "g2_stage1.md"
    assert read.main(["stage1", "--work", str(work), "--out", str(out)]) == 0
    assert not out.exists()
    pre = tmp_path / "g2_stage1_preliminary.md"
    text = pre.read_text()
    assert "PRELIMINARY: 1 of 2 assigned items labelled" in text and "correct 1" in text


def test_output_centre_feature_and_new_stage1_sections(tmp_path):
    root, work = tmp_path / "cases", tmp_path / "work"
    fake.main(["--out", str(root), "--n", "2"])
    ingest.main(["--root", str(root), "--visibility", str(root), "--out", str(work / "g2_manifest.csv")])
    man = pd.read_csv(work / "g2_manifest.csv", keep_default_na=False)

    def stub(frames, prompt):                       # the object stays where the prompt put it, then vanishes
        return [prompt if k < 60 else np.zeros_like(prompt) for k in range(len(frames))]

    f = feats.features(man, root, tracker=stub)
    assert (f.error == "").all() and "track_error" not in f
    assert f.out_present_hidden.between(0, 1).all() and f.out_offcentre0_deg.notna().all()
    hid = g2.hidden_model_frames(np.r_[np.ones(25), np.zeros(N - 25)])
    assert f.out_present_hidden.iloc[0] == pytest.approx(np.mean(hid < 60))
    f.to_csv(work / "g2_features.csv", index=False)
    sheets.main(["--manifest", str(work / "g2_manifest.csv"), "--visibility", str(root)])
    for p in (work / "share").glob("g2_label_template_*.csv"):
        t = pd.read_csv(p, dtype=str, keep_default_na=False)
        t["category"], t["confidence"] = "correct", "2"
        t.to_csv(p, index=False)
    out = tmp_path / "g2_stage1.md"
    assert read.main(["stage1", "--work", str(work), "--out", str(out)]) == 0
    text = out.read_text()
    assert "## 3b. Depth with path held fixed" in text and "CONFOUNDED by path" in text
    assert "## 5. Output object's centre" in text and "correct" in text.split("## 5.")[1]
