"""experiments/08_scaling_ablations/scripts/p3_read.py: the registered Phase 3 rule on synthetic per-clip scores."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
_spec = importlib.util.spec_from_file_location("hans_e1_p3_read", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p3_read.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)

UIDS = [f"case{i:02d}" for i in range(pr.N_CASES)]


def _scores(primary_gain, visible_gain=0.0, lost_in_x1=()):
    """Both arms, both seeds: x1.0 primary 0.3 (None where lost), ttm_3_7 = x1.0 + gain; visible metrics 0.8."""
    rows = []
    for i, u in enumerate(UIDS):
        for k in pr.SEEDS:
            base = None if u in lost_in_x1 else 0.3
            g = primary_gain[i] if np.ndim(primary_gain) else primary_gain
            for arm, prim, vis in (("x1.0", base, 0.8), ("ttm_3_7", (base or 0.0) + g, 0.8 + visible_gain)):
                rows.append({"arm": arm, "seed": k, "uid": u, pr.PRIMARY: prim,
                             **{m: vis for m in pr.GUARDRAILS}, **{m: 0.5 for m in pr.SECONDARY}})
    return pd.DataFrame(rows)


def test_a_consistent_gain_is_confirmed():
    m, missing = pr.case_means(_scores(0.2), UIDS)
    text, r = pr.verdict(m, missing)
    assert r["call"] == "Time-to-Move confirmed" and r["p"] < 0.001 and r["n"] == 24 and not missing
    assert "MISSING" not in text


def test_no_track_counts_as_zero():
    s = _scores(0.0, lost_in_x1=UIDS[:12])             # x1.0 has no hidden track on 12 cases; ttm_3_7 gets 0.0
    m, _ = pr.case_means(s, UIDS)
    d = pr.paired(m, pr.PRIMARY)
    assert len(d) == 24 and (d == 0).all()              # null -> 0 on both sides: no difference, not dropped


def test_mixed_small_gains_are_not_confirmed():
    gains = np.array([0.05, -0.05] * 12)
    _, r = pr.verdict(*pr.case_means(_scores(gains), UIDS))
    assert r["call"] == "not confirmed" and abs(r["mean"]) < 1e-9 and r["ci"][0] < 0 < r["ci"][1]


def test_a_visible_drop_beyond_the_slack_fails_a_guardrail():
    _, r = pr.verdict(*pr.case_means(_scores(0.2, visible_gain=-0.1), UIDS))
    assert r["call"].startswith("helps hidden frames, harms visible ones")
    assert all(not v["ok"] for v in r["guards"].values())
    _, ok = pr.verdict(*pr.case_means(_scores(0.2, visible_gain=-0.04), UIDS))
    assert ok["call"] == "Time-to-Move confirmed"


def test_missing_clips_are_reported():
    s = _scores(0.2)
    s = s[~((s.arm == "ttm_3_7") & (s.seed == 1) & (s.uid == UIDS[0]))]
    text, _ = pr.verdict(*pr.case_means(s, UIDS))
    assert "MISSING 1 clip scores" in text


def test_camera_labels():
    assert pr.camera_label({"present_hidden": 1.0, "iou_hidden": 0.4, "iou_visible": 0.1}) == "kept"
    assert pr.camera_label({"present_hidden": 1.0, "iou_hidden": 0.0, "iou_visible": 0.1}) == "camera failure"
    assert pr.camera_label({"present_hidden": 0.0, "iou_hidden": 0.0, "iou_visible": 0.6}) == "lost"


def test_camera_table_and_cases(tmp_path):
    for u in UIDS[:2]:
        for k in pr.SEEDS:
            (tmp_path / f"{pr.check_name('x1.0', u, k)}.json").write_text(json.dumps({"iou_visible": 0.1}))
            (tmp_path / f"{pr.check_name('ttm_3_7', u, k)}.json").write_text(
                json.dumps({"present_hidden": 1, "iou_hidden": 0.5, "iou_visible": 0.7}))
    cam = pr.camera_table(tmp_path, UIDS[:3])
    assert (cam[cam.uid == UIDS[0]]["x1.0"] == "camera failure").all()
    assert (cam[cam.uid == UIDS[0]]["ttm_3_7"] == "kept").all()
    assert (cam[cam.uid == UIDS[2]]["x1.0"] == "missing").all()

    sel = pd.DataFrame({"uid": [f"d{i}" for i in range(5)] + [f"s{i}" for i in range(21)],
                        "source": ["dev"] * 5 + ["spare"] * 21, "stratum": ["lost"] * 26,
                        "rank": [""] * 5 + [str(i) for i in range(21)],
                        "role": [""] * 5 + ["drawn"] * 19 + ["alternate"] * 2})
    sel.to_csv(tmp_path / "sel.csv", index=False)
    pd.DataFrame({"uid": ["s3"], "replaced_by": ["s19"], "reason": ["rule (c)"]}).to_csv(tmp_path / "rep.csv",
                                                                                         index=False)
    cs = pr.cases(tmp_path / "sel.csv", tmp_path / "rep.csv")
    assert len(cs) == 24 and "s3" not in set(cs.uid) and "s19" in set(cs.uid) and "s20" not in set(cs.uid)


def test_report_runs():
    m, missing = pr.case_means(_scores(0.2), UIDS)
    cs = pd.DataFrame({"uid": UIDS, "source": ["dev"] * 5 + ["spare"] * 19, "stratum": ["lost"] * 17 + ["kept"] * 7})
    text = pr.report(m, missing, cs, None)
    assert "Registered Phase 3 verdict: Time-to-Move confirmed." in text and "tier A" in text
