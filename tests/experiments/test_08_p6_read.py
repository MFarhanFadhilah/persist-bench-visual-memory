"""experiments/08_scaling_ablations/scripts/p6/p6_read.py: the registered Phase 6 rule on synthetic results (no scores read, no GPU)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("hans_e1_p6_read", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p6/p6_read.py")
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)
P3 = rd.P3


def scores(uids, diff=0.2, guard=0.0, noise=0.0, seed=0):
    """Synthetic per-clip results: ttm_masked_scale = x1.0 + diff on the primary, + guard on the guardrails."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in uids:
        base = {m: 0.5 for m in P3.METRICS}
        rows.append({"arm": "x1.0", "seed": 0, "uid": u, **base})
        ttm = {m: 0.5 + (guard if m in P3.GUARDRAILS else 0.0) for m in P3.METRICS}
        ttm[P3.PRIMARY] = 0.5 + diff + noise * rng.normal()
        rows.append({"arm": "ttm_masked_scale", "seed": 0, "uid": u, **ttm})
    return pd.DataFrame(rows)


def test_the_private_p3_copy_is_phase6_and_p3_read_itself_is_untouched():
    assert (P3.EXPERIMENT, P3.ARMS, P3.SEEDS, P3.N_CASES) == ("hans_e1_ttm_p6", ("x1.0", "ttm_masked_scale"), (0,), 20)
    assert P3.check_name("x1.0", "u", 0) == "p6_x1.0_u_s0"
    spec = importlib.util.spec_from_file_location("p3_fresh", rd.HANS_E1 / "p3_read.py")
    p3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p3)
    assert p3.ARMS == ("x1.0", "ttm_3_7") and p3.check_name("x1.0", "u", 0).startswith("p3_")


def test_cases_are_the_20_in_use_with_their_splits():
    cs = rd.cases()
    assert len(cs) == 20 and cs.slot.tolist() == list(range(1, 21)) and cs.uid.is_unique
    assert set(cs.path_stratum) == {"long", "short"}
    assert ((cs.factor > 1) == cs.factor_side.str.startswith(">")).all()


def test_verdict_confirmed_harm_and_not_confirmed_with_phase6_wording():
    uids = [f"u{i}" for i in range(20)]
    m, missing = P3.case_means(scores(uids, diff=0.2, noise=0.05), uids)
    assert missing == []
    text, v = P3.verdict(m, missing)
    assert v["call"] == "Time-to-Move confirmed" and v["n"] == 20
    t6 = rd.phase6_text(text)
    assert "Registered Phase 6 verdict: ttm_masked_scale confirmed." in t6 and "ttm_3_7" not in t6
    _, v = P3.verdict(P3.case_means(scores(uids, diff=0.2, guard=-0.06, noise=0.05), uids)[0], [])
    assert v["call"].startswith("helps hidden frames, harms visible ones")
    _, v = P3.verdict(P3.case_means(scores(uids, diff=-0.1, noise=0.05), uids)[0], [])
    assert v["call"] == "not confirmed"


def test_missing_primary_counts_as_zero_and_missing_clips_are_listed():
    uids = [f"u{i}" for i in range(20)]
    s = scores(uids, diff=0.2)
    s.loc[(s.arm == "x1.0") & (s.uid == "u0"), P3.PRIMARY] = np.nan
    s = s[~((s.arm == "ttm_masked_scale") & (s.uid == "u1"))]
    m, missing = P3.case_means(s, uids)
    assert missing == ["ttm_masked_scale/s0/u1"]
    assert m.loc[("u0", "x1.0"), P3.PRIMARY] == 0.0


def meta(root, arm, uid, pod, gpu="NVIDIA A100-SXM4-80GB"):
    d = Path(root) / rd.EXPERIMENT / arm / f"{uid}_s0"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"record": {"pod_id": pod, "gpu_type": gpu}}))


def test_sessions_and_the_same_session_sensitivity_analysis(tmp_path):
    uids = [f"u{i}" for i in range(20)]
    for i, u in enumerate(uids):
        meta(tmp_path, "x1.0", u, "colab-A" if i < 18 else "colab-B")
        if i != 19:
            meta(tmp_path, "ttm_masked_scale", u, "colab-A")               # u18: other session; u19: no meta
    ses = rd.sessions(tmp_path, uids)
    assert ses.same_session.sum() == 18 and set(ses.uid[~ses.same_session]) == {"u18", "u19"}
    s = scores(uids, diff=0.2, noise=0.05)
    s.loc[(s.arm == "ttm_masked_scale") & s.uid.isin(["u18", "u19"]), P3.PRIMARY] = 5.0   # would sway the mean
    m, _ = P3.case_means(s, uids)
    text, r = rd.same_session_primary(m, ses)
    assert r["n"] == 18 and r["cross"] == ["u18", "u19"] and r["mean"] < 1.0
    assert "u18, u19" in text
    for u in uids[18:]:
        for a in rd.ARMS:
            (tmp_path / rd.EXPERIMENT / a / f"{u}_s0").mkdir(parents=True, exist_ok=True)
            (tmp_path / rd.EXPERIMENT / a / f"{u}_s0" / "meta.json").write_text(
                json.dumps({"record": {"pod_id": "colab-A"}}))
    text, r = rd.same_session_primary(m, rd.sessions(tmp_path, uids))
    assert r["n"] == 20 and "this is the primary analysis" in text


def test_report_has_the_registered_splits_and_camera_labels(tmp_path):
    cs = rd.cases()
    uids = cs.uid.tolist()
    m, missing = P3.case_means(scores(uids, diff=0.2, noise=0.05), uids)
    ses = pd.DataFrame({"uid": uids, "x1.0": "a", "ttm_masked_scale": "a", "same_session": True,
                        "gpu x1.0": "A100", "gpu ttm_masked_scale": "A100"})
    for u in uids:
        for a, iou in (("x1.0", 0.1), ("ttm_masked_scale", 0.4)):
            (tmp_path / f"{P3.check_name(a, u, 0)}.json").write_text(
                json.dumps({"present_hidden": 1.0, "iou_hidden": iou, "iou_visible": 0.5}))
    cam = P3.camera_table(tmp_path, uids)
    assert set(cam["x1.0"]) == {"lost"} and set(cam["ttm_masked_scale"]) == {"kept"}
    text = rd.report(m, missing, cs, ses, cam)
    for want in ("primary difference by path_stratum", "primary difference by category",
                 "primary difference by factor_side", "Registered sensitivity analysis", "camera-follow labels",
                 "ttm_masked_scale confirmed", "GPU types (one type registered for all clips): A100 x40"):
        assert want in text, want


def test_gpu_types_names_any_clip_off_the_main_type(tmp_path):
    uids = [f"u{i}" for i in range(20)]
    for u in uids:
        for a in rd.ARMS:
            meta(tmp_path, a, u, "pod-A")
    ses = rd.sessions(tmp_path, uids)
    assert rd.gpu_types(ses) == "GPU types (one type registered for all clips): NVIDIA A100-SXM4-80GB x40"
    meta(tmp_path, "x1.0", "u3", "pod-A", gpu="NVIDIA L4")
    text = rd.gpu_types(rd.sessions(tmp_path, uids))
    assert "NVIDIA A100-SXM4-80GB x39, NVIDIA L4 x1" in text and "clips not on NVIDIA A100-SXM4-80GB: x1.0/u3" in text
