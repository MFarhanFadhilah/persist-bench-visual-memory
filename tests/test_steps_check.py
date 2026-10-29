"""The step-count check (H6) on synthetic PersistBench results: flips, the visible-permanence check,
the seed-noise check, the 'pending' states, and the tier guard."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("persistbench")

from vmem.analysis import steps_check as sc  # noqa: E402
from vmem.metrics import judges  # noqa: E402

UIDS = [  # the E0 cases, as in configs/e0t_steps.yaml
    ("static", "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"),
    ("dynamic", "People_Blogs_p5g7R15lp9M_0000024_obj_0033"),
    ("static", "Science_Technology_ZliGc5gke4A_0000002_obj_0000"),
    ("dynamic", "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002"),
    ("static", "Film_Animation_vwTFMeeFads_0000017_obj_0003"),
    ("dynamic", "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"),
]


def result(case_uid: str, visible: float, invisible: float, frames: int = 10, exit_at: int = 5) -> dict:
    """A result.json in PersistBench's schema; scalars are the means over each mask, as it checks."""
    vis = [i < exit_at - 1 for i in range(frames)]
    inv = [i >= exit_at for i in range(frames)]
    per_frame = [visible if v else invisible for v in vis]
    payload = {"metadata": {"visible_mask": vis, "invisible_mask": inv, "track_start_frame_idx": 0,
                            "matching_score": 0.9}}
    for metric in ("object_permanence", "motion_continuity", "appearance_preservation"):
        payload[metric] = {"scalars": {"visible": visible, "invisible": invisible},
                           "per_frame": {"score": per_frame}}
    return {"uid": case_uid, "results": payload}


def write_run(d: Path, invisible: list[float], visible: list[float] | None = None, tier: str = "qwen3vl-8b-local"):
    visible = visible or [1.0] * len(invisible)
    for (s, u), i, v in zip(UIDS, invisible, visible):
        (d / f"{s}__{u}").mkdir(parents=True, exist_ok=True)
        (d / f"{s}__{u}" / "result.json").write_text(json.dumps(result(f"{s}__{u}", v, i)))
    judges.write_record(d, judges.load_judge(tier))
    return d


BASE = [1.0, 0.75, 1.0, 0.0, 0.0, 0.25]


def run(tmp_path, steps30, seeds=True, visible30=None, extra=()):
    base = write_run(tmp_path / "e0", BASE)
    r30 = write_run(tmp_path / "e0t", steps30, visible30)
    argv = ["--set", f"paths.persist_root={tmp_path}", f"paths.data_root={tmp_path}",
            "--baseline-results", str(base), "--results", str(r30), "--out", str(tmp_path / "out.csv"), *extra]
    if seeds:
        argv += ["--seed-results", str(write_run(tmp_path / "s1", [1.0, 0.75, 1.0, 0.25, 0.0, 0.25])),
                 str(write_run(tmp_path / "s2", [0.75, 0.5, 1.0, 0.0, 0.0, 0.25]))]   # largest spread 0.25
    return sc, argv


def decision(capsys, argv):
    assert sc.main(argv) == 0
    out = capsys.readouterr().out
    return [line for line in out.splitlines() if line.startswith("decision")][0]


def test_small_changes_within_seed_noise_allow_30_steps(tmp_path, capsys):
    _, argv = run(tmp_path, [1.0, 0.75, 0.75, 0.0, 0.25, 0.25])
    assert "30 steps allowed" in decision(capsys, argv)
    import pandas as pd

    t = pd.read_csv(tmp_path / "out.csv")
    assert len(t) == 6 and (t.flip == 0).all()
    assert {"object_permanence_invisible_50", "object_permanence_invisible_30", "delta_motion_continuity_invisible"} \
        <= set(t.columns)


def test_a_flip_keeps_50(tmp_path, capsys):
    _, argv = run(tmp_path, [1.0, 0.25, 1.0, 0.0, 0.0, 0.25])          # dynamic positive fails at 30
    assert "keep 50" in decision(capsys, argv)


def test_low_visible_permanence_keeps_50(tmp_path, capsys):
    _, argv = run(tmp_path, BASE, visible30=[1.0, 1.0, 0.5, 1.0, 1.0, 1.0])
    assert "keep 50" in decision(capsys, argv)


def test_a_change_larger_than_seed_noise_keeps_50(tmp_path, capsys):
    _, argv = run(tmp_path, [1.0, 0.75, 0.5, 0.0, 0.0, 0.25])          # 0.5 drop, no flip, noise 0.25
    assert "keep 50" in decision(capsys, argv)


def test_without_seed_results_the_decision_waits(tmp_path, capsys):
    _, argv = run(tmp_path, BASE, seeds=False)
    assert "pending: needs the E0-S" in decision(capsys, argv)


def test_mixed_tiers_are_refused(tmp_path):
    base = write_run(tmp_path / "e0", BASE)
    other = write_run(tmp_path / "e0t", BASE, tier="qwen27b-selfhosted")
    with pytest.raises(SystemExit, match="different tiers"):
        sc.case_table(base, other)


def test_minutes_come_from_the_manifest(tmp_path):
    from vmem.runlog import make_run_id, manifest_dir

    uid = UIDS[0][1]
    d = manifest_dir(tmp_path)
    d.mkdir(parents=True)
    (d / f"{make_run_id('E0T', 'steps30', uid, 0)}.json").write_text(json.dumps({"status": "done", "minutes": 7.4}))
    (d / f"{make_run_id('E0T', 'steps30', UIDS[1][1], 0)}.json").write_text(json.dumps({"status": "failed",
                                                                                       "minutes": 1.0}))
    assert sc.manifest_minutes(tmp_path, "E0T", "steps30", [u for _, u in UIDS], 0) == {uid: 7.4}


def test_the_config_plans_six_30_step_clips():
    from vmem.config import load_config
    from vmem.data.cases import load_cases
    from vmem.experiments.run import expand_jobs

    cfg = load_config(ROOT / "configs/e0t_steps.yaml")
    e0 = load_config(ROOT / "configs/e0_baseline.yaml")
    assert cfg["cases"]["uids"] == e0["cases"]["uids"]
    jobs = expand_jobs(cfg, load_cases(ROOT / cfg["cases"]["table"], "/x", uids=cfg["cases"]["uids"]))
    assert len(jobs) == 6 and {j.cfg["sampling"]["steps"] for j in jobs} == {30}
    assert {j.seed for j in jobs} == {0} and {j.condition for j in jobs} == {"steps30"}
