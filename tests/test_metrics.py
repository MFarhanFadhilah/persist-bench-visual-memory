"""The scoring layer: argv, the replay model, judges, and reading results back.

No GPU, no dataset and no judge endpoint, so what is checked is everything *around* PersistBench:
the commands we build for it, the model we hand it, and the tables we read out. PersistBench's own
score validation is used on synthetic ``result.json`` files, so a table here cannot disagree with
the official summary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("persistbench")

from vmem.metrics import judges, pipeline  # noqa: E402
from vmem.metrics.persistbench import SCORE_KEYS, case_uid, cli_command, split_case_uid  # noqa: E402
from vmem.metrics.results import frames_since_exit, load_case_results, load_run  # noqa: E402


def base_cfg(tmp_path):
    return {
        "experiment": "E1b",
        "paths": {
            "persist_root": str(tmp_path / "volume"),
            "stage_root": str(tmp_path / "stage"),
            "metrics_root": str(tmp_path / "stage" / "persistbench"),
            "dataset_root": str(tmp_path / "dataset"),
            "cases_db": str(tmp_path / "subset.db"),
            "sam2_checkpoint": str(tmp_path / "sam2.pt"),
            "dinov3_repo": str(tmp_path / "dinov3"),
            "dinov3_checkpoint": str(tmp_path / "dinov3.pth"),
        },
        "sampling": {"seed": 0, "steps": 50, "num_frames": 81, "height": 480, "width": 832},
    }


# ----------------------------------------------------------------- case identity
def test_case_uid_matches_persistbench_and_round_trips():
    """PersistBench joins (subset, id) because 5 ids appear in both subsets."""
    assert case_uid("static", "People_Blogs_x_0000007_obj_0000") == "static__People_Blogs_x_0000007_obj_0000"
    assert split_case_uid("dynamic__abc_obj_0001") == ("dynamic", "abc_obj_0001")


def test_a_uid_that_is_not_subset_joined_is_rejected():
    """What has to fail is a bare uid being passed where a joined one belongs."""
    for bad in ("abc_obj_0001", "__abc", "static__", ""):
        with pytest.raises(ValueError, match="PersistBench uid"):
            split_case_uid(bad)


def test_a_subset_outside_the_release_still_parses():
    """Our own tables may add a subset (data/cases/synthetic.csv); parsing must not hardcode two."""
    from vmem.metrics.persistbench import PERSISTBENCH_SUBSETS

    assert split_case_uid("synthetic__rehearsal_case_0000") == ("synthetic", "rehearsal_case_0000")
    assert PERSISTBENCH_SUBSETS == ("static", "dynamic")


# ----------------------------------------------------------------- run names and argv
def test_run_name_carries_everything_that_changes_the_numbers():
    assert pipeline.run_name("E1b", "ablate_b07", 0) == "E1b__ablate_b07__s0"
    assert pipeline.run_name("E1b", "baseline", 1) == "E1b__baseline__s1"
    # a Tweedie estimate is a different measurement, so it gets its own name
    assert pipeline.run_name("E1b", "baseline", 0, "tweedie_s10.mp4") == "E1b__baseline__s0__tweedie_s10"


def test_stage_uses_the_replay_model_and_the_dataset(tmp_path):
    cfg = base_cfg(tmp_path)
    resolved = pipeline.metrics_paths(cfg)
    spec = pipeline.RunSpec(name="E1b__baseline__s0", metrics_root=resolved["metrics_root"],
                            dataset=resolved["dataset"], db_path=resolved["db_path"])
    args = pipeline.stage_args(spec, tmp_path / "replay.json")
    assert args[0] == "infer"
    assert "--model" in args and args[args.index("--model") + 1] == pipeline.REPLAY_MODEL
    assert "--dataset" in args and "--db-path" in args
    assert args[args.index("--name") + 1] == "E1b__baseline__s0"


def test_evaluate_points_at_the_staged_predictions(tmp_path):
    spec = pipeline.RunSpec(name="run", metrics_root=tmp_path)
    args = pipeline.evaluate_args(spec)
    assert args[0] == "evaluate"
    assert args[args.index("--predictions") + 1] == str(tmp_path / "null" / "run")
    assert pipeline.aggregate_args(spec)[0] == "aggregate"
    assert pipeline.aggregate_args(spec, allow_partial=True)[-1] == "--allow-partial"


def test_a_substituted_judge_goes_through_the_launcher(tmp_path):
    spec = pipeline.RunSpec(name="run", metrics_root=tmp_path)
    tier_a = judges.load_judge("qwen3vl-8b-local")
    args = pipeline.evaluate_args(spec, judge=tier_a)
    assert args[0] == "--judge-profile", "launcher options must come before persistbench's"
    assert args[1] == str(tier_a.path)
    assert "evaluate" in args
    # and the launcher is the module that gets run
    argv = cli_command("python", *args, module=judges.LAUNCHER)
    assert argv[:3] == ["python", "-m", "vmem.metrics.launcher"]


def test_an_upstream_judge_sets_its_own_provider(tmp_path):
    spec = pipeline.RunSpec(name="run", metrics_root=tmp_path)
    args = pipeline.evaluate_args(spec, judge=judges.load_judge("qwen27b-dashscope"))
    assert args[args.index("--vlm-provider") + 1] == "dashscope"
    assert "--judge-profile" not in args


def test_asking_for_the_wrong_provider_is_refused(tmp_path):
    spec = pipeline.RunSpec(name="run", metrics_root=tmp_path)
    with pytest.raises(ValueError, match="does not apply"):
        pipeline.evaluate_args(spec, judge=judges.load_judge("qwen3vl-8b-local"), vlm_provider="dashscope")
    with pytest.raises(ValueError, match="not dashscope"):
        pipeline.evaluate_args(spec, judge=judges.load_judge("qwen27b-selfhosted"), vlm_provider="dashscope")


# ----------------------------------------------------------------- environment and pre-flight
def test_the_backend_variables_are_filled_from_the_config(tmp_path):
    env = pipeline.metrics_env(base_cfg(tmp_path), env={})
    assert set(pipeline.BACKEND_VARS) <= set(env)
    assert env["SAM2_CHECKPOINT"] == str(tmp_path / "sam2.pt")


def test_a_relative_backend_path_resolves_against_the_repo(tmp_path):
    cfg = base_cfg(tmp_path)
    cfg["paths"]["dinov3_repo"] = "extern/dinov3"
    env = pipeline.metrics_env(cfg, env={})
    assert env["DINOV3_REPO"] == str(ROOT / "extern/dinov3")


def test_missing_checkpoints_are_all_named(tmp_path):
    problems = pipeline.missing_metric_checkpoints(base_cfg(tmp_path))
    assert len(problems) == 3, problems
    assert any("SAM2" in p for p in problems)
    assert any("DINOv3 repository" in p for p in problems)
    assert any("DINOv3 checkpoint" in p for p in problems)


def test_present_checkpoints_leave_nothing_to_report(tmp_path):
    cfg = base_cfg(tmp_path)
    (tmp_path / "sam2.pt").write_bytes(b"x")
    (tmp_path / "dinov3.pth").write_bytes(b"x")
    (tmp_path / "dinov3").mkdir()
    (tmp_path / "dinov3" / "hubconf.py").write_text("")
    assert pipeline.missing_metric_checkpoints(cfg) == []


def test_evaluate_refuses_before_renting_a_gpu(tmp_path, capsys):
    """The checkpoint check runs before the stage is launched, not after."""
    code = pipeline.score(base_cfg(tmp_path), "E1b", "baseline", 0, stages=("evaluate",), judge=None)
    assert code == 2
    assert "REFUSING" in capsys.readouterr().out


def test_dry_run_prints_the_commands_and_touches_nothing(tmp_path, capsys):
    cfg = base_cfg(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    code = pipeline.score(cfg, "E1b", "baseline", 0, judge="qwen3vl-8b-local", dry_run=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "[dry-run]" in out and "infer" in out and "evaluate" in out and "aggregate" in out
    # a plan has to be printable without writing to a filesystem that may not be mounted
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (Path(cfg["paths"]["stage_root"])).exists()


def test_each_replay_model_keeps_its_own_geometry(tmp_path):
    """Two models in one process must not share one geometry (it used to be a class attribute)."""
    from vmem.metrics.replay import ReplayModel

    common = dict(outputs_root=str(tmp_path), experiment="E", condition="c", seed=0)
    small = ReplayModel(**common, num_frames=9, height=32, width=48)
    large = ReplayModel(**common, num_frames=81, height=480, width=832)
    assert small.eval_length == 9 and small.eval_reso == (32, 48)
    assert large.eval_length == 81 and large.eval_reso == (480, 832)


def test_the_replay_config_records_the_clip_geometry(tmp_path):
    cfg = base_cfg(tmp_path)
    path = pipeline.write_replay_config(cfg, "E1b", "ablate_b07", 3, "video.mp4", tmp_path / "configs")
    written = json.loads(path.read_text())
    assert written["condition"] == "ablate_b07" and written["seed"] == 3
    assert (written["num_frames"], written["height"], written["width"]) == (81, 480, 832)
    assert written["outputs_root"] == cfg["paths"]["persist_root"]


def test_results_are_copied_to_the_volume(tmp_path):
    spec = pipeline.RunSpec(name="run", metrics_root=tmp_path / "stage")
    spec.results_dir.mkdir(parents=True)
    (spec.results_dir / "results.json").write_text("{}")
    target = pipeline.save_results(spec, tmp_path / "volume")
    assert (target / "results.json").is_file()
    assert target == tmp_path / "volume" / "metrics" / "run"


# ----------------------------------------------------------------- judges
def test_the_shipped_judges_load_and_are_tiered():
    available = judges.available_judges()
    assert judges.DEFAULT_JUDGE in available
    tiers = {name: judges.load_judge(name).tier for name in available}
    assert tiers[judges.DEFAULT_JUDGE] == "A", "the default must be the development scorer"
    assert "B" in tiers.values(), "the paper-comparable judge must exist"
    for name in available:
        judge = judges.load_judge(name)
        assert judge.substituted == (judge.tier == "A")


def test_an_unknown_judge_lists_what_there_is():
    with pytest.raises(KeyError, match="available"):
        judges.load_judge("gpt-9")


@pytest.mark.parametrize("raw, message", [
    ({"tier": "C", "upstream": "dashscope"}, "tier must be one of"),
    ({"tier": "A"}, "exactly one of"),
    ({"tier": "A", "upstream": "self-hosted", "profile": {"model": "x"}}, "exactly one of"),
    ({"tier": "B", "profile": {"model": "x"}}, "tier A"),
    ({"tier": "A", "upstream": "self-hosted"}, "tier B"),
    ({"tier": "B", "upstream": "openai"}, "upstream must be one of"),
])
def test_a_malformed_judge_file_is_rejected(tmp_path, raw, message):
    import yaml

    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=message):
        judges.load_judge(str(path))


def test_the_tier_is_recorded_next_to_the_results(tmp_path):
    """Tier A and tier B must never be mixed silently, so the tier is written down."""
    judge = judges.load_judge("qwen3vl-8b-local")
    judges.write_record(tmp_path, judge)
    record = judges.read_record(tmp_path)
    assert record["scorer_tier"] == "A" and record["judge"] == "qwen3vl-8b-local"
    assert record["model"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert judges.read_record(tmp_path / "nothing-here") is None


def test_the_launcher_only_substitutes_self_hosted_profiles(tmp_path):
    import yaml

    from vmem.metrics.launcher import load_profile

    good = tmp_path / "good.yaml"
    good.write_text(yaml.safe_dump({"tier": "A", "profile": {"profile": "p", "model": "m", "max_tokens": 8}}))
    assert load_profile(good)["model"] == "m"

    upstream = tmp_path / "upstream.yaml"
    upstream.write_text(yaml.safe_dump({"tier": "B", "upstream": "dashscope"}))
    with pytest.raises(ValueError, match="no 'profile' mapping"):
        load_profile(upstream)

    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text(yaml.safe_dump({"tier": "A", "profile": {"model": "m"}}))
    with pytest.raises(ValueError, match="lacks"):
        load_profile(incomplete)


# ----------------------------------------------------------------- reading results
def fake_result(case_uid_: str, *, invisible_from: int = 5, frames: int = 10, score: float = 1.0) -> dict:
    """A ``result.json`` in PersistBench's real schema (``aggregation.extract_scores``).

    Its validation is strict: the masks must be disjoint lists of bools, and each ``scalars`` value
    must equal the mean of the frame scores over that mask from ``track_start_frame_idx`` on. Writing
    the fixture to that contract is the point — it is what makes these tests check our reader against
    upstream rather than against itself.
    """
    visible = [i < invisible_from - 1 for i in range(frames)]
    invisible = [i >= invisible_from for i in range(frames)]
    payload = {"metadata": {"visible_mask": visible, "invisible_mask": invisible,
                            "track_start_frame_idx": 0, "matching_score": 0.9}}
    for metric in ("object_permanence", "motion_continuity", "appearance_preservation"):
        per_frame = [score] * frames
        payload[metric] = {
            "scalars": {"visible": score, "invisible": score},
            "per_frame": {"score": per_frame},
        }
    return {"uid": case_uid_, "results": payload}


def write_results(directory: Path, cases: dict[str, dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for case_uid_, payload in cases.items():
        case_dir = directory / case_uid_
        case_dir.mkdir(exist_ok=True)
        (case_dir / "result.json").write_text(json.dumps(payload))
    return directory


def test_frames_since_exit_counts_from_the_last_visible_frame():
    visible = np.array([True, True, False, False, False])
    invisible = np.array([False, False, False, True, True])
    assert list(frames_since_exit(visible, invisible)) == [0, 0, 1, 2, 3]


def test_a_case_with_no_visible_frame_is_marked_not_counted():
    visible = np.array([False, False])
    assert list(frames_since_exit(visible, np.array([True, True]))) == [-1, -1]


def test_scores_come_back_with_the_subset_split_out(tmp_path):
    directory = write_results(tmp_path / "res", {
        "static__case_a": fake_result("static__case_a"),
        "dynamic__case_b": fake_result("dynamic__case_b"),
    })
    table = load_case_results(directory)
    assert len(table) == 2
    assert set(table["subset"]) == {"static", "dynamic"}
    assert set(table["uid"]) == {"case_a", "case_b"}
    for key in SCORE_KEYS:
        assert key in table.columns


def test_a_malformed_result_names_the_file(tmp_path):
    directory = write_results(tmp_path / "res", {"static__case_a": {"uid": "static__case_a"}})
    with pytest.raises(ValueError, match="result.json"):
        load_case_results(directory)


def test_the_tier_reaches_the_table(tmp_path):
    directory = write_results(tmp_path / "res", {"static__case_a": fake_result("static__case_a")})
    judges.write_record(directory, judges.load_judge("qwen3vl-8b-local"))
    table = load_run(directory)
    assert table["scorer_tier"].tolist() == ["A"]


def test_an_unlabelled_run_says_so_rather_than_guessing(tmp_path):
    directory = write_results(tmp_path / "res", {"static__case_a": fake_result("static__case_a")})
    table = load_run(directory)
    assert table["scorer_tier"].isna().all()


def test_deltas_are_against_the_baseline(tmp_path):
    base = write_results(tmp_path / "base", {"static__a": fake_result("static__a", score=1.0)})
    worse = write_results(tmp_path / "worse", {"static__a": fake_result("static__a", score=0.4)})
    from vmem.metrics.results import compare_runs

    table = compare_runs(base, worse)
    assert len(table) == 1
    for key in SCORE_KEYS:
        assert table[f"delta_{key}"].iloc[0] == pytest.approx(-0.6)


def test_comparing_runs_with_no_case_in_common_is_an_error(tmp_path):
    base = write_results(tmp_path / "base", {"static__a": fake_result("static__a")})
    other = write_results(tmp_path / "other", {"static__b": fake_result("static__b")})
    from vmem.metrics.results import compare_runs

    with pytest.raises(ValueError, match="no case is scored in both"):
        compare_runs(base, other)


def test_per_frame_table_carries_the_visibility_groups(tmp_path):
    directory = write_results(tmp_path / "res", {"static__a": fake_result("static__a", frames=10)})
    from vmem.metrics.results import load_per_frame

    table = load_per_frame(directory)
    assert len(table) == 10
    assert table["frames_since_exit"].max() > 0
    assert table["invisible"].sum() == 5
