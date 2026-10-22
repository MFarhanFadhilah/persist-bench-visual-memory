"""Stopping a machine that has nothing left to do, and never stopping one that would lose work.

Every decision here is pure: the stop command, the clock, the GPU readings and the subprocess are
all passed in, so nothing in these tests can stop anything.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.cloud.autostop import (  # noqa: E402
    STOP_COMMAND_VAR,
    busy_dir,
    check,
    hold,
    queue_running,
    stop_command,
    stop_machine,
    stop_when_done,
    unsaved_results,
)
from vmem.cloud.autostop import main as autostop_main  # noqa: E402
from vmem.cloud.watchdog import IdleTimer, gpu_utilization, run_watchdog  # noqa: E402


class FakeRun:
    """Stands in for subprocess.run; records what it was asked to do."""

    def __init__(self, returncode=0, stderr=""):
        self.returncode = returncode
        self.stderr = stderr
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        import subprocess

        return subprocess.CompletedProcess(argv, self.returncode, "", self.stderr)


def paths(tmp_path):
    return {"stage_root": str(tmp_path / "stage"),
            "persist_root": str(tmp_path / "volume"),
            "metrics_root": str(tmp_path / "stage" / "persistbench")}


# ----------------------------------------------------------------- the stop command
def test_the_command_is_filled_from_the_environment():
    env = {STOP_COMMAND_VAR: "runpodctl stop pod $RUNPOD_POD_ID", "RUNPOD_POD_ID": "abc123"}
    assert stop_command(env) == ["runpodctl", "stop", "pod", "abc123"]


def test_no_command_configured_means_no_stop():
    assert stop_command({}) is None
    assert stop_command({STOP_COMMAND_VAR: "   "}) is None


def test_an_unset_variable_refuses_rather_than_stopping_some_pod():
    """Stopping the wrong machine is worse than idling, so a half-filled command is an error."""
    with pytest.raises(ValueError, match="unset variable"):
        stop_command({STOP_COMMAND_VAR: "runpodctl stop pod $RUNPOD_POD_ID"})


def test_stop_runs_the_command(tmp_path):
    run = FakeRun()
    env = {STOP_COMMAND_VAR: "stopit now"}
    assert stop_machine("done", paths=paths(tmp_path), env=env, run=run) is True
    assert run.calls == [["stopit", "now"]]


def test_stop_reports_failure_without_raising(tmp_path, capsys):
    env = {STOP_COMMAND_VAR: "stopit"}
    assert stop_machine("done", paths=paths(tmp_path), env=env, run=FakeRun(returncode=3, stderr="nope")) is False
    assert "exited 3" in capsys.readouterr().out


def test_stop_never_raises_even_when_the_command_cannot_run(tmp_path):
    def explode(argv, **kwargs):
        raise OSError("no such binary")

    assert stop_machine("done", paths=paths(tmp_path), env={STOP_COMMAND_VAR: "x"}, run=explode) is False


def test_an_unconfigured_machine_says_so(tmp_path, capsys):
    assert stop_machine("done", paths=paths(tmp_path), env={}, run=FakeRun()) is False
    assert STOP_COMMAND_VAR in capsys.readouterr().out


# ----------------------------------------------------------------- checking before a long queue
def test_check_passes_when_the_command_resolves_to_an_installed_program():
    env = {STOP_COMMAND_VAR: "true $RUNPOD_POD_ID", "RUNPOD_POD_ID": "abc123", "PATH": os.environ["PATH"]}
    assert check(env) is None


def test_check_names_the_missing_variable():
    assert STOP_COMMAND_VAR in check({"PATH": os.environ["PATH"]})


def test_check_refuses_a_command_that_names_an_unset_variable():
    assert "RUNPOD_POD_ID" in check({STOP_COMMAND_VAR: "runpodctl stop pod $RUNPOD_POD_ID"})


def test_check_refuses_a_program_that_is_not_installed(tmp_path):
    env = {STOP_COMMAND_VAR: "runpodctl stop pod abc123", "PATH": str(tmp_path)}   # nothing on PATH
    assert "not on PATH" in check(env)


def test_the_check_command_exits_1_on_an_unconfigured_machine(monkeypatch, capsys):
    monkeypatch.delenv(STOP_COMMAND_VAR, raising=False)
    assert autostop_main(["check"]) == 1
    assert "cannot stop itself" in capsys.readouterr().out


# ----------------------------------------------------------------- never lose a scored run
def test_an_aggregated_run_only_on_the_pod_disk_blocks_the_stop(tmp_path, capsys):
    p = paths(tmp_path)
    local = Path(p["metrics_root"]) / "persist_bench" / "E1b__baseline__s0"
    local.mkdir(parents=True)
    (local / "results.json").write_text("{}")
    assert unsaved_results(p) == ["E1b__baseline__s0"]
    run = FakeRun()
    assert stop_machine("done", paths=p, env={STOP_COMMAND_VAR: "stopit"}, run=run) is False
    assert run.calls == [], "the machine must not be stopped while a scored run is unsaved"
    assert "only on the pod disk" in capsys.readouterr().out


def test_a_run_copied_to_the_volume_does_not_block(tmp_path):
    p = paths(tmp_path)
    local = Path(p["metrics_root"]) / "persist_bench" / "run"
    local.mkdir(parents=True)
    (local / "results.json").write_text("{}")
    saved = Path(p["persist_root"]) / "metrics" / "run"
    saved.mkdir(parents=True)
    (saved / "results.json").write_text("{}")
    assert unsaved_results(p) == []
    assert stop_machine("done", paths=p, env={STOP_COMMAND_VAR: "stopit"}, run=FakeRun()) is True


def test_a_half_finished_scoring_does_not_block(tmp_path):
    """Without results.json nothing has been aggregated, so there is nothing final to lose."""
    p = paths(tmp_path)
    (Path(p["metrics_root"]) / "persist_bench" / "run" / "static__a").mkdir(parents=True)
    assert unsaved_results(p) == []


def test_nothing_scored_yet_is_fine(tmp_path):
    assert unsaved_results(paths(tmp_path)) == []


# ----------------------------------------------------------------- busy markers
def test_a_running_queue_is_visible_to_the_watchdog(tmp_path):
    p = paths(tmp_path)
    assert queue_running(p) is False
    with stop_when_done("queue", p, enabled=False):
        assert queue_running(p) is True
        assert (busy_dir(p) / str(os.getpid())).is_file()
    assert queue_running(p) is False


def test_a_dead_process_marker_is_cleaned_up(tmp_path):
    p = paths(tmp_path)
    directory = busy_dir(p)
    directory.mkdir(parents=True)
    stale = directory / "999999"      # a pid that does not exist
    stale.write_text("crashed queue")
    assert queue_running(p) is False
    assert not stale.exists()


def test_a_held_script_keeps_the_machine_busy_while_it_lives(tmp_path):
    p = paths(tmp_path)
    marker = hold(p, os.getpid(), "first_ablation.sh")
    assert marker.read_text() == "first_ablation.sh"
    assert queue_running(p) is True


def test_a_held_script_that_died_no_longer_keeps_the_machine_up(tmp_path):
    """A script killed with its terminal leaves its marker behind; the watchdog must still stop."""
    p = paths(tmp_path)
    hold(p, 999999, "first_ablation.sh")      # a pid that does not exist
    assert queue_running(p) is False


def test_the_queue_stops_the_machine_when_it_finishes(tmp_path, monkeypatch):
    stopped = []
    monkeypatch.setattr("vmem.cloud.autostop.stop_machine",
                        lambda reason, **kw: stopped.append(reason) or True)
    with stop_when_done("queue of 3 clip(s)", paths(tmp_path), enabled=True) as state:
        state["status"] = "3/3 done"
    assert stopped == ["queue of 3 clip(s) 3/3 done"]


def test_a_crash_still_stops_the_machine(tmp_path, monkeypatch):
    stopped = []
    monkeypatch.setattr("vmem.cloud.autostop.stop_machine",
                        lambda reason, **kw: stopped.append(reason) or True)
    with pytest.raises(RuntimeError), stop_when_done("queue", paths(tmp_path), enabled=True):
        raise RuntimeError("boom")
    assert stopped == ["queue failed"]


def test_ctrl_c_does_not_stop_the_machine(tmp_path, monkeypatch):
    """Someone is at the keyboard; stopping the pod under them would be rude and expensive."""
    stopped = []
    monkeypatch.setattr("vmem.cloud.autostop.stop_machine", lambda reason, **kw: stopped.append(reason))
    with pytest.raises(KeyboardInterrupt), stop_when_done("queue", paths(tmp_path), enabled=True):
        raise KeyboardInterrupt
    assert stopped == []


def test_disabled_means_the_marker_is_kept_but_nothing_stops(tmp_path, monkeypatch):
    stopped = []
    monkeypatch.setattr("vmem.cloud.autostop.stop_machine", lambda reason, **kw: stopped.append(reason))
    with stop_when_done("queue", paths(tmp_path), enabled=False):
        pass
    assert stopped == []


def test_a_model_that_fails_to_load_still_stops_the_machine(tmp_path, monkeypatch):
    """The weights load inside the queue's stop block, so a pod whose model never loads does not idle."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.experiments import run

    make_synthetic_case.main(["--out", str(tmp_path)])
    stopped = []
    monkeypatch.setattr("vmem.cloud.autostop.stop_machine",
                        lambda reason, **kw: stopped.append(reason) or True)
    with pytest.raises(AttributeError):
        run.main(["--config", str(ROOT / "configs" / "rehearse.yaml"), "--yes", "--auto-stop", "--limit", "1",
                  "--set", f"paths.persist_root={tmp_path}", f"paths.data_root={tmp_path / 'data'}",
                  f"paths.stage_root={tmp_path / 'stage'}", f"paths.metrics_root={tmp_path / 'persistbench'}",
                  "model.loader=vmem.models.tiny_recammaster:no_such_loader"])
    assert stopped == ["queue of 1 clip(s) failed"]


# ----------------------------------------------------------------- the idle timer
def test_idleness_has_to_last():
    timer = IdleTimer(idle_seconds=60)
    assert timer.update(0, [0], busy=False) is False
    assert timer.update(59, [0], busy=False) is False
    assert timer.update(60, [0], busy=False) is True


def test_any_activity_restarts_the_clock():
    timer = IdleTimer(idle_seconds=60)
    timer.update(0, [0], busy=False)
    timer.update(30, [80], busy=False)      # the GPU woke up
    assert timer.update(80, [0], busy=False) is False
    assert timer.update(140, [0], busy=False) is True


def test_a_busy_queue_counts_as_activity():
    """A queue loading the model or writing videos shows 0% GPU and must not be stopped."""
    timer = IdleTimer(idle_seconds=60)
    assert timer.update(0, [0], busy=True) is False
    assert timer.update(120, [0], busy=True) is False
    assert timer.update(121, [0], busy=False) is False   # the clock only starts now


def test_an_unreadable_gpu_counts_as_busy():
    """The watchdog only stops a machine it can see is idle."""
    timer = IdleTimer(idle_seconds=60)
    assert timer.update(0, None, busy=False) is False
    assert timer.update(600, None, busy=False) is False


def test_the_threshold_is_inclusive():
    timer = IdleTimer(idle_seconds=0, threshold=5)
    assert timer.update(0, [5], busy=False) is True
    assert timer.update(0, [6], busy=False) is False


def test_gpu_utilization_is_none_when_nvidia_smi_is_missing():
    def explode(argv, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    assert gpu_utilization(run=explode) is None
    assert gpu_utilization(run=FakeRun(returncode=9)) is None


def test_gpu_utilization_parses_the_csv():
    import subprocess

    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, "0\n37\n", "")

    assert gpu_utilization(run=run) == [0, 37]


# ----------------------------------------------------------------- the watchdog loop
def test_the_watchdog_stops_an_idle_machine(tmp_path):
    p = paths(tmp_path)
    Path(p["stage_root"]).mkdir(parents=True)
    clock = iter([0, 100, 200, 300])
    stopped = []
    code = run_watchdog(p, idle_minutes=1, interval=0, poll=lambda: [0],
                        stop=lambda reason, **kw: stopped.append(reason) or True,
                        clock=lambda: next(clock), sleep=lambda s: None, max_polls=4)
    assert code == 0 and len(stopped) == 1


def test_the_pause_file_keeps_an_idle_pod_alive(tmp_path):
    p = paths(tmp_path)
    Path(p["stage_root"]).mkdir(parents=True)
    (Path(p["stage_root"]) / "watchdog.pause").write_text("reading results")
    clock = iter(range(0, 10000, 100))
    stopped = []
    code = run_watchdog(p, idle_minutes=1, interval=0, poll=lambda: [0],
                        stop=lambda reason, **kw: stopped.append(reason) or True,
                        clock=lambda: next(clock), sleep=lambda s: None, max_polls=10)
    assert code == 1 and stopped == []


def test_a_failed_stop_restarts_the_idle_period(tmp_path):
    p = paths(tmp_path)
    Path(p["stage_root"]).mkdir(parents=True)
    clock = iter(range(0, 10000, 100))
    attempts = []
    code = run_watchdog(p, idle_minutes=1, interval=0, poll=lambda: [0],
                        stop=lambda reason, **kw: attempts.append(reason) or False,
                        clock=lambda: next(clock), sleep=lambda s: None, max_polls=6)
    assert code == 1
    assert len(attempts) >= 2, "it should keep trying rather than give up after one failure"
