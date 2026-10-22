"""Stop the machine when a queue ends, so a finished (or crashed) queue never bills an idle GPU.

The stop itself is provider configuration, not code: ``VMEM_STOP_COMMAND`` in the pod's environment
(RunPod: ``runpodctl stop pod $RUNPOD_POD_ID``). ``$VAR`` references are filled from the environment
when the command runs; if one is missing the machine is **not** stopped, because stopping "some pod"
is never the right fallback. A machine with no such variable never stops itself.

Before stopping, anything that lives only on the pod disk is checked:
:func:`unsaved_results` looks for PersistBench results directories under ``paths.metrics_root``
(container disk, because its run directories need POSIX locks the volume does not have) that have no
copy under ``<persist_root>/metrics/``. If one is found the machine is left running: losing a scored
run costs more than idling. Clips themselves are never at risk, because ``vmem.experiments.run``
copies each one to the volume as soon as it is written.

A queue marks itself busy while it runs (:func:`stop_when_done` writes ``<stage>/vmem-busy/<pid>``)
so the idle watchdog (:mod:`vmem.cloud.watchdog`) never stops a machine in the middle of a queue's
CPU-only phases: loading the model, writing videos, waiting for a hosted judge. A shell script that
drives several steps holds the same kind of marker for its own pid (:func:`hold`), and the watchdog
then stops the machine once the script is gone, however it went.

From a shell (``scripts/first_ablation.sh`` does both):

    python -m vmem.cloud.autostop check                   # exit 1 unless this machine can stop itself
    python -m vmem.cloud.autostop hold --config C --pid $$ --label "my script"
"""
from __future__ import annotations

import os
import shlex
import shutil
import string
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

STOP_COMMAND_VAR = "VMEM_STOP_COMMAND"
BUSY_DIR = "vmem-busy"


def stop_command(env: Mapping[str, str]) -> list[str] | None:
    """The configured stop command as argv with ``$VAR`` filled in; None when none is configured.

    Raises ValueError when the command names a variable that is not set (e.g. ``RUNPOD_POD_ID`` off
    a pod).
    """
    raw = (env.get(STOP_COMMAND_VAR) or "").strip()
    if not raw:
        return None
    filled = string.Template(raw).safe_substitute(env)
    if "$" in filled:
        raise ValueError(f"{STOP_COMMAND_VAR}={raw!r} references an unset variable: {filled!r}")
    return shlex.split(filled)


def metrics_root(paths: Mapping[str, str]) -> Path:
    return Path(paths.get("metrics_root") or Path(paths["stage_root"]) / "persistbench")


def unsaved_results(paths: Mapping[str, str]) -> list[str]:
    """Names of scored runs that exist only on the pod disk.

    A results directory counts as saved once ``<persist_root>/metrics/<run>/results.json`` exists
    (:func:`vmem.metrics.pipeline.save_results` writes it by copying the whole directory).
    """
    local = metrics_root(paths) / "persist_bench"
    if not local.is_dir():
        return []
    saved_root = Path(paths["persist_root"]) / "metrics"
    unsaved = []
    for entry in sorted(local.iterdir()):
        if not entry.is_dir() or not (entry / "results.json").is_file():
            continue  # not aggregated yet: nothing final to lose
        if not (saved_root / entry.name / "results.json").is_file():
            unsaved.append(entry.name)
    return unsaved


def stop_machine(
    reason: str,
    *,
    paths: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Check nothing would be lost, then run the provider's stop command.

    Returns True if the command ran and exited 0. Never raises: it is called from ``finally`` blocks
    and from the watchdog.
    """
    env = dict(os.environ) if env is None else env
    try:
        argv = stop_command(env)
    except ValueError as exc:
        print(f"auto-stop ({reason}): not stopping: {exc}")
        return False
    if argv is None:
        print(f"auto-stop ({reason}): no {STOP_COMMAND_VAR} set; not stopping")
        return False
    if paths is not None:
        pending = unsaved_results(paths)
        if pending:
            print(f"auto-stop ({reason}): not stopping, these scored runs are only on the pod disk: "
                  f"{', '.join(pending)}. Re-run the aggregate stage so they are copied to the volume.")
            return False
    print(f"auto-stop ({reason}): {shlex.join(argv)}", flush=True)
    try:
        completed = run(argv, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"auto-stop: stop command failed: {type(exc).__name__}: {exc}")
        return False
    if completed.returncode != 0:
        print(f"auto-stop: stop command exited {completed.returncode}: {(completed.stderr or '').strip()}")
        return False
    return True


def check(env: Mapping[str, str]) -> str | None:
    """Why this machine could not stop itself, or None when it can.

    Run before a long queue, so a missing variable or a missing ``runpodctl`` refuses at the start
    instead of being discovered, as an idle GPU, at the end.
    """
    try:
        argv = stop_command(env)
    except ValueError as exc:
        return str(exc)
    if argv is None:
        return (f"no {STOP_COMMAND_VAR} set. Set it in the pod's Environment Variables, e.g. "
                f"{STOP_COMMAND_VAR}=runpodctl stop pod $RUNPOD_POD_ID")
    if shutil.which(argv[0], path=env.get("PATH")) is None:
        return f"{STOP_COMMAND_VAR} runs {argv[0]!r}, which is not on PATH"
    return None


# ----------------------------------------------------------------- busy markers
def busy_dir(paths: Mapping[str, str]) -> Path:
    return Path(paths["stage_root"]) / BUSY_DIR


def hold(paths: Mapping[str, str], pid: int, label: str) -> Path:
    """Mark the machine busy for as long as process ``pid`` is alive.

    Nothing has to remove the marker: :func:`queue_running` drops it once the process is gone.
    """
    marker = busy_dir(paths) / str(pid)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(label)
    return marker


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    return True


def queue_running(paths: Mapping[str, str]) -> bool:
    """True while any live process holds a busy marker; markers of dead processes are removed."""
    directory = busy_dir(paths)
    if not directory.is_dir():
        return False
    running = False
    for marker in directory.iterdir():
        if marker.name.isdigit() and _alive(int(marker.name)):
            running = True
        else:
            marker.unlink(missing_ok=True)
    return running


@contextmanager
def stop_when_done(label: str, paths: Mapping[str, str], *, enabled: bool) -> Iterator[dict]:
    """Mark the machine busy for the block; afterwards, if ``enabled``, stop it.

    Yields a dict whose ``status`` the caller may set (e.g. "2 of 5 failed"); an exception sets it to
    "failed". Ctrl-C does not stop the machine: someone is at the keyboard.
    """
    marker = hold(paths, os.getpid(), label)
    state = {"status": "finished"}
    try:
        yield state
    except KeyboardInterrupt:
        state["status"] = None
        raise
    except BaseException:
        state["status"] = "failed"
        raise
    finally:
        marker.unlink(missing_ok=True)
        if enabled and state["status"]:
            stop_machine(f"{label} {state['status']}", paths=paths)


def main(argv=None) -> int:
    import argparse

    from vmem.config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="exit 1 unless VMEM_STOP_COMMAND can stop this machine")
    hold_ap = sub.add_parser("hold", help="mark the machine busy while process --pid is alive")
    hold_ap.add_argument("--config", default="configs/base.yaml")
    hold_ap.add_argument("--pid", type=int, required=True)
    hold_ap.add_argument("--label", default="script")
    args = ap.parse_args(argv)

    if args.command == "check":
        problem = check(os.environ)
        if problem:
            print(f"auto-stop: this machine cannot stop itself: {problem}")
            return 1
        print(f"auto-stop: will run {shlex.join(stop_command(os.environ))}")
        return 0
    marker = hold(load_config(args.config)["paths"], args.pid, args.label)
    print(f"auto-stop: busy while pid {args.pid} runs ({marker})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
