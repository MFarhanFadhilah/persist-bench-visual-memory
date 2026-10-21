"""Idle watchdog: stop the machine after the GPU has done nothing for a while.

    python -m vmem.cloud.watchdog --config configs/base.yaml --idle-minutes 15 &

It polls ``nvidia-smi`` every ``interval`` seconds. When every GPU reports at most ``threshold`` %
utilisation, no queue holds a busy marker (:func:`vmem.cloud.autostop.queue_running`) and
``<stage>/watchdog.pause`` does not exist, for ``idle_minutes`` in a row, it calls
:func:`vmem.cloud.autostop.stop_machine`. If ``nvidia-smi`` cannot be read the GPU counts as busy:
the watchdog only ever stops a machine it can see is idle.

Touch the pause file to keep an idle pod alive while reading results. The budget this protects is
``runlog.HARD_CAP_USD``: a pod left running overnight is most of a week's cap.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from vmem.cloud.autostop import queue_running, stop_machine

PAUSE_FILE = "watchdog.pause"
QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]


def gpu_utilization(run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> list[int] | None:
    """Utilisation in % of every GPU, or None when nvidia-smi is missing or fails."""
    try:
        completed = run(QUERY, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        values = [int(line.strip()) for line in completed.stdout.splitlines() if line.strip()]
    except ValueError:
        return None
    return values or None


class IdleTimer:
    """Decides when "idle" has lasted long enough. Pure: time and readings are passed in."""

    def __init__(self, idle_seconds: float, threshold: int = 0):
        self.idle_seconds = idle_seconds
        self.threshold = threshold
        self.idle_since: float | None = None

    def update(self, now: float, utilization: list[int] | None, busy: bool) -> bool:
        """Record one reading; True once the GPU has been idle for ``idle_seconds``."""
        idle = utilization is not None and not busy and max(utilization) <= self.threshold
        if not idle:
            self.idle_since = None
            return False
        if self.idle_since is None:
            self.idle_since = now
        return now - self.idle_since >= self.idle_seconds

    def reset(self) -> None:
        self.idle_since = None


def run_watchdog(
    paths: Mapping[str, str],
    idle_minutes: float = 15,
    interval: float = 60,
    threshold: int = 0,
    *,
    poll: Callable[[], list[int] | None] = gpu_utilization,
    stop: Callable[..., bool] = stop_machine,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    max_polls: int | None = None,
) -> int:
    """Poll until the machine has been stopped (returns 0) or ``max_polls`` readings were taken
    (returns 1; used by tests). A failed stop is logged and the idle period starts over."""
    timer = IdleTimer(idle_minutes * 60, threshold)
    pause = Path(paths["stage_root"]) / PAUSE_FILE
    polls = 0
    print(f"watchdog: stop after {idle_minutes:g} min at <= {threshold}% GPU (pause: touch {pause})",
          flush=True)
    while max_polls is None or polls < max_polls:
        polls += 1
        busy = pause.exists() or queue_running(paths)
        if timer.update(clock(), poll(), busy):
            if stop(f"GPU idle for {idle_minutes:g} min", paths=paths):
                return 0
            timer.reset()
        sleep(interval)
    return 1


def main(argv=None) -> int:
    from vmem.config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--idle-minutes", type=float, default=15)
    ap.add_argument("--interval", type=float, default=60)
    ap.add_argument("--threshold", type=int, default=0, help="GPU %% counted as idle")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    return run_watchdog(cfg["paths"], args.idle_minutes, args.interval, args.threshold)


if __name__ == "__main__":
    sys.exit(main())
