"""Run PersistBench's CLI with a different judge profile.

PersistBench reads its judge profile from its own package (``persistbench/configs/judge*.yaml``,
``runtime.judge_config``) and only accepts an endpoint that serves exactly that model
(``runtime.check_judge_model``). This launcher swaps the profile for the duration of one
``persistbench`` command, then runs the unmodified CLI, so the substitute judge is the one checked,
called, and recorded in the run manifest and ``summary.json``.

    python -m vmem.metrics.launcher --judge-profile configs/judges/qwen3vl-8b-local.yaml \\
        evaluate --predictions ... --vlm-url http://127.0.0.1:8000/v1

Only self-hosted (OpenAI-compatible) profiles can be substituted; DashScope is PersistBench's own.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import yaml

REQUIRED_PROFILE_KEYS = ("profile", "model", "max_tokens")


def load_profile(path: str | Path) -> dict:
    """The ``profile`` mapping of a judge config (``configs/judges/<name>.yaml``)."""
    config = yaml.safe_load(Path(path).read_text())
    profile = (config or {}).get("profile")
    if not isinstance(profile, dict):
        raise ValueError(f"{path}: no 'profile' mapping (upstream judges need no launcher)")
    missing = [key for key in REQUIRED_PROFILE_KEYS if key not in profile]
    if missing:
        raise ValueError(f"{path}: judge profile lacks {missing}")
    if profile.get("provider") == "dashscope":
        raise ValueError(f"{path}: DashScope serves PersistBench's own judge only; use qwen27b-dashscope")
    return dict(profile)


@contextmanager
def substituted_judge(profile: dict) -> Iterator[None]:
    """Make ``persistbench.runtime.judge_config`` return ``profile`` (a copy per call)."""
    from persistbench import runtime

    original = runtime.judge_config

    def judge_config(args):
        provider = getattr(args, "vlm_provider", None)
        if provider == "dashscope":
            raise ValueError("a substituted judge is self-hosted; drop --vlm-provider dashscope")
        revision = getattr(args, "vlm_revision", None)
        if revision and revision != profile.get("revision"):
            raise ValueError(f"judge {profile['model']} is pinned to revision {profile.get('revision')}")
        return dict(profile)

    runtime.judge_config = judge_config
    try:
        yield
    finally:
        runtime.judge_config = original


def current_judge_config(args) -> dict:
    """The judge profile PersistBench would use right now (``runtime.judge_config``)."""
    from persistbench import runtime

    return runtime.judge_config(args)


def judge_environment(profile: dict, endpoint: str, key: str) -> dict:
    """The variables PersistBench's metric code reads to reach the judge."""
    from persistbench import runtime

    return runtime.judge_environment(profile, endpoint, key)


def _persistbench_main(argv: Sequence[str]) -> int:
    from persistbench.cli import main as persistbench_main

    return persistbench_main(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vmem.metrics.launcher", description=__doc__)
    parser.add_argument("--judge-profile", required=True, help="judge config with a 'profile' mapping")
    args, rest = parser.parse_known_args(argv)
    with substituted_judge(load_profile(args.judge_profile)):
        code = _persistbench_main(rest)
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
