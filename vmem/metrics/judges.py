"""Which VLM judges object permanence, and which scorer tier that makes a run.

Tiers follow the playbook, and ``vmem/metrics/schema.py`` records the tier on every row:

* **Tier A, local development scorer**: a substitute 7-8B VLM judge that fits on one GPU next to
  SAM2 + DINOv3 (+ DINOv2): ``profile: {...}`` in the judge file, run through
  :mod:`vmem.metrics.launcher` and recorded under its own name. Used for every development
  experiment (E0-E3).
* **Tier B, Guangzhao's scorer**: PersistBench's own pinned Qwen3.8-27B judge,
  ``upstream: self-hosted | dashscope`` (its ``--vlm-provider``). Final test only (E4); the only
  tier comparable with the paper.

A judge is a file in ``configs/judges/<name>.yaml``. Picking one writes ``vmem_judge.json`` into
the results directory, and :mod:`vmem.metrics.results` adds ``judge`` and ``scorer_tier`` columns
from it, so tier A and tier B numbers cannot be mixed silently.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
JUDGES_DIR = REPO_ROOT / "configs" / "judges"
JUDGE_RECORD = "vmem_judge.json"
UPSTREAM_PROVIDERS = ("self-hosted", "dashscope")
TIERS = ("A", "B")
DEFAULT_JUDGE = "qwen3vl-8b-local"  # tier A: development runs; tier B must be asked for
LAUNCHER = "vmem.metrics.launcher"


@dataclass(frozen=True)
class Judge:
    name: str
    tier: str
    path: Path
    upstream: str | None = None
    profile: dict | None = None

    @property
    def substituted(self) -> bool:
        """True when PersistBench's own judge profile has to be swapped for this one."""
        return self.profile is not None

    def record(self) -> dict:
        model = self.profile["model"] if self.profile else "Qwen/Qwen3.8-27B"
        return {
            "judge": self.name,
            "scorer_tier": self.tier,
            "model": model,
            "upstream": self.upstream,
            "profile": self.profile,
            "config": str(self.path),
        }


def available_judges() -> list[str]:
    return sorted(path.stem for path in JUDGES_DIR.glob("*.yaml"))


def load_judge(name: str) -> Judge:
    """A judge by name (``configs/judges/<name>.yaml``) or by path to such a file."""
    path = Path(name).expanduser()
    if not path.is_file():
        path = JUDGES_DIR / f"{name}.yaml"
    if not path.is_file():
        raise KeyError(f"unknown judge {name!r}; available: {available_judges()}")
    raw = yaml.safe_load(path.read_text()) or {}
    tier, upstream, profile = raw.get("tier"), raw.get("upstream"), raw.get("profile")
    if tier not in TIERS:
        raise ValueError(f"{path}: tier must be one of {TIERS}, got {tier!r}")
    if (upstream is None) == (profile is None):
        raise ValueError(f"{path}: give exactly one of 'upstream' or 'profile'")
    if upstream is not None and upstream not in UPSTREAM_PROVIDERS:
        raise ValueError(f"{path}: upstream must be one of {UPSTREAM_PROVIDERS}, got {upstream!r}")
    if profile is not None and tier != "A":
        raise ValueError(f"{path}: a substitute judge is tier A (tier B = Guangzhao's 27B judge only)")
    if upstream is not None and tier != "B":
        raise ValueError(f"{path}: PersistBench's own judge is tier B (tier A = local development scorer)")
    return Judge(name=path.stem, tier=tier, path=path, upstream=upstream, profile=profile)


def write_record(results_dir: str | Path, judge: Judge) -> Path:
    path = Path(results_dir) / JUDGE_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(judge.record(), indent=2) + "\n")
    return path


def read_record(results_dir: str | Path) -> dict | None:
    path = Path(results_dir) / JUDGE_RECORD
    return json.loads(path.read_text()) if path.is_file() else None
