"""Score finished clips with PersistBench's own three stages, with our paths filled in.

    stage      persistbench infer     (vmem.metrics.replay)  -> <metrics>/null/<run>/
    evaluate   persistbench evaluate  (SAM2 + DINOv3 + judge) -> <metrics>/persist_bench/<run>/
    aggregate  persistbench aggregate                         -> results.json, summary.json

Nothing here re-implements PersistBench logic; it builds argv and an environment. Every function
returns the argv, so ``--dry-run`` prints exactly what would run.

    python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --dry-run
    python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --judge qwen3vl-8b-local

**Where the directories live.** PersistBench's run directories need POSIX locks the RunPod volume
does not have, so they are built under ``paths.metrics_root`` on the pod disk. The per-case
``result.json`` files are small and must outlive the pod, so :func:`save_results` copies the results
directory to ``<persist_root>/metrics/<run>/`` when aggregation succeeds. The frames staged under
``null/`` are reproducible from the clips and are not copied.

**One run name per (experiment, condition, seed, source).** ``run_name`` is what appears in
PersistBench's manifests and in our results tables, so it has to carry everything that changes the
numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from vmem.config import load_config
from vmem.metrics.judges import DEFAULT_JUDGE, LAUNCHER, Judge, load_judge, write_record
from vmem.metrics.persistbench import case_uid, run_cli

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAY_MODEL = "vmem.metrics.replay:ReplayModel"
# PersistBench's metric backends read these from the environment (its configs/backends.yaml).
BACKEND_VARS = ("SAM2_CHECKPOINT", "DINOV3_REPO", "DINOV3_CHECKPOINT")


def run_name(experiment: str, condition: str, seed: int, source: str = "video.mp4") -> str:
    """The name PersistBench files this scoring under. ``source`` only shows when it is not the
    prediction itself, so a normal run keeps the obvious name."""
    name = f"{experiment}__{condition}__s{seed}"
    stem = Path(source).stem
    return name if stem == "video" else f"{name}__{stem}"


@dataclass(frozen=True)
class RunSpec:
    name: str
    metrics_root: Path
    dataset: Path | None = None
    db_path: Path | None = None
    num_splits: int = 1
    split_id: int = 0
    device: str = "cuda:0"

    @property
    def predictions_dir(self) -> Path:
        return self.metrics_root / "null" / self.name

    @property
    def results_dir(self) -> Path:
        return self.metrics_root / "persist_bench" / self.name

    def common_args(self) -> list[str]:
        args = ["--num-splits", str(self.num_splits), "--split-id", str(self.split_id),
                "--device", self.device]
        if self.dataset is not None:
            args += ["--dataset", str(self.dataset)]
        if self.db_path is not None:
            args += ["--db-path", str(self.db_path)]
        return args


# ----------------------------------------------------------------- argv builders
def stage_args(spec: RunSpec, model_config: Path, *, resume: bool = False, overwrite: bool = False) -> list[str]:
    """``persistbench infer`` with the replay model: builds the predictions directory from clips."""
    args = ["infer", "--model", REPLAY_MODEL, "--model-config", str(model_config),
            "--name", spec.name, "--output", str(spec.metrics_root), *spec.common_args()]
    if resume:
        args.append("--resume")
    if overwrite:
        args.append("--overwrite")
    return args


def evaluate_args(
    spec: RunSpec,
    *,
    judge: Judge | None = None,
    vlm_provider: str | None = None,
    vlm_url: str | None = None,
    vlm_concurrency: int | None = None,
    backend_config: Path | None = None,
    resume: bool = False,
    overwrite: bool = False,
) -> list[str]:
    args = ["evaluate", "--predictions", str(spec.predictions_dir), "--name", spec.name,
            "--output", str(spec.metrics_root), *spec.common_args()]
    if judge is not None and judge.substituted:
        if vlm_provider == "dashscope":
            raise ValueError(f"judge {judge.name} is self-hosted; --vlm-provider dashscope does not apply")
        args = ["--judge-profile", str(judge.path), *args]  # launcher options first, then upstream's
    elif judge is not None:
        if vlm_provider and vlm_provider != judge.upstream:
            raise ValueError(f"judge {judge.name} is --vlm-provider {judge.upstream}, not {vlm_provider}")
        vlm_provider = judge.upstream
    if vlm_provider:
        args += ["--vlm-provider", vlm_provider]
    if vlm_url:
        args += ["--vlm-url", vlm_url]
    if vlm_concurrency is not None:
        args += ["--vlm-concurrency", str(vlm_concurrency)]
    if backend_config is not None:
        args += ["--backend-config", str(backend_config)]
    if resume:
        args.append("--resume")
    if overwrite:
        args.append("--overwrite")
    return args


def aggregate_args(spec: RunSpec, *, allow_partial: bool = False) -> list[str]:
    args = ["aggregate", "--results", str(spec.results_dir)]
    if allow_partial:
        args.append("--allow-partial")
    return args


# ----------------------------------------------------------------- environment and paths
def metrics_paths(cfg: dict) -> dict:
    """The scoring paths of a config, with the defaults the base config documents."""
    paths = cfg["paths"]
    stage = Path(paths["stage_root"])
    return {
        "metrics_root": Path(paths.get("metrics_root") or stage / "persistbench"),
        "dataset": Path(paths["dataset_root"]) if paths.get("dataset_root") else None,
        "db_path": Path(paths["cases_db"]) if paths.get("cases_db") else None,
        "persist_root": Path(paths["persist_root"]),
    }


def metrics_env(cfg: dict, env: dict | None = None) -> dict:
    """The process environment plus the three variables PersistBench's backends expand."""
    paths = cfg["paths"]
    out = dict(os.environ if env is None else env)
    for var, key in zip(BACKEND_VARS, ("sam2_checkpoint", "dinov3_repo", "dinov3_checkpoint")):
        value = paths.get(key)
        if value:
            path = Path(value)
            out[var] = str(path if path.is_absolute() else REPO_ROOT / path)
    return out


def missing_metric_checkpoints(cfg: dict) -> list[str]:
    """What PersistBench's metric backends need and cannot find. Checked before a GPU is asked for."""
    env = metrics_env(cfg)
    problems = []
    sam2 = env.get("SAM2_CHECKPOINT")
    if not sam2 or not Path(sam2).is_file():
        problems.append(f"SAM2 checkpoint {sam2 or '(paths.sam2_checkpoint unset)'}")
    repo = env.get("DINOV3_REPO")
    if not repo or not (Path(repo) / "hubconf.py").is_file():
        problems.append(f"DINOv3 repository {repo or '(paths.dinov3_repo unset)'} "
                        "(git submodule update --init extern/dinov3)")
    checkpoint = env.get("DINOV3_CHECKPOINT")
    if not checkpoint or not Path(checkpoint).is_file():
        problems.append(f"DINOv3 checkpoint {checkpoint or '(paths.dinov3_checkpoint unset)'} (gated)")
    return problems


def write_replay_config(cfg: dict, experiment: str, condition: str, seed: int, source: str,
                        directory: Path, *, dry_run: bool = False) -> Path:
    """The ``--model-config`` the replay model is constructed from, kept next to the run.

    ``dry_run`` returns the path it would write without creating anything, because a plan has to be
    printable without touching a filesystem that may not even be mounted.
    """
    sampling = cfg["sampling"]
    config = {
        "outputs_root": str(Path(cfg["paths"]["persist_root"])),
        "experiment": experiment,
        "condition": condition,
        "seed": int(seed),
        "num_frames": int(sampling["num_frames"]),
        "height": int(sampling["height"]),
        "width": int(sampling["width"]),
        "source": source,
    }
    path = directory / f"{run_name(experiment, condition, seed, source)}.replay.json"
    if dry_run:
        return path
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def save_results(spec: RunSpec, persist_root: Path) -> Path:
    """Copy the (small) results directory to the volume, so it outlives the pod."""
    target = Path(persist_root) / "metrics" / spec.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(spec.results_dir, target)
    return target


# ----------------------------------------------------------------- the three stages
def score(
    cfg: dict,
    experiment: str,
    condition: str,
    seed: int,
    *,
    source: str = "video.mp4",
    judge: str | None = DEFAULT_JUDGE,
    stages: tuple[str, ...] = ("stage", "evaluate", "aggregate"),
    python: str | None = None,
    dry_run: bool = False,
    vlm_url: str | None = None,
    vlm_concurrency: int | None = None,
    device: str = "cuda:0",
    resume: bool = False,
) -> int:
    """Run the selected stages for one (experiment, condition, seed). Returns an exit code."""
    resolved = metrics_paths(cfg)
    spec = RunSpec(
        name=run_name(experiment, condition, seed, source),
        metrics_root=resolved["metrics_root"],
        dataset=resolved["dataset"],
        db_path=resolved["db_path"],
        device=device,
    )
    interpreter = python or cfg["paths"].get("eval_python") or sys.executable
    env = metrics_env(cfg)
    chosen = load_judge(judge) if judge else None

    if "stage" in stages:
        model_config = write_replay_config(cfg, experiment, condition, seed, source,
                                           spec.metrics_root / "configs", dry_run=dry_run)
        code = run_cli(interpreter, stage_args(spec, model_config, resume=resume), env=env, dry_run=dry_run)
        if code:
            return code

    if "evaluate" in stages:
        problems = missing_metric_checkpoints(cfg)
        if problems and not dry_run:
            print("REFUSING: PersistBench's metric backends cannot start:")
            for problem in problems:
                print(f"  - {problem}")
            return 2
        args = evaluate_args(spec, judge=chosen, vlm_url=vlm_url, vlm_concurrency=vlm_concurrency, resume=resume)
        module = LAUNCHER if chosen is not None and chosen.substituted else "persistbench"
        code = run_cli(interpreter, args, env=env, dry_run=dry_run, module=module)
        if code:
            return code
        if chosen is not None and not dry_run:
            write_record(spec.results_dir, chosen)

    if "aggregate" in stages:
        code = run_cli(interpreter, aggregate_args(spec), env=env, dry_run=dry_run)
        if code:
            return code
        if not dry_run:
            print(f"results -> {save_results(spec, resolved['persist_root'])}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the config the clips were generated with")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, as in vmem.experiments.run")
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: sampling.seed of the config")
    ap.add_argument("--source", default="video.mp4", help="which video of the clip folder to score")
    ap.add_argument("--judge", default=DEFAULT_JUDGE, help="configs/judges/<name>.yaml, or 'none'")
    ap.add_argument("--stages", default="stage,evaluate,aggregate")
    ap.add_argument("--vlm-url")
    ap.add_argument("--vlm-concurrency", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, touch nothing")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    seed = args.seed if args.seed is not None else int(cfg["sampling"]["seed"])
    return score(
        cfg, cfg["experiment"], args.condition, seed,
        source=args.source,
        judge=None if args.judge in ("none", "") else args.judge,
        stages=tuple(s.strip() for s in args.stages.split(",") if s.strip()),
        dry_run=args.dry_run, vlm_url=args.vlm_url, vlm_concurrency=args.vlm_concurrency,
        device=args.device, resume=args.resume,
    )


__all__ = [
    "BACKEND_VARS", "REPLAY_MODEL", "RunSpec", "aggregate_args", "case_uid", "evaluate_args",
    "metrics_env", "metrics_paths", "missing_metric_checkpoints", "run_name", "save_results",
    "score", "stage_args", "write_replay_config",
]

if __name__ == "__main__":
    sys.exit(main())
