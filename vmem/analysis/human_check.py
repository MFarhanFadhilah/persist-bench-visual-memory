"""Human check (playbook §6.4, H5): three of us label the same generated clips, blind, and we report
agreement between us and with the metric. Owner: Hans.

Guangzhao did not keep his ReCamMaster outputs, so (agreed with him, 22 Oct) the clips are our own
first ones: E0 (6 cases, seed 0) and E0-S (4 of them, seeds 1 and 2), 14 in all. The clip list comes
from the experiment configs through the run machinery (`expand_jobs`), so the sheet names exactly
the clips `vmem.experiments.run` writes, at the paths `vmem.experiments.clips.clip_dir` gives.

    python -m vmem.analysis.human_check sheets \\
        --config configs/e0_baseline.yaml configs/e0s_seed_noise.yaml --annotators hans jiwon shifeng
    python -m vmem.analysis.human_check score \\
        --metric E0:0:<results dir> --metric E0S:1:<results dir> --metric E0S:2:<results dir>

The sheets give ``video`` relative to ``paths.persist_root`` (where `run` writes clips) and
``reference`` relative to ``paths.data_root`` (the case media), so they work wherever the clips are
copied: download ``outputs/E0`` and ``outputs/E0S`` plus the cases' ``reference.mp4`` and open
them from there.

**What each annotator answers, per clip** (watch the generated video next to the reference video;
`hidden_frames` is the window PersistBench scores as invisible, in the clip's own 81 frames):

* ``present``: y if the tracked object (``object_name``; it is in view in the reference video) is
  visible in the generated video for at least half of the ``hidden_frames``. Half matches the 0.5
  threshold of a permanence verdict.
* ``identity``: only if present. y if it is recognisably the same object (category and instance;
  pose, lighting and small appearance changes are fine), n if it turned into something else.
* ``unsure`` (x or blank) and ``notes``.

The sheets are blind: no scores, no pools, and each annotator gets the clips in a different random
order. Do not discuss clips until all sheets are in.

**What `score` reports** (kappa always next to % agreement, `vmem.analysis.stats.cohen_kappa`):
for ``present``, ``identity`` and the human verdict (present and same identity), every annotator
pair, each annotator against the metric verdict (invisible object permanence >= 0.5), and the
majority (2 of 3) against the metric; overall and per subset. With n = 14 these are descriptive.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.analysis.stats import cohen_kappa
from vmem.config import load_config
from vmem.data.cases import load_cases
from vmem.experiments.clips import CLIP_VIDEO, clip_dir

OUT = Path("data/human_check")
SUCCESS = 0.5
QUESTIONS = ("present", "identity", "verdict")
SHEET_COLUMNS = ["clip_no", "clip_id", "subset", "uid", "object_name", "hidden_frames", "video", "reference",
                 "present", "identity", "unsure", "notes"]
REPO_ROOT = Path(__file__).resolve().parents[2]


def _relative(path: str | Path, root: str | Path) -> str:
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def clip_list(config_paths: list[Path], overrides: list[str] | None = None) -> pd.DataFrame:
    """One row per clip the configs generate: the same jobs `vmem.experiments.run` runs."""
    from vmem.experiments.run import expand_jobs

    rows = []
    for path in config_paths:
        cfg = load_config(path, overrides)
        paths, cases_cfg = cfg["paths"], cfg["cases"]
        cases = load_cases(REPO_ROOT / cases_cfg["table"], paths["data_root"],
                           uids=cases_cfg.get("uids"), splits=cases_cfg.get("splits"))
        for job in expand_jobs(cfg, cases):
            c = job.case
            rows.append({
                "experiment": job.experiment, "condition": job.condition, "seed": job.seed,
                "subset": c.subset, "uid": c.uid, "clip_id": job.run_id,
                "hidden_frames": c.hidden_frames or "",
                "video": _relative(clip_dir(paths["persist_root"], job.experiment, job.condition, c.uid,
                                            job.seed) / CLIP_VIDEO, paths["persist_root"]),
                "reference": _relative(Path(c.source_video).with_name("reference.mp4"), paths["data_root"])
                if c.source_video else "",
            })
    df = pd.DataFrame(rows)
    if df.clip_id.duplicated().any():
        raise ValueError("the same clip is listed twice (overlapping configs?)")
    return df


CAPTIONS = REPO_ROOT / "data/cases/captions.csv"


def object_names(captions: Path = CAPTIONS) -> dict:
    """object_name per (subset, uid) from the caption record (H2), when it exists."""
    if not Path(captions).is_file():
        return {}
    c = pd.read_csv(captions, dtype=str, keep_default_na=False)
    return {(s, u): n for s, u, n in zip(c.subset, c.uid, c.get("object_name", [""] * len(c)))}


def make_sheets(clips: pd.DataFrame, annotators: list[str], out: Path = OUT, seed: int = 5787,
                captions: Path = CAPTIONS) -> list[Path]:
    """clips.csv (the key, kept for scoring) and one shuffled, blind sheet per annotator."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    taken = [n for n in annotators if (out / f"labels_{n}.csv").exists()]
    if taken:
        raise SystemExit(f"labels already exist for {taken} in {out}; refusing to overwrite anyone's labels")
    names = object_names(captions)
    clips = clips.assign(object_name=[names.get((s, u), "") for s, u in zip(clips.subset, clips.uid)])
    clips[["clip_id", "experiment", "condition", "seed", "subset", "uid"]].to_csv(out / "clips.csv", index=False)
    written = []
    for i, name in enumerate(annotators):
        path = out / f"labels_{name}.csv"
        s = clips.sample(frac=1, random_state=seed + i).reset_index(drop=True)
        s["clip_no"] = range(1, len(s) + 1)
        for col in ("present", "identity", "unsure", "notes"):
            s[col] = ""
        s[SHEET_COLUMNS].to_csv(path, index=False)
        written.append(path)
    return written


def _yn(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().str[:1]


def read_labels(out: Path = OUT) -> dict[str, pd.DataFrame]:
    """Validated labels per annotator, indexed by clip_id, with a derived ``verdict`` column."""
    labels, problems = {}, []
    clips = pd.read_csv(out / "clips.csv", dtype=str)
    for f in sorted(out.glob("labels_*.csv")):
        name = f.stem.removeprefix("labels_")
        t = pd.read_csv(f, dtype=str, keep_default_na=False)
        t["present"], t["identity"] = _yn(t.present), _yn(t.identity)
        if set(t.clip_id) != set(clips.clip_id):
            problems.append(f"{f.name}: clip ids differ from clips.csv")
        for r in t.itertuples():
            if r.present not in ("y", "n"):
                problems.append(f"{f.name} clip {r.clip_no}: present must be y or n")
            elif r.present == "y" and r.identity not in ("y", "n"):
                problems.append(f"{f.name} clip {r.clip_no}: identity must be y or n when present = y")
        t.loc[t.present == "n", "identity"] = "n"   # nothing there, so not the same object either
        t["verdict"] = np.where((t.present == "y") & (t.identity == "y"), "y", "n")
        labels[name] = t.set_index("clip_id")
    if len(labels) < 2:
        problems.append(f"need at least 2 label files in {out}, found {len(labels)}")
    if problems:
        raise SystemExit("labels not accepted:\n  " + "\n  ".join(problems))
    return labels


def metric_verdicts(specs: list[str]) -> pd.DataFrame:
    """``EXPERIMENT:SEED:RESULTS_DIR`` -> one row per clip with the scorer's invisible permanence.
    Scores come from PersistBench's own result files (`vmem.metrics.results.load_case_results`)."""
    from vmem.metrics.results import load_case_results

    frames = []
    for spec in specs:
        experiment, seed, results = spec.split(":", 2)
        r = load_case_results(results)
        frames.append(r[["subset", "uid", "object_permanence_invisible"]].assign(experiment=experiment,
                                                                                 seed=int(seed)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def score(labels: dict[str, pd.DataFrame], clips: pd.DataFrame, metric: pd.DataFrame | None,
          out: Path = OUT) -> pd.DataFrame:
    clips = clips.copy()
    clips["seed"] = clips.seed.astype(int)
    per = clips[["clip_id", "experiment", "seed", "subset", "uid"]].copy()
    if metric is not None and not metric.empty:
        per = per.merge(metric, on=["experiment", "seed", "subset", "uid"], how="left")
        if per.object_permanence_invisible.isna().any():
            missing = per[per.object_permanence_invisible.isna()].clip_id.tolist()
            raise SystemExit(f"no score for {len(missing)} clips, e.g. {missing[:2]}")
        per["metric"] = np.where(per.object_permanence_invisible >= SUCCESS, "y", "n")
    names = sorted(labels)
    for n in names:
        for q in QUESTIONS:
            per[f"{q}_{n}"] = labels[n].loc[per.clip_id, q].to_numpy()
    for q in QUESTIONS:
        votes = (per[[f"{q}_{n}" for n in names]] == "y").sum(axis=1)
        per[f"{q}_majority"] = np.where(votes * 2 > len(names), "y", "n")
    rows = []
    for q in QUESTIONS:
        for sub in ("all", "static", "dynamic"):
            p = per if sub == "all" else per[per.subset == sub]
            if p.empty:
                continue
            pairs = [(f"{a} vs {b}", f"{q}_{a}", f"{q}_{b}") for a, b in combinations(names, 2)]
            if "metric" in per:
                pairs += [(f"{n} vs metric", f"{q}_{n}", "metric") for n in names]
                pairs.append(("majority vs metric", f"{q}_majority", "metric"))
            for label, x, y in pairs:
                k = cohen_kappa(p[x].tolist(), p[y].tolist())
                rows.append({"question": q, "subset": sub, "comparison": label, "n": k["n"],
                             "agreement": round(k["agreement"], 3), "kappa": round(k["kappa"], 3)})
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "agreement.csv", index=False)
    per.to_csv(out / "per_clip.csv", index=False)
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Human check: blind labelling sheets and agreement")
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sheets")
    s.add_argument("--config", nargs="+", required=True, type=Path)
    s.add_argument("--annotators", nargs="+", required=True)
    s.add_argument("--set", nargs="*", default=[], help="dotted config overrides, as in vmem.experiments.run")
    s.add_argument("--out", type=Path, default=OUT)
    c = sp.add_parser("score")
    c.add_argument("--metric", action="append", default=[],
                   help="EXPERIMENT:SEED:RESULTS_DIR (repeat); without it only annotator pairs are reported")
    c.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "sheets":
        clips = clip_list(a.config, a.set)
        for p in make_sheets(clips, a.annotators, a.out):
            print("wrote", p)
        print(f"{len(clips)} clips: {clips.groupby('experiment').size().to_dict()}")
        return 0
    labels = read_labels(a.out)
    table = score(labels, pd.read_csv(a.out / "clips.csv", dtype=str),
                  metric_verdicts(a.metric) if a.metric else None, a.out)
    print(table.to_string(index=False))
    n = int(table.n.max()) if not table.empty else 0
    print(f"\nn = {n} clips: descriptive only; report kappa with % agreement and the per-clip table.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
