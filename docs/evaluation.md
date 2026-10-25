# Evaluation: PersistBench's own metrics on our clips

*Owner: Jiwon.* The measurement is not ours. PersistBench defines the three metrics, the
visible/invisible split and the judge protocol, and it ships the code that applies them. We call
that code; we never re-implement it (`AGENTS.md` rule 1). `vmem/metrics/persistbench.py` is the only
module allowed to import it.

## The three metrics

PersistBench scores an object that leaves the input view on **object permanence**, **motion
continuity** and **appearance preservation**, each on the *visible* and the *invisible* frames
separately — six numbers per case. A frame is visible when the official `view_0_visibility` is
above 0.7 and invisible when it is below 0.3; frames in between are the camera's turn-away and
belong to neither group. Those two thresholds live in two places that must stay in step:
`vmem/metrics/persistbench.py` (for scoring) and `vmem/data/visibility.py` (for the rebuild).

The invisible-segment numbers are the memory measurement. The visible ones are the within-case
control: an ablation that damages both has damaged rendering, not memory
(`docs/ablation_plan.md` section 8).

## How our clips reach the scorer

`vmem.experiments.run` is the only thing that drives ReCamMaster. It writes one clip per job:

```
<persist_root>/outputs/<experiment>/<condition>/<uid>_s<seed>/
    video.mp4  logs.npz  meta.json  [tweedie_sNN.mp4]
```

PersistBench, on the other hand, wants a predictions directory with `input/`, `prediction/` and the
two camera files per case, and it takes the reference frames, the masks and the visibility from its
own dataset (`engine._link_existing_results`). Rather than build that layout by hand — which would
mean re-implementing upstream's frame sampling and centre crop — we let PersistBench build it:

1. **stage** — `persistbench infer` with `vmem.metrics.replay:ReplayModel`. That "model" generates
   nothing; it returns the frames of a clip that is already on disk. Upstream's own staging code
   writes the directory, so it is exactly the shape upstream expects, and no GPU or weights are
   involved.
2. **evaluate** — `persistbench evaluate`, which runs SAM2 tracking, DINOv3 features and the VLM
   judge, and writes `<case_uid>/result.json` per case.
3. **aggregate** — `persistbench aggregate`, which writes `results.json` and `summary.json`.

`vmem.metrics.pipeline` builds the argv for all three and runs them:

```bash
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --dry-run
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition ablate_b07 --judge qwen3vl-8b-local
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --source tweedie_s10.mp4
```

`--source` is how a per-step Tweedie estimate gets scored as if it were a prediction: the same three
stages over `tweedie_s10.mp4` instead of `video.mp4`, filed under a run name that says so.

### Where the directories live, and what that costs

PersistBench's run directories need POSIX locks the RunPod volume does not have, so they are built
under `paths.metrics_root` on the **pod disk**, and the staged frames are about 71 MiB per clip. The
per-case `result.json` files are small and must outlive the pod, so the aggregate stage copies the
results directory to `<persist_root>/metrics/<run>/`. `vmem.cloud.autostop` refuses to stop a
machine that still holds a scored run with no copy on the volume.

`vmem.experiments.run --plan-scoring` adds the staging frames to the disk pre-flight, so a 30-block
sweep is checked against the container disk *before* the first clip is generated.

### Case identity

The metadata release identifies a case by (subset, id), and PersistBench joins them into
`uid = "<subset>__<id>"`, because five ids appear in both subsets. Our case tables keep the two
apart. `vmem.metrics.persistbench.case_uid` is the one place that converts, and every results table
carries `subset` and `uid` split back out, so it joins straight to `data/cases/*.csv`.

Our clip folders are named by uid alone, which would collide for a case present in both subsets.
`ReplayModel` reads the folder's `meta.json` and refuses when the subset does not match, so that
collision is a loud error rather than a wrong score.

## Scorer tiers

The judge is the expensive and the most substitutable part of the stack, so a run always records
which one scored it. A judge is a file in `configs/judges/`.

| tier | judge | when |
|---|---|---|
| **A** | a substitute 7-8B VLM (`qwen3vl-8b-local`) that fits on one GPU next to SAM2 + DINOv3 | every development experiment (E0-E3) |
| **B** | PersistBench's own pinned Qwen3.8-27B (`qwen27b-selfhosted`, `qwen27b-dashscope`) | the final test (E4) only |

Tier B is the only tier comparable with the paper. **Tier A and tier B numbers must never be
compared or averaged together**, which is why picking a judge writes `vmem_judge.json` into the
results directory and every table from `vmem.metrics.results` carries a `scorer_tier` column.

A tier A judge is not something PersistBench supports: it checks that the endpoint serves exactly
the model in its own profile. `vmem.metrics.launcher` swaps that profile for the duration of one
command and then runs the unmodified CLI, so the substitute is the judge that is checked, called and
recorded in upstream's own manifests and `summary.json` — not a 27B label over an 8B run.

## Reading the results

```python
from vmem.data.cases import load_cases
from vmem.metrics.results import compare_runs, load_per_frame, load_run

scores = load_run("<persist_root>/metrics/E1b__baseline__s0")          # one row per case
deltas = compare_runs(base_dir, ablated_dir)                            # + delta_<metric> columns
frames = load_per_frame(ablated_dir)                                    # one row per (case, frame)
```

`load_per_frame` adds `frames_since_exit`, so "how fast does the object decay after it leaves view"
is a group-by rather than a new script. Score validation is PersistBench's own `extract_scores`, so a
table here can never disagree with the official summary; a malformed `result.json` raises with the
offending file named.

`vmem.analysis.stats` has the exact tests (sign test, McNemar, binomial, Cohen's kappa) the playbook
asks for at n = 6-12. At that size this is a screen: report counts and exact tests, say "suggests",
never "significant".

## What is set up but not yet run

The stage/evaluate/aggregate argv is unit-tested, and the replay model and the results readers are
tested on synthetic files. The stack itself has **not** been executed. It needs:

- a reconstructed PersistBench dataset at `paths.dataset_root`. `python -m vmem.data.scoring_dataset`
  builds it on a laptop for our 34 Dev and Test cases, with its own `data.db` holding only those rows,
  so `paths.cases_db` can stay null. Upload it to the volume and register it on the pod once per
  session (`persistbench dataset register <dataset_root>`, in the eval env).
  **TODO: verify** that PersistBench can read `data.db` from the volume, which has no POSIX locks. If
  it can't, copy `data.db` to the pod disk and set `paths.cases_db` to that copy; the frames can stay
  on the volume;
- the SAM2 and DINOv3 checkpoints at `paths.sam2_checkpoint` / `paths.dinov3_checkpoint` and the
  `extern/dinov3` submodule — `vmem.metrics.pipeline` refuses the evaluate stage and names whichever
  is missing, before a GPU is asked for;
- a judge endpoint for the tier A profile. **TODO: verify** on the 4090 that an 8B judge fits next to
  SAM2 + DINOv3 + DINOv2, and measure the per-case evaluation cost on the first scored run.
