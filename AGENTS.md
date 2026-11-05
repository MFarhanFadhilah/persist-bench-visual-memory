# Working in this repository (humans and coding agents)

Coding agents load this file automatically (Claude Code via `CLAUDE.md`, Codex/Cursor/others via
`AGENTS.md`). Humans: read it once, then `README.md`. The rules below are also enforced
mechanically by `make lint test` and CI, so nobody has to remember them.

## The project in one paragraph

We study where ReCamMaster keeps, and loses, objects that leave the input view, measured on
PersistBench — Guangzhao He et al., *Can 4D Foundation Models Remember?* Plan of record:
*Research Requirements & Execution Playbook v3.1*. Cases come from Guangzhao's archive, are selected
once (seed 5787) into committed tables under `data/cases/`, and are generated through one
entry point, `vmem.experiments.run`. The research is in the ablations — which DiT block's
self-attention carries the memory (`docs/ablation_plan.md`) — and the measurement is PersistBench's
own three metrics, run through its own CLI (`vmem/metrics/`). Team: Hans (data & splits) ·
Jiwon (ablation & evaluation) · Shifeng (attention) · contact: Guangzhao He. Cornell CS5787.

## Repository map

| Path | What lives there | Owner of the rules |
|---|---|---|
| `extern/` | Pinned upstream code as git submodules: `PersistBench`, `ReCamMaster`, `sam2`, `dinov3`. **Read-only.** | `extern/README.md` |
| `vmem/data/` | Cases, splits, case media from the archive, official visibility, pixel ↔ token arithmetic. **The authoritative data layer.** | `data/cases/README.md` |
| `vmem/models/` | `recammaster.py` (load + generate), `hooks.py` (ablation, attention logging, Tweedie), `ablation.py` (the mode ladder), `seams.py` (where we attach), `tiny_recammaster.py` (CPU stand-in). | `docs/ablation_plan.md` |
| `vmem/experiments/` | `run.py` — the single entry point for GPU runs; `sweep.py` — ablation sweeps as conditions, and the disk pre-flight. | `README.md` |
| `vmem/metrics/` | PersistBench's own scoring: the one import door, the replay model, the three stages, judges and tiers, results as tables. | `docs/evaluation.md` |
| `vmem/analysis/` | `stats.py` (exact tests, kappa), `run_diff.py` (PSNR/SSIM between conditions), `ablation.py` (block ranking), `frames.py`. | — |
| `vmem/cloud/` | Stopping a rented machine that has nothing left to do. | — |
| `configs/` | Declarative settings: one YAML per experiment (all inherit `base.yaml`), plus `judges/`. No code. | — |
| `prereg/` | One pre-registration per experiment, committed **before** its first run. | `prereg/TEMPLATE.md` |
| `data/cases/` | Committed case tables. Datasets, media and weights are never here. | `data/cases/README.md` |
| `scripts/` | Machine setup, session bookkeeping, the synthetic rehearsal case. | `README.md` |
| `experiments/` | One folder per experiment or analysis, per person, by date: the log, the scripts behind the numbers, small figures. Outputs stay under `paths.persist_root` / `$E3M_RESULTS`. | `experiments/README.md` |
| `notebooks/` | Colab notebooks: prepare a machine and call `vmem.experiments.run`; no logic of their own. | `README.md` |
| `tests/` | pytest; no GPU, no network, no real data. | — |

## Rules

1. **Extern first.** Before writing a function, look for it in `extern/` and in installed packages.
   PersistBench already loads the dataset, applies the three metrics, samples frames and serialises
   model outputs; ReCamMaster already loads the pipeline. If it exists, call it. If it almost
   exists, wrap it. Re-implementing upstream logic is a bug.
2. **One door to extern.** Only `vmem/metrics/persistbench.py` may import `persistbench`, and only
   `vmem/models/` may import `diffsynth` (`tests/test_import_boundaries.py` fails otherwise). Add a
   re-export there instead of importing upstream elsewhere.
3. **Never edit `extern/` in place.** Bump the pin in its own commit, wrap it in `vmem/`, or keep a
   patch in `extern/patches/`. Every directory in `extern/` must be a submodule
   (`tests/test_extern_pins.py`): no copied upstream code.
4. **Never edit model files to run an experiment.** Ablation and logging are config switches under
   `hooks:`; `vmem/models/seams.py` is the only place that names a module inside ReCamMaster, and
   every patch is reversible, because one pipeline object serves every clip of a run.
5. **One data layer.** Cases, splits, visibility and case media come from `vmem/data/` and the
   committed tables under `data/cases/`. Do not add a second way to decide which cases are run or
   when an object is out of view.
6. **One entry point for generation.** Every clip comes from `vmem.experiments.run`, from a config
   that inherits `base.yaml`. New behaviour is added through the existing extension points — a
   condition, a `sweep:` type, a `hooks:` mode, a `model.loader`, a judge file — not by adding flags
   to unrelated code. If a change needs a new extension point, add the point.
7. **No hard-coded paths.** Every path comes from a config's `paths:` block, so the same code runs
   on a pod, on another provider and on a laptop.
8. **Nothing heavy in git.** Models, videos, datasets, outputs and bulk logs live under
   `paths.persist_root` (`.gitignore` blocks the common cases). Secrets only in the environment.
   Case tables and merged logs under `data/` and `logs/` are the exception and are committed.
9. **Tests with the change.** Pure logic (configs, sweep expansion, token arithmetic, argv building,
   results parsing) is unit-tested on synthetic data; the model is stubbed by
   `vmem.models.tiny_recammaster`, which drives the real hook and ablation code on a CPU. Run
   `make lint test` before opening a PR.
10. **Results are reproducible or they are not results.** Every clip records seed, case, condition,
    config hash, repo commit and the ReCamMaster commit (`meta.json`, the manifest). Compare like
    with like: only the ablation changes. Report a number only with the run name, the config and the
    baseline it is compared to — and with the scorer tier, because tier A and tier B are not
    comparable.
11. **Say what was not verified.** No GPU in the agent's environment means the generation path and
    the setup scripts are reviewed, not executed. Write `TODO: verify` instead of guessing how
    ReCamMaster behaves, and say so in the PR.
12. **No reference leakage.** An ablation may use anything from the INPUT view (frames, input
    cameras, input-view visibility, `hidden_frames`) but never reference-view pixels or masks.
    Attention *logging* only observes, so its query set may use the reference mask; an ablation's
    token set may not. Using reference information to change what is generated is leakage, and
    reviews should reject it.
13. **Pre-register before running.** An experiment gets its `prereg/<name>.md` — hypothesis, cases,
    primary outcome, decision rule — committed before its first clip. Changes afterwards go in that
    file's *Amendments* section, not silently into the config.

## Workflow

- Branch per task, named by area (`data/…`, `model/…`, `eval/…`, `docs/…`, `chore/…`); small PRs
  into `main`. CI (`ruff`, `pytest`) must pass.
- Commit messages: imperative one-liner, then *why* if non-obvious.
- Every pod session ends with `scripts/end_session.sh` and **stopping the pod**.
- Agents additionally: do not commit, push, download datasets/models or launch GPU jobs unless
  asked; never write credentials into files; when a rule conflicts with a request, say so instead of
  silently deviating.

## Commands

```bash
make setup                 # local dev env (no GPU): vmem + PersistBench + lint/test tools
make lint test             # what CI runs
make rehearse              # the whole sweep on this machine with the weightless stand-in

bash scripts/first_ablation.sh                      # on a pod: plan the whole sweep, no GPU work
bash scripts/first_ablation.sh --go --auto-stop     # generate + rank + stop the pod (resumable)

python -m vmem.experiments.run --config configs/smoke.yaml --dry-run        # plan + cost, no GPU
python -m vmem.experiments.run --config configs/e1_blocks.yaml --yes        # the per-block sweep
python -m vmem.experiments.run --config configs/e1_blocks.yaml --dry-run --plan-scoring   # + disk

python -m vmem.analysis.ablation --config configs/e1_blocks.yaml           # rank the blocks
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --dry-run
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition ablate_b07 \
    --judge qwen3vl-8b-local                                               # score it (tier A)
python -m vmem.cloud.watchdog --idle-minutes 15 &                          # stop an idle pod

bash scripts/end_session.sh --hours <billed hours> --what "<what ran>"
```

## Read next

`README.md` (where things live, how a run works) · `docs/ablation_plan.md` (the research question
and the mode ladder) · `docs/evaluation.md` (PersistBench's metrics, tiers, how our clips reach
them) · `data/cases/README.md` (how the cases were chosen) · `extern/README.md` (the pins).
