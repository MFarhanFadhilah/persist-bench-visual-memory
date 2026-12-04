# Reproducibility

What this branch was built from, what a run records, which seeds were used, and what can only run at its
source commit. The open items are in [`TODO.md`](../TODO.md).

## Sources

Every file on this branch was copied from one of these commits with `git checkout <sha> -- <path>` (never from a
local branch). [`path_map.md`](path_map.md) maps each file's source path to its path here.

| Ref | Commit | Owner | What came from it |
|---|---|---|---|
| `origin/main` | `492d68f` | shared | branch base; `prereg/E0C.md`; `data/cases/`; `extern/` pins |
| `origin/model/e3m-attention-maps` | `b9c46bb` | Jiwon | library (`vmem/`, `tests/`, `pyproject.toml`, `configs/`, `scripts/`); E3M, E3R, E3K, E3S, E3B, E3O, E3I 9b, E3P (amendment 2), E3W; report-figure scripts; `docs/e3m_notes.md` |
| `origin/model/e3p-h2-h3` | `9320664` | Jiwon + Shifeng | E3P amendment 3 (`prereg/E3P.md` merge, [T46](../TODO.md)), Shifeng's E3P scripts |
| `origin/hans_e2` | `6d4fb77` | Hans | everything under `notebooks/hans_e1/` at that commit, `prereg/hans_e1_PREREG.md` |
| `origin/docs/object-direction` | `441e3bd` | Shifeng | object direction |
| `origin/docs/circuits-demo-e3m` | `c1412c4` | Shifeng | head circuits |
| `origin/model/e3d-direction-steer` | `cd5e640` | Shifeng | E3U (prereg, configs, `vmem.patch`, `tests.patch`) |

Why `b9c46bb` is the library: `origin/main` is its ancestor, and `origin/model/e3p-h2-h3` has no `vmem/` commits of
its own, so `b9c46bb`'s `vmem/` contains every other branch's `vmem/` except E3U's and the object direction's. Those two
are kept as patches (see [below](#runs-only-at-its-source-commit)).

Files whose content changed in the copy are listed in [`redactions.md`](redactions.md) (scores redacted) and
[`path_map.md`](path_map.md) ("path fixes since").

## Pinned upstream code

| Submodule | Commit |
|---|---|
| `extern/ReCamMaster` | `fcf98bc` |
| `extern/PersistBench` | `c888e25` |
| `extern/sam2` | `2b90b9f` |
| `extern/dinov3` | `91ffb68` |

The model is ReCamMaster's public release on Wan2.1-1.3B. [`setup.md`](setup.md) says how to fetch the weights.

## What every clip records

`vmem.experiments.run` writes `meta.json` next to each clip, with its seed, case, condition, configuration hash,
repository commit and ReCamMaster commit, and a manifest record under `logs/manifest/`. Sampling defaults are in
[`configs/base.yaml`](../configs/base.yaml): 50 steps, CFG 5.0, 832×480, 81 frames, seed 0. Each config's
`seeds:` list overrides the seed. The configs each experiment ran are named in its folder's README.

## Seeds and fixed choices

- **Case selection:** seed 5787 ([`data/cases/README.md`](../data/cases/README.md), `vmem/data/splits.py`). The
  committed case tables are its output.
- **Generation:** the seeds of each run are in its config (`seeds:`) and in each clip's `meta.json`.
- **Bootstraps** in Hans's analyses: 2000 resamples, seed 0 (as written in each result file's header).
- **Across sessions:** generations are not bit-exact across environments. The report's §8.1 gives 26.8 dB PSNR between
  sessions at the same seed, so conditions are compared only within one session.

  The 26.8 dB is E2's determinism check (16 Nov): the kept clip at ×1.0, seed 0, regenerated in the E2 Colab session
  against the old E3M baseline's `tweedie_s10.mp4` gave 26.76 dB, worst frames 69–77; the likely cause is the Colab
  environment (Python 3.13). Recorded in [`prereg/hans_e1_PREREG.md`](../prereg/hans_e1_PREREG.md#exploratory-not-pre-registered-observations-from-the-e2-checks), line 441.

- **Judges:** tier A is a local 8B judge (development), tier B is the benchmark's 27B judge. Tier A and tier B scores are
  never compared ([`evaluation.md`](evaluation.md)).

## Clips and analysis outputs

The clips behind the reported numbers are not in git (media). Jiwon's and Shifeng's runs on the `vmem-e3m` VM are in
`gs://persistbench-e3m-outputs/vmem-e3m/outputs/<experiment>/<condition>/<uid>_s<seed>/`. Hans's runs are on the team
Drive and on RunPod volumes.

> **TODO T26 (all):** a permanent home for the clips behind reported numbers; then replace the `gs://` paths here and in the folder READMEs.

> **TODO T13 (Jiwon, provisional):** who owns the bucket and its billing? The billing account is closed; downloads may be blocked.

> **TODO T07 (Hans + Jiwon):** every figure in `report/figures/` exists, but `make_figures.py` cannot rebuild them from
> this repository alone: Figure 6 needs the scores (T29), Figures 1, 3, 5a and 7 need media (T36).

Many result files that the pre-registrations quote (`$E3M_RESULTS/analysis/*.json`) were written on the analysts'
own machines and are in neither git nor the bucket. Each folder's Results table lists them with a TODO.

## Runs only at its source commit

These files are on this branch as records, but they cannot run against this branch's `vmem/` or layout. Run them at
their source commit:

```bash
git worktree add ../at-src <commit>      # a second checkout; this one stays as it is
```

| File | Why | Commit | How to run |
|---|---|---|---|
| <a id="ro-hans-notebooks"></a>Hans's Colab notebooks: [`07/notebooks/`](../experiments/07_translation_downscaling/notebooks/) (`step4_6qyut`, `step5_vmhpq`, `step5b_nuiue`, `e2_colab`, `e2c_colab`) and [`08/notebooks/`](../experiments/08_scaling_ablations/notebooks/) (`depth_check`, `p5_colab`, `p6_colab`, `p6_smoke_colab`) | Run records, kept unmodified. They treat `notebooks/hans_e1/` as one folder for configs, scripts and tables (`HERE`, `sys.path`, `git status notebooks/hans_e1/p5`) | `origin/hans_e2` @ `6d4fb77` | `git worktree add ../at-src 6d4fb77`, then open `notebooks/hans_e1/<name>.ipynb` there (Colab: clone the repo at that commit) |
| <a id="ro-draw-p6"></a>[`08/scripts/p6/draw_p6.py`](../experiments/08_scaling_ablations/scripts/p6/draw_p6.py), [`extract_used_uids.py`](../experiments/08_scaling_ablations/scripts/p6/extract_used_uids.py) and [`tests/experiments/test_08_p6_draw.py`](../tests/experiments/test_08_p6_draw.py) | They audit the old `notebooks/hans_e1/` tree for the Phase 6 draw already made (`p6_draw_log.txt`). On this branch the test passes on its committed tables, but rerunning the scripts would look for files that have moved | `origin/hans_e2` @ `6d4fb77` | in that worktree: `python notebooks/hans_e1/p6/draw_p6.py`, `pytest notebooks/hans_e1/p6/test_p6_draw.py` |
| <a id="ro-object-direction"></a>[`10_residual_stream/object_direction/scripts/test_object_direction.py`](../experiments/10_residual_stream/object_direction/scripts/test_object_direction.py) and `object_direction.py` | They need `vmem/analysis/object_direction.py` and the `grid` argument of `Clip.load`, which conflict with this branch's `Clip.load` ([T47](../TODO.md)). The saved [`vmem.patch`](../experiments/10_residual_stream/object_direction/vmem.patch) applies to `vmem @ 492d68f` only | `origin/docs/object-direction` @ `441e3bd` | in that worktree: `pytest tests/test_object_direction.py`; the analysis as in [its README](../experiments/10_residual_stream/object_direction/README.md) |
| <a id="ro-e3u"></a>[`10_residual_stream/e3u_direction_removal/`](../experiments/10_residual_stream/e3u_direction_removal/): `vmem.patch`, `tests.patch`, `configs/`, `scripts/test_steering.py` | E3U's `vmem/` changes (`models/steering.py` and edits to `hooks.py`, `ablation.py`, `recammaster.py`, `data/tokens.py`, `experiments/run.py`) are not merged into this branch's `vmem/` | `origin/main` @ `492d68f` + the patches | the steps in [its README](../experiments/10_residual_stream/e3u_direction_removal/README.md#reproduce) |

`scripts/import_check.py` lists `test_object_direction.py` and `test_steering.py` as expected import failures for this
reason.

## Tests and checks on this branch

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e extern/PersistBench -e ".[dev,metrics]"
pip install "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python-headless==5.0.0.93 matplotlib==3.11.2 statsmodels==0.15.0 scikit-learn==1.9.1
ruff check . && pytest -q tests && python scripts/import_check.py
```

On 4 Dec 2026 (CPU, Python 3.11.6, `vmem` imported from this checkout) this gave 615 passed and 4 skipped. The skips
were no GPU, no `google.genai`, Guangzhao's raw CSV and `$ARCHIVE` data. The import check gave 0 failures. CI
([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs the same.

**Hans's tests against this branch's `vmem/` ([T38](../TODO.md)).** Hans's code ran on `main`'s `vmem/`; this branch's
`vmem/` is `b9c46bb`'s. The 161 tests copied into `tests/experiments/` give the same result in both places: 160 passed
and 1 skipped (missing archive data). One place was run at `origin/hans_e2 @ 6d4fb77` on `main`'s `vmem/`, the other
here. Three test files of Hans's were not copied, because their code stays on his branch: `p2_read`, `s1_read` and
`select_p3`.

The generation path and the GPU setup scripts were reviewed, not executed, when this branch was built: nothing was
generated or re-analysed.
