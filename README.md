# Visual Memory in ReCamMaster

Code for CS5787 Direction 1: where ReCamMaster keeps (and loses) objects that
leave the input view, measured on PersistBench. Plan of record:
*Research Requirements & Execution Playbook v3.1*.

Team: Hans (data & splits) · Jiwon (ablation & evaluation) · Shifeng (attention) · contact: Guangzhao He.

## Where things live

| What | Where | Why |
|---|---|---|
| This repo, ReCamMaster, Python packages | pod disk `/root` (wiped on terminate) | the global volume can't chmod, so clones and venvs fail there |
| Weights, case media, outputs, per-run logs | RunPod global volume `/workspace` | survives pods |
| Merged manifest + spend log, configs, prereg, case tables | this repo (`logs/`, `configs/`, `prereg/`, `data/cases/`) | reviewed, versioned |

```
configs/        YAML per experiment (inherit base.yaml); every run comes from one
data/cases/     committed case tables (uid, subset, split, prompt, inputs)
prereg/         one pre-registration per experiment, committed before its first run
logs/           merged manifest.csv and spend_log.csv (generated)
scripts/        bootstrap.sh, pod_setup.sh, end_session.sh, log_spend.py, merge_logs.py
experiments/    per person, by date: each experiment's log and the analysis scripts behind its numbers
docs/           ablation_plan.md (the research question), evaluation.md (how clips are scored)
extern/         pinned upstream submodules: PersistBench, ReCamMaster, sam2, dinov3
vmem/
  models/       recammaster.py (load + generate), hooks.py (ablation, attention, Tweedie),
                ablation.py (the mode ladder), seams.py (where we attach),
                tiny_recammaster.py (weightless CPU stand-in)
  data/         cases.py, inputs.py (video/camera/masks), tokens.py (pixel ↔ token), splits.py
  experiments/  run.py — the single entry point for GPU runs; sweep.py — sweeps + disk pre-flight
  metrics/      PersistBench's own scoring: persistbench.py (the one import door), replay.py,
                pipeline.py (the three stages), judges.py, launcher.py, results.py, schema.py
  analysis/     stats.py (exact tests, kappa), run_diff.py, ablation.py (block ranking)
  cloud/        autostop.py, watchdog.py — never bill an idle GPU
  viz/          attention overlays, panels
tests/          CPU tests, incl. hooks and ablations against ReCamMaster's real block code
```

Rules for humans and coding agents: `AGENTS.md`.

## One-time setup

1. **RunPod env vars** (Pod template → Environment Variables; use RunPod *Secrets* for the token):
   - `VMEM_REPO=<owner>/visual-memory-recammaster`
   - `GITHUB_TOKEN={{ RUNPOD_SECRET_github_token }}` — a fine-grained token, *Contents: read & write* on this repo only
   - `VMEM_PERSON=<your name>`
   - `VMEM_GIT_EMAIL=<id>+<username>@users.noreply.github.com` — your own GitHub email (Settings → Emails); commits are shown under whoever owns it
   - `VMEM_STOP_COMMAND=runpodctl stop pod $RUNPOD_POD_ID` — lets `--auto-stop` and the idle watchdog stop the pod; without it nothing can
2. **Install the bootstrap on the volume** (from any pod, once):
   ```bash
   git clone https://x-access-token:$GITHUB_TOKEN@github.com/$VMEM_REPO.git /root/vmem
   cp /workspace/setup.sh /workspace/setup_v0.sh      # keep the old one
   cp /root/vmem/scripts/bootstrap.sh /workspace/setup.sh
   ```

## Every pod

```bash
bash /workspace/setup.sh                           # ~3 min: this repo + ReCamMaster @ fcf98bc, weights linked
cd /root/vmem
bash scripts/first_ablation.sh                     # plan: cost + disk + inputs, no GPU work
bash scripts/first_ablation.sh --go --auto-stop    # generate, rank the blocks, stop the pod
```

That is the whole ablation sweep. It is **resumable** — re-run the same command and finished clips
are skipped — so a stopped pod costs at most the clip in progress. `--auto-stop` starts the idle
watchdog and stops the pod 10 minutes (`VMEM_IDLE_MINUTES`) after the script ends, whether it
finished, failed or was killed with its terminal; ranking and the volume copy of the ranking come
first. It needs `VMEM_STOP_COMMAND` in the pod's environment and refuses to start without it, rather
than guessing which pod to stop. To keep a finished pod up, `touch /root/stage/watchdog.pause`.

On Google Colab instead of a pod, `notebooks/e3m_colab.ipynb` prepares the machine (an L4 or A100),
fetches the weights and runs E3M through the same entry point, with Colab paths set by `--set`.

One config at a time, if you prefer:

```bash
python -m vmem.experiments.run --config configs/smoke.yaml --dry-run    # plan + cost + disk, no GPU
python -m vmem.experiments.run --config configs/smoke.yaml --yes        # run
bash scripts/end_session.sh --hours <billed hours> --what "<what ran>"  # spend record, merge logs, push
# then STOP THE POD in the console (or pass --auto-stop, or run the idle watchdog)
```

**What the sweep needs on the volume:** the Wan2.1 + ReCamMaster weights, and the case media for the
uids in the config (`python -m vmem.data.prepare`, see `data/cases/README.md`). The pre-flight
refuses and names whichever is missing before any GPU time is spent. Scoring is a separate, heavier
step with its own prerequisites — `VMEM_WITH_METRICS=1 bash /workspace/setup.sh` installs it, and
`docs/evaluation.md` lists what it still needs.

Before any of that, the whole thing rehearses on a laptop with no GPU and no weights:

```bash
make setup && make rehearse   # synthetic case -> sweep -> block ranking, all real code bar the model
```

## How a run works

- `run.py` loads the model **once** (5–9 min) and generates every job in the config:
  conditions (explicit or a `sweep`) × seeds × cases.
- Before loading anything it prints the cost estimate and **refuses** if it is
  above `compute.max_usd`, if a uid list is still a TODO, or if an input file is missing.
- Each clip goes to `/root/stage/<run_id>/` first, then is copied to
  `/workspace/outputs/<experiment>/<condition>/<uid>_s<seed>/` as
  `video.mp4`, `logs.npz` (all attention + Tweedie arrays for the clip, one file),
  `meta.json`, and optional `tweedie_sNN.mp4`. Then its manifest record is written to
  `/workspace/logs/manifest/<run_id>.json`. A stopped pod loses at most one clip;
  rerunning the same command skips finished clips.
- Never edit model files. Ablation and logging are config switches under `hooks:`
  (see `vmem/models/hooks.py` for exactly where each attaches):
  ```yaml
  hooks:
    ablation:      {blocks: [0, 1, 2], steps: all | early_third | late_third | [..] | {start, end},
                    mode: zero_branch | zero_attn, branches: [cond, uncond], token_mask: hidden_target}
                   # or mode: mask_object_attention, keys: input_object | random_input - hidden-frame
                   # queries cannot attend to the input object's tokens (or a random control set)
    attention_log: {blocks: all, steps: [0, 5, 10], branch: cond, max_query_tokens: 64}
    attention_maps: {blocks: all, steps: all, branch: cond, heads: all | mean,
                     directions: [generated_to_input, input_to_generated],
                     tokens: {object: 48, background: 16, seed: 0}}
    attention_groups: {branch: cond, near_radius: 2, max_queries_per_group: 256,
                       masses: {steps: all}, maps: {steps: [..]}, head_maps: {steps: [..]}, states: {steps: [..]}}
    tweedie:       {steps: [10, 20], decode: [20], stop_after: null}
  ```
  `attention_groups` keeps what every region of both videos attends to - per frame, the object, a near
  ring and the background (126 groups) - at every head, block and step, plus group-averaged maps and the
  residual stream per group: ~6 GB per clip in `configs/e3_maps.yaml` (`vmem/models/attention_groups.py`).
  `attention_maps` keeps, for single tokens, the whole attention row over the *other* video as a
  21 x 30 x 52 map, in `attn_map_<direction>.npy` next to `logs.npz` (index in `logs.npz`). It is
  large: ~151 GB per clip as configured in `configs/e3_maps.yaml`; `--dry-run` prints the size.
- One-off changes without editing YAML: `--set sampling.steps=30 hooks.tweedie=null`.

## How a clip is scored

PersistBench owns the metrics, so we call its CLI rather than reimplementing it. Our runner writes
`video.mp4`; `persistbench infer` with `vmem.metrics.replay` turns finished clips into the
predictions directory upstream expects, then `evaluate` and `aggregate` run unchanged.

```bash
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --dry-run
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition ablate_b07 --judge qwen3vl-8b-local
python -m vmem.analysis.ablation --config configs/e1_blocks.yaml      # rank blocks, straight from the clips
```

Tier A (a local 8B judge) is for development; tier B (Guangzhao's 27B) is the final test and the only
tier comparable with the paper. The tier is written next to every result so the two cannot be mixed.
Details, and what is still unverified, in `docs/evaluation.md`.

## Verified from code (ReCamMaster @ fcf98bc)

- 30 DiT blocks, dim 1536, 12 heads; joint self-attention over target **then** source
  latents (`torch.cat([latents, source_latents], dim=2)`), 21 + 21 latent frames ×
  30 × 52 tokens = 65,520 tokens.
- Block update: `x = x + gate_msa * projector(self_attn(input_x + cam_emb, freqs))`.
- Scheduler: flow matching, model predicts velocity; `x0 = x_t − σ·v`.
- Sampling defaults in the script: seed 0, 50 steps, CFG 5.0, σ-shift 5.0, 480×832, 81 frames.

## Open items (blocked on Guangzhao unless noted)

- **Custom target trajectories.** `vmem/data/inputs.py:load_camera` accepts `preset:N`
  or a `.npy`; the pose convention for PersistBench trajectories is an assumption until confirmed.
- Inference settings he used (seed, steps, CFG, resolution, frames) → `configs/base.yaml`.
- Mask format and visibility timeline → `load_mask`, `hidden_frames` column.
- ~~His CSV header → `vmem/metrics/schema.py`, `vmem/data/splits.py` column names (Hans).~~ Done 17 Oct; splits drawn (seed 5787), see `data/cases/README.md`.
- Budget: measured 12.3 min/clip vs 8 assumed → plan scales ×1.54 (~$28 vs $20 cap). Unresolved.

## Tests

```bash
make setup && make lint test   # what CI runs: ruff + pytest
```

The hook and ablation tests drive ReCamMaster's real `DiTBlock`, RoPE and scheduler on a CPU, from
the `extern/ReCamMaster` submodule (or `/root/ReCamMaster`, or `$RECAMMASTER_REPO`). Everything else
runs on synthetic data, so the suite needs no GPU, no network and no case media.
