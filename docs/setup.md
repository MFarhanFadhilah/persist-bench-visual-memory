# Setup: a laptop, a RunPod pod, Colab or a GCP VM

Every clip comes from one entry point, `python -m vmem.experiments.run`, and a config that inherits
[`configs/base.yaml`](../configs/base.yaml). Paths come from the config's `paths:` block (or `--set`), so the same
code runs on each machine below. What each experiment ran is in its folder's README under `experiments/`.

## On a laptop (no GPU)

```bash
make setup                  # vmem + PersistBench + lint/test tools, in .venv
make lint test              # what CI runs: ruff + pytest
python scripts/import_check.py   # every script under experiments/ compiles and imports (CI runs it too)
make rehearse               # the whole ablation sweep with the weightless stand-in: synthetic case -> sweep -> block ranking
```

The hook and ablation tests drive ReCamMaster's real `DiTBlock`, RoPE and scheduler on a CPU, from the
`extern/ReCamMaster` submodule (or `/root/ReCamMaster`, or `$RECAMMASTER_REPO`). Everything else runs on synthetic
data, so the suite needs no GPU, no network and no case media. Test counts and the scripts that run only at their
source commit: [reproducibility.md](reproducibility.md).

## Where things live on a pod

| What | Where | Why |
|---|---|---|
| This repo, ReCamMaster, Python packages | pod disk `/root` (wiped on terminate) | the global volume can't chmod, so clones and venvs fail there |
| Weights, case media, outputs, per-run logs | RunPod global volume `/workspace` | survives pods |
| Configs, pre-registrations, case tables | this repo (`configs/`, `prereg/`, `data/cases/`) | reviewed, versioned |

## RunPod: one-time setup

1. **Env vars** (Pod template → Environment Variables; use RunPod *Secrets* for the token):
   - `VMEM_REPO=<owner>/<repo>`
   - `GITHUB_TOKEN={{ RUNPOD_SECRET_github_token }}`: a fine-grained token, *Contents: read & write* on this repo only
   - `VMEM_PERSON=<your name>`
   - `VMEM_GIT_EMAIL=<id>+<username>@users.noreply.github.com`: your own GitHub no-reply email
   - `VMEM_STOP_COMMAND=runpodctl stop pod $RUNPOD_POD_ID`: lets `--auto-stop` and the idle watchdog stop the pod
2. **Install the bootstrap on the volume** (from any pod, once):
   ```bash
   git clone https://x-access-token:$GITHUB_TOKEN@github.com/$VMEM_REPO.git /root/vmem
   cp /root/vmem/scripts/bootstrap.sh /workspace/setup.sh
   ```

## RunPod: every pod

```bash
bash /workspace/setup.sh                           # ~3 min: this repo + ReCamMaster @ fcf98bc, weights linked
cd /root/vmem
python -m vmem.experiments.run --config configs/<experiment>.yaml --dry-run   # plan + cost + disk, no GPU
python -m vmem.experiments.run --config configs/<experiment>.yaml --yes       # run
bash scripts/end_session.sh --hours <billed hours> --what "<what ran>"        # spend record, merge logs
# then STOP THE POD in the console (or pass --auto-stop, or run the idle watchdog)
```

Runs are **resumable**: re-run the same command and finished clips are skipped, so a stopped pod costs at most the
clip in progress. `python -m vmem.cloud.watchdog --idle-minutes 15 &` stops an idle pod; it needs
`VMEM_STOP_COMMAND`. To keep a finished pod up, `touch /root/stage/watchdog.pause`.

The per-block sweep has a wrapper: `bash scripts/first_ablation.sh` (plan only) and
`bash scripts/first_ablation.sh --go --auto-stop` (generate, rank the blocks, stop the pod).

**What a run needs on the volume:** the Wan2.1 + ReCamMaster weights, and the case media for the uids in the config
(`python -m vmem.data.prepare`, see [`data/cases/README.md`](../data/cases/README.md)). The pre-flight refuses, and
names whichever is missing, before any GPU time is spent. Scoring is a separate, heavier step:
`VMEM_WITH_METRICS=1 bash /workspace/setup.sh` installs it, and [evaluation.md](evaluation.md) lists what it needs.

## Colab

[`experiments/02_attention_tracking/notebooks/e3m_colab.ipynb`](../experiments/02_attention_tracking/notebooks/e3m_colab.ipynb)
prepares the machine (an L4 or A100), fetches the weights and runs E3M through the same entry point, with Colab paths
set by `--set`. Hans's notebooks in `experiments/07_translation_downscaling/notebooks/` and
`experiments/08_scaling_ablations/notebooks/` are run records that expect their source commit
([reproducibility.md](reproducibility.md#ro-hans-notebooks)).

## GCP VM

Most of Jiwon's and Shifeng's runs used one NVIDIA L4 on the VM `vmem-e3m`. Their launch scripts are kept as run
records next to the experiment (for example
[`experiments/09_blockwise_camera/scripts/vm/`](../experiments/09_blockwise_camera/scripts/vm/)). They pass the
machine's paths with `--set`, copy the outputs to the bucket and stop the VM.

## How a run works

- `run.py` loads the model **once** (5–9 min) and generates every job in the config: conditions (explicit or a
  `sweep`) × seeds × cases.
- Before loading anything it prints the cost estimate and **refuses** if it is above `compute.max_usd`, if a uid list
  is still a TODO, or if an input file is missing.
- Each clip goes to `<stage_root>/<run_id>/` first, then is copied to
  `<persist_root>/outputs/<experiment>/<condition>/<uid>_s<seed>/` as `video.mp4`, `logs.npz` (all attention and
  Tweedie arrays for the clip), `meta.json`, and optional `tweedie_sNN.mp4`. Then its manifest record is written. A
  stopped machine loses at most one clip.
- Model files are never edited. Ablation and logging are config switches under `hooks:` (see
  [`vmem/models/hooks.py`](../vmem/models/hooks.py) for where each attaches, and
  [`vmem/models/ablation.py`](../vmem/models/ablation.py) for the modes):
  ```yaml
  hooks:
    ablation:      {blocks: [0, 1, 2], steps: all | early_third | late_third | [..] | {start, end},
                    mode: zero_branch | zero_attn, branches: [cond, uncond], token_mask: hidden_target}
                   # or mode: mask_object_attention, keys: input_object | random_input
                   # or mode: boost_key_attention, swap_camera, ...
    attention_log: {blocks: all, steps: [0, 5, 10], branch: cond, max_query_tokens: 64}
    attention_maps: {blocks: all, steps: all, branch: cond, heads: all | mean,
                     directions: [generated_to_input, input_to_generated],
                     tokens: {object: 48, background: 16, seed: 0}}
    attention_groups: {branch: cond, near_radius: 2, max_queries_per_group: 256,
                       masses: {steps: all}, maps: {steps: [..]}, head_maps: {steps: [..]}, states: {steps: [..]}}
    tweedie:       {steps: [10, 20], decode: [20], stop_after: null}
  ```
  `attention_groups` keeps what every region of both videos attends to (per frame: the object, a near ring and the
  background; 126 groups) at every head, block and step, plus group-averaged maps and the residual stream per group:
  ~6 GB per clip in `configs/e3_maps.yaml`. `attention_maps` keeps, for single tokens, the whole attention row over
  the *other* video as a 21 × 30 × 52 map; it is large (~151 GB per clip as configured in `configs/e3_maps.yaml`), and
  `--dry-run` prints the size.
- One-off changes without editing YAML: `--set sampling.steps=30 hooks.tweedie=null`.

## How a clip is scored

PersistBench owns the metrics, so we call its CLI rather than reimplementing it. `persistbench infer` with
`vmem.metrics.replay` turns finished clips into the predictions directory upstream expects; then `evaluate` and
`aggregate` run unchanged.

```bash
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --dry-run
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition ablate_b07 --judge qwen3vl-8b-local
```

Tier A (a local 8B judge) is for development; tier B (Guangzhao's 27B) is the final test and the only tier comparable
with the paper. The tier is written next to every result so the two cannot be mixed. Details in
[evaluation.md](evaluation.md).

## Verified from code (ReCamMaster @ fcf98bc)

- 30 DiT blocks, dim 1536, 12 heads; joint self-attention over target **then** source latents
  (`torch.cat([latents, source_latents], dim=2)`), 21 + 21 latent frames × 30 × 52 tokens = 65,520 tokens.
- Block update: `x = x + gate_msa * projector(self_attn(input_x + cam_emb, freqs))`.
- Scheduler: flow matching, model predicts velocity; `x0 = x_t − σ·v`.
- Sampling defaults in the script: seed 0, 50 steps, CFG 5.0, σ-shift 5.0, 480×832, 81 frames.
