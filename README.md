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
vmem/
  models/       recammaster.py (load + generate), hooks.py (ablation, attention, Tweedie)
  data/         cases.py, inputs.py (video/camera/masks), tokens.py (pixel ↔ token), splits.py
  experiments/  run.py — the single entry point for GPU runs
  metrics/      schema.py (Tier A scorer goes here)
  analysis/     stats.py (exact tests, kappa)
  viz/          attention overlays, panels
tests/          CPU tests, incl. hooks against ReCamMaster's real block code
```

## One-time setup

1. **RunPod env vars** (Pod template → Environment Variables; use RunPod *Secrets* for the token):
   - `VMEM_REPO=<owner>/visual-memory-recammaster`
   - `GITHUB_TOKEN={{ RUNPOD_SECRET_github_token }}` — a fine-grained token, *Contents: read & write* on this repo only
   - `VMEM_PERSON=<your name>`
   - `VMEM_GIT_EMAIL=<id>+<username>@users.noreply.github.com` — your own GitHub email (Settings → Emails); commits are shown under whoever owns it
2. **Install the bootstrap on the volume** (from any pod, once):
   ```bash
   git clone https://x-access-token:$GITHUB_TOKEN@github.com/$VMEM_REPO.git /root/vmem
   cp /workspace/setup.sh /workspace/setup_v0.sh      # keep the old one
   cp /root/vmem/scripts/bootstrap.sh /workspace/setup.sh
   ```

## Every pod

```bash
bash /workspace/setup.sh            # ~3 min: clones this repo + ReCamMaster @ fcf98bc, installs, links weights
cd /root/vmem
python -m vmem.experiments.run --config configs/smoke.yaml --dry-run    # plan + cost, no GPU
python -m vmem.experiments.run --config configs/smoke.yaml --yes        # run
bash scripts/end_session.sh --hours <billed hours> --what "<what ran>"  # spend record, merge logs, push
# then STOP THE POD in the console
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
    attention_log: {blocks: all, steps: [0, 5, 10], branch: cond, max_query_tokens: 64}
    tweedie:       {steps: [10, 20], decode: [20], stop_after: null}
  ```
- One-off changes without editing YAML: `--set sampling.steps=30 hooks.tweedie=null`.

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
pip install pytest && python -m pytest -q     # hook tests need torch + /root/ReCamMaster (or $RECAMMASTER_REPO)
```
