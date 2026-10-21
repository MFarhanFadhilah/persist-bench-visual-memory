# Ablation plan: which DiT block's self-attention carries the visual memory?

*Owner: Jiwon. Fixed 2026-10-11, ported to this repository 2026-10-21. Changes to the definitions
below are made here first, then in the code. The pre-registration is `prereg/E1.md`.*

Inspired by Stable Flow (Avrahami et al., 2024), which finds the "vital" layers of a DiT by
bypassing one layer at a time and measuring how much the output changes. We do the same on
ReCamMaster, but at the sub-block level (the self-attention branch is where the source frames are
read) and with PersistBench's visual-memory metrics as the measurement, not only the distance to the
unablated output.

## 1. Question

ReCamMaster renders the target view from the source frames in one forward pass per denoising step:
every target token attends to every source token in every block. When the object has left the input
view, the only way to render it is to read it from earlier source frames through that attention.
Which blocks do that work? Removing one block's attention should hurt the memory segment (object
permanence, motion continuity, appearance preservation on the invisible frames) much more than the
re-render segment if that block carries memory, and roughly equally if it carries general rendering.

## 2. The block, as the code runs it

Each of the 30 DiT blocks (`extern/ReCamMaster/diffsynth/models/wan_video_dit.py`,
`DiTBlock.forward`, at the pinned commit `fcf98bc`):

| step | operation |
|---|---|
| 5a | the block's learned 6 x 1536 table is added to the timestep's six vectors: shift, scale and gate for attention and for the MLP |
| 5b | layer-norm the tokens, multiply by one plus the attention scale, add the attention shift |
| 5c | camera: a linear layer maps the 21 poses from 12 to 1536, the 21 vectors are duplicated for the 21 source frames, each is copied to all 1,560 positions of its frame, and the result is added to the normalised tokens |
| 5d | 3D self-attention over all 65,520 tokens (q, k, v projections, RoPE, the attention kernel, the output projection `o`) |
| 5e | ReCamMaster's `projector` linear layer on that output, multiplied by the attention gate, added to the residual tokens |
| 5f | layer-norm, cross-attention to the 512 text tokens, added to the residual |
| 5g | layer-norm, MLP scale and shift, MLP 1536 to 8960 to 1536, MLP gate, added to the residual |

In code: `x = x + gate_msa * projector(self_attn(modulate(norm1(x)) + cam_emb))`. Two consequences
fix the definitions: the camera (5c) reaches the block *only* through the attention input, and the
whole branch's contribution to the residual stream is exactly the term added in 5e.

`vmem/models/seams.py` is the only module that names any of these by name, so when upstream moves
one there is a single file to fix.

## 3. The ablations

One block (or one group) per condition. The ablation is applied at every denoising step and in both
classifier-free-guidance passes; nothing else changes (same cases, seed, prompt, steps, cfg).
Configured under `hooks.ablation.mode`, implemented in `vmem/models/ablation.py` and
`vmem/models/hooks.py`.

| mode | plan variant | removes | definition | what survives in the block |
|---|---|---|---|---|
| `zero_branch` | `5c5d5e` | 5c + 5d + 5e | the self-attention branch adds nothing: the residual stream passes the branch unchanged (Stable Flow's bypass, restricted to this branch) | cross-attention, MLP |
| `zero_attn` | — | 5d | the attention module's output is zero, so the projector still adds its bias | camera 5c, projector bias, cross-attention, MLP |
| `identity_attention` | `5d` | 5d | the attention kernel returns its value input: every token attends only to itself, no mixing across tokens or frames | camera 5c (it still shifts the values), projector and gate 5e, cross-attention, MLP |
| `identity_attention_no_camera` | `5c5d` | 5c + 5d | as above, and the block's camera encoder output is zero | projector and gate 5e, cross-attention, MLP |
| `skip_block` | `block` | 5a to 5g | the whole block is the identity (Stable Flow's original ablation) | nothing |
| `zero_camera` | — | 5c | only the camera embedding is zeroed at that block | everything else |
| `mask_source_attention` | — | — | target queries cannot attend to source keys at that layer (the direct source → target information flow is cut; source queries unchanged) | everything else |
| `scale_source_attention` | — | — | source keys' attention is re-weighted by `scale` for target queries (exact; 0 = mask, 1 = no change, >1 = emphasise the source) | everything else |

`zero_branch` and `zero_attn` are forward hooks on an output, so they also honour a step window, a
choice of CFG branch, and `token_mask: hidden_target` (only the tokens of latent frames that are
hidden in the input view). The rest replace a module, because an output hook cannot change what the
kernel *computes*; they honour the same step and branch selection through the predicate the hook
manager passes them.

> **Run `zero_branch` first; be careful with the rest.** It is the only mode here whose result is
> about the self-attention branch and nothing else, and it is the first sweep in section 6. The
> others are implemented and unit-tested, but each carries a caveat that changes how (or whether)
> its numbers can be read. `hooks.ablation` and `vmem.experiments.sweep` warn when one is selected;
> the reasons live in one place, `vmem.models.ablation.CAUTIONS`:
>
> | mode | why to be careful |
> |---|---|
> | `zero_attn` | the projector still adds its bias (`x + gate * projector(0)`), and the camera still shifts the values it was computed from, so the block perturbs the stream rather than leaving it alone. |
> | `identity_attention` | the camera embedding still shifts the values and the projector and gate still add them to the residual. The model never saw such an input in training, and a metric drop cannot tell that apart from lost memory. |
> | `identity_attention_no_camera` | the same perturbation: the projector and gate still add the unmixed values. |
> | `skip_block` | removes cross-attention and the MLP too, so an effect is not attributable to attention or to memory. This is Stable Flow's own ablation; it answers Stable Flow's question, not section 1's. |
> | `zero_camera` | ablates camera control, not memory. It belongs in the results as a control. |
> | `mask_source_attention` | splits the kernel call in two per block per denoising pass, so the cost table in section 6 understates the sweep. |
> | `scale_source_attention` | splits the kernel call up to four ways per pass (same cost caveat), and `scale > 1` *amplifies* the source instead of removing it, which is out of distribution. |
>
> None of this makes the other modes wrong; the ladder below is still how the sub-block terms get
> isolated. It means a number from them needs the caveat reported next to it.

"Identity attention" rather than "zero attention" is the definition of removing 5d, because it keeps
the per-token value path and therefore keeps 5c and 5e meaningful; with a zero kernel the three
variants would collapse into one. `attention: zero` is available as a robustness check, not part of
the plan.

Why a ladder: `identity_attention` minus `identity_attention_no_camera` isolates what the camera
does at that block; `identity_attention_no_camera` minus `zero_branch` isolates the projector's bias
and gate; `zero_branch` minus `skip_block` isolates cross-attention and the MLP.

## 4. Cases

Cases on which the unablated model has *good* visual memory, so that a drop is measurable. The
selection is the data layer's, not this plan's: `data/cases/dev.csv` with
`data/cases/experiment_uids.yaml` (seed 5787), 8 Dev positives in rank order, a budget cut taking a
prefix (see `data/cases/README.md`).

Two resolutions of the same sweep:

* **`configs/e1_ablation.yaml`** — the pre-registered screen: 10 groups of 3 consecutive blocks over
  8 Dev positives, 4 static and 4 dynamic. 80 clips. This is what `prereg/E1.md` fixes.
* **`configs/e1_blocks.yaml`** — the per-block map: 30 single-block conditions over 2 static
  positives from *different* source videos (one case per video: two crops of one video share scene,
  rig and lighting, so they are not two samples). 62 clips.

Static at the smaller n on purpose. At n = 2, one static and one dynamic case is a single sample per
level, which cannot test the contrast and only adds a large known difference between the two cases;
static is also where the model has memory to lose (the paper's permanence on the invisible segment
is 0.70 static against 0.45 dynamic) and it removes motion extrapolation, so a drop means the object
was forgotten rather than mispredicted. Dynamic cases follow once the per-block map exists.

The same cases, same seed and same settings are used for the baseline and for every ablation.

## 5. Measurements

1. **PersistBench metrics**, invisible and visible segments separately, per ablated block, reported
   as the difference to the baseline run. The signature of a memory block: a drop on the invisible
   segment with the visible segment roughly intact. A drop on both is a rendering block.
   `vmem.metrics.pipeline` scores a condition; `vmem.metrics.results.compare_runs` and
   `vmem.analysis.ablation.rank_by_metrics` read the deltas.
2. **Distance to the unablated output** (Stable Flow's criterion): per-frame PSNR and SSIM between
   the ablated and the baseline clip, averaged per case and over cases
   (`vmem.analysis.run_diff`, ranked by `vmem.analysis.ablation.rank_blocks`). Vital blocks are the
   ones whose removal changes the output most; memory blocks are the ones where the change
   concentrates on the invisible frames, which is why the comparison is restricted to each case's
   own exit frame (`hidden_frames`), never to one global index. This needs only the clips, so it is
   readable the moment a sweep finishes — no judge, no dataset, no GPU.
3. **Per-step Tweedie estimate.** At denoising step *i* the model predicts the velocity v̂; with the
   scheduler's convention x_t = (1 − σ_t)·x0 + σ_t·ε and v̂ ≈ ε − x0, the clean-latent estimate is
   x̂0 = x_t − σ_t·v̂. `hooks.tweedie.steps` keeps those latents, `hooks.tweedie.decode` writes
   `tweedie_sNN.mp4`, and `vmem.metrics.pipeline --source tweedie_s10.mp4` scores an estimate as if
   it were a prediction. For *every* step the relative change of x̂0 since the previous step is
   recorded in `logs.npz` (`x0_relative_change`), which is free and shows when the estimate settles
   — and so whether the early stop in `hooks.tweedie.stop_after` is safe. Baseline first; ablated
   blocks only where the final metrics moved.

## 6. Cost and order

**Where the output lands, and what that costs.** Per generated clip the volume gets `video.mp4`
plus `logs.npz`, whose size is dominated by the kept Tweedie latents (16 × 21 × 60 × 104 float16 =
4.2 MiB per step). Scoring is the expensive half on disk: `persistbench infer` stages `input/` and
`prediction/` PNGs, about 71 MiB per clip, and those go on the **container disk**, because
PersistBench's run directories need POSIX locks the network volume does not have. So ask for a
container disk with room for the frames on top of the image and environments, not just for the
volume. `vmem.experiments.run --plan-scoring` projects both and refuses up front if either will not
fit (`vmem.experiments.sweep.disk_shortfalls`).

Per case, 50 denoising steps take about 12.3 minutes (measured 15 Oct, RTX 4090 at $0.89/h), about
$0.18. Evaluation cost per case (SAM2 tracking, DINOv3, up to 16 judge calls) is measured on the
first scored run.

| stage | conditions | clips | at 12.3 min/clip |
|---|---|---|---|
| baseline (with the Tweedie trace) | 1 | 2 | 0.4 h |
| per-block sweep, `5c5d5e`, 30 blocks | 30 | 60 | 12.3 h ≈ $11 |
| the pre-registered group screen instead | 10 | 80 | 16.4 h ≈ $15 |
| second and third variant on the vital blocks only (≈ 5) | 10 | 20 | 4.1 h |

Order: baseline → `zero_branch` over the blocks (the cleanest removal) → read the two measurements →
the other two variants on the blocks that moved → Tweedie estimates on those. Twenty steps are
acceptable for the sweep if the 50-step and 20-step baselines rank the same cases; that check is
part of the baseline.

## 7. Procedure

Before spending GPU hours, rehearse on a laptop with the weightless stand-in
(`vmem/models/tiny_recammaster.py`): a few thousand parameters keeping the shape of the denoising
loop, so configs, every ablation mode, hook attachment, step and CFG-branch bookkeeping, the Tweedie
recording, `logs.npz`, the manifest, the sweep expansion, the disk pre-flight, run-diff and the
block ranking all run the same code as the real thing. It says nothing about ReCamMaster — its
blocks are random, so *which* block ranks first there is meaningless — only that the machinery runs
and records correctly.

```bash
make rehearse        # synthetic case + the sweep over blocks 0-3 + the ranking, no GPU, no weights
```

On a pod prepared with `bash /workspace/setup.sh`:

```bash
# 1. plan: cost and disk, no GPU touched
python -m vmem.experiments.run --config configs/e1_blocks.yaml --dry-run --plan-scoring

# 2. generate (resumable: re-launch to continue; --auto-stop stops the pod when the queue ends)
python -m vmem.experiments.run --config configs/e1_blocks.yaml --yes --auto-stop

# 3. Stable Flow's criterion, straight from the clips
python -m vmem.analysis.ablation --config configs/e1_blocks.yaml --out logs/e1b_rank.csv

# 4. the metrics, per condition (tier A for development; tier B is the final test only)
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline \
    --judge qwen3vl-8b-local --vlm-url http://127.0.0.1:8000/v1
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition ablate_b07 --judge qwen3vl-8b-local

# 5. a Tweedie estimate scored as if it were a prediction
python -m vmem.metrics.pipeline --config configs/e1_blocks.yaml --condition baseline --source tweedie_s10.mp4
```

Condition names are `ablate_b07` for one block and `ablate_b00-02` for a group, so a clip's path
(`outputs/<experiment>/<condition>/<uid>_s<seed>/`) and every results table carry the block the
number came from. The full config of each clip is in its `meta.json`, with the repo and ReCamMaster
commits, so a number is never separated from the block, variant, steps and seed that produced it.

## 8. Reading the result

- A block is a **memory block** if removing its attention branch drops the invisible-segment metrics
  by more than the visible-segment metrics, consistently across cases (`memory_gap > 0` in
  `rank_by_metrics`).
- A block is a **vital block** (Stable Flow sense) if removing it changes the output most, on either
  segment (the head of `rank_blocks`).
- Confounds to keep in view: a removed branch also changes camera control and texture (both show up
  on the visible segment, which is the within-case control); cross-attention and the MLP still run,
  so a block can compensate downstream; gates differ per timestep, so the Tweedie trace says *when*
  in the chain the block matters.
- At n = 2 to 8 this is a screen. Report counts and exact tests (`vmem.analysis.stats`), say
  "suggests" or "consistent with", never "significant".
- No result is reported without the run name, the config, the scorer tier and the baseline it is
  compared to.

## 9. Out of scope for now

Windows of several blocks beyond the group screen, per-step ablation (only some steps ablated —
`hooks.ablation.steps` already allows it, and `configs/e2_windows.yaml` is where it belongs),
attention re-weighting, and feature injection at the vital blocks. They follow once the per-block
map exists.

## 10. Status

Implemented and unit-tested against the weightless stand-in: all eight modes, the step and
CFG-branch selection, the Tweedie trace, the sweep expansion, the disk pre-flight, run-diff and both
rankings. The scoring path builds PersistBench's argv and is unit-tested, but **has not been run**:
it needs the reconstructed dataset, SAM2 and DINOv3 checkpoints and a judge endpoint. Nothing in
this plan has run on a GPU; the first baseline run verifies the seams against the real model.

The current focus is `zero_branch` (variant `5c5d5e`) alone: baseline, then that sweep over the
blocks, then read the two measurements. The other modes stay implemented and warn on use (section
3); they are not part of the next GPU session.
