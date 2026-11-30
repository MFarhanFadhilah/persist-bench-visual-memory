# E3D — stable-flow-dropout: which groups of blocks make the lost case's placement

Written 16 Nov 2026, before the first clip. Commit before the first clip; changes afterwards go under *Amendments*.

- **Owner:** Jiwon
- **Config:** `configs/e3d_stable_flow_dropout.yaml`. Existing extension points only: `sweep: block_groups`
  (group size 3, prefix `drop`), variant `5c5d5e` = `zero_branch`, `hooks.tweedie.stop_after: 10`. No code change.
- **Why.** Stable Flow (Avrahami et al., 2025) finds a DiT's vital layers by removing each one and measuring how much
  the output changes. Here the question is narrower: which blocks make the lost case's tower leave the requested spot?
  Observation so far: the strongest readers of the input object leave the requested spot at blocks 6-9 (findings
  32-33); lifting blocks 1-3's reads does not move the placement (35-36). Removal localises it causally.
- **Removal.** `zero_branch`: the block's self-attention residual `gate * projector(self_attn(.))` is set to zero, both
  CFG passes, at every step the clip runs; cross-attention and the MLP stay. Stable Flow's own removal is the whole
  block (`skip_block`); `zero_branch` is the plan's clean removal of the mechanism under study (as in E1's grouped
  screen, `prereg/E1.md`).
- **Run.** As E3R: ReCamMaster @ `fcf98bc`, CFG 5, seed 0, camera translation x1.0, prompt as E3M-E3B
  (`~/e3r_cases.csv`). Every clip stops after step 10 (11 of 50 steps) and its video is the decoded clean-video
  estimate at that step. No logging. One NVIDIA L4 (`vmem-e3m`).
- **Case.** lost `Film_Animation_vwTFMeeFads_0000017_obj_0003`. **Conditions.** `baseline` and the ten groups
  `drop_b00-02` ... `drop_b27-29`.
- **Is a step-10 preview enough? Checked 16 Nov, before this registration**, with the tracker below on E3M's own
  step-10 previews: lost, IoU with the requested spot 0.86 / 0.58 / 0.43 / 0.29 / 0.13 / 0.06 / 0 at latent 0-6
  (finished clip 0.86 / 0.59 / 0.43 / 0.29 / 0.13 / 0.05 / 0); kept holds its building in both (IoU 0.28-0.64). But the
  lost preview keeps a blurry remnant in 5 of 6 hidden frames that the finished clip has lost (2 of 6). So the screen
  is read on **position only**; presence in the hidden frames is not an outcome here. (hans_e1 check B agrees.)
- **Primary outcome, per condition** (SAM2 track of the preview, prompted with the input mask at frame 0, one video
  frame per latent frame): the first latent frame where the tracked tower's IoU with the requested footprint falls
  below 0.2 (`first_off`; baseline 4), and the mean IoU over latent 4-14 (baseline 0.017; kept's preview 0.55).
- **Decision rule, per group.** *Fixes the placement*: `first_off` >= 10 or never, and IoU(4-14) >= 0.2. *Moves it
  earlier*: `first_off` <= 2. *Leaves it*: otherwise (the x1.0 seed spread of `first_off` is 2-7, hans_e1). *Breaks the
  image* (Stable Flow's sense of vital): mean PSNR of the preview against the baseline preview over latent 0-3 below
  15 dB (calibration: the same clip 99 dB, E3B test 2 22-25 dB, a different scene 10 dB); such a group's placement call
  is reported as "image broken", not "fixed".
- **Hypothesis (H5).** (a) At least one group fixes the placement, and it is 6-8 or 9-11. (b) The groups 15-17 to 27-29
  leave it.
- **Secondary.** PSNR per latent frame against the baseline preview (vitality); IoU of the tracked tower with the input
  object's screen position (does it follow the input instead?); the tower's x-centre; the frames by eye. Determinism:
  the baseline preview against E3M's `tweedie_s10.mp4` (same x0; expect PSNR >= 40 dB, encoding aside).
- **Not a memory measurement.** At x1.0 the lost case's drift is a translation-scale effect (`prereg/E0C.md`,
  amendment 2026-11-15); E3D locates the blocks that make that camera-driven placement.
- **Follow-up rule.** A group that fixes the placement is confirmed with full 50-step clips on the lost and kept cases
  (do-no-harm) before any claim; that run is an amendment here.
- **Test.** Screen, descriptive. One case, one seed, eleven previews.
- **Budget.** 11 x ~9 min on the L4 (11 steps + VAE), ~1.75 h, ~$1.5; cap $2.00.
- **Stop conditions.** If the baseline preview differs from E3M's step-10 preview beyond encoding, stop and find out
  why before reading any group.

## Amendments
