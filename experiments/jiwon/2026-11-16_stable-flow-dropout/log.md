# E3D - stable-flow-dropout: which block groups make the lost case's placement?

- **Owner:** Jiwon · **Started:** 2026-11-16 · **Status:** ran 2026-11-16 23:03 - 11-17 00:39 UTC (11/11 clips, `outputs/E3D/`); readout pending
- **Question:** removing the self-attention of one group of three blocks during the first 11 denoising steps, which
  groups change where the lost case puts its tower, and which change the whole image?
- **Pre-registration:** `prereg/E3D.md` (commit before the first clip).
- **Run (planned):** E3D, `configs/e3d_stable_flow_dropout.yaml` with `--set cases.table=~/e3r_cases.csv`, lost
  case, `baseline` + `drop_b00-02` ... `drop_b27-29` (`zero_branch`, both CFG passes), seed 0, camera x1.0, every
  clip stopped after step 10 (video = the step-10 clean-video estimate). No logging. GCP L4. Dry run: 11 clips,
  99 min, ~$1.4.
- **Code state:** existing extension points only (`sweep: block_groups`, variant `5c5d5e`, `tweedie.stop_after`).
- **Checks done before registering (16 Nov):** E3M's own step-10 previews, tracked with SAM2
  (`track_output_object.py lost_s10 / kept_s10`): lost's tower position matches the finished clip to two decimals
  (IoU with the requested spot 0.86 / 0.58 / 0.43 / 0.29 / 0.13 / 0.06 / 0 at latent 0-6 vs 0.86 / 0.59 / 0.43 /
  0.29 / 0.13 / 0.05 / 0); kept holds its building in both; but the lost preview keeps a blurry remnant in 5 of 6
  hidden frames (finished: 2). Read on position only. **Checks at readout:** the baseline preview against E3M's
  `tweedie_s10.mp4` (same x0; PSNR >= 40 dB expected).
- **Results (17 Nov):** no group fixes the placement. Registered calls: leaves it 03-05, 06-08, 09-11, 15-17, 21-23; moves it earlier 12-14, 18-20, 24-26; image broken 00-02 (12.5 dB), 27-29 (13.7 dB). Determinism 40.3 dB against E3M's step-10 preview. By eye, the three "moves it earlier" previews dissolve after frame 0 (no tower, no structure): five groups are vital to the step-10 image, and the latent-0-3 PSNR rule caught only two. **Findings:** 37 in `docs/e3m_notes.md`. Frame strips: scratch only (regenerate from `outputs/E3D/`).
- **Files:** `scripts/e3d_results.py` (tracks each preview, the pre-registered calls, PSNR, determinism).
- **Follow-ups:** a group that fixes the placement gets full 50-step clips on lost and kept (do-no-harm) before any
  claim.
