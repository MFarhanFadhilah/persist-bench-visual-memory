# hans_e1 - pilot: training-free fixes for the lost clip (DRAFT: commit before the first clip)

- **Owner:** (fill in)
- **Where:** everything in `notebooks/` (so the pilot changes nothing else in the repo): the notebook
  `notebooks/hans_e1_colab.ipynb`; configs `notebooks/hans_e1/screen.yaml`, `seeds.yaml`; this file.
  **Measures:** `notebooks/hans_e1/tower.py` (SAM2 position, the movement the camera does not explain),
  `scripts/camera_follow_check.py` (from `main`).
- **Cases:** `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (kept, hidden video frames 64-80) and
  `Film_Animation_vwTFMeeFads_0000017_obj_0003` (lost, hidden 60-80). Captions at `ca63fa0`, 832x480, 81 frames,
  50 steps, CFG 5. The existing seed-0 clips of both cases (Drive: `outputs/E3M/baseline/`) are the baselines.

## Step 1 - free checks (no generation)

**A. Why is the tower lost?** The earlier attention write-up reads it as a camera-following failure; `prereg/E0C.md` (2026-11-03)
measures the camera ~10 deg off the requested one, too little to push the tower out of view. On the baseline lost and kept
clips: the camera check, then `tower.py` with its CSV.

- `the object moved by itself` (largest unexplained movement >= 10 deg): the tower slides in the scene while the
  camera roughly follows. The lost clip is an object failure; attention changes are on target.
- `the camera's turn explains` (<= 5 deg): the camera moved it; E0C's field-of-view argument needs re-checking, and
  methods aimed at the object are not the first thing to try.
- In between: unclear; report both numbers, do not choose.

**B. Can a step-10 screen be trusted?** On both baseline clips, the same two checks on `tweedie_s10.mp4` and on the final
`video.mp4`. The screen is read only if, for both clips, the step-10 verdicts agree with the final ones: kept, object
present at its requested position in the hidden frames; lost, off position from the same latent frame (+-2); the
camera check's final yaw within 5 deg. If they disagree, raise `stop_after` (e.g. 15 or 20) and check again
(amendment) before screening.

## Step 2 - quick screen (stop after step 10)

`screen.yaml`, both clips: `baseline`, `src_x2_b0_8`, `src_x2_b15_25` (`scale_source_attention` x2,
steps 0-16). `seeds.yaml`: lost clip, seeds 1 and 2. Next, when its hook exists (amendment):
head-blurring guidance at two strengths (block 18 heads 5, 8, 10, 11 and block 22 head 4; chosen on the kept clip
in the earlier attention analysis, fixed now and not re-chosen).

- **Determinism check:** the seed-0 baseline equals the baseline clip's `tweedie_s10.mp4` (or differs only by encoding).
- **Primary outcome (lost clip):** `iou_visible` and `first_latent_off_position` from `tower.py`
  (baseline: off position from latent frame 4). **Secondary:** `present_hidden`, the camera check's final yaw.
- **Do no harm (kept clip):** `area_hidden` (the tracked building's total size in the hidden frames) at least 90%
  of the seed-0 baseline's, `present_hidden` = 1, and by eye the same layout.
- **Decision rule:** a setting goes to step 3 only if it moves the lost clip's primary outcome beyond the range of
  the three seeds (0, 1, 2) and passes do-no-harm. At most two settings go on.

## Step 3 - full runs (50 steps) of at most two settings, both clips (amendment with the chosen settings)

Success, as in the handoff: the lost clip keeps the tower at its requested position and the camera near the
requested one, by more than the seed-to-seed change; the kept clip keeps at least 90% of object size and looks the
same. Two clips: descriptive, "suggests" not "shows"; a positive result is a hypothesis for more cases.

## Budget

Step 1: GPU only for SAM2 (minutes). Step 2: 8 clips x 11 steps, about 1.5 h on an L4 with model loads. Step 3:
up to 4 full clips, about 2.5 h. Colab bills compute units: check the rate in Colab's Resources panel first.

## Amendments

### 2026-11-15: free checks A and B done; camera-units run added before any attention method (Hans)

**Check A (baseline finished clips; notebook cells 9-10).** Camera estimator error on the lost clip 1.5-1.6 deg
(reference, source); on the kept clip 2.0 and 7.5 deg. Lost: generated final yaw -13.9 deg (target -3.5, input
-54.4); the tracked tower moves from -0.3 deg to +28 deg (right edge) and is gone by video frame 80; overlap with
its requested position 0.84, 0.59, 0.40, 0.23, 0.11, 0.03 over latent frames 0-5; movement not explained by the
camera's turn ~7 deg at latent 5, up to 20.8 deg (frames 48-56); reading "the object moved by itself". Kept: yaw
-0.6 (target -5.4), building in place, largest unexplained movement 3.3 deg. Caveats: the tower check subtracts
only the camera's turn (pure rotation), so a sideways camera slide would also count as "unexplained"; SAM2's mask
roughly doubles around frames 36-44 (likely spilling onto nearby structure). So "object failure" is provisional
until the camera-units run below.

**Check B (step-10 previews vs finished clips).** Tower position agrees: kept present at its position in all hidden
frames in both; lost first off position at latent 5 in both, overlap over latent 0-5 nearly identical. The camera
check fails on the lost preview (no features in 42 blurry frames; yaw +113 deg). Amendment: a step-10 screen is
judged on tower position only (iou_visible, first_latent_off_position); camera readings and present_hidden for the
lost clip come from full runs only.

**Hypothesis withdrawn, pending check C.** "The output tower follows the input tower's screen motion" does not fit
the earlier F9 numbers: the lost clip's input camera turns only 0, 1.0, 1.1 deg by video frames 0, 16, 24, while the
output tower is already off position by frame 20.

**New order (replaces Step 2's order; Step 2's screen moves to Step 3).**

- **Check C (free).** tower.py now also reports the input tower's direction per frame and the first latent frame
  where each tower has moved >= 3 deg (`first_latent_output_moved`, `first_latent_input_moved`); camera_units.py
  --report gives the requested camera's sideways path over latent 0-5, for both clips.
- **Camera-units run (`units.yaml`, ~45 min with seeds).** Both clips with the requested camera's translations
  scaled by 0.1794 (prereg/E0C.md: 2.0 / 11.146) about the input camera's first pose, rotations unchanged: equal to
  main's `sampling.camera_translation_scale`, implemented as scaled copies of target_c2w.npy (camera_units.py) so
  no repo code changes. Plus the lost clip at seeds 1-2 (`seeds.yaml`). All stop after step 10.
- **Decision.** "Stays put" = the lost clip's first_latent_off_position is None, or later than every seed's (0, 1,
  2) by at least 3 latent frames, and its iou_visible is above every seed's; with the kept clip doing no harm
  (present_hidden = 1, area_hidden >= 90% of baseline_kept_step10's). If it stays put: a units problem, not memory;
  record it, stop methods on this clip, and screen the E3S candidates with tower.py for a replacement. If it still
  slides beyond the seeds: Step 3.
- **Step 3: attention screen (`screen.yaml`).** baseline, scale_source_attention x2 and x0.5 in blocks 0-8, x2 in
  blocks 15-25 (control; expected no change in position), steps 0-16, both clips, judged on tower position. An
  "anchor to input frames 0-2" mode is built only if the blocks 0-8 rows show promise. Head-blurring guidance and
  early re-noising are deferred.
