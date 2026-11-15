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
