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

### 2026-11-15 (second): check C and the camera-units run done; new working setup for Step 3 (Hans)

**Check C.** Lost: the output tower starts moving at latent 2 (direction -0.3 -> 3.2 -> 6.5 deg over latent 0-4),
the input tower only at latent 8; the output then lands on the input tower's position around latent 12-14. The
requested camera moves 3.8 units left and 5.2 forward by latent 5 (11.2 left, 10.6 forward, 23.25 units in all)
while turning < 2 deg; a left slide shifts the picture right, the tower's direction. The output tower grows 2.3x by
latent 11 (49.6k -> 113.6k px) while it keeps its size in the requested view (~50k): the model moves its camera much
closer than the requested view does. Kept: requested camera moves 12 units back; the building halves in both the
requested view and the output, so its scale matches. Each scene's unit is arbitrary (prereg/E0C.md).

**Camera-units run (step-10 previews; translations x0.1794).**

| clip | first latent off position | iou_visible | iou_hidden | output / input tower first moves |
|---|---|---|---|---|
| lost, seed 0 / 1 / 2 (x1.0) | 5 / 2 / 7 | 0.15 / 0.09 / 0.27 | 0 / 0 / 0 | 2 / 1 / 5 vs 8 |
| lost, x0.1794 | 11 | 0.38 | 0 | 8 vs 8 |
| kept, x1.0 | never | 0.49 | 0.29 | 8 vs 4 |
| kept, x0.1794 | never | 0.27 | 0.14 | 13 vs 4 |

Reading: the scaling removes the lost clip's early drift (holds position through latent 5, no longer moves before
the input, grows 1.2x not 2.3x), but from latent 8, when the input tower starts moving, the output tower slides
right along with it (3.5 -> 20.8 deg; input 4.6 -> 28 deg), leaves its position at latent 11 and is at its
requested position in no hidden frame. The kept clip is harmed: its camera barely moves back, the building stays at
~23-26k px against 12k requested, and its overlap halves. Seeds 0-2 disagree on timing but all lose the tower.

**The decision rule above gave a misleading answer.** By its letter the lost clip "stays put" (off at 11 >= 7 + 3,
iou_visible above every seed) and the kept clip passes do-no-harm (area_hidden 113,911 >= 90% of 62,155), which
would say "units problem, drop the clip". It had two gaps: it did not require the tower to be at its position in the
hidden frames, and its one-sided size test cannot catch an object that is too big. Not followed; recorded here.

**Working setup for Step 3 (fixed now, before any attention method).** Lost clip at camera x0.1794 (removes the
units-driven early drift), kept clip at x1.0 (its scale was right): one case table, `camera_units.py --build-table
... --uids <lost>`. Choosing a scale per clip after seeing results is not principled; it is a fixed input setting,
reported with every result. What Step 3 then targets: the tower dragged along with the input's turn from latent 8.

- **Seed spread at the new setup:** lost x0.1794 at seeds 1-2 (`seeds_units.yaml`) plus the camera-units seed 0.
- **Primary outcome (lost, step 10):** first_latent_off_position, iou_visible and iou_hidden (position at step 10
  matches the finished clip, check B). A setting goes on only if it beats all three seeds at the new setup on
  first_latent_off_position (by >= 3 latent frames, or never off) and on iou_hidden.
- **Do no harm (kept x1.0, two-sided):** present_hidden = 1, and iou_visible and iou_hidden each >= 90% of
  baseline_kept_step10's (0.49, 0.29); by eye the same layout.
- **Screen (`screen.yaml`, unchanged settings):** baseline, x2 and x0.5 in blocks 0-8, x2 in blocks 15-25 (control),
  steps 0-16. Now the anchoring idea can matter: from latent 8 the input moves, so its first frames differ from the
  frames read at that moment. The anchor-to-input-frames-0-2 mode is built only if the blocks 0-8 rows point that
  way.

## Step 4 — a static failure at in-range camera size (registered 15 Nov 2026, before any clip)

**Why.** Across 1,903 archive cases (Test videos excluded; `archive_camera_paths.csv`, exploratory),
ReCamMaster's invisible permanence falls with camera path length over the 21 latent poses
(Spearman -0.45; static success 90 / 82 / 80 / 31 % by path quartile, dynamic 75 / 61 / 40 / 12 %),
while GEN3C, given the same cameras, shows no trend (+0.01). In the longest quartile ReCamMaster also
loses objects that are still visible (visible permanence < 0.8 in 21 % static / 32 % dynamic, vs 3-10 %).
vwTFMeeFads_0000017_obj_0003 (path 23.2) kept the tower in 2 of 3 seeds when translations were scaled by
0.1794. So a failure counts as a memory failure only if it happens at an in-range camera size.

**Clip.** static Dev `Travel_Events_6qYUTQMay3Q_0000132_obj_0002`: path 10.4 over the 21 latent poses
(the only static Dev failure in range; the kept case 4AEMa_Zt4_4_0000007_obj_0000 is 12.5), net move
+10.2 forward. Guangzhao's ReCamMaster score: invisible permanence 0, "tracked but rejected" (SAM2
tracked, the judge rejected), so the screen below decides whether the object is really lost.

**Settings.** As E0: 50 steps, CFG 5.0, 832x480, 81 frames, prompt = caption_final from
data/cases/captions.csv, poses relative to the first input pose. Two conditions:
`camera_translation_scale` 1.0 and 0.1794 (prereg/E0C.md's factor). Seeds 0, 1, 2. 6 clips.

**Measured per clip.**
(a) camera follows: generated final yaw closer to the target than to the input
(scripts/camera_follow_check.py; valid only where its error on this case's reference and source videos
is small next to the target-input gap), and the object's tracked position overlaps the requested one
over the visible latent frames;
(b) object lost: in the hidden frames the object is absent or clearly changed (tracked area at most
50 % of its visible-frame average, or an identity change shown with the frames).
A seed is "lost" if (a) and (b) hold, "kept" if (a) holds and (b) does not, "camera failure" if (a) fails.

**Decision rule** (majority of the 3 seeds per condition):

| at 1.0 | at 0.1794 | reading |
|---|---|---|
| kept | any | the CSV failure was the judge or the seed; no in-range static Dev failure is left: plan B is the dynamic YMZwrwxbEsA_0000002_obj_0001 (path 5.4), which is Jiwon's E3S: tell her, don't run it |
| lost | kept | another camera-size failure; supports the archive trend |
| lost | lost | memory-failure candidate at in-range camera size: the replacement for vwTFM |
| camera failure | - | reported as a camera failure; not used for memory claims |

**Reporting.** Counts per condition (n = 3 seeds, one static case); "suggests", never "significant";
every figure states n, subset and seed.

**Budget.** 6 clips on an L4 on Colab, as in the pilot (about 2.5 h per 4 full clips; Colab bills compute units: check the rate in Colab's Resources panel first). Stop if a clip fails to generate twice.

**Not done.** No tuning on Test. The archive check is exploratory and is reported as such.

Known risks (added 15 Nov, before any clip). The tracked object (object_name: tree) is the small slender tree with pinkish-mauve blossoms beside the path, at the centre of the view beyond the low white-flowered shrubs. It matches the caption’s “slender tree with bright pink flowers lining the concrete path”, confirmed from the reference mask outline at frame 40. It is not the large purple-blossom tree whose branches overhang the top-left of frames 0–40, though their blossoms look alike. In the reference it stays central and grows from frame 60 to 80 as the camera moves forward (net forward +10.2). The caption names stone ruins and a shelter as “the main subjects”, so the generated view may favour them (as the E3S YMZw clip followed the person its caption emphasised). A judge may confuse the tree with the overhanging purple tree or others nearby (PersistBench Supp. C.2), which may explain the CSV’s “tracked but rejected”. The screen tracks the masked region, not the name. Rule (a) is judged by eye as well as by camera_follow_check.py, whose rotation error can hide a 10–25° drift (E3S Ll9U). If the tree leaves the view before the hidden window while the input still shows it, the seed counts as “camera failure”, not “lost”.

Result (15 Nov, after the 6 clips; eye calls by Hans, not blind). Camera follows and tree kept: 1.0·s2, 0.1794·s2. Camera failure: 1.0·s0 (forward overshoot, ends zoomed into the bush), 1.0·s1 (left drift, zoom), 0.1794·s0 (left drift, invented foliage), 0.1794·s1 (left/down drift, branch occlusion). No seed lost the tree while the camera followed. Majority per condition: camera failure at both factors → reported as a camera failure, not used for memory claims. At 1.0 the tree grows 1.8–2.9× in the hidden frames (forward overshoot); at 0.1794 0.9–1.3×, but 2 of 3 seeds still drift. The automatic screen alone passed all 6 (yaw closer to target than input; tracker present), and the eye check overruled it in 4. Guangzhao’s failure for this case (“tracked but rejected”) does not reproduce as memory loss. n = 3 seeds per condition, one static case: suggests, not proves.

## Step 5 — a short-path static failure, camera following (registered 15 Nov 2026, before any clip)

**Question.** When the camera path is short and the camera follows, does ReCamMaster still lose a static object
during the hidden frames? Step 4 (6qYUT, path 10.42) gave camera failures, so it could not answer this.

**Case.** `People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001` (static; object: the low cream-coloured building beside the
pink lodge, confirmed from the frame-0 mask). Chosen from `short_path_failures.csv` as the shortest path (3.97) with
almost no net forward motion (-0.10). Archive scores: ReCamMaster visible 1.0 / invisible 0.0; GEN3C invisible 1.0.
Backup: `Travel_Events_NUIUeDoy7SI_0000084_obj_0006`, used only if VmhpQ gives a majority of camera failures.
gGWW9 excluded (`contrast_cases.csv`: tracked but rejected).

**Media.** `notebooks/hans_e1/prepare_spare.py` (team `prepare_case`; only the dev/test table check skipped). Hidden
frames 64-80 (from case.json). Visibility labels rebuilt from the Hugging Face annotations, not checked against a
real label file for this case.

**Caption.** `step5_caption.txt` (161 words), drafted by Claude from video frames using
`data/cases/caption_instruction.txt`, checked against the video by Hans, written before any generation. Mentions the
building once, plainly. Differs from the Gemini method used for the 34 cases and from PersistBench's own captioner.

**Settings.** The same sampling settings as step 4 (`step4.yaml`), in a separate `step5.yaml` with its own experiment
name and a one-row case table under `notebooks/hans_e1/`; translation scale 1.0 only (the path is already well inside
ReCamMaster's training range), seeds 0, 1, 2. GPU: L4 on Colab, about 35 min per clip.

**Screen and calls.** Same as step 4. (a) camera follows: by eye plus `camera_follow_check.py`; (b) object lost in
the hidden frames by SAM2 tracking from the input mask. Each clip is called kept, lost or camera failure; the eye
overrules the automatic screen.

**Reading the outcome.**
- 2 or 3 of 3 "lost" with the camera following -> a real memory failure at the right camera scale; this becomes the
  study's failure clip.
- 2 or 3 of 3 "kept" -> the archive failure does not reproduce with our caption and seeds; report that, and do not go
  on to the backup.
- 2 or 3 of 3 "camera failure" -> run the backup NUIUe with the same rules.
- Any other split -> report as mixed; no backup.

Result (15 Nov 2026, after the 3 clips; eye calls by Hans, not blind). Scale 1.0: s0 camera failure (drifts left and
low; building still visible), s1 camera failure (pans left; building still visible), s2 lost, borderline (camera
mostly follows, tilts up slightly less than the reference; the cream building is replaced by a snow slope with a dark
artifact in frames 64-80). Majority camera failure, so the backup was run.

**Backup (registered 15 Nov 2026, before any NUIUe clip).** Case `Travel_Events_NUIUeDoy7SI_0000084_obj_0006`
(static; object: pillar; path 5.93, net forward +0.69; hidden frames 61-80 from case.json). Caption
`step5b_caption.txt`, drafted by Claude from video frames and checked by Hans; mentions the pillars once. Everything
else identical to Step 5: scale 1.0, seeds 0-2, same screen and calls (`step5b.yaml`, `step5b_cases.csv`,
`step5b_nuiue.ipynb`).
Reading:
- 2 or 3 of 3 "lost" with the camera following -> the study's failure clip.
- 2 or 3 of 3 "kept" -> does not reproduce.
- 2 or 3 of 3 "camera failure" -> stop; report that short-path static cases also fail on the camera.
- Any other split -> mixed.

No further backups.

Result (15 Nov 2026, after the 3 NUIUe clips; eye calls by Hans, not blind). Scale 1.0: s0 camera failure (pans too
far right and forward; pillar off the left edge by frame 31), s1 kept, s2 kept. Majority kept: the archive failure
does not reproduce. No further backups; study closed. Note: 3 of 6 clips were camera failures at paths 3.97 and 5.93,
inside the training range; VmhpQ s2 is the only clip lost with the camera roughly following. n = 3 seeds per case,
two static cases: suggests, not proves.

## Depth check (registered 16 Nov 2026, before any depth is computed) (Hans)

**Question.** Across the archive, does camera path / scene depth predict ReCamMaster's hidden-object failures better
than path length alone? ReCamMaster was trained on camera moves of 1/4 to 1x the camera-to-subject distance, with
subjects within 10 m (ICCV 2025 supplement), and never sees depth. If it reads camera moves relative to the scene,
path / depth should do better; if it reads them in absolute metres, path alone should do as well. The answer decides
the fix: a per-scene, depth-based translation scale (ParaScale-style) or a single constant.

**Data.** The 1,903 archive cases of `archive_camera_paths.csv` (Test videos excluded; path over the 21 latent poses,
ReCamMaster's and GEN3C's scores already joined). One image per case: the first frame of the input video
(`extract_first_frames.py`; video frame 0 = the first of PersistBench's 81 sampled frames for every video length),
1024x768, with the case's `cam_intrinsic` (`intrinsics.csv`). The archive holds no depth maps.

**Method** (`depth_check.py`, notebook `depth_check.ipynb`).
- Depth: Depth Pro (apple/ml-depth-pro at commit 9e65e4d, weights `depth_pro.pt`), run once per image; its metric
  depth is rescaled to the case's own fx (Depth Pro's depth is proportional to the focal length used). Its own focal
  estimate is kept only as a sanity column.
- One depth per case, inside the band of frame 0 that ReCamMaster sees (cover-resize to 832x480, centre crop: rows
  88-679 of 768, all columns), finite and positive pixels only. **Primary: the 20th-percentile depth** (as ZeroNVS).
  Secondary: the median depth (as ParaScale), and the median depth inside the case's frame-0 input object mask (only
  where >= 50 mask pixels fall inside the band).
- Predictors: path (baseline) and path / depth for each of the three depths.

**Primary outcome and decision rule.** Spearman correlation of each predictor with `rcm_inv` (ReCamMaster's hidden
permanence) over all cases with a valid primary depth. Gain = |rho(path / depth_p20, rcm_inv)| - |rho(path,
rcm_inv)|, on the same cases; paired bootstrap 95% interval (2,000 resamples of cases, seed 0).
- **Better** if the gain is >= 0.05 and the interval's lower end is > 0: path / depth predicts better; the next
  step is the depth-normalised scale (E3).
- Otherwise **not better**: no evidence that depth matters beyond path; a single constant stays the honest fix.

**Reported but not deciding.** The same for the two secondary depths, and per subset (static, dynamic); correlations
with `rcm_vis`; GEN3C's `gen3c_inv` as the control (expected near 0 for every predictor, as for path: +0.006).

**Limits.** Monocular depth on one frame per case; the archive's poses are ViPE metric but the depth is Depth Pro's,
so their scales can disagree case by case. Correlations, not causes. The baseline correlation (-0.449) was seen
before this registration; the depth-based predictors were not.

### Depth check — result (16 Nov 2026) (Hans)

Registered verdict: **NOT BETTER**. Dividing the camera path by the scene's 20th-percentile depth (Depth Pro, in the
band ReCamMaster sees) does not predict ReCamMaster's losses better than the path alone. Spearman with rcm_inv:
path −0.449; path ÷ depth_p20 −0.484; gain +0.035, 95% CI [−0.003, +0.070]. The rule needed a gain ≥ 0.05 with a
CI that excludes 0, and neither condition holds. The gain doesn't hold up within subsets either (static −0.053,
dynamic −0.097). For GEN3C the ratio does worse (−0.084). Conclusion: E2 uses the absolute camera path, not a
depth-normalised one.

Full output of `depth_check.py compare`:
```
hans_e1 depth check: 1903 of 1903 archive cases have a depth row (1903 rows in depth_stats.csv); Depth Pro focal estimate / given fx: median 1.14

Spearman correlation (negative = larger value, lower score):
  predictor                    subset       n  rcm_inv  rcm_vis gen3c_inv
  path                         all       1903   -0.449   -0.280    +0.006
  path                         static     945   -0.472   -0.263    -0.034
  path                         dynamic    958   -0.526   -0.309    +0.054
  path / depth_p20 (primary)   all       1903   -0.484   -0.311    -0.084
  path / depth_p20 (primary)   static     945   -0.419   -0.222    -0.141
  path / depth_p20 (primary)   dynamic    958   -0.429   -0.372    -0.056
  path / depth_median          all       1903   -0.493   -0.309    -0.092
  path / depth_median          static     945   -0.395   -0.209    -0.157
  path / depth_median          dynamic    958   -0.449   -0.386    -0.066
  path / object depth          all          0     +nan     +nan      +nan
  path / object depth          static       0     +nan     +nan      +nan
  path / object depth          dynamic      0     +nan     +nan      +nan

Gain = |rho(path/depth, rcm_inv)| - |rho(path, rcm_inv)| on the same cases, paired bootstrap (2000 resamples, seed 0), 95% interval:
  path / depth_p20 (primary)   all      n= 1903  gain +0.035  [-0.003, +0.070]
  path / depth_p20 (primary)   static   n=  945  gain -0.053  [-0.108, -0.000]
  path / depth_p20 (primary)   dynamic  n=  958  gain -0.097  [-0.141, -0.051]
  path / depth_median          all      n= 1903  gain +0.044  [+0.005, +0.082]
  path / depth_median          static   n=  945  gain -0.077  [-0.135, -0.020]
  path / depth_median          dynamic  n=  958  gain -0.078  [-0.119, -0.032]
  path / object depth          all      n=    0  gain +nan  [+nan, +nan]
  path / object depth          static   n=    0  gain +nan  [+nan, +nan]
  path / object depth          dynamic  n=    0  gain +nan  [+nan, +nan]

Pre-registered verdict (primary measure, all cases): NOT BETTER: path / depth does not beat path alone by the registered margin (gain +0.035, needs >= 0.05 with the interval above 0).
```

### Exploratory, NOT pre-registered: path and depth as separate predictors (16 Nov 2026) (Hans)

This analysis came after the verdict above and doesn't change it. Logistic regression of success (rcm_inv ≥ 0.5,
the same success as archive_check_summary.txt) on log path, log depth_p20 and forward motion (the camera ends further
forward than it started). The pooled model also includes subset. Path and depth coefficients are log-odds per
doubling; forward is log-odds for forward vs. not.
- ReCamMaster (pooled): path −1.35, depth +0.26, forward −1.15.
- GEN3C (pooled): path −0.13, depth +0.38, forward −0.46.

Reading: ReCamMaster's losses follow the absolute size of the camera move. A depth-relative reading would need a
depth coefficient of about +1.35, and it is +0.26. Depth helps both models by a similar amount, so it looks like
general scene difficulty rather than something specific to ReCamMaster. Forward motion hurts ReCamMaster much more
than GEN3C. This is a hypothesis for later work, not a result.

Output of the regression cell:
```
median depth_p20 (m): static 3.96, dynamic 1.98
Spearman of depth_p20 with rcm_inv: all +0.158, static -0.019, dynamic +0.034

Logistic regression of success on log path, log depth, forward (+ subset when pooled). Coefficients per
doubling: x ln2. 'absolute' predicts depth ~ 0; 'relative' predicts depth ~ -path (the ratio).

outcome    subset       n            path x2           depth x2 forward p(depth=0)  p(sum=0)  reading
rcm_kept   all       1903  -1.35 [-1.50,-1.21]  +0.26 [+0.15,+0.36]   -1.15   2.62e-06  9.11e-42  neither cleanly
rcm_kept   static     945  -1.59 [-1.83,-1.36]  +0.20 [+0.04,+0.36]   -1.19     0.0165  5.42e-27  neither cleanly
rcm_kept   dynamic    958  -1.18 [-1.36,-1.00]  +0.33 [+0.18,+0.49]   -1.18   1.57e-05  3.72e-15  neither cleanly
gen3c_kept all       1903  -0.13 [-0.24,-0.02]  +0.38 [+0.26,+0.50]   -0.46   1.89e-10   0.00108  neither cleanly
gen3c_kept static     945  -0.23 [-0.39,-0.08]  +0.35 [+0.20,+0.51]   -0.59   9.32e-06     0.223  relative (fits the ratio)
gen3c_kept dynamic    958  +0.00 [-0.16,+0.17]  +0.43 [+0.24,+0.61]   -0.31   5.54e-06   0.00046  neither cleanly
```

## E2 — camera-scale fix on six clips (registered 16 Nov 2026, before any E2 clip) (Hans)

**Hypothesis.** ReCamMaster loses objects when the requested camera path is longer than anything it saw in
training (at most 10 m, ICCV supplement). Shortening the path should keep the object at its requested position.

**Clips (6).** Path length in dataset units in brackets. Kept clip, used as the do-no-harm check:
People_Blogs_4AEMa_Zt4_4_0000007_obj_0000 (12.49). Failure clips:
- Film_Animation_vwTFMeeFads_0000017_obj_0003 (23.25)
- Travel_Events_yd5rmt7dn0s_0000035_obj_0001 (47.16)
- Travel_Events_6qYUTQMay3Q_0000132_obj_0002 (10.42)
- People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001 (3.97, step5_cases.csv)
- Travel_Events_NUIUeDoy7SI_0000084_obj_0006 (5.93, step5b_cases.csv)

**Settings.**
- x1.0: the requested camera as given.
- x0.1794: every translation multiplied by 0.1794.
- cap10m: each translation multiplied by min(1, 10 / path), computed per case. That gives factors of about 0.80,
  0.43, 0.21 and 0.96 for 4AEMa, vwTFM, yd5rm and 6qYUT.

VmhpQ and NUIUe have paths under 10 m, so the cap leaves them unchanged. Their cap10m result is their x1.0 clip,
not a second generation. Rotations are never changed. Poses are relative to the first input pose. Only
input-view information is used (AGENTS.md rule 12).

**Run.** Seeds 0, 1 and 2. Every clip stops after step 10 of 50 (hooks.tweedie.stop_after: 10). 832×480, 81
frames, CFG 5. 48 clips in total. Configs: e2_x1.yaml, e2_fixed.yaml, e2_cap.yaml. Notebook: e2_colab.ipynb.

**Primary outcome.** tower.py on each clip. SAM2 is prompted with the input's source_mask at frame 0. The
reference_mask is used for evaluation only. A clip-seed counts as *in place* when present_hidden ≥ 0.5 and
iou_hidden ≥ 0.15.

**Decision rule** (applied by e2_read.py):
- A setting **helps** if, across the 5 failure clips × 3 seeds = 15, it has at least 4 more clip-seeds in place
  than x1.0.
- It **does no harm** if the kept clip is in place in at least 2 of its 3 seeds, and the kept clip's mean
  iou_hidden is at least 90% of x1.0's.
- A setting passes if it both helps and does no harm. Among the settings that pass, the one with the most
  failure clip-seeds in place goes on to full 50-step runs. On a tie, cap10m goes on, because it leaves in-range
  cameras untouched.
- If neither setting passes, no camera-scale fix goes to full runs.
- If any check is missing, the verdict is incomplete and must not be used.

**Limits.**
- Judging at step 10 was validated on 2 clips only (check B). A winner must be confirmed with full runs before any
  claim.
- The reference mask comes from the requested camera, so "in place" means "matches the requested view". That is
  what PersistBench scores.
- Six clips can only screen. This is not an estimate of an effect size.

**Budget.** About 48 × 9.5 min ≈ 7.5 h on an L4, ≈ 15–17 Colab units. Stop if units fall below 25.

### E2 amendment (16 Nov 2026, before any E2 clip) (Hans)
The cap is applied as 10 in the case's own pose units (the path measured by camera_units.path_table).
Calling it "10 m" assumes those units are metres. That holds if the archive poses are ViPE metric, as the
Depth check section states, but prereg/E0C.md says PersistBench translations are not metres. The setting
and the decision rule are unchanged either way: E2 tests "shorten requested paths longer than 10 units to
10". If the units are not metres, a positive result supports a length threshold but not the link to
ReCamMaster's 10 m training range.

## E2 — result (16 Nov 2026) (Hans)

All 48 clips were made and checked: x1.0 18, x0.1794 18, cap10m 12. For VmhpQ and NUIUe, cap10m reuses their x1.0
clips, as registered. Verdict from e2_read.py, applying the registered rule: **neither setting passes, so no
camera-scale fix goes to full runs.**
- x0.1794: failure clip-seeds in place 6/15, against 1/15 for x1.0 (gain +5, needed +4), so it **helps**. But the
  kept clip is in place in only 2/3 seeds, with mean iou_hidden 0.26 against x1.0's 0.35 (needed ≥ 0.315), so it
  **harms** the kept clip.
- cap10m: 2/15 (gain +1), so it **does not help**. The kept clip is in place 3/3, with iou_hidden 0.35 (no harm).

In place per clip (of 3), as x1.0 / x0.1794 / cap10m: 4AEMa (kept) 3/2/3, vwTFM 0/2/0, yd5rm 0/1/1, 6qYUT 0/1/0,
VmhpQ 1/2/1, NUIUe 0/0/0.

### Exploratory, NOT pre-registered: observations from the E2 checks
- vwTFM at x0.1794: in place in seeds 1 and 2 (iou_hidden 0.35, 0.26), with iou_visible 0.74 and 0.84, against
  0.09–0.27 at x1.0. Shrinking fixes this clip, but the cap's ×0.43 does not. The kept clip, with a path of 12.5,
  is harmed by the same shrink: iou_visible about 0.47 at x1.0 against about 0.30 at x0.1794. Any cap that leaves
  the kept clip alone cannot shrink vwTFM enough, so path length alone does not set the right camera size.
- Three of the five failure clips are off position while still visible at x1.0: iou_visible is yd5rm 0.00
  (off from latent 1), VmhpQ 0.03–0.07, NUIUe 0.04–0.08. For these, the failure is not one of memory for an object
  that has left the view. yd5rm's 0.00 may also be a tracking failure; its tower masks are unchecked.
- Determinism: the kept clip's x1.0 seed 0 against the old baseline tweedie_s10.mp4 gives PSNR 26.76 dB (worst
  frames 69–77), which is not identical. Prompt, seed and camera are the same, so the likely cause is the Colab
  environment (Python 3.13, newer packages); this is unverified. Comparisons within E2 share one environment and
  are valid. Exact comparisons with clips from earlier sessions are not.

### E2 diagnostic — exploratory, NOT pre-registered (16 Nov 2026) (Hans)
Cells 13-16 of e2_colab.ipynb, on the E2 clips, with no new generation:
- Placement at x1.0, judged on the visible frames: VmhpQ, NUIUe and yd5rm are off position while the object is
  still in view (iou_visible 0.00-0.08). 6qYUT is mostly "lost after view". vwTFM is off position in 2 seeds and
  lost after view in 1.
- Mask sheets (seed 0): at x1.0, yd5rm's scene breaks down into fog by frame 16 (path 47). At x0.1794 it survives,
  and the building is near its requested position by frames 64-80. vwTFM at x1.0 starts right, then the tower
  slides off and smears. VmhpQ's container is tracked and present in every frame, but offset from its requested
  position from frame 0 on. The camera check is meaningless where the scene broke down (yaw -176 deg for yd5rm s1,
  -127 deg for vwTFM s1).
- Frame 0 is a copy of the input, not the requested view. Generated frame 0 against input frame 0 is 28-32 dB at
  step 10 and 32-36 dB in the full 50-step clips (E3M, E3F and step 4/5/5b baselines). Against the requested
  frame 0 it is 10-17 dB. The requested camera starts at the input's position (shift 0.0), turned 1.1-12.1 deg.
  Ranked by object overlap at frame 0 if the clip copies the input: vwTFM 0.84, 4AEMa 0.37, 6qYUT 0.23,
  VmhpQ 0.13, NUIUe 0.04, yd5rm 0.00. The three lowest are exactly the three "never placed" clips.
- Reading: ReCamMaster, run with poses relative to the first input pose, appears to start every clip at the input
  view. Where the requested first view puts the object elsewhere, the clip is off position from frame 0, whatever
  the model remembers. Six clips, so this is a lead, not a result. Whether ReCamMaster's training trajectories
  always start at the input pose is unverified (TODO: check its dataset code).

## Start check (registered 16 Nov 2026, before any start offset is computed) (Hans)
**Question.** Across the archive, does a requested camera that starts away from the input view predict
ReCamMaster's failures beyond the camera path, and does it do so specifically for ReCamMaster?
**Data.** The 1,903 cases in archive_camera_paths.csv (Test videos already dropped), with rcm_inv and gen3c_inv
from per_case_scores.csv.
**Measures** (start_check.py measure, from the archive's own files):
- start_turn_deg and start_shift: the reference camera's first pose, seen from the input camera's first pose.
- start_overlap: IoU of the input and reference object masks at frame 0, inside the band ReCamMaster sees
  (cover-resize to 832x480, centre crop: rows 88-679 of 768). A case is dropped when its input object is not in
  that band at frame 0.
**Primary analysis** (start_check.py compare): logistic regression of success (inv >= 0.5) on log path, forward
(net_forward > 0), subset (static) and start_overlap. It is fitted separately for ReCamMaster and GEN3C. The
statistic is the start_overlap coefficient: log-odds from overlap 0 to overlap 1, with a 95% Wald CI. The difference
(ReCamMaster minus GEN3C) gets a 95% CI from a paired bootstrap over cases (2,000 resamples, seed 0; resamples whose
fit does not converge are skipped and counted).
**Decision rule.**
- CONFIRMED (ReCamMaster-specific): ReCamMaster's CI lies above 0, AND the difference CI lies above 0.
- GENERAL: only ReCamMaster's CI lies above 0. Both models are hurt, so it is a property of the cases.
- NOT SUPPORTED: otherwise.
**Reported without a rule:** the share of cases with start_overlap < 0.3, overall and per subset; success rates in
start_overlap bins <0.1, 0.1-0.3, 0.3-0.5 and >=0.5, per subset, with each bin's median path; the Spearman
correlation of start_overlap with path and with start_turn_deg.
**Consequence.**
- If CONFIRMED: from now on, results are reported split at start_overlap 0.3. The next experiment tests how the
  requested start is given to ReCamMaster, for example poses relative to the requested camera's own first pose.
- If NOT SUPPORTED: the six-clip pattern is treated as chance, and the work goes back to memory and camera size.
**Limits.** Observational, so start_overlap may stand in for other scene properties; the GEN3C contrast is the
control. "Success" is PersistBench's object permanence score, and how much it depends on the object's position
is unverified (TODO: read the scorer).

### Start check — result (16 Nov 2026) (Hans)
Registered verdict: **GENERAL**. ReCamMaster's start_overlap coefficient is +0.43 [+0.02, +0.85], so its CI is
above 0. But the ReCamMaster − GEN3C difference is −2.94, bootstrap CI [−3.76, −2.22] (2,000 resamples, 0
skipped), entirely below 0. GEN3C's coefficient is +3.38 [+2.71, +4.04]. 1,903 cases, none dropped. start_shift
is 0 for every case. start_turn median 6.8 deg (5–95%: 1.3–25.8). 50.9% of cases have start_overlap < 0.3
(static 43.3%, dynamic 58.4%). start_overlap vs path: Spearman +0.035. Full output: start_check_result.txt.

**Amendment: consequence of GENERAL** (the registration named none; decided after seeing the result, so it is
recorded as such). A poor start is not a ReCamMaster-specific explanation of its failures. It is a strong predictor
of GEN3C's (static success 0.65 at overlap < 0.1 against 0.95 at ≥ 0.5). ReCamMaster results are not split by start
overlap. The start-convention experiment is dropped.

**Exploratory reading.** ReCamMaster copies the input's first frame (E2 diagnostic), so the requested start barely
affects its PersistBench score. GEN3C renders the requested view from a 3D reconstruction of the input, so it is
hurt where the requested first view sees less of what the input's first frame covers. The E2 "never placed"
pattern came from tower.py's overlap with the reference mask, which penalises a frame-0 offset directly.
PersistBench's object permanence (VLM-judged) evidently does so much less. E2's outcome measure therefore does not
match the benchmark's. E2's verdict stands as registered, but any future screen should be checked against
PersistBench's own scorer.

### Start vs motion continuity — exploratory, NOT pre-registered (16 Nov 2026) (Hans)
start_motion.py, on Guangzhao's official tier-B scores (per_case_scores.csv, not committed), 1,903 cases. The
start_overlap coefficient is from OLS of each score on log path, forward, subset and start_overlap (overlap 0 → 1):
ReCamMaster mc_vis +0.379 [+0.352, +0.407], mc_inv +0.152 [+0.112, +0.192] (25.7% null), op_inv +0.058
[+0.000, +0.116]. GEN3C mc_vis +0.288 [+0.262, +0.314], mc_inv +0.221 [+0.188, +0.253] (4.3% null), op_inv +0.286
[+0.240, +0.333]. ReCamMaster's visible motion continuity runs from 0.43 / 0.47 (dynamic / static, overlap < 0.1)
to 0.67 / 0.77 (overlap ≥ 0.5).

Reading. The benchmark's position metric (motion continuity: SAM2 centre distance) penalises a poor start for
ReCamMaster, even though its permanence (VLM judge) barely does. tower.py's "in place" tracks motion continuity, so
E2's "never placed" clips do lose benchmark points. Part of the effect is general (GEN3C +0.29), and whether
ReCamMaster's excess is significant is untested. This qualifies the start check's amendment: ReCamMaster results are
still not split by start overlap for permanence, but its motion continuity should be reported with start overlap as
a covariate.

Consequence for screens: from now on, a screen of a memory or camera-size fix uses cases with start_overlap ≥ 0.5
(from start_offsets.csv), so that ReCamMaster's frame-0 copy does not decide the outcome. Of the E2 clips only vwTFM
(0.84) qualifies.

## E2C — camera size on clean cases (registered 16 Nov 2026, before any E2C clip) (Hans)
**Why.** E2 mixed three problems in its five failures. Three of them were decided by ReCamMaster's frame-0 copy of
the input (start overlap < 0.3; see "Start vs motion continuity"). E2C asks E2's question on cases where the
requested start sits on the input view, so the result reflects camera size, not the start.
**Cases (18).** From select_cases.py (seed 5787): e2c_selection.csv, with any swaps marked. Rules: static;
start_overlap ≥ 0.5; one case per source video; no video shared with E2's six. 12 failures (rcm_inv < 0.5,
gen3c_inv ≥ 0.5), 2 per cell of path (≤10, 10–25, >25) × direction (forward, backward). 6 kept cases
(rcm_inv ≥ 0.5), 1 per cell. Table: e2c_cases.csv. Prompts: e2c_captions.csv, drafted by Claude Code from the
input video only and reviewed by Hans.
**Settings.**
- x1.0: the requested camera as given.
- x0.1794: every translation ×0.1794.
- fwd0.1794: only the forward part (z in the input camera's first-pose axes) ×0.1794; sideways, vertical and
  rotations unchanged.
**Run.** Seeds 0 and 1. Every clip stops after step 10 (hooks.tweedie.stop_after: 10). 832×480, 81 frames, CFG 5.
108 clips. Configs: e2c_x1.yaml, e2c_fixed.yaml, e2c_fwd.yaml. Notebook: e2c_colab.ipynb.
**Primary outcome.** As E2: tower.py, SAM2 prompted by source_mask, reference_mask used for evaluation only.
A clip-seed is in place when present_hidden ≥ 0.5 and iou_hidden ≥ 0.15.
**Decision rule** (e2c_read.py):
- A setting HELPS if, over the 24 failure clip-seeds, it has at least ceil(25% × 24) = 6 more in place than x1.0.
- It does NO HARM if, over the 12 kept clip-seeds, it has at most 1 fewer in place than x1.0 AND their mean
  iou_hidden is ≥ 90% of x1.0's.
- Among the settings that pass both, the one with the most failure clip-seeds in place goes to full 50-step runs.
  On a tie, fwd0.1794 goes, because it changes less of the requested camera.
- If neither passes, no camera-size fix goes to full runs.
- If any check is missing, the verdict is not final.
- Reported without a rule: in-place counts per selection cell.
**Limits.**
- Step-10 judging was validated on 2 clips.
- The tower measure tracks PersistBench's motion continuity (exploratory evidence), not its permanence.
- Static cases only.
- The failure/kept roles come from Guangzhao's runs (other prompts). The rule compares against our own x1.0, so a
  "failure" that is in place at x1.0 simply cannot gain.
- With 18 cases and 2 seeds, this is a screen, not an estimate of an effect size.
**Budget.** About 108 × 9.5 min ≈ 17 h on an L4, ≈ 33 Colab units. Stop if units fall below 15.

## E2C — result (17 Nov 2026) (Hans)
All 108 clips made and checked; nothing missing. Registered verdict (e2c_read.py): **no setting passes, so no
camera-size fix goes to full runs.**
- x0.1794: failures in place 8/24 against 4/24 for x1.0 (gain +4, needed +6), so it does not help. Kept cases in
  place 5/12 against 8/12, mean iou_hidden 0.22 against 0.26, so it harms.
- fwd0.1794: failures 5/24 (+1), so it does not help. Kept cases 10/12, iou_hidden 0.31, so no harm.

### Exploratory, NOT pre-registered: E2C by selection cell
Clip-seeds in place, as x1.0 / x0.1794 / fwd0.1794:
- Failures: 10–25 forward 0/4/1; >25 forward 0/2/0; ≤10 forward 0/0/1; 10–25 backward 3/0/2; ≤10 backward 1/1/1;
  >25 backward 0/1/0.
- Kept: 10–25 forward 1/0/1; >25 forward 1/1/1; the others 2/2/2, 2/1/2, 1/0/2, 1/1/2.

Reading: the full shrink fixes forward moves with paths over 10 (0/8 → 6/8) and breaks backward 10–25 ones (3/4 →
0/4). Shrinking only the forward component does not reproduce the gain (1/8), so what hurts on long forward moves
is not the forward component alone. A conditional rule (×0.1794 only for forward moves with a path over 10) would
have passed E2C's rule on these cases. It was chosen after seeing the results, though, so it must be registered and
tested on fresh cases before it counts.

## S1 — start-view fix (registered 17 Nov 2026, before any S1 clip) (Hans)
**Why.** ReCamMaster copies its source video's frame 0 (E2 diagnostic), but the requested camera starts turned
1–12 deg away from the input camera with no shift (start check: shift 0 in all 1,903 cases). On cases with a poor
start, this costs PersistBench's position metric (Start vs motion continuity: ReCamMaster mc_vis +0.38 from overlap 0
to 1). The literature review found no published training-free calibration for ReCamMaster. Re-anchoring the
conditioning view (cf. CamTrol++'s warp-then-generate) was the best-matched lever.
**Method** (start_fix.py; training-free; uses only the input video, its masks and cameras, and the requested camera).
A pure rotation moves the image by the homography H = K R K⁻¹, so no depth is needed. The border opened by the turn
is filled by repeating the edge pixels.
- frame0: the source's frame 0 and its mask are turned to the requested start view; cameras unchanged.
- rotate: every source frame and mask is turned, and the input cameras are rotated to match (c2w_i · R), so the
  requested path, seen from the new input start, begins with no turn.
- x1.0: the input as given, regenerated in the same environment as the variants.
**Cases (6).** Poor start (start_overlap): 4AEMa 0.37, 6qYUT 0.23, VmhpQ 0.13, NUIUe 0.04. Good-start controls:
vwTFM 0.84, sjaI08 0.81. Prompts are exactly those used in E2 and E2C. yd5rm is excluded: its scene breaks down at
x1.0 for path reasons.
**Run.** Seeds 0 and 1. Step 10. 832×480, 81 frames, CFG 5. 36 clips. Configs: s1_x1.yaml, s1_frame0.yaml,
s1_rotate.yaml. Notebook: s1_colab.ipynb.
**Gate (before any generation).** On the poor-start cases, the mean frame-0 IoU between the turned input mask and the
requested-view mask must rise by at least +0.20 over the original. If it does not, stop: the rotation convention is
wrong.
**Primary outcome.** tower.py, with SAM2 prompted by each setting's own frame-0 source mask. iou_visible: the overlap
with the requested position while the object is in view, which tracks motion continuity.
**Decision rule** (s1_read.py):
- A variant WORKS if, on the 8 poor-start case-seed pairs, its iou_visible beats x1.0's in at least 6 AND the mean
  gain is at least 0.05.
- It does NO HARM if (i) its poor-start hidden-frame in-place count (present_hidden ≥ 0.5, iou_hidden ≥ 0.15) is at
  most 1 below x1.0's, and (ii) on the 4 control clip-seeds its mean iou_visible is at least 90% of x1.0's and its
  in-place count is at most 1 below.
- If both variants pass, the larger mean gain is adopted. Within 0.01 of each other, rotate is adopted.
- If neither passes, no start fix is adopted.
- If any check is missing, the verdict is not final. If the x1.0 cell cannot be completed for budget reasons, the
  E2/E2C x1.0 clips stand in for the missing ones, and the result says so.
**Limits.**
- Step-10 judging.
- tower.py's iou_visible approximates motion continuity; permanence is not measured.
- 6 cases and 2 seeds make this a screen.
- The repeated-edge border is visible in the turned input.
**Budget.** About 36 × 9.5 min ≈ 6 h on an L4, ≈ 11–12 Colab units.

### S1 amendment (20 Nov 2026, before any S1 clip) (Hans)
- **frame0 is dropped.** The literature review (first handoff, Challenge 2) warns that replacing only the source's
  frame 0 can create a jump against frame 1 and change apparent motion. S1 now compares two settings, x1.0 and
  rotate, at 6 cases × 2 seeds = 24 clips. s1_frame0.yaml is removed.
- **Decision rule, as now applied by s1_read.py:** rotate WORKS if, on the 8 poor-start case-seed pairs, its
  iou_visible beats x1.0's in at least 6 AND the mean gain is at least 0.05. It does NO HARM if (i) its poor-start
  hidden-frame in-place count is at most 1 below x1.0's, and (ii) on the 4 control clip-seeds its mean iou_visible is
  at least 90% of x1.0's and its in-place count is at most 1 below. Rotate is adopted if it works and does no harm.
  The gate, cases, seeds, step-10 judging and limits are unchanged.
- **Budget:** about 24 × 9.5 min ≈ 3.8 h on an L4, ≈ 8 Colab units plus setup. This replaces the original
  section's 36-clip budget line.
- **Where S1 sits in the plan now.** The experiment map (ReCamMaster: Problems and Literature Study) folds S1's
  rotate arm into a Phase 2 main screen beside Time-to-Move, which will be registered on its own before it runs. S1
  runs on its own, as amended here, only if that plan's gate G1 or G2 sends it to the S1-only fallback.

## Phase 0 result and Time-to-Move pilot (registered 20 Nov 2026, before any pilot clip) (Hans)
**Phase 0 (no generation).** warp_guide.py built Time-to-Move guides for 9 cases (Depth Pro on 21 input frames,
fused into one point cloud, drawn at the requested cameras) and checked them against the requested view (evaluation
only). The guide's object overlaps the requested one by 0.39–0.93 while visible in all 9 cases, and is present in
the hidden frames in 8 of 9; sjaI08 (night, moving crowd) breaks down. Depth scale s (camera translation vs Depth Pro
metres, fitted from the input's own motion): 2.7–9 in 8 cases, 20 (search limit) for vwTFM, 0.25 for sjaI08.
Results: data/ttm/phase0_check.csv on Drive.
**Deviation from the experiment map.** Gate G1 required a sharp scale fit (sharpness ≥ 1.5) and overlap ≥ 0.3 in 6
of 9 cases; only 4 met both, all failures being on sharpness. The gate was not registered here. We proceed because
the direct test (overlap) passed 9 of 9. Night and crowd scenes are excluded from guided arms.
**Phase 2 arms changed:** x1.0, Time-to-Move, and per-case 1/s camera scale (exploratory lead from s). S1 rotate leaves
the screen; Time-to-Move already starts at the requested view. Phase 2 is registered separately before it runs.
**Pilot (exploratory: tuning, not a test).** vwTFM and X_hlaF8, seed 0, step 10: x1.0, Time-to-Move (tweak 2, strong 5)
and (3, 7), plus (2, 5) to all 50 steps on vwTFM. Configs ttm_pilot_*.yaml, notebook ttm_pilot.ipynb, loader
ttm_loader.py through model.loader. About 2 h on an L4, about 4 units.
**What the pilot decides.** (a) The setting for Phase 2: the one whose clips look sane in the mask sheets and place the
object best (iou_visible, iou_hidden) against x1.0. (b) Whether step-10 previews may judge guided clips: yes if the
vwTFM (2, 5) preview's iou_visible and iou_hidden are within 0.1 of the finished clip's; if not, Phase 2 judges the
Time-to-Move arm on finished clips with fewer cases. (c) Gate G2: if neither setting gives sane clips, Time-to-Move is
dropped and Phase 2 runs x1.0 vs 1/s scale.

### Time-to-Move pilot — result (20 Nov 2026) (Hans)
Exploratory (tuning, not a test): 2 cases × 1 seed.

| setting | clip | case | iou_visible | iou_hidden | present_hidden | in place |
|---|---|---|---|---|---|---|
| x1.0 | step-10 preview | vwTFM | 0.15 | 0.00 | 0.67 | no |
| x1.0 | step-10 preview | X_hlaF8 | 0.49 | 0.00 | 0.00 | no |
| (2, 5) | step-10 preview | vwTFM | 0.67 | 0.36 | 1.0 | yes |
| (2, 5) | step-10 preview | X_hlaF8 | 0.86 | 0.33 | 0.50 | yes |
| (3, 7) | step-10 preview | vwTFM | 0.74 | 0.44 | 1.0 | yes |
| (3, 7) | step-10 preview | X_hlaF8 | 0.88 | 0.63 | 1.0 | yes |
| (2, 5) | finished, 50 steps | vwTFM | 0.67 | 0.41 | 1.0 | yes |

- **Rule (a): (3, 7) is chosen.** It places the object best on both cases, and in the mask sheets (2, 5) loses
  X_hlaF8 by frame 80.
- **Rule (b): step-10 previews may judge guided clips.** vwTFM (2, 5), preview vs finished: iou_visible 0.666 vs
  0.668, iou_hidden 0.358 vs 0.415, both within 0.1. PSNR preview vs finished: 22.5 dB.
- **Rule (c): G2 passes on placement.** Quality flag: in the finished clip, frames 48–80 show input content leaking in
  and smearing. The most likely cause is the guide's hole fill (nearest-neighbour stretch) carried through 7 guided
  steps. Phase 2 must check frame quality.
- **Caveat:** 2 cases × 1 seed, exploratory.

## Time-to-Move Phase 2 (registered 20 Nov 2026, before any Phase 2 clip) (Hans)

**Question.** On cases the pilot did not use, does (a) Time-to-Move at the pilot's setting or (b) a per-case camera
scale of 1/s keep the lost object in place better than plain ReCamMaster, without breaking motion, and does
Time-to-Move keep the finished frames clean?

**Arms** (all training-free; every input comes from the input view only, AGENTS.md rule 12):
- `x1.0`: plain ReCamMaster, requested cameras as given (the comparison, regenerated in the same session).
- `ttm_3_7`: Time-to-Move, tweak 3 / strong 7 (the pilot's pick), guided by the Phase 0 guide (`warp_guide.py`;
  input frames, input cameras and Depth Pro only), through `ttm_loader.py`.
- `inv_s`: plain ReCamMaster with every requested camera translation multiplied by 1/s about the input camera's
  first pose (rotations unchanged), where s is the case's depth scale from Phase 0 (`warp.json` `depth_scale`, fitted
  on input frames and input cameras only). `camera_units.py --scales-json`.

**Cases.** The six Phase 0 cases the pilot did not use, excluding sjaI08 (night crowd, guide breaks): 4AEMa, 6qYUT,
VmhpQ, NUIUe, el2VkHe, XNrAk (full uids in `p2_read.py`). Prompts as in E2 / E2C / S1. None has its depth-scale fit
at the edge of its range (the notebook asserts this). Seed 0.

**Clips.** 6 cases x 3 arms as step-10 previews (18; the pilot showed previews agree with finished clips within 0.1
on iou_visible and iou_hidden). Quality check: finished 50-step clips of `x1.0` and `ttm_3_7` on el2VkHe and 6qYUT
(4; the two cases were fixed now, before any Phase 2 clip). Notebook `ttm_p2.ipynb`, configs `ttm_p2_*.yaml`,
experiment `hans_e1_ttm_p2`. L4 on Colab, about 5.3 h, about 10.5 units.

**Primary outcome.** Per clip, tower.py's hidden-frame "in place" (present_hidden >= 0.5 and iou_hidden >= 0.15),
counted over the 6 cases; with iou_hidden and iou_visible.

**Decision rule** (`p2_read.py`), each arm against `x1.0`:
- **Works** if its in-place count is at least 2 higher than x1.0's AND its mean iou_hidden gain (same case) is
  >= 0.10.
- **No harm** if its mean iou_visible is >= 90% of x1.0's AND at most 1 case in place under x1.0 is not in place
  under the arm.
- **Quality** (`ttm_3_7` only): passes if, on both quality cases, the mean sharpness (variance of the Laplacian of the
  grey image) over the hidden frames of the finished `ttm_3_7` clip is >= 0.7 x that of the finished `x1.0` clip,
  AND Hans's eye call of the finished `ttm_3_7` clip is not "severe". The eye call (none / minor / severe: smeared or
  broken, object or scene not readable, or input content leaking in) is written in the notebook (cell 12) before the
  sharpness is computed. Not blind: Hans sees the sheets of both arms.
- **Verdict per arm:** works and no harm (and, for `ttm_3_7`, quality passes) -> adopted for Phase 3.
  `ttm_3_7` that works and does no harm but fails quality -> "places but degrades": before Phase 3 the guide's
  hole filling must be fixed. Full clips not run (units ran short) -> "places, quality unchecked".

**Limits.** One seed, six cases: a screen, not a confirmation (Phase 3 is). Step-10 previews judge placement, not
image quality. The guide's depth and the 1/s factor come from the same Phase 0 fit, so a bad fit hurts both arms.
tower.py's SAM2 tracking is our proxy for PersistBench's metrics, not the metrics themselves.

### Time-to-Move Phase 2 — result (20 Nov 2026) (Hans)
**Registered verdict** (`p2_read.py`): **`ttm_3_7` ADOPTED for Phase 3; `inv_s` not adopted.**
- **`ttm_3_7`:** in place 4/6 vs x1.0's 2/6; mean iou_hidden gain +0.240; iou_visible 2.15× x1.0's; 1 case lost
  that x1.0 kept (XNrAk), within slack 1.
- **`inv_s`:** in place 3/6 (needs 4); gain +0.083 (needs +0.10); iou_visible 1.14×; 1 case lost (XNrAk).

Per-case in place:

| case | x1.0 | ttm_3_7 | inv_s |
|---|---|---|---|
| 4AEMa | Y | Y | Y |
| VmhpQ | N | Y | Y |
| XNrAk | Y | N | N |
| el2VkHe | N | Y | Y |
| 6qYUT | N | Y | N |
| NUIUe | N | N | N |

**Quality: pass.** Hidden-frame sharpness, finished `ttm_3_7` vs finished `x1.0`: 67.7 vs 12.3 on el2VkHe and 184.9
vs 3.6 on 6qYUT. Eye calls by Hans, not blind, made before the sharpness was seen: el2VkHe "minor", 6qYUT "minor".

**Notes.**
- The 6qYUT call was borderline: the input's pergola is drawn where the requested view has trees. It was read as a
  real scene element in the wrong place rather than a leak; a strict reading ("severe") would turn the verdict into
  "places but degrades".
- The sharpness test is weak because x1.0's finished hidden frames are themselves very blurred.
- Cell 13 first ran with EYE empty and failed before printing any sharpness, so the order eye-call-first was kept.

**Limits.** 1 seed, 6 cases, tower.py proxy, not PersistBench's metrics.

## Time-to-Move Phase 3: confirmation on PersistBench (registered 23 Nov 2026, before any Phase 3 case is drawn) (Hans)

**Question.** On 24 new static cases, does Time-to-Move (tweak 3 / strong 7) raise PersistBench's hidden-frame
scores for ReCamMaster, without lowering its visible-frame scores? Phase 2 was a screen (6 cases, 1 seed, our SAM2
proxy, step-10 previews); this is the confirmation (finished clips, 2 seeds, PersistBench's own metrics).

**Arms** (training-free; generation uses input-view information only, AGENTS.md rule 12):
- `x1.0`: plain ReCamMaster, requested cameras as given (translation scale 1.0).
- `ttm_3_7`: Time-to-Move, tweak 3 / strong 7, guided by `warp_guide.py` (input frames, input cameras, Depth Pro on
  input frames; per-case depth scale fitted on the input's own motion), loaded through `ttm_loader.py`. Translation
  scale 1.0. Settings exactly as in Phase 2; no tuning on Phase 3 cases.

**Cases: 24 static cases, none used in any earlier hans_e1 study, none from a Test video, one case per source
video.**
- Dev (5, all included): Science_Technology_ZliGc5gke4A_0000002_obj_0000, Travel_Events_2CSiJw4a0-Y_0000048_obj_0000,
  Science_Technology_NCV9Zaha1uY_0000035_obj_0016, People_Blogs_cj9lsW8a3RA_0000060_obj_0012,
  Film_Animation_-z6sQledZC0_0000022_obj_0022. (r9Cw76zHxLY excluded: its video was used before.)
- Spare (19): drawn by `select_p3.py` with seed 5787 from the static spare cases whose source video nothing in
  hans_e1 has used and that are not from a Test video (the Mac count of 23 Nov 2026: 68 cases).
  - Stratified by ReCamMaster's archive result (Guangzhao's per_case_scores.csv, used only to choose cases, never in
    generation): 14 "lost" (archive hidden-frame object permanence < 0.5, or hidden-frame motion continuity null)
    and 5 "kept". If a stratum runs short, the rest comes from the other stratum, and that is recorded.
  - The draw writes an ordered list per stratum; drawn cases are taken in order.
- **Replacement, input-only reasons only, decided before any clip of that case:** a case is replaced by the next
  alternate of its stratum (a dev case: by the next alternate of the stratum its archive result puts it in) if
  (a) its media are not in the archive or `prepare_spare.py` / the scoring-dataset `check()` fails; (b) its
  depth-scale fit is at the edge of its range (`warp.json` `scale_at_edge`); (c) its input frames show a night or
  crowd scene (Hans, from the input video only). Every replacement is listed with its reason.
- **Prompts:** dev cases use `data/cases/captions.csv`. Spare cases get a caption drafted by Claude Code from the
  input video's frames only, reviewed by Hans, committed before any Phase 3 clip (as E2C).

**Clips.** 24 cases x 2 arms x seeds {0, 1} = 96 finished 50-step clips, 832x480, 81 frames, on RunPod (A100 80GB;
the smoke test measured 11.2 min plain and 12.1 min Time-to-Move per clip). All generation first, then scoring.
Experiment `hans_e1_ttm_p3`. Expected cost about $40-48.

**Scoring.** PersistBench's own three metrics through `vmem.metrics.pipeline`, judge `qwen3vl-8b-local` (tier A;
never compared with tier B or the paper's numbers), one run per arm and seed, on a scoring dataset built from the
24 cases with `vmem.data.scoring_dataset` (`build_cases` + `write_index` into a new folder). tower.py runs on every
clip as a cross-check.

**Unit of analysis.** The case: each metric is averaged over the two seeds of that case and arm.

**Primary outcome.** Hidden-frame motion continuity (`motion_continuity_invisible`), with a missing value (no track
in the hidden frames, i.e. the object was not found) counted as 0.

**Decision rule** (`p3_read.py`):
- **Confirmed** if the per-case difference (ttm_3_7 minus x1.0) of the primary outcome is greater than 0 by a
  one-sided Wilcoxon signed-rank test at alpha 0.05 (zero differences dropped), AND its mean is > 0.
- **No harm** (each must hold, case means):
  - mean visible-frame motion continuity difference >= -0.05;
  - mean visible-frame object permanence difference >= -0.05;
  - mean visible-frame appearance preservation difference >= -0.05.
- **Verdict:** confirmed and no harm -> "Time-to-Move confirmed"; confirmed but a guardrail fails -> "helps hidden
  frames, harms visible ones" (name which); not confirmed -> "not confirmed" (report the effect and its 95%
  bootstrap interval over cases).

**Secondary outcomes** (reported, not part of the verdict):
- hidden-frame object permanence and hidden-frame appearance preservation (null reported as missing, with counts);
- per clip, a camera-follow label from tower.py, for both arms: **kept** (in place: present_hidden >= 0.5 and
  iou_hidden >= 0.15); **camera failure** (not in place and iou_visible < 0.3: the clip does not follow the requested
  view even while the object should be visible); **lost** (not in place, iou_visible >= 0.3). The table of label
  changes from x1.0 to ttm_3_7 shows how much of any gain comes from following the camera rather than remembering
  the object;
- the same results split by dev vs spare and by archive stratum (lost vs kept).

**Limits.** Static scenes only: the guide merges all input frames into one frozen scene, so moving objects are out
of scope. Tier A judge (8B), lenient on permanence (the smoke test scored a blurred plain clip as "kept"), so
permanence is secondary. One sampler, one setting, no tuning. The archive stratum uses tier B scores of the
original ReCamMaster runs, only for choosing cases.

### Time-to-Move Phase 3 — Amendments (Hans)

- **23 Nov 2026.** One case per source video: spare cases sharing a video with a Phase 3 dev case are dropped; the
  remaining pool is shuffled with seed 5787 and the first case of each video kept (52 cases), before stratum
  shuffles. Decided after registration, before any Phase 3 clip or score was seen (49b801b).

### Time-to-Move Phase 3 — result (25 Nov 2026) (Hans)
**Run.** 96 finished clips (24 cases x 2 arms x seeds {0, 1}), A100 80GB on RunPod, experiment `hans_e1_ttm_p3`;
scored with `qwen3vl-8b-local` (tier A, never compare with tier B); read-out `p3_read.py`.

**Registered verdict:** **"helps hidden frames, harms visible ones (appearance_preservation_visible)".**
- **Primary** (hidden-frame motion continuity, no track = 0, case means over seeds, ttm_3_7 - x1.0): mean +0.124,
  95% bootstrap [-0.006, +0.247], 13 up / 3 down / 8 tied of 24; one-sided Wilcoxon p = 0.0193 -> confirmed.
- **Guardrails** (mean differences, need >= -0.05): visible motion continuity +0.099 ok; visible object permanence
  -0.013 ok; visible appearance preservation -0.060 **FAIL**.

**Secondary.**
- Hidden object permanence -0.078 (24 cases; judge known lenient, smoke test); hidden appearance +0.053 (9 cases
  with both).
- Primary by source: dev +0.133 (5), spare +0.122 (19); by stratum: kept +0.105 (7), lost +0.132 (17).
- Camera-follow labels (48 clip pairs, x1.0 -> ttm_3_7):

| x1.0 label | n | -> camera failure | -> kept | -> lost |
|---|---|---|---|---|
| camera failure | 36 | 23 | 8 | 5 |
| kept | 9 | 1 | 7 | 1 |
| lost | 3 | 0 | 3 | 0 |

  Kept clips 9 -> 18; most of the gain is camera following.

**Notes.**
- The bootstrap interval of the mean touches 0 while the Wilcoxon test passes (direction consistent, size
  uncertain).
- The 8 ties are cases neither arm tracks in the hidden frames.
- Run interruptions (balance, a Ctrl-C, disk full during the last copy) changed no clip or score: finished clips were
  skipped on resume; the last scoring run's results were copied from the pod disk after scoring completed.
- Replacements: rule (c) x2, rule (b) x2 (see `p3_replacements.csv`), all decided before any clip.
- Actual cost: about $54 on RunPod (Session A guides + Session B
  generation, checks, scoring), vs ~$40-48 registered / ~$48-54 revised; overruns from a Ctrl-C restart, a second setup
  after the balance stop, and per-clip scoring time.

## Phase 4: translation-distance limit (registered 25 Nov 2026, before any outcome value is read) (Hans)
**Question.** How far can the requested camera translate, for an object at a given depth, before ReCamMaster loses
it? Working log with every step: `notebooks/hans_e1/p4/log.md`. Guide: `hans_distance_limit_guide.md` (rev. 5).

**Data.** The 945 static archive cases of `archive_camera_paths.csv` (`motion_persistence_v7_sampled_2k`, Test
videos already dropped). Outcomes: Guangzhao's `per_case_scores.csv` (gitignored, never committed), ReCamMaster
(`recammaster`) and GEN3C (`gen3c`) rows, judge **`Qwen/Qwen3.8-27B` (tier B; never compared with tier A)**. Before
any analysis, assert exactly one row per (subset, uid, model, judge); stop if not.
**Hidden window.** Official PersistBench labels, rebuilt for all 945 cases with `scripts/rebuild_visibility.py`
(22/22 real files reproduced exactly): model frames after the last frame whose label is >= 0.3
(`vmem.data.matching.case_features(..., official=...)`).
**Units.** Pose units (the numbers ReCamMaster receives; not metres) and degrees.
**Geometry** (`p4/scripts/case_geometry.py`, 81 model frames, poses relative to input frame 0, OpenCV axes): path
over the 21 latent requested poses; r_k = ray through the reference-mask centroid; P = mean over hidden k of
angle(r_0, r_k); M(D) = mean over hidden k of angle(C_0 + D r_0 - C_k, r_k), D in {5, 10, 15, 20, 30, 50, 100}.
Frames whose reference mask touches the border or covers < 0.1% of the image are left out of P and M.
**Direction classes.** dir_primary = forward if net_forward > 0, else backward (as E2C); dir_dominant (largest of
|net_forward|, |net_side|, |net_y|) is exploratory.

### Cohorts (`p4/scripts/eligible.py` -> `p4/analysis/eligible.csv`; first matching reason wins)
| excluded_reason | primary | incl_border |
|---|---|---|
| possible memory failure (VmhpQ, 6qYUT) | 2 | 2 |
| tracking failure (both yd5rm cases: `..._0000035_obj_0001`, `..._0000251_obj_0009`) | 2 | 2 |
| known broken scene (sjaI08) | 1 | 1 |
| test-split video | 0 | 0 |
| pose jump (max latent step > 20 x median step AND > 0.10 x path; objective) | 12 | 12 |
| no usable P/M (frame-0 reference mask empty/border/tiny, or no usable hidden frame) | 285 | 0 |
| **eligible** | **643** (382 forward, 261 backward; 260 videos) | **928** |

- **Primary** = the border rule above. **Registered sensitivity analyses:** (i) incl_border (border-touching and tiny
  frames kept for P, M and depth); (ii) the 12 pose-jump cases kept (650 cases); (iii) path > 100 excluded
  (6 primary cases); (iv) the pilot cases included in parts A and B.
- **E3T pilot superset:** all 23 static `data/cases/request_46.csv` cases (the exact E3T list is unconfirmed) are
  excluded from parts A and B, because the pilot suggested D = 15; 18 of them are in the primary cohort. They stay in
  part C (path and depth, not D). Parts A/B: 625 cases (372 forward, 253 backward; 256 videos).
- Cases with path < 0.01 are excluded from part C only (none in the cohort; count reported).

### Part A: E3T, CONFIRMATORY
- **Y** = ReCamMaster's `object_permanence_invisible`. **Direction requirement:** rho(M(15), Y) < 0 (Spearman).
- **Statistic:** G = rho(path, Y) - rho(M(15), Y).
- **Pass:** rho(M(15), Y) < 0 AND G >= 0.05 (the team's margin from the registered depth check; a point-estimate
  margin) AND the 2.5th percentile of the bootstrap distribution of G > 0.
- **Bootstrap:** paired, **video-level** (resample source videos with all their cases), 2,000 resamples, seed 0.
  Secondary, for comparison: the case-level bootstrap (as E3T) and the leave-one-video-out range of G.
- **Registered secondary outcome:** hidden-frame motion continuity (`motion_continuity_invisible`), the same G and
  bootstrap, analysed two ways: (i) no track = 0, (ii) no track = unavailable (excluded). Reason: Phase 3 showed
  that permanence and motion continuity can move in opposite directions (judge known lenient on permanence).

### Part B: angular limit (secondary)
logit P(lost) = b0 + b1 log(max(M(15), 0.1°)), lost = Y < 0.5, fitted separately for forward and backward;
M50 = exp(-b0 / b1) (from the fitted pipeline). The 10%-loss point is exploratory. Pilot cases excluded.

### Part C: translation-distance limit — EXPLORATORY in both directions
- **Model** on reliable-depth cases, by dir_primary: logit P(lost) = b0 + b1 log T + b2 log Z + b3 log T log Z
  + b4 (log Z)^2, T = path, Z = depth0. The (log Z)^2 term is included because each direction has >= 50 reliable
  depths below 15 and >= 50 above 30 (forward 98 / 82, backward 57 / 52).
- **T50(Z)** at Z = 5, 15, 50, 200: the path where the fitted pipeline predicts P(lost) = 0.5, found numerically
  (root-finding over log T at fixed Z, including any standardisation), never from the closed form. Unit test on
  synthetic data: plain and ridge fits return T50 where the pipeline predicts 0.5 +/- 0.001; the unpenalised T50
  matches the closed form.
- **Travel slope** s(Z) = d logit / d log T at each reported Z, from the pipeline on the original scale; its
  bootstrap 2.5th percentile must be > 0, otherwise "increasing loss not established at this depth" and no T50.
- **Joint support:** T50(Z) is reported only if the log-depth bin Z +/- 0.5 (in log Z) holds >= 20 cases and T50 lies
  between that bin's 10th and 90th path percentiles; otherwise it is extrapolation.
- **Intervals** from the video-level bootstrap (2,000, seed 0), never model standard errors.
- **Unconstrained/unreliable-depth cases** form their own group; their loss rate is reported next to the reliable
  subset. This shows that the samples differ; it does not correct the selection bias in T50.
- **Geometric sanity check** (not an estimate): for mostly sideways cases, |atan(T/15) - atan(T/Z)|; the first
  crossing of the threshold is the geometric limit, "no solution" if the peak is below it.
- **Why exploratory (step 3e gate, recorded in the log before this registration).** The shared validation condition
  fails: on the E3O scenes the dam triangulates to 281.6 against plane-sweep ~620 (2.2x low) and is unreliable
  (unstable under 10-px perturbation); the two tree scenes are unreliable (reprojection 5.98°) or unconstrained, and
  their tree/park labels are unresolved; the s x Depth Pro check on the 12 primary-reliable Phase 3 cases gives
  Spearman 0.46 (< 0.8), 9/12 within 2x, median ratio 1.00. Data conditions (loss rates forward 0.369, backward 0.181,
  `archive_check_summary.txt`, overall static rates):

  | primary | eligible | reliable | coverage | videos | IQR log path | IQR log depth | exp. lost | exp. kept |
  |---|---|---|---|---|---|---|---|---|
  | forward | 382 | 237 | 0.62 | 138 | 0.66 | 1.55 | 87.5 | 149.5 |
  | backward | 261 | 157 | 0.60 | 80 | 0.66 | 1.32 | 28.4 (< 50) | 128.6 |

  Forward meets the four data conditions; backward fails expected lost. Part A is unaffected.

### Safeguards for parts B and C
| Situation | Rule |
|---|---|
| M(15) = 0 | floor at 0.1° before the log |
| Expected sign | slope on log M (B), and s(Z) at every reported Z (C), positive |
| Interval of that slope includes 0 | "increasing loss not established"; no limit claimed |
| Slope negative with interval below 0 | "contradicts the hypothesis" |
| Limit outside the observed range (B) or the joint path-depth support (C) | extrapolation, not a limit |
| Zero path (C) | excluded if path < 0.01; count reported |
| Complete or quasi-complete separation | ridge (L2) logistic regression, C = 1.0, standardised predictors (scikit-learn), the only fallback; flagged; T50 and s(Z) computed numerically from the pipeline |
| Fewer than 50 lost or 50 kept in a direction's fit | no limit claimed for that fit |
| Invalid bootstrap resample | only technical failure (no convergence, or separation after the ridge fallback); intervals from valid resamples; share reported; > 10% invalid -> "unstable", no limit |
| Resample with s(Z) <= 0 or no 0.5 crossing inside the joint support | valid, counted as T50 = infinity (upper bound may be infinity); share reported |
| Duplicate score rows | one row per (subset, uid, model, judge) asserted before any analysis |

### Depth (`p4/scripts/object_depth.py`)
Triangulation of the reference-mask centroid: the least-squares point closest to the rays C_k + t r_k over all 81
model frames minus border/tiny frames; depth0 = |X - C_0| (pose units). **Reliable** = constrained (>= 2 frames;
cond_A <= 1e12, a fixed numerical guard) AND in front of every camera used AND max ray angle >= 5 x ray noise (2 px
through K) AND **reproj_err < 2.0°** AND **cond_A < 1e6** AND the **10-px perturbed depth (median of 20 draws, seed
0) within 1.5x** of depth0. Cut-offs fixed on 25 Nov 2026 before this registration. Unreliable cases get no depth.
Primary 394 / 643 reliable (61%); incl_border 461 / 928. Limitation: a mask centroid is not a fixed 3D point.
**s x Depth Pro** (Phase 3 guides' depth scale x Depth Pro radial depth in the input frame-0 mask) is an
exploratory alternative depth only. The filter 0.5 <= s <= 15 (Spearman 0.92 on 9 cases) was chosen after seeing
the data and is **post hoc**.

### Buckets and other fixed choices
- has_long_displacement: path > 10 (descriptive; the cut sits in the main peak of the path distribution, 154 of 643
  cases between 9 and 12). has_drastic_rotation: max_target_turn_deg > 30. Neither switched to the top quartile
  (57.4% and 26.6% above the cut).
- Reading the reference view is legitimate here: analysis, not ablation (AGENTS.md rule 12).

### Parts D-G
- **D (exploratory):** the (log Z)^2 term or a spline in log Z; a U-shape with its minimum near Z = 15-30 supports
  the two-sided hypothesis. Not concluded from part A alone.
- **E (negative control):** G for GEN3C (`gen3c`, the same Y and judge); registered secondary: the paired difference
  G_RCM - G_GEN3C on common cases, same video-level bootstrap. A non-significant GEN3C G alone is not evidence that
  GEN3C is unaffected.
- **F (exploratory):** off-centre angle in a multivariable fit with path, direction and start offset; the rho(D)
  curve over D = 5..100; dir_dominant classes; visible-frame permanence.
- **G (clip validation):** G1, geometry on the E3O/E3P step-10 previews (position, image shift against M(D), camera
  following; never kept/lost); G2, permanence on full-step clips only (failure_category in order: camera failure ->
  disappeared -> misplaced -> correct; team labels kept / lost / camera failure; blind; ~20% second labeller with
  `stats.cohen_kappa`). If no full-step clips exist: "permanence cross-check unavailable".

### Disclosures
- **Score values seen by accident** (25 Nov 2026, a grep over `data/cases/*.csv`): ReCamMaster's visible and hidden
  permanence for the two static E3O scenes (`Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001`,
  `Travel_Events_R_rM_y5P9KY_0000001_obj_0025`) in `human_check_40.csv`, and one dynamic case
  (`Autos_Vehicles_w4-_aKB8W7s_0000015_obj_0021`) in `contrast_cases.csv`. Both static cases are pilot cases (excluded
  from A and B); the dynamic case is outside Phase 4. Nothing computed used these values.
- `notebooks/hans_e1/archive_camera_paths.csv` carries committed score columns (`rcm_inv, rcm_vis, gen3c_inv,
  gen3c_vis`, commit 661a227); Phase 4 code reads only its camera columns. Follow-up: move the scored copy out of the
  repo and commit a score-free version.
- **Outcomes known in aggregate before this registration:** Spearman of path with rcm_inv -0.449 (static -0.472);
  the depth check (path / depth_p20 not better, gain +0.035); E2C (no single camera scale works; forward moves hurt
  most); the per-direction and per-path-quartile success rates in `archive_check_summary.txt` (used above for the
  gate's expected counts); E3T's pilot (D = 15).

**Config.** none: analysis of existing data, no new clips; scripts at commit b22360b.

### Phase 4 — Amendments (Hans)
- **25 Nov 2026, decided after the outcome values were opened; none affects part A.** Six implementation choices in
  `p4/scripts/analyse.py` that the registration did not fix:
  1. The geometric first-crossing check uses part B's M50 (per direction) as its threshold.
  2. Part B: a bootstrap resample whose slope is <= 0 or whose M50 falls outside the observed M(15) range counts as
     M50 = infinity (the analogue of part C's T50 = infinity rule).
  3. Quasi-separation (which triggers the registered ridge fallback) = non-convergence of the unpenalised fit, or a
     fitted |logit| > 30 for any case.
  4. T50 (and M50) are root-found for paths (angles) between 1e-3 and 1e5.
  5. Joint-support bounds (bin size, 10th-90th path percentiles) come from the original sample, not each resample.
  6. Part F's multivariable fit uses log path, forward (dir_primary), start_turn_deg and offcentre0_deg.
- **25 Nov 2026: G1 protocol (part G1, geometry on the E3O/E3P step-10 previews), decided before any E3O/E3P clip
  was tracked.**
  - **G1 primary (E3O):** for each scene and SIDEWAYS offset (side0p5, side1, side4), the measured shift is the mean
    angle between the tracked object-centroid ray in the offset clip and in the off0 clip of the same scene, over
    model frames 40-80 (after the 5-latent ramp). The statistic is the dam-to-near-tree ratio of measured shifts at
    side1 and at side4 (dam = Film_Animation_vwTFMeeFads_0000017_obj_0003; near tree =
    Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001). Rationale: all scenes got the same offset, so units, axes and sign
    cancel in the ratio. Correct geometry predicts ratio ~ Z_tree/Z_dam ~ 5.6/620 ~ 0.01; a fixed implied depth
    (~15, H1) predicts ratio ~ 1. Reading: ratio >= 0.3 supports H1; ratio <= 0.1 supports correct geometry;
    in between is inconclusive. The middle tree (Travel_Events_R_rM_y5P9KY_0000001_obj_0025, depth ~29) is
    reported alongside.
  - **G1 secondary (descriptive):** the fwd1 and fwd4 clips (their shift depends on the object's position in the
    frame); shift vs offset size within each scene.
  - **E3P (descriptive):** vwTFM's mean tracked-centroid angular error against the requested object ray over the
    hidden frames, x1.0 vs x0.1794, seeds 1 and 2.
  - **Tracking:** SAM2.1 hiera-small via tower.track, prompt = reference_mask frame 0 for E3O (generated from the
    reference view), source_mask frame 0 for E3P. Every track is eye-checked on a contact sheet; a track that
    locks onto the wrong object is marked track_failed, excluded and reported.
  - **Limits:** step-10 previews (position only, never presence or kept/lost); the camera_offset's units, axes and
    ramp are undocumented (config e3o_offset.yaml at e76439669471 is not available), so only scale-free comparisons
    across scenes are used; the near-tree depth (5.6) is from incl_border triangulation and the dam's ~620 from
    Jiwon's plane-sweep; three scenes only.
- **25 Nov 2026: G1 amendment (after tracking only E3O off0 vwTFM, before any offset clip or ratio).** Window =
  model frames 20-80 (ramp ends ~frame 17-20); a frame counts only if both masks (offset clip and off0) are
  non-empty and touch no image edge; a shift needs >= 3 counting frames, otherwise 'not computable' (and so is any
  ratio using it); the number of frames is reported with every shift. Reason: in off0 the generated dam drifts right
  and leaves the frame by frame 52 with zero offset, leaving the 40-80 window nearly empty. Observation recorded: with
  requested camera = input camera (E3O off0), the generated dam still drifts out of view while the reference keeps it
  in view (P7-like drift, preview, position only).

- **28 Nov 2026, written after every Phase 4 result was seen; a check of the hidden-frame definition, nothing re-run
  (hans_e2 T1c, `notebooks/hans_e2/notes.md`).** PersistBench's scorer (`extern/PersistBench`, `engine.py:161-171`)
  calls a model frame hidden when its input-view label is < 0.3, frame by frame, and averages from the first visible
  frame on. Phase 4 (via `vmem.data.matching.case_features`), `data/cases/README.md` and tower.py's `--hidden` use the
  frames AFTER the last frame whose label is >= 0.3. The two can differ only if a label rises again after falling or
  an object starts hidden. Counted on the official labels (`$E3M_RESULTS/p4/visibility`, sampled to 81 model frames):
  **0 of the 625 part A/B cases differ (0 frames), and 0 of all 945 static cases.** Every label sequence is
  non-increasing (mode `persist`; values 1, 0.5, 0), so no frame is hidden before a visible one and none is visible
  again after hiding. Phase 4's hidden windows are exactly the scorer's; no result changes. The definitions would
  differ for other visibility schedules, so later work uses the scorer's definition (hans_e2).

### Phase 4 — result (25 Nov 2026) (Hans)
Run: `p4/scripts/analyse.py`, judge `Qwen/Qwen3.8-27B` (tier B), video-level bootstrap 2,000, seed 0; one score row
per (subset, uid, model, judge) asserted; every eligible case has a permanence score. Aggregates:
`p4/analysis/phase4_results.{md,json}`, `fig_rho_D_curve.png`.

**Part A (confirmatory): FAIL.** Rule: rho(M15, Y) < 0 AND G >= 0.05 AND the 2.5th percentile of the video
bootstrap of G > 0. Only the direction condition holds.

| analysis | n (videos) | rho(path, Y) | rho(M15, Y) | G | video 95% | case 95% | LOVO range | verdict |
|---|---|---|---|---|---|---|---|---|
| **primary** | 625 (256) | -0.506 | -0.471 | **-0.034** | [-0.129, +0.063] | [-0.107, +0.044] | [-0.056, -0.018] | **FAIL** |
| with E3T superset | 643 (260) | -0.503 | -0.481 | -0.022 | [-0.114, +0.071] | [-0.096, +0.052] | [-0.043, -0.006] | FAIL |
| incl_border | 907 (316) | -0.473 | -0.475 | +0.002 | [-0.091, +0.097] | [-0.073, +0.072] | [-0.011, +0.015] | FAIL |
| path <= 100 | 619 (253) | -0.492 | -0.459 | -0.033 | [-0.133, +0.064] | [-0.115, +0.051] | [-0.055, -0.016] | FAIL |
| pose jumps kept | 632 (258) | -0.510 | -0.474 | -0.036 | [-0.132, +0.063] | [-0.108, +0.042] | [-0.057, -0.020] | FAIL |

**Registered secondary outcome, hidden motion continuity, same rule: PASS both ways.** (i) no track = 0 (n 625):
rho(path) -0.360, rho(M15) -0.492, G **+0.132** [+0.034, +0.226]; (ii) no track excluded (n 522; 103 without a
track): rho(path) -0.043, rho(M15) -0.328, G **+0.285** [+0.194, +0.383].

**Part B (secondary).** Forward (120 lost / 252 kept): slope 1.30 [0.95, 1.76], **M50 = 48.1° [38.2, 63.8]**, limit.
Backward (45 / 208): M50 31.4°, **no limit claimed** (< 50 lost). Sensitivities: forward M50 45.8-49.7° in every
cohort; backward reaches 50 lost only in incl_border (66 lost: 65.9° [35.1, inf]). No invalid resamples.

**Part C (EXPLORATORY in both directions, per the gate).** Forward, primary (237 reliable cases, 70 / 167,
unpenalised fit, 0% invalid):

| Z | s(Z) [95%] | T50 [95%] | joint support (n, p10-p90 path) | status |
|---|---|---|---|---|
| 5 | 2.26 [1.21, 4.17] | 10.2 [7.5, inf] (10.6% of resamples infinite) | 55, 2.6-13.5 | limit |
| 15 | 2.88 [2.23, 4.35] | (21.9 outside 3.9-15.4) | 71 | extrapolation |
| 50 | 3.57 [2.66, 5.90] | 23.7 [19.4, 28.1] | 58, 7.9-49.3 | limit |
| 200 | 4.35 [2.49, 8.15] | (15.5) | 14 (< 20) | extrapolation |

Backward (157 reliable, 27 lost): no limit claimed at any Z (< 50 lost); at Z = 5, s = -0.31 [-4.49, +4.28]
(increasing loss not established); ridge fallback in 5.4% of resamples. Sensitivities: path <= 100 and pose jumps kept
within 0.1 of the primary; incl_border forward T50 12.7 (Z = 5) and 21.8 (Z = 50).
Unconstrained/unreliable-depth group vs reliable subset, loss rate: forward 0.386 vs 0.295, backward 0.192 vs 0.172
(the cases without a reliable depth are lost more often; this does not correct the bias).
Geometric first crossing (threshold = part B M50): forward no solution at Z = 5, 15, 50, T = 20.7 at Z = 200;
backward no solution at Z = 5, 15, T = 20.2 at Z = 50, 10.3 at Z = 200.

**Part D (exploratory).** Forward b4 = +0.59 [-0.24, +1.27]; loss lowest near Z = 46 at the median path (U-shape in
the point estimate, not established). Backward b4 = +0.08 [-2.69, +1.78].

**Part E (registered secondary, negative control).** On the 625 common cases: G_GEN3C = +0.089 [-0.004, +0.188];
G_RCM - G_GEN3C = **-0.123 [-0.244, -0.010]**, the opposite of the predicted direction. GEN3C's permanence barely
follows path (rho -0.019; rho(M15) -0.107).

**Part F (exploratory).** rho(M(D), Y): D = 5 -0.260, 10 -0.437, **15 -0.471**, 20 -0.447, 30 -0.409, 50 -0.322,
100 -0.212; P -0.266; path -0.506. Loss by dominant direction: forward 0.35 (n 220), sideways 0.24 (260), backward
0.18 (143). Visible permanence: rho(path) -0.296, rho(M15) -0.269. Multivariable logit (n 625): log path +2.69
[2.13, 3.50], forward +1.08 [0.66, 1.57], start turn -0.007 [-0.048, +0.029], off-centre at frame 0 +0.085 per degree
[+0.021, +0.166].

**Reading.** M(15), the misplacement an assumed depth of 15 predicts, explains where the object ends up in the hidden
frames (motion continuity, which scores position, passes clearly) but not whether the benchmark judges the object
present: hidden-frame permanence follows the camera path at least as well as M(15) in every cohort. Among the assumed
depths, D = 15 fits best, yet no D beats path. The GEN3C control does not come out in the predicted direction:
M(15) gains relatively more over path for GEN3C, whose permanence hardly depends on the camera at all. Part C gives
exploratory forward limits of about 10 pose units of travel for objects near Z = 5 and about 24 near Z = 50; backward
has too few losses for any limit. All numbers are tier B (one judge, one seed per case).

### Phase 4 — G1 result (25 Nov 2026) (Hans)
Run: `p4/scripts/g1_track.py` (SAM2.1 hiera-small via `tower.track`, MPS; 22 clips: E3O 3 scenes x 6 conditions,
E3P vwTFM x1.0 / x0.1794 x seeds 1, 2), under the G1 protocol (a2d74d0) and its amendment (359c376). Aggregates:
`p4/analysis/g1_results.json`. Step-10 previews: position only.
**Eye check (Hans): no track failures.** Borderline, kept: dam side4 late frames (the mask bleeds into smeared
background by frame 80; those frames are not in any counted window), near tree side4 frame 32 (only the top of the
tree masked; counted in the exploratory variant) and near tree fwd4 frame 80 (mask bleeds into blur).

**G1 primary (registered): NOT COMPUTABLE.** Counting frames (frames 20-80, both masks non-empty and off every
edge), dam / near tree / mid tree: side1 3 / 0 / 0, side4 0 / 0 / 1. The near tree (a tall Christmas tree) touches
the top and bottom edges in every frame of all six of its clips, and the dam touches the edge from frame 12 at side4,
so both registered ratios (side1, side4) are not computable. Shifts that could be computed (>= 3 frames): dam side0p5
0.39° (3), dam side1 0.36° (3); every near- and mid-tree sideways shift is not computable.
**G1 secondary (descriptive):** dam fwd1 0.45° (3), mid tree fwd1 0.85° (3); fwd4 and every near-tree forward shift
not computable.
**E3P (descriptive), mean angular error of the tracked tower against the requested object ray over the hidden frames
60-80:** x1.0 not computable in both seeds (the tracked tower is gone after frame 36); x0.1794: 4.87° (seed 1, 6
frames), 6.43° (seed 2, 6 frames).

**EXPLORATORY, decided after the frame counts were seen: horizontal-only variant.** A frame counts if both masks are
non-empty and touch neither the left nor the right edge (top/bottom allowed); shift = mean |difference of horizontal
directions| in degrees; >= 3 frames; same window and ratios.

| sideways shift (deg, frames) | side0p5 | side1 | side4 |
|---|---|---|---|
| dam (vwTFM) | 0.46 (5) | 0.19 (5) | 14.66 (5) |
| near tree (w4-_aKB8W7s) | 0.69 (16) | 0.98 (16) | 7.79 (16) |
| mid tree (R_rM_y5P9KY) | 1.66 (9) | 2.44 (10) | 5.42 (9) |

Dam-to-near-tree ratio: side1 0.19 (inconclusive by the registered thresholds), side4 1.88 (>= 0.3, the H1 side);
dam-to-mid-tree 0.08 and 2.70. Forward: dam 0.13 / 2.86, near tree 0.58 / 1.61, mid tree 0.62 / 2.57 (fwd1 / fwd4).
Caveats: the dam's counted frames are 20-36 only (its off0 tower reaches the right edge after that), the trees' run
to 52-80, so the two sides of each ratio cover different frames; side0p5 and side1 shifts are below ~1° for the dam
and near tree, about the size of the frame-to-frame jitter (dam side0p5 > side1); one scene per depth, one seed.

**Reading.** The registered G1 test cannot be computed: the near tree is too tall for the edge rule, and the dam
leaves the frame. In the exploratory horizontal-only variant, a sideways offset of 4 moves the far dam (~620) by
more than the near tree (~5.6) and the mid tree (~29), the opposite of what correct geometry predicts (dam near 0),
in line with a fixed implied depth; at the smaller offsets every shift is below a few degrees and the ratios carry no
information. Combined with the off0 observation (the dam drifts out of view with no offset at all), the previews do
not place objects by their true depth. This is exploratory, from three scenes and step-10 previews.

## Phase 5: depth-matched camera scale + masked-start guidance (screen) (registered 25 Nov 2026, before any Phase 5 clip) (Hans)
**Question.** Phase 4 found that hidden-frame permanence follows the camera path, and that the object's misplacement
is best described by an assumed depth of 15 pose units (exploratory rho(D) curve, highest at D = 15). If ReCamMaster
renders as if objects sat at ~15, does scaling each case's camera translation by 15 / Z (Z = the object's depth
estimated from the input) keep the hidden object in place more often than plain ReCamMaster, alone or combined with
Time-to-Move guidance that starts only from the guide's covered region?

**Depth, input information only (AGENTS.md rule 12).** Z_input = s x the median Depth Pro radial depth inside the
INPUT frame-0 object mask, in pose units:
- s = the case's depth scale from its Phase 3 guide (`warp.json` `depth_scale`), fitted by `warp_guide.py` on input
  frames and input cameras only;
- Depth Pro on input frame 0, rescaled to the case's fx as `warp_guide.build` does, z-depth converted to radial
  distance per pixel, median inside `source_mask.npz[0]` (`p4/scripts/depth_pro_check.py`; values in
  `$E3M_RESULTS/p4/depthpro_check.csv`).
Factor = 15 / Z_input. The constant 15 comes from Phase 4's rho(D) analysis: a single analysis-derived setting
shared by every case, not per-case reference information. No reference-view pixels, masks or poses enter any arm, so
rule 12 is satisfied. (Phase 4's triangulated depth0 uses the reference view and is not used here.)

**Arms** (seed 0, step-10 previews, the Phase 2/3 pipeline):
- `x1.0`: plain ReCamMaster, requested cameras as given (regenerated in the same session).
- `scale_15_over_Z`: every requested camera translation multiplied by 15 / Z_input about the input camera's first
  pose, rotations unchanged (`camera_units.py --scales-json`, as `inv_s` in Phase 2).
- `ttm_masked`: Time-to-Move tweak 3 / strong 7 (as `ttm_3_7`) with `masked_start: true` (`ttm_loader.py`): at the
  start step only the guide's covered region is replaced by the noised guide; the rest keeps the model's own latent.
  Guides: the existing Phase 3 guides (`warp_guide.py`: input frames, input cameras, Depth Pro).
- `ttm_masked + scale_15_over_Z`: both. It uses the SAME existing Phase 3 guides, rendered at the true requested
  cameras (the guide shows the wanted output); only the camera conditioning given to ReCamMaster is scaled. No new
  guides are built.

**Cases.** From the 24 Phase 3 cases (`p3_read.cases()`), ranked by s-fit sharpness (`warp.json`
`scale_sharpness`, an input-only measure of how sharply the input's own motion pins s; ties broken by uid):
1. **Filter (input-only, decided before any Phase 5 clip):** exclude cases whose s lies outside [0.5, 15]. The range
   was first noticed post hoc in Phase 4's s x Depth Pro vs triangulation check; here it is applied as a
   pre-registered filter. Excluded, in rank order: KQsqjy-tBs4 (rank 2, s 16.38), o4XJwS1FEjY (7, s 0.123),
   cj9lsW8a3RA (14, s 0.302), Q55ClWf3RSk (15, s 0.082), 3OtPcrFM9AA (19, s 18.10), hDjo5ReFUFs (20, s 0.407).
2. The 12 highest-ranked remaining cases, i.e. ranks 1-16 minus the four excluded among them (the next eligible
   case would be 8dbhBxLDhJE, rank 17).
All 24 have a guide, none has its fit at the search edge, and all 24 have Z_input.

| rank | uid | source | dir_primary | s | sharpness | Z_input | factor 15/Z |
|---|---|---|---|---|---|---|---|
| 1 | Autos_Vehicles_s14H0wow6WU_0000042_obj_0001 | spare | forward | 2.012 | 2.735 | 6.91 | 2.170 |
| 3 | Travel_Events_ySWQRS2EZZY_0000032_obj_0000 | spare | forward | 13.414 | 2.225 | 23.27 | 0.645 |
| 4 | Travel_Events_mwKhOKCFnDA_0000010_obj_0014 | spare | forward | 9.942 | 2.185 | 66.54 | 0.225 |
| 5 | Film_Animation_-z6sQledZC0_0000022_obj_0022 | dev | forward | 2.999 | 1.680 | 46.85 | 0.320 |
| 6 | Travel_Events_2CSiJw4a0-Y_0000048_obj_0000 | dev | forward | 1.349 | 1.658 | 6.38 | 2.351 |
| 8 | Travel_Events_oDbMaqPZBi4_0000033_obj_0001 | spare | forward | 1.648 | 1.584 | 6.55 | 2.291 |
| 9 | People_Blogs_3Ah4URMXhes_0000022_obj_0000 | spare | backward | 4.047 | 1.477 | 68.96 | 0.218 |
| 10 | Film_Animation_WdsXZqv1Rrg_0000009_obj_0002 | spare | backward | 2.456 | 1.407 | 9.33 | 1.608 |
| 11 | People_Blogs_RNCziV-EDH4_0000023_obj_0007 | spare | backward | 5.461 | 1.356 | 19.78 | 0.758 |
| 12 | Science_Technology_oTYuVJg758o_0000007_obj_0006 | spare | backward | 2.714 | 1.319 | 8.93 | 1.679 |
| 13 | Science_Technology_ZliGc5gke4A_0000002_obj_0000 | dev | forward | 2.714 | 1.273 | 15.98 | 0.939 |
| 16 | People_Blogs_EHAor8lbnuc_0000007_obj_0022 | spare | forward | 6.034 | 1.225 | 32.46 | 0.462 |

8 forward, 4 backward; 9 spare, 3 dev; factors 0.218-2.351 (5 cases above 1: their camera moves are enlarged).
Prompts: the reviewed Phase 3 captions.

**Clips.** 12 cases x 4 arms = 48 step-10 previews (the pilot showed previews agree with finished clips within 0.1
on iou_visible and iou_hidden). No new guides.

**Primary outcome.** Per clip, tower.py's hidden-frame "in place" (present_hidden >= 0.5 and iou_hidden >= 0.15),
counted over the 12 cases; with iou_hidden. **Secondary outcome.** Mean iou_visible (camera following).

**Decision rule** (as Phase 2), each arm against `x1.0`:
- **Works** if its in-place count is >= x1.0's + 2 AND its mean iou_hidden gain over x1.0 (same case) is >= 0.10.
- **No harm** if its mean iou_visible is >= 90% of x1.0's AND at most 1 case in place under x1.0 is not in place
  under the arm.
- **Verdict per arm:** works and no harm -> carried to a confirmation phase on fresh cases; otherwise not.
- Also reported (same rule, descriptive): `ttm_masked + scale_15_over_Z` against `ttm_masked`, i.e. what the scale
  adds on top of the guidance.

**Limits.**
- **Known cases.** All 12 were generated and scored in Phase 3, and the constant 15 comes from Phase 4's analysis of
  the archive, which these cases' videos belong to. This is a screen on known cases; a confirmation must use fresh
  cases not seen in Phase 3 or Phase 4.
- One seed, 12 cases, step-10 previews: a screen. tower.py is a proxy for PersistBench's metrics.
- Z_input is only as good as s. The [0.5, 15] filter keeps the range where Phase 4's s x Depth Pro check agreed with
  triangulation, but that range was itself found post hoc (Spearman 0.92 on the 9 reliable cases inside it); within
  it, s still has its own error.
- Depth Pro was run on the Mac (fp32, MPS) for Z_input; s was fitted on the pod with CUDA fp16 Depth Pro, so the two
  depths may differ slightly.
- The combined arm pairs a guide drawn at the true cameras with scaled camera conditioning; the two may disagree,
  which is part of what the arm tests.

### Phase 5 — Amendments (Hans)

- **26 Nov 2026, after the Phase 5 screen; a correction of provenance, the registered text above is unchanged.**
  The constant 15 was not chosen by Phase 4's rho(D) analysis. It was fixed by the E3T pilot ("the pilot suggested
  D = 15", hypothesis H1) and registered in Phase 4 as the predictor M(15) before any Phase 4 outcome was read
  (commit a780aa7). Phase 4's rho(D) analysis tested it (part F, exploratory: the curve peaked at D = 15); it did not
  choose it. Where the text above says "the constant 15 comes from Phase 4's rho(D) analysis" or "from Phase 4's
  analysis of the archive", read "fixed by the E3T pilot, registered and tested in Phase 4". The Phase 5 arms,
  cases and decision rule are unaffected.

## Phase 5 — result (26 Nov 2026) (Hans)
- **Run:** Colab L4, 12 cases x 4 arms x 1 seed = 48 step-10 previews, experiment `hans_e1_ttm_p5`, configs
  `p5/p5_x1.yaml`, `p5/p5_scale.yaml`, `p5/p5_ttm_masked.yaml`, `p5/p5_ttm_masked_scale.yaml`.
- **Placement** (tower.py rule: present_hidden >= 0.5 and iou_hidden >= 0.15), against x1.0 at 4/12 in place:

  | arm | in place | mean iou_hidden gain | iou_visible vs x1.0 | cases lost | registered call |
  |---|---|---|---|---|---|
  | scale_15_over_Z | 5/12 | +0.061 | 1.33x | 1 | not carried |
  | ttm_masked | 5/12 | +0.137 | 1.88x | 0 | not carried |
  | ttm_masked_scale | 8/12 | +0.208 | 1.92x | 0 | **CARRIED to confirmation (Phase 6)** |

- **Eye check** (Hans + Claude, all 48 sheets):
  - The 4 newly placed cases (mwKhOKCFnDA, 3Ah4URMXhes, s14H0wow6WU, 2CSiJw4a0-Y) track the right object on target.
  - The tracker slips at frame 80 in s14H0wow6WU.
  - There is a false track on the snow slope in RNCziV-EDH4, frames 16-48 (the case fails anyway).
  - Possible regression on WdsXZqv1Rrg: in the carried arm the tent sits left of the target.
  - The 4 cases that fail in every arm (-z6sQledZC0, EHAor8lbnuc, RNCziV-EDH4, oDbMaqPZBi4) fail because the frame
    dissolves into noise by frames 48-80, not because of tracking.
- **Caveat:** step-10 previews show position only; appearance and permanence need finished 50-step clips. This is a
  screen, not a confirmation.
- **26 Nov 2026:** re-fitting s on the Mac (MPS fp32) puts 3 of the 12 Phase 5 cases (WdsXZqv1Rrg, mwKhOKCFnDA,
  oDbMaqPZBi4) one s-grid step (x1.105) from the pod (CUDA fp16) fit, so their 15/Z factors carry about 10%
  uncertainty; the screen's verdict is unchanged.

## Phase 6 smoke (exploratory, not a test) (registered 26 Nov 2026, before any Phase 6 clip) (Hans)
**Purpose.** Before Phase 6 spends ~50 Colab units: (a) does PersistBench tier-A scoring (SAM2 + DINOv3 + DINOv2 +
the `qwen3vl-8b-local` judge, served by vLLM with `--quantization fp8` on the same GPU) run on ONE Colab L4, and how
long per clip per stage (stage / evaluate / aggregate) and how much GPU memory does it take? (b) Do the step-10
failures of Phase 5 survive into a finished 50-step clip?

**Cases** (full uids as in `p5/p5_selection.csv`; table `p6/p6_smoke_cases_scaled.csv` = those 2 rows of
`p5/p5_cases_scaled.csv`, unchanged):
- `Film_Animation_-z6sQledZC0_0000022_obj_0022`: failed in every Phase 5 arm; the frame dissolved into noise.
- `Film_Animation_WdsXZqv1Rrg_0000009_obj_0002`: possible regression in the carried arm (a tent left of the target
  in the preview).

**Clips.** Arm `ttm_masked_scale` (the arm Phase 5 carried: Time-to-Move 3 / 7 with `masked_start`, the Phase 3
guides, camera translations x 15 / Z_input), seed 0, all 50 steps (finished clips): 2 clips. Config
`p6/p6_smoke_full.yaml` (= `p5/p5_ttm_masked_scale.yaml` without `stop_after`), experiment `hans_e1_p6_smoke`,
notebook `p6/p6_smoke_colab.ipynb` (Colab L4, about 3 h, about 6 units). Scoring dataset: the same 2 cases taken
unchanged from the Phase 3 scoring dataset (`p6/p6_smoke_dataset.py`).

**What is read.** Operational facts only: seconds per stage, peak GPU memory, whether the vLLM server starts at the
chosen memory share, and PASS / FAIL (PASS if both clips get a `result.json` and the run a `results.json` without
error). The notebook looks at the mask sheets and at the Phase 5 preview above the finished clip, by eye.
**The PersistBench scores are not printed, not read and not used for any decision**: they stay on Drive.
tower.py's numbers are written to Drive and not printed.

**Not confirmatory.** Both cases were in the Phase 5 screen (and in Phase 3), so nothing here is evidence for or
against `ttm_masked_scale`; Phase 6 is drawn from fresh cases.

### Phase 6 smoke — Amendments (Hans)
- **26 Nov 2026, before any smoke clip.** tower.py's numbers are printed in the notebook (`SHOW_TOWER = True`):
  tower.py is our position check, used by eye with the sheets. PersistBench's results stay unprinted and unread.

## Phase 6: depth-matched camera scale + masked-start guidance, confirmation on PersistBench (registered 26 Nov 2026, before any Phase 6 case is drawn) (Hans)

**Order.** This registration (the filters, the draw rules and seed 6) is committed to `PREREG.md` BEFORE
`draw_p6.py` runs. The drawn uids (selection and spares, with the draw log's sha256) then go into a dated entry under
*Phase 6 — Amendments*, committed before any Phase 6 caption, guide or clip. The draw scans hans_e1 files for used
cases, so no Phase 6 uid is written outside `p6/` before it runs.

**Question.** On 20 fresh static cases, does `ttm_masked_scale` (the arm the Phase 5 screen carried) raise
PersistBench's hidden-frame scores for ReCamMaster, without lowering its visible-frame scores? Phase 5 was a screen
(12 known Phase 3 cases, 1 seed, step-10 previews, tower.py as a proxy). This is the confirmation: fresh cases,
finished 50-step clips, PersistBench's own metrics.

**Arms** (training-free; generation uses input-view information only, AGENTS.md rule 12):
- `x1.0`: plain ReCamMaster, requested cameras as given (translation scale 1.0).
- `ttm_masked_scale`: Time-to-Move tweak 3 / strong 7 with `masked_start: true` (`ttm_loader.py`), guided by
  `warp_guide.py` guides built for these cases (input frames, input cameras, Depth Pro on input frames), drawn at the
  TRUE requested cameras; the camera conditioning given to ReCamMaster has every translation multiplied by
  15 / Z_input about the input camera's first pose, rotations unchanged (`camera_units.py --scales-json`, as Phase 5).
  Z_input = s x the median Depth Pro radial depth inside the INPUT frame-0 mask (`p4/scripts/input_depth_all.py`).
  Settings exactly as Phase 5; no tuning on Phase 6 cases.

**Cases: 20 static cases + 6 ranked spares, drawn by `p6/draw_p6.py` (seed 6) from input-only data.**
The draw reads `$E3M_RESULTS/p4/input_depth_all.csv` (all 945 static cases of the distance-limit table) and refuses
to run unless that table has >= 945 rows and its log shows the run finished. Filters, in order, each logged with
the count removed (`p6/p6_draw_log.txt`):
1. **status ok**: no `error`; s, mask_frac and the Depth Pro median present.
2. **static with hidden frames and a path**: subset static, n_hidden >= 1, a hidden window and a finite `path` in
   `p4/analysis/distance_limit_cases.csv` (the official window: frames after the last frame whose `view_0_visibility`
   is >= 0.3, as `data/cases/README.md` defines it; only `subset, uid, video, path, hidden_frames, n_hidden` are
   read).
3. **s in [0.5, 15] and not at the edge of its fit range** (the CSV's own `scale_at_edge`).
4. **frame-0 mask usable**: mask area 0.5%-40% of the frame, a finite Depth Pro median inside it, Z_input > 0.
   4b. **frame-0 mask inside the image**: `frame0_state == "ok"` (the input frame-0 mask touches no image border;
   the rule of `input_depth_all.py`'s `usable` flag, as Phase 4). **Fallback:** if fewer than 60 cases would remain
   after all seven filters, border masks are allowed (`frame0_state` in {ok, border}; tiny or empty masks stay out)
   and the log says so. The fallback is decided from counts alone, before the seeded generator is created.
5. **not from a Test video** (`data/cases/test_candidates.csv`), following Phase 3 ("none from a Test video"): E4's
   cases stay untouched.
6. **not from a used video**: a source video (YouTube id) is excluded entirely if ANY of its cases appears in an
   earlier hans_e1 study (Phase 0/1/2/3/4/5 selections, alternates and replacements, G1, E2 / E2C / S1 / Step 4 /
   Step 5 lists, every case named in the hans_e1 code, configs, notes and notebook sources) or in
   `data/cases/dev.csv`, `smoke.csv` or `request_46.csv` (whose static rows are the E3T pilot that suggested
   D = 15). The files read are listed in the log. The earlier lists that carry score columns
   (`e2c_selection.csv`, `short_path_failures.csv`, `step5_results/step5b_screen.csv`) are never opened by the
   draw: `p6/extract_used_uids.py` copied their `uid` column once (pandas `usecols=["uid"]`, no other column loaded)
   to `p6/used_uids/<name>.txt`, and `draw_p6.py` reads only those copies. On the Mac count of 26 Nov 2026
   (before the depth filters), this removes 129 of the 322 static videos, leaving 392 cases in 193 videos.
7. **one case per source video** (the YouTube id in the uid): one per video, picked by the seeded generator.
Then a seeded draw (`numpy.random.default_rng(6)`), **stratified by path**: 10 cases with path > 10 ("long") and
10 with path <= 10 ("short"), each stratum stratified as evenly as possible across the categories present (the uid
prefix: each category gets the same count unless it runs out; the remainder goes to categories in a seeded order);
then 3 + 3 spares drawn the same way from the rest of each stratum. If a stratum has fewer eligible cases than it
needs, the shortfall is filled from the other stratum and the log says so. The 20 cases are ranked 1-20 by one
seeded shuffle over both strata (so every generation block mixes both), the spares 1-6 likewise.
Outputs `p6/p6_selection.csv`, `p6/p6_spares.csv` (uid, category, video_id, path, path_stratum, s, z_input,
factor = 15 / z_input, mask_area, rank). Rerunning gives the same files. No score enters the draw.
- **Why stratify by path.** Phase 4 found that ReCamMaster's hidden-frame losses rise with the requested camera path
  (Spearman of path with hidden permanence -0.51 on the primary cohort; exploratory forward T50 of ~10 pose units for
  objects near Z = 5). A random draw would be mostly short paths, where few objects are lost and the fix has little to
  change; the long half raises the share of cases where it can matter, and the short half shows whether it harms
  cases that already work. **Input-only:** `path` is the length of the REQUESTED camera's path over the 21 latent
  poses, relative to input frame 0 (Phase 4's `case_geometry.py`; its argument is named `ref_c2w` because the
  requested camera is the reference view's camera, but only the poses are used: the same poses ReCamMaster receives
  as `target_c2w`), i.e. a generation input, the camera ReCamMaster is asked to follow. It uses no reference-view pixel or mask and no score (AGENTS.md rule 12). The cut at 10 is Phase 4's
  and E2C's (`has_long_displacement`), fixed before any Phase 6 case is drawn.

- **Replacement, input-only reasons only, decided before any clip of that case:** a case is replaced by the
  best-ranked unused spare of its category (if none: the best-ranked unused spare) if (a) its media are not in the
  archive or `prepare_spare.py` / the scoring dataset's `check()` fails; (b) its guide's depth-scale fit
  (`warp.json`) is at the edge of its range, or its `depth_scale` differs from the draw's s by more than 5%
  (`input_depth_all.py --check-ttm`; `warp_guide.py build` always fits s itself and cannot take a given s, so the
  guide's s and the draw's s, which sets 15 / Z_input, are two fits that must agree; guides are built on the Mac,
  MPS fp32, as the depth job, so a CUDA fp16 vs MPS fp32 difference cannot trigger the 5% rule); (c) its input frames show a night or crowd scene (Hans, from the input video
  only; the Phase 0 rule for guided arms). Every replacement is listed with its reason in
  `p6/p6_replacements.csv`.
- **Prompts:** a caption per case drafted by Claude Code from the input video's frames only, reviewed by Hans,
  committed before any Phase 6 clip (as E2C and Phase 3).

**Clips.** One seed: 20 cases x 2 arms x seed 0 = 40 finished 50-step clips, 832x480, 81 frames, on a Colab L4
(~33 min per clip, ~22 h of generation). All generation first, then scoring. Experiment `hans_e1_ttm_p6`.
- **Session pairing.** The same seed and inputs give different clips in different Colab sessions (M3; recorded
  under E2: the kept clip's x1.0 seed 0 against its earlier-session copy, 26.76 dB PSNR, likely the Colab
  environment), so the two arms of a case are generated in the SAME session. Generation runs
  in 3 blocks by draw rank: ranks 1-7, 8-14, 15-20; a replacement takes its slot's block. Within a block, one Colab
  session generates the `x1.0` clips of the block, then its `ttm_masked_scale` clips (2 model loads per block;
  ~7.7 h for a 7-case block).
- **Session id.** At notebook start, before any clip, the notebook sets `RUNPOD_POD_ID=colab-<VM boot time>-<random
  6-hex tag>`; `vmem.experiments.run` writes it as `pod_id` (and inside `session_id`) into every clip's `meta.json`
  and manifest record, unchanged code. Two clips share a session if their `pod_id` is equal.
- **Interruptions.** A block cut off part-way is completed in the next session (finished clips are skipped on
  resume). Every pair whose two clips have different `pod_id`s is listed with the read-out. Budget: ~55 of the 77 Colab units left (generation ~46, guides / scoring / checks the
rest; the scoring cost per clip is measured by the Phase 6 smoke test first). **Why one seed:** two seeds (80 clips)
would need ~90-100 units (2 x ~46 for generation, plus scoring), more than the 77 available.

**Scoring.** PersistBench's own three metrics through `vmem.metrics.pipeline`, judge `qwen3vl-8b-local` (tier A;
never compared with tier B or the paper's numbers), served by vLLM in fp8 on the same L4 (settings as the smoke
test found to work), one run per arm, on a scoring dataset built from the 20 cases with `vmem.data.scoring_dataset`
(`build_cases` + `write_index` into a new folder). tower.py runs on every clip as a cross-check.

**Unit of analysis.** The case (one seed, so one clip per case and arm).

**Registered sensitivity analysis.** The primary test (and its mean and bootstrap interval) repeated on the
same-session pairs only (both clips with one `pod_id`), with their count. Reported next to the verdict; the verdict
itself uses all pairs. If every pair is same-session, this is stated and the analysis is the primary.

**Primary outcome** (as Phase 3). Hidden-frame motion continuity (`motion_continuity_invisible`), with a missing
value (no track in the hidden frames, i.e. the object was not found) counted as 0.

**Decision rule** (`p6/p6_read.py`, reusing `p3_read.py`'s functions with arms `x1.0`, `ttm_masked_scale` and
seed 0):
- **Confirmed** if the per-case difference (ttm_masked_scale minus x1.0) of the primary outcome is greater than 0 by
  a one-sided Wilcoxon signed-rank test at alpha 0.05 (zero differences dropped), AND its mean is > 0.
- **No harm** (each must hold, case means):
  - mean visible-frame motion continuity difference >= -0.05;
  - mean visible-frame object permanence difference >= -0.05;
  - mean visible-frame appearance preservation difference >= -0.05.
  A guardrail metric missing for a case in one arm is averaged over the cases where both arms have it, and the count
  is reported (as decided for `p3_read.py` before Phase 3).
- **Verdict:** confirmed and no harm -> "ttm_masked_scale confirmed"; confirmed but a guardrail fails -> "helps
  hidden frames, harms visible ones" (name which); not confirmed -> "not confirmed" (report the effect and its 95%
  bootstrap interval over cases).

**Secondary outcomes** (reported, not part of the verdict; as Phase 3):
- hidden-frame object permanence and hidden-frame appearance preservation (null reported as missing, with counts);
- per clip, a camera-follow label from tower.py, for both arms: **kept** (present_hidden >= 0.5 and
  iou_hidden >= 0.15); **camera failure** (not in place and iou_visible < 0.3); **lost** (not in place,
  iou_visible >= 0.3); the table of label changes from x1.0 to ttm_masked_scale;
- the same results split by path stratum (long: path > 10; short: path <= 10), by category and by factor
  (15 / Z_input > 1: camera moves enlarged; < 1: shrunk).

**Limits.**
- **Where 15 comes from.** The constant was fixed before any Phase 4 outcome was read: it is hypothesis H1 (ReCamMaster
  renders as if objects sat at ~15 pose units), from the E3T pilot ("the pilot suggested D = 15"; its cases, the
  static rows of `data/cases/request_46.csv`, were excluded from Phase 4 parts A and B and their videos are excluded
  here by filter 6; the E3O scenes were H1's geometry check in G1). Phase 4 registered it as the predictor M(15)
  (a780aa7, before any outcome value was read) and tested it there; it was not tuned on Phase 4's outcomes.
  Phase 4's later exploratory rho(D) curve also peaked at D = 15 (the wording in the Phase 5 registration), which
  agrees with H1 but is not its source. Phase 6 cases are fresh for generation (no hans_e1 clip, guide or tower.py
  check, and no case from a video used before).
- One seed (Phase 3 had two; two would not fit the budget): case-level noise and seed noise are not separated.
- **Small-object skew.** Filter 4b drops objects whose frame-0 mask touches the image border; large objects and
  objects near the frame edge are the ones most likely to touch it, so the cases lean towards smaller, more central
  objects than the static population. The log reports how many filter 4b removed (and whether the fallback was used);
  the result holds for that kind of case and may not carry over to large or edge objects.
- Static scenes only; tier A judge (8B), lenient on permanence, so permanence is secondary.
- The judge runs in fp8 on an L4 (Phase 3: bf16 on an A100); Phase 6 numbers are compared only between its own two
  arms, never with Phase 3's.
- Path stratification makes the case mix differ from the static population (half long paths); the overall effect is
  for this 50/50 mix, and each stratum is reported on its own (10 cases each: descriptive).
- Z_input is only as good as s. The [0.5, 15] filter on s (filter 3) was first noticed post hoc in Phase 4 (s x
  Depth Pro vs triangulation, Spearman 0.92 on the 9 reliable cases inside the range), pre-registered as a filter in
  Phase 5, and is inherited here unchanged; within the range, s still has its own error.
- The guide is drawn at the true cameras while the conditioning is scaled; the two may disagree (part of the arm).

### Phase 6 — Amendments (Hans)

- **26 Nov 2026, the draw (before any Phase 6 caption, guide or clip).** `p6/draw_p6.py`, seed 6, on
  `input_depth_all.csv` (945 rows, 0 errors). `p6/p6_draw_log.txt` sha256
  `747074bcaaea9ba4afc232b0341441dd3ead0ba8dac17b15fc29758a61fd8351`. Border fallback NOT used (128 cases left
  after all filters, >= 60). Path strata filled as registered (10 + 10 cases, 3 + 3 spares; no fill).
  Selection (rank, stratum, uid):
   1. short `Howto_Style_DCsevPdUZ5s_0000000_obj_0001`
   2. long  `Howto_Style_ON3HR7aAhPo_0000007_obj_0010`
   3. long  `Travel_Events_fSc7UXWfTs0_0000004_obj_0013`
   4. short `Comedy_2bjmLGvR5BY_0000000_obj_0001`
   5. long  `Autos_Vehicles_sBF-6wzdPXc_0000014_obj_0012`
   6. short `Education_iBknM-KWMmE_0000029_obj_0001`
   7. short `Autos_Vehicles_qJLbltlhKis_0000003_obj_0015`
   8. long  `People_Blogs_n06tz7q8Ngw_0000011_obj_0003`
   9. long  `People_Blogs_8FRv30Ucdvw_0000003_obj_0001`
  10. long  `Science_Technology_uhaPfcudagI_0000017_obj_0009`
  11. short `Science_Technology_l4mjxR94AWI_0000000_obj_0012`
  12. short `Film_Animation_DwctHtHz8jM_0000018_obj_0000`
  13. long  `Autos_Vehicles_nhGss2k4YoQ_0000007_obj_0004`
  14. long  `Entertainment_I9u-rdFmdT0_0000017_obj_0021`
  15. short `People_Blogs_SHZ2KxVYubE_0000049_obj_0001`
  16. short `Travel_Events_UZS-E4-XEwQ_0000004_obj_0011`
  17. short `Entertainment_UjcpPNMb0qo_0000059_obj_0005`
  18. long  `Travel_Events_VfASQCDoubI_0000002_obj_0008`
  19. long  `Film_Animation_2L9syQXwZT4_0000017_obj_0011`
  20. short `Science_Technology_yz6cdBAEyfQ_0000002_obj_0003`
  Spares (rank, stratum, uid):
  1. long  `Howto_Style_mvl0bvV93bA_0000000_obj_0000`
  2. short `Film_Animation_b2Q8WR4-rMs_0000003_obj_0000`
  3. long  `Travel_Events_ALayBSMX0gc_0000029_obj_0000`
  4. short `Entertainment_saZ0hvsOAc4_0000066_obj_0008`
  5. long  `Film_Animation_Of4mvIJU-Uw_0000004_obj_0019`
  6. short `Science_Technology_f55viXjJ_FA_0000012_obj_0006`
- **26 Nov 2026, replacement rule (c), decided by Hans from the input videos only, before any Phase 6 clip**
  (`p6/p6_replacements.csv`):
  - #16 `Travel_Events_UZS-E4-XEwQ_0000004_obj_0011` (short): crowd of moving people and dark scene -> replaced by
    the best-ranked unused Travel_Events spare, spare 3 `Travel_Events_ALayBSMX0gc_0000029_obj_0000` (**long**).
    The selection's path strata become **11 long / 9 short** (registered 10 / 10); not rebalanced, because the
    registered rule replaces within the category, not the stratum.
  - #17 `Entertainment_UjcpPNMb0qo_0000059_obj_0005` (short): crowd of moving people and dark scene -> replaced by
    the best-ranked unused Entertainment spare, spare 4 `Entertainment_saZ0hvsOAc4_0000066_obj_0008` (short).
  Both replacements take slots 16 and 17 (generation block 3). Unused spares left: 1 (Howto_Style, long),
  2 (Film_Animation, short), 5 (Film_Animation, long), 6 (Science_Technology, short).
- **26 Nov 2026, before any Phase 6 clip: order within a block.** The registered Clips text has each block's session
  generate the `x1.0` clips, then the `ttm_masked_scale` clips. Changed to `ttm_masked_scale` FIRST, then `x1.0`, in
  the same session, so that a problem loading the Mac-built guides on CUDA shows up in the block's first clip. The
  guided arm's first clip of each block runs on its own, and tower.py and its mask sheet are shown before the rest
  (a look, not a gate): 3 model loads per block instead of 2 (~7 min more per block). Pairing, session ids, blocks,
  cases, arms and the read-out are unchanged.
- **27 Nov 2026, before any Phase 6 clip: RunPod A100 instead of the Colab L4.** No Colab L4 was available for
  10+ hours, so Phase 6 moves to RunPod (`p6/p6_runpod.sh`, runbook `p6/p6_runpod.md`; `p6/p6_colab.ipynb` is no
  longer used). Cases, arms, settings, guides, tables, blocks, the within-block order and the read-out are unchanged.
  - **GPU.** One RunPod A100 80GB for ALL 40 clips: no clip on any other GPU type. `vmem.experiments.run` records
    the GPU (`torch.cuda.get_device_name`) as `gpu_type` in every clip's manifest record and `meta.json`; the
    read-out lists any clip whose `gpu_type` differs. The configs' `compute:` block (budget only, not in
    `config_hash`) now gives A100 figures.
  - **Sessions.** All three blocks may run in one pod session, block 1, 2, 3 in order; within each block
    `ttm_masked_scale` first (its first clip alone, then tower.py and its mask sheet as a look), then `x1.0`, as
    amended on 26 Nov. Session id: `RUNPOD_POD_ID` (set by RunPod), written as `pod_id` by unchanged code. A
    stopped and restarted RunPod pod keeps its `RUNPOD_POD_ID` while its container (and GPU host) is new, so the
    script exports `RUNPOD_POD_ID=<RunPod's id>-<UTC time of container setup>-<random 6-hex tag>` to the generation
    processes only (the tag is kept on the container disk, which a stop erases); the stop command uses RunPod's own
    id. Two clips share a session iff their `pod_id` is equal, as registered. If the pod stops mid-run, the
    registered block and session rules and the same-session sensitivity analysis apply unchanged.
  - **Scoring.** Judge `qwen3vl-8b-local` (tier A), served by vLLM on the same A100 exactly as in Phase 3
    (`runpod_common.sh` `vllm_up`: bf16, no quantization, `--gpu-memory-utilization 0.35`, `--max-model-len 16384`),
    NOT fp8. The Colab fp8 smoke test of the judge is therefore not needed and is not run. Phase 6 numbers are still
    compared only between its own two arms (never with Phase 3, tier B or the paper). The limit "the judge runs in
    fp8 on an L4" no longer applies.
  - **Budget.** About $20 of A100 time (~10-12 h at ~$2/h: generation ~40 clips x ~12 min plus 9 model loads, setup,
    tower.py checks and scoring), replacing the Colab-units line (~55 of 77 units). One seed, as registered.

## Phase 6 — result (27 Nov 2026) (Hans)
- **Run:** RunPod A100 80GB PCIe, experiment `hans_e1_ttm_p6`, 20 static cases x 2 arms (`ttm_masked_scale`, `x1.0`)
  x seed 0 = 40 finished 50-step clips, all in one session, `r2jiwwly9vksp7-20261127T130857Z-aaa314` (blocks 1, 2, 3
  in order, 13:19-21:22 UTC). tower.py checks, scoring (`qwen3vl-8b-local`, bf16, tier A) and the read-out
  (`p6/p6_read.py`) finished on that pod, and the watchdog then stopped the idle pod. No clip was regenerated. The
  runbook's `pack` step did not run, so Hans made a slim results tar by hand (JSON results, verdict, checks, sheets,
  logs). A later pod on the same volume (`8bhw252y2q7vco-20261127T231346Z-590efb`, ~13 min) made no clip: `all`
  skipped every block and the checks.
- **Registered read-out** (copied from `p6_verdict.txt`):

  ```
  primary (motion_continuity_invisible, no track = 0), seed 0, ttm_masked_scale - x1.0: mean +0.074, 95% bootstrap [-0.075, +0.226], n = 20 cases, 12 up / 7 down / 1 tied; one-sided Wilcoxon p = 0.1868 (needs < 0.05) -> not confirmed
  guardrail motion_continuity_visible: mean difference +0.126 over 20 cases (needs >= -0.05) -> ok
  guardrail object_permanence_visible: mean difference -0.055 over 20 cases (needs >= -0.05) -> FAIL
  guardrail appearance_preservation_visible: mean difference -0.027 over 20 cases (needs >= -0.05) -> ok

  Registered Phase 6 verdict: not confirmed.

  every pair's two clips come from one session (20 pairs): this is the primary analysis
  GPU types (one type registered for all clips): NVIDIA A100 80GB PCIe x40
  ```

  All scores are tier A: compare only these two arms, never with Phase 3, tier B or the paper.
- **Cost** (`p6_cost.csv`, at $2.00/h): the generation pod logged 33,207 s (9.22 h, ~$18.45) up to the end of
  scoring; the read-out and the watchdog's 30 idle minutes after it are not logged (~0.5 h, ~$1 more). The later
  pod logged 794 s (0.22 h, ~$0.44). Total ~9.9 h, **~$19.9**, within the amendment's "about $20".
- **Exploratory, decided after the result** (not part of the verdict; descriptive only):
  - Primary difference by camera-scale factor side: shrunk (factor < 1, 11 cases) **+0.185**; enlarged (> 1, 9 cases)
    **-0.060**.
  - Camera-follow labels per clip, `x1.0` -> `ttm_masked_scale`: camera failures 10 -> 7, kept 7 -> 11, lost 3 -> 2.
  - Visible appearance preservation: -0.027 here vs Phase 3's -0.060. Phase 6's arm differs from Phase 3's
    `ttm_3_7` in both masked start and the 15/Z scale (and in cases and GPU), so the change from -0.060 to -0.027
    cannot be attributed to masked start alone; descriptive only.
