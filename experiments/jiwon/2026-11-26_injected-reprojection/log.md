# E3I - inject the reprojected input into the first denoising steps, then let ReCamMaster run free

- **Owner:** Jiwon · **Started:** 2026-11-26 · **Status:** registered (dataset version); reviewed; launching
- **Question:** with the correct layout held for steps 0-9 (the input reprojected to the requested camera with
  depth), does ReCamMaster keep it after release, fill what the moved camera newly sees, and does it matter whether
  its camera input agrees with the injected layout?
- **Pre-registration:** `prereg/E3I.md`. **Config:** `configs/e3i_inject.yaml` (6 full clips, ~4 h, ~$3.50).
- **Scripts:** `scripts/e3i_targets.py` (targets into each case's media folder), `scripts/e3i_results.py` (readout).
- **Code:** `vmem/data/reproject.py`, `hooks.inject` (`vmem/models/hooks.py` + seams), `inject_target`
  (`vmem/models/recammaster.py`); tests `tests/test_reproject.py`, `tests/test_inject.py`.

## 26 Nov, design (from the camera-geometry discussion)

- **Why.** Pixel motion is depth-free only when the camera's centre stays put; ReCamMaster handles rotation but
  misjudges translation. Do the translation with geometry, and leave to the model what geometry cannot see.
- **c2c vs c2w-then-w2c.** They are the same transform for one source frame (tested equal); composing one matrix per
  frame keeps the numbers small. The real choice is single-frame (time-aligned, chosen) vs fusing all frames in a
  world point cloud (fills more, but smears moving things; later).
- **Targets:** near 68 % known (frames 20-80), far 100 %. Known latent cells: 67 % / 99 %. Eye check of
  `figures/e3i_targets.jpg`: the near scene shifts left with the newly seen right side unknown; the far target is
  the input moved about 1 px.
- **Review (independent agent, before the run):** no blocking bug. Fixed:
  - the warp's occlusion order (several starting depths, the nearest surface kept, a test with a sharp post);
  - the hook now records `into_model_max_gap` and the target hashes; the pre-flight checks the mask's shape;
  - `e3o_truth.py` paths from the environment (rule 7); depth decompressed once.
  - Noted in the prereg: the injection is faint (sigma 0.952 at release); the budget includes the decodes (~$3.70).
- **Targets rebuilt** with the fixed warp: unchanged in substance (near 68 % known, far 100 %).
- **Amendment 1 (Jiwon, before any clip):** `inject10_inputcam` -> `inject10_rotonly` (`sampling.camera_rotation_only`:
  rotations kept, every translation 0). The input's own camera still carries its whole path, the translation the
  model misreads.

## 26 Nov, redesign before any clip (Jiwon): the dataset's camera pairs

- The requested camera is now the dataset's (the reference view's camera), on PersistBench's kept and lost Dev pair
  (`dev.csv`, seed 0 as E3M; prompts checked equal to E3M's runs).
- The two views share their centre every frame (gap 0), so the reprojection is an exact rotation (`K R K^-1`), with
  no depth. Targets: kept 85 -> 14 % known over the clip, lost 96 -> 14 %. The object is fully known at frame 0 and
  unknown from about frame 60 (the hidden frames). Eye check: the target matches the reference footage where known.
- Truth = the reference footage. Primary = the object in place in the hidden frames (Hans's rule); secondary = PSNR
  vs reference on known pixels, injected minus free.
- Old E3O-based targets (`e3i_side1_*`) deleted from the media folders.
- **Amendment 5 (Jiwon, before any clip):** step-10 previews (stop after step 10; step 9 decoded too). Question: does
  the model take up the faint injected layout at all? ~1 h, ~$0.90. Amendment 6 clarifies the method is general
  (rotation and translation); this run exercises only the rotation case.

## 27 Nov, result (run 09:03-10:08 UTC, ~$0.90)

- **Validity:** all injected clips steps 0-9, `into_model_max_gap` 0, hashes match.
- **Lost tower in place in the hidden frames with injection + rotation-only camera** (IoU 0.84; free 0.00;
  `inject10` 0.18).
- **Kept building:** in place in every condition; injection + dataset camera best (+2.6 dB known); rotation-only
  +0.4.
- **Reading:** the right camera translation for the model scales with (assumed depth) / (true depth): ~0 for the far
  tower, ~1 for the building. Details in `prereg/E3I.md`, *Result*. Figure: `$E3M_RESULTS/figures/e3i_strip.jpg`.
- **Next:**
  - full 50-step clips of the winners (lost `rotonly`, kept `inject10`) to see if the layout survives the free
    steps;
  - a camera scaled by assumed / true depth as the principled middle;
  - more cases and seeds.

## 27 Nov, amendment 7 (Jiwon: rotonly to 50 steps; two more bad cases at step 10; general method parked)

- **Baseline reuse checked:** E3M's full seed-0 clips are byte-identical to E3K's hook-free clip and E3R's. The camera
  input and source video are byte-identical at E3R's commit and now. E3I step-10 `free` = E3D step-10 baseline,
  byte for byte. So `free` was not rerun.
- **Preview oddity explained:** a stopped run's step-10 clip and a stored step-10 estimate differ at 34-40 dB even
  within one run setting (rotonly stopped vs rotonly full: 37.6 / 39.6 dB). The difference is the preview path, not
  generation. Previews from the two paths are not compared.
- **Target builder:** takes cases on the command line; a gate against the reference footage (>= 30 dB on known
  pixels, frames 20-80, and >= 10 dB above the inverted rotation). Kept 36.2 / 9.0, lost 41.7 / 11.8 dB; the
  injected files rebuilt byte for byte.
- **Two more bad cases:** Dev static negatives rank 4 (`NCV9Zaha1uY`) and rank 6 (`yd5rmt7dn0s_0000035`). Their
  media is only in `pb_prepared.zip` (team Drive, private; not on this machine, the VM, the bucket or
  `request_46_persistbench_data.zip`). Jiwon chose the download. Not delivered yet, so `e3i_more` was skipped in this
  session.
- **Committed:** 35833bb (amendment 7, `configs/e3i_full.yaml`, `configs/e3i_more.yaml`, the builder), before any
  clip.

## 27 Nov, result 7a (run 14:28-15:45 UTC on vmem-e3m, vmem 35833bb, ~$1.06; L4 stockout 12:29-14:22)

- **Validity:** both clips steps 0-9 applied, gap 0.0, hashes match, 50 steps, estimates at 10/25/40.
- **Lost tower stays in place to the end:** IoU hidden 0.82, present 1.00 (E3M baseline 0.00 / 0.83). IoU per
  latent 0.84-0.97 through latent 17, then 0.80 / 0.72 / 0.71. Known-pixel PSNR +8.2 dB vs baseline (kept); flat
  from step 10 to the end (20.0 / 20.0 / 20.0 / 19.9). Unknown pixels 20.3 vs 13.8 dB.
- **Kept building unchanged:** in place in both (IoU hidden 0.33 / 0.33); +0.2 dB (snapped back), as at step 10.
- **Eye:** lost `rotonly_full` coherent and sharp through frame 80, close to the reference (the baseline slides and
  smears). Kept: coherent; generated walkers in both (prompt), a large foreground one at f20 in `rotonly_full`.
- Readout: `e3i_results.py full` (`$E3M_RESULTS/analysis/e3i_results_full.json`, `figures/e3i_strip_full.jpg`).

## 27 Nov, result 7b (run 21:23-22:06 UTC, vmem 35833bb, ~$0.60)

- **Media:** `pb_prepared.zip` fetched with `fetch_pb_prepared.sh` (Jiwon enabled gcloud Drive access and allowed
  the script). The zip is a Mac zip: the first chain picked the `__MACOSX` shadow folder ("source.mp4 missing");
  fixed in `prepare_and_launch_e3i_more.sh`.
- **Gate passed:** neg4 31.1 / 13.9 dB, neg6 34.6 / 8.6 dB. Targets: neg4 known 86 % at f0, 7 % at f40, 0 from
  f60 (the tree only in the first ~20 frames); neg6 75 -> 27 %.
- **Validity:** passed (steps 0-9, gap 0, hashes match, rotation-only).
- **Result:** no object in place in either case or condition. `free` washes out after frame 0 (travel asked: 91 and
  47 units vs <= ~10 in training); `inject10_rotonly` keeps a blurry coherent scene without the object. Known +2.2 /
  +1.9 dB.
- **Tracker prompt (amendment 8, post hoc):** the input's frame-0 mask misses the object in these cases (IoU with the
  reference f0 mask 0.05 / 0.00), so every clip first read "absent from frame 0". `--prompt reprojected` (the mask
  turned into the requested view, input-only) starts at 0.99-1.00; the objects are then lost by latent 1-2, same
  calls. On the first pair every in-place call is unchanged with the turned prompt (IoUs move 0.30-0.49 kept,
  0.84-0.88 lost).
- Figures: `$E3M_RESULTS/figures/e3i_strip_more_rp.jpg`, `e3i_targets_neg4_neg6.jpg`.

## 27-28 Nov, amendment 9 (da24897): amendment 8 withdrawn; controls registered

- **Why.** A step-by-step review with Jiwon found two problems.
  - E3I never ran the rotation-only camera without injection, so 7a's rescue can't yet be credited to the injection.
  - Every clip's frame 0 is the input's frame 0, so amendment 8's turned tracker start was wrong.
- **(a) Amendment 8 withdrawn.**
  - Frame 0 matches the input's at 22-35 dB and the requested view's at 10-17 dB, in all 14 E3I clips, injected or
    not.
  - From the turned start, SAM2 begins off the object (0.00-0.05) and loses it by latent 1-2; its "0.99" was the
    prompt against itself.
  - 7b is now read with the input start (`e3i_results_more.json`). No call changes.
- **(d) Rotation-only geometry** (`e3i_rotonly_geometry.py`, `analysis/e3i_rotonly_geometry.json`). This is the IoU a
  perfect rotation-only render would score in the hidden frames (the reference mask moved to where the object's
  frame-0 direction lands):
  - lost: 0.84 (observed 0.84 / 0.82). Offset 10 px; ~695 units away, the camera ends 15.6 from its start.
  - kept: 0.38 (observed 0.32-0.33). Offset 48 px; ~39 away, 12.4.
  - neg4: 0.00. The camera walks past the tree (~55 away, 91 of travel); its direction swings ~116° and leaves the
    view.
  - neg6: 0.00. Offset 106 px; ~194 away, 47.
  - So geometry explains all four rotation-only outcomes: rotation-only can only work when the object is far compared
    with the travel. For neg4 and neg6 no rotation-only render could have put the object in place.
- **(e) Frame 0** (`e3i_frame0.py`, `analysis/e3i_frame0.json`): general.
  - The counted clips are the 10 non-E3I clips whose cameras differ by >= 3° at frame 0: the white building in
    E3K/E3M/E3R, and Ll9U (21.6°) and YMZw (3.4°) in E3R/E3S.
  - Every one renders the input's frame 0, 17.5-22.3 dB closer to it than to the requested view's.
  - ReCamMaster ignores the first pose's rotation at frame 0.
- **(b) + (c) launched** 04:14 UTC on vmem-e3m (L4 stockout 03:11-04:08). `configs/e3i_control.yaml` (`rotonly_full`,
  2 clips, 50 steps), then `e3i_filler_test.py`.
- **(b) + (c) done** 05:42 UTC; the VM powered itself off at 05:43 (~1.5 h, ~$1.3). Downloaded to `$E3M_RESULTS`.

## 28 Nov, amendment 9 (b) and (c): results

- **(b) Camera only** (`e3i_results.py control` → `analysis/e3i_results_control.json`; validity passed: rotation-only
  camera, no inject record, 50/50 steps).
  - **Lost tower: the rescue is the camera's.** `rotonly_full` is in place with no injection: IoU 0.86 in the hidden
    frames, vs 0.82 with the injection and 0.00 for the baseline. Geometry (9d) predicted 0.84.
  - The injection still adds layout: +5.4 dB on the known pixels over the camera alone (19.9 vs 14.5 dB). It also
    holds the tower through the middle of the clip, where the camera alone lets it drift (IoU 0.93-0.97 vs
    0.41-0.49 at latents 5-11; eye: the towers slide right and come back). That middle stretch is not in the
    registered rule.
  - **Kept building:** in place in all three conditions (0.33). Unknown PSNR 10.2 dB (baseline 10.9, injected 10.1).
  - **People** (`e3i_control_sheet.py` → `figures/e3i_control_kept_16_48.jpg`): `rotonly_full` shows none. The
    injected clip shows several distorted figures from frame 16, so **the people come with the injection**. The
    baseline also has one figure at frames 24-48.
- **(c) Filler test** (`analysis/e3i_filler_test.json`). **Erode 1 is not enough in any case.**
  - Contaminated share in ring 2: 43 % (kept), 64 % (lost), 23 % (neg4), 15 % (neg6).
  - At erode 1, 0.7-3.8 % of the held cells carried filler.
  - Smallest erode that is enough: 4 for kept, 3 for lost and neg6, none up to 6 for neg4 (5 % contaminated even 5-8
    cells in).
  - TODO: verify whether neg4's deep contamination comes from the causal VAE's time direction.
- **So, for E3I so far:** no case where the injection decides the primary outcome.
  - The rotation-only camera decides the tower; geometry decides where the camera can work.
  - The injection sharpens the layout where it holds (+5 dB), brings the input's people in, and held a thin rim of
    filler.

## Amendment 10: the high-rise (run 28 Nov 22:41-23:33 UTC, vmem 4133fcc; read 29 Nov)

- **Runs:** (a) `rotonly`, step 10 (10.0 min); (b) `inject10_rotonly_full`, 50 steps (38.2 min). About $0.75 with
  the two model loads. Launched from `~/e3m_results/launch/e3i_highrise/`; the VM powered itself off.
- **Validity:** passed (rotation-only camera recorded; (a) no injection and a stop after step 10; (b) steps 0-9,
  gap 0, 50 steps, 7b's target hashes).
- **Readings** (`e3i_results.py highrise`, `highrise_full`; full text in prereg/E3I.md, Result, amendment 10):
  - (a) camera only, step 10: **in place**, IoU 0.47 in the hidden frames (9d: 0.00 for a perfect turn).
  - (b) injection to 50 steps: **in place by the rule** (IoU 0.22), **doubtful by eye**: the track follows the tree
    in front; the clearest tower is drawn right of the footprint.
  - Reading 2: 7b's step-10 injection adds +3.7 dB on known pixels over (a), "adds layout beyond the camera", but its
    object is lost at latent 3.
- **So:** on the high-rise as on the dam tower, the rescue is the camera's. Still no case where the injection
  decides placement.
- Eye-check sheets: scratch only (regenerate from the tracks in `output_masks/e3i_*_neg6.npz`).
