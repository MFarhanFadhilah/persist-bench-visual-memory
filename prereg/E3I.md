# E3I — inject the reprojected input into the first denoising steps, then let ReCamMaster run free

Written 26 Nov 2026, before the first clip; the design is as amended the same day before any clip (see
*Amendments*; earlier versions in git: 18db6c7, 8204570, 43c492b). Changes from now on go under *Amendments*.

- **Owner:** Jiwon (camera thread; Hans owns camera inputs, H1: he is told). **Config:** `configs/e3i_inject.yaml`.
- **Cases:** PersistBench's own task on two Dev cases from `data/cases/dev.csv`, both at seed 0, with the same rows,
  prompts and settings as their E3M runs (checked equal):
  - **kept:** `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`, the white building; hidden frames 64-80.
  - **lost:** `Film_Animation_vwTFMeeFads_0000017_obj_0003`, the dam tower, a camera-scale failure at x1.0; hidden
    frames 60-80.

  In both, the input is the input view (`source.mp4`, `input_c2w.npy`) and the requested camera is the reference
  view's (`target_c2w.npy`).
- **New code:**
  - `vmem/data/reproject.py`: camera-to-camera reprojection.
  - `hooks.inject` (`vmem/models/hooks.py`), with its seams (`scheduler_next_sigma`, `encode_video`,
    `latent_known_mask`) and the per-case target (`vmem.models.recammaster.inject_target`).
  - `sampling.camera_rotation_only` (`vmem/data/cameras.py`).
  - Pre-flight checks in `vmem/experiments/run.py`.
  - Tests:
    - `tests/test_reproject.py`: one camera-to-camera matrix equals the trip through the world, even far from the
      origin; a turn is the same homography at any depth; a slide matches the plane homography; a near object
      occludes what is behind it; unseen pixels are unknown.
    - `tests/test_inject.py`, run with ReCamMaster's own FlowMatchScheduler:
      - held cells equal the noised target exactly;
      - unknown cells and the free steps are untouched;
      - holding to the end returns the target;
      - the model is handed exactly what was held;
      - it chains with tweedie and comes off cleanly.
    - `tests/test_cameras.py`: rotation-only keeps the turns, drops every translation, and refuses a scale or an
      offset.
- **Why.**
  - ReCamMaster places content well under rotation but misreads translation (E3P, E3O, E3T). On these cases the
    translation is the shared camera path (vwTFM 23 units), which slides the tower out.
  - Layout is settled by step 10 of 50 (E3M check; E3P: the camera becomes layout in blocks 9-14).
  - PersistBench renders the input and reference views from one 360-degree camera, so at every frame the requested
    view is the input camera turned: what the input sees can be put into the requested view exactly by geometry.
  - So: give the model that layout for steps 0-9 and let it run free. Does the layout survive? And does the object
    stay in place in the hidden frames, where geometry has nothing and the model must remember?

## Target (built before any clip)

`experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_targets.py`, from the INPUT only (AGENTS.md rule
12): the input frames, the input camera and the requested camera; no reference pixels or masks.

- **One camera-to-camera matrix per frame:** `T_f = inv(c2w_requested,f) @ c2w_input,f`. This is the same transform
  as c2w then w2c through the world (tested equal), composed once.
- **The cameras share their centre in every frame** (checked: largest gap 0), so `T_f = [R_ref,f^T R_in,f | 0]` is a
  pure rotation. The reprojection is then the homography `K R K^-1`: exact at any depth, with no depth map.
- **Each target frame comes from the input frame of the same moment.** Fusing frames through a world point cloud
  would need depth and smear moving things; it is left for later.
- **Known pixels** are those the input frame sees; the rest are unknown, and among them is the object once it has
  left the input view. Unknown pixels are filled smoothly only so the VAE sees no hard edge, and never injected.

| Case | Known share, frames 0 / 40 / 60 / 80 | Share of the object the target knows, same frames | Known latent cells |
|---|---|---|---|
| kept | 85 / 31 / 20 / 14 % | 100 / 53 / 0 / 0 % | 41 % |
| lost | 96 / 73 / 35 / 14 % | 100 / 100 / 0 / 0 % | 63 % |

Checked by eye (`$E3M_RESULTS/figures/e3i_targets.jpg`): wherever known, the target matches the reference footage,
the object's outline included.

## The injection (`hooks.inject`)

- The target video is VAE-encoded by the pipeline's own encoder, with the tiling it uses for the source video.
- A latent cell is known only if every pixel it encodes is (latent frame 0 = video frame 0, then 4 video frames per
  latent, 8 x 8 px), then one more cell is taken off the known region's edge.
- After each of steps 0-9, the scheduler's output becomes, in known cells,

      x_next = (1 - sigma_next) z_target + sigma_next eps

  This is the scheduler's own noising (`add_noise`), with eps the clip's own starting noise (the latent at step 0,
  where sigma = 1). Unknown cells are untouched. From step 10 the model runs free.
- **How faint this is.** With ReCamMaster's schedule (shift 5, 50 steps), the target's weight in a held cell is
  1 - sigma_next: 0.4 % after step 0, rising to 4.8 % after step 9 (11.8 % would need 20 steps, 23 % 30). Whether
  the model reads so faint a layout is part of the question. The estimates at steps 9 and 10 show it; a longer
  injection is the follow-up if it does not.
- **Recorded per clip** (`describe()`): the injected steps, the sigma at release, the known share, the target files'
  hashes, and `into_model_max_gap`, the largest difference in the known cells between the latent the model is next
  handed and what was held (0 = the injection reached the model).

## Runs

Six full 50-step clips: seed 0, CFG 5, both passes. Clean-video estimates are kept and decoded at steps 9, 10, 15
and 25.

| Condition | Camera given to the model | Injection |
|---|---|---|
| `free` | the dataset's requested camera (the benchmark run) | none |
| `inject10` | the dataset's requested camera | steps 0-9 |
| `inject10_rotonly` | its rotations, every translation 0 (`sampling.camera_rotation_only`) | steps 0-9 |

In `inject10_rotonly` the shared path, which the model misreads, never reaches it. In ReCamMaster's convention,
zero translation literally means "stay at the input's first position", which the moving input contradicts. The
model barely perceives far movement, but that contradiction is part of what is tested.

## Measurements and readings

`experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_results.py`, against the real reference footage.

1. **The object in the hidden frames (primary).**
   - SAM2 tracks the object from the input's frame-0 mask (`track_output_object.py`, as E3P), one video frame per
     latent frame.
   - Measure: IoU with the reference mask per latent frame.
   - In place = present in >= half of the hidden latent frames, and mean IoU there >= 0.15 (Hans's E2 rule).
   - Read per case and condition. Expectation: `free` repeats E3M (kept in place, lost not).
   - Does an injection put the lost tower in place without moving the kept building out of place?
2. **Does the injected layout survive?** Delta = PSNR against the reference on the target-known pixels of video frames
   20-80, injected minus `free`.
   - **Kept** if delta >= 3 dB; **snapped back** if delta <= 1 dB; **partly kept** in between.
   - Also the PSNR at steps 9, 10, 15, 25 and the end: how much is lost, and by when.
3. **The camera input:** `inject10_rotonly` against `inject10`, by measures 1 and 2. Does removing the translation
   from the camera input help the layout and the object survive?
4. **What the model supplies (descriptive):** PSNR against the reference on the target-unknown pixels, and an eye
   check of those regions (coherent, smeared, broken; visible seams).

- **Validity check (on return, before any reading):** each `inject10*` clip must record steps 0-9 applied,
  `into_model_max_gap` 0, and the hashes of the target files built here. If not, the hook did not act as tested, and
  those clips are not read.
- **Seen before this registration:**
  - the cases' footage, masks and E3M clips;
  - the targets and masks, and every job's set-up, captured through `generate()` and `build_token_info`: the cameras
    as in the table above (rotation-only: |t| = 0); the known latent cells.

  No E3I clip.
- **Reviewed before the run:** an independent read of the code against upstream confirmed:
  - the injection formula and sigma_next (including the last step);
  - the starting noise at step 0;
  - the VAE's frame and pixel grouping (`wan_video_vae.py`);
  - dtypes, devices and memory;
  - the camera-to-camera direction;
  - rule 12.

  It found the warp's occlusion order wrong (fixed and tested; irrelevant to a pure rotation) and the first
  validity check testing the model rather than the hook (replaced).
- **Not verified before the run:**
  - the hook on the GPU at full size (tested on CPU, also in bfloat16);
  - the VAE encoding of the target, which is the pipeline's own call, as for the source video. A known cell still
    depends a little on pixels outside its block; `erode: 1` is a margin.
- **Budget:** 6 clips (`--dry-run`: 204 min + 7 min load), plus 24 estimate decodes (~45 min) and 4 target encodes:
  ~4.3 h, ~$3.70; cap $4.00. The VM is shared with Shifeng: launch only while it is stopped.
- **Stop condition:** a clip fails twice.

## Amendments

All before any clip, 26 Nov 2026:

1. **18db6c7:** first registration, on E3O's near and far scenes with an artificial request (the footage's own path
   + 1 unit right) and depth-based reprojection.
2. **8204570:** the third condition became rotation-only (Jiwon: the input's own camera still carries its whole
   path).
3. **43c492b:** corrected the injected target's weight (0.4-4.8 %, not 5-12 %).
4. **This version (Jiwon):** the requested camera should be the dataset's, not an invented shift. The cases became
   PersistBench's kept and lost Dev pair, with input view, reference camera and hidden frames from `dev.csv`. Because
   the two views share their centre, the reprojection became an exact rotation with no depth. The truth for every
   measure became the reference footage, so the target is no longer its own yardstick. The primary reading became the
   object's placement in the hidden frames.
5. **Every clip stops after step 10 (26 Nov 2026, 22:28 EST, Jiwon, before any clip).**
   - **The clip:** the video is the clean-video estimate at step 10, the first step after release: the model's own
     picture right after the last held step. Step 9, the last held step, is decoded beside it (`tweedie` steps 9 and
     10, `stop_after: 10`). Tested: the stop reads the latent held after step 9, the hook still records
     `into_model_max_gap`, and the scheduler comes off (`tests/test_inject.py`).
   - **The question this first run answers:** does the model take up the injected layout at all, even though the
     target is only 0.4-4.8 % of the held cells?
   - **Deferred to full clips** if it does: whether the layout survives the free steps 10-49.
   - **Readings, adjusted:**
     - Primary: the object's placement against the reference mask (IoU, hidden and visible latent frames) in the
       step-10 estimate.
     - Presence in the hidden frames is reported with care: step-10 previews show placement reliably but can show an
       object present that the finished clip loses (E3M check).
     - Reading 2: PSNR against the reference on the known pixels of the step-10 estimate, injected minus `free`, with
       the same thresholds.
     - Readings 3 and 4 as before, on the step-10 estimates.
   - **Budget:** 6 step-10 previews (`--dry-run`: 54 min + 7 min load), plus 6 step-9 decodes: about 1 h, about
     $0.90; cap $1.50.
6. **Scope of the method (clarification, no change to this run).** The method is general: requested and input cameras
   may differ in both rotation and translation at each moment. The per-frame camera-to-camera transform then has a
   turning part, exact with no depth, and a moving part that shifts each point by about (distance moved) / (its
   depth), from the input's own stereo depth. Regions the requested camera sees that the input frame does not are
   unknown, including those behind nearer objects. `vmem/data/reproject.py` implements and tests both parts.
   PersistBench's two views share their centre, so this run exercises only the turning part. Testing the moving part
   needs pairs where the requested camera really stands elsewhere, with real footage from there as the truth (for
   example ReCamMaster's MultiCamVideo); the target builder would then take a depth map instead of refusing pairs
   whose centres differ.
7. **The winner to 50 steps; two more bad cases at step 10; the general method parked (27 Nov 2026, Jiwon, after the
   step-10 result, before any clip of what this adds).**
   - **(a) `inject10_rotonly` to the end** (`configs/e3i_full.yaml`, condition `inject10_rotonly_full`): the step-10
     run's `inject10_rotonly` on the kept and lost pair, not stopped. Estimates decoded at steps 10, 25 and 40, the
     steps E3M decoded.
     - **Baseline, not rerun:** the existing full seed-0 clips, `outputs/E3M/baseline/<uid>_s0`. They are
       byte-identical to E3K's hook-free clip (kept) and to E3R's (both).
     - **Checked before this amendment:**
       - the camera input and the source video are byte-identical at E3R's commit (2da7d69) and now;
       - prompt, seed and sampling settings are identical in the run records;
       - E3I's step-10 `free` clips are byte-identical to E3D's step-10 baseline.

       E3M's stored step-10 previews differ from E3I's step-10 `free` clips (34-40 dB), so previews from the two paths
       (stopped run vs. stored estimate) are not compared with each other.
     - **Readings 1-4 as registered,** on the finished clips: `inject10_rotonly_full` against the E3M baseline, with
       reading 2's thresholds. PSNR at steps 10, 25 and 40 is compared with E3M's decodes at the same steps (same
       path).
     - **The question:** does the lost tower stay in place through step 50, with the kept building still in place?
     - **Validity:** as before (steps 0-9 applied, `into_model_max_gap` 0, target hashes kept f68a72d5a6f79252 /
       ebfc2bc99d2b9ec4, lost 51baa45a3219bce7 / 0cd0422b6148dc05).
   - **(b) Two more bad cases at step 10** (`configs/e3i_more.yaml`):
     - **Cases:** the next static Dev negatives in rank order (`selection_manifest.csv`; rank 2 is the lost tower):
       rank 4 `Science_Technology_NCV9Zaha1uY_0000035_obj_0016` and rank 6
       `Travel_Events_yd5rmt7dn0s_0000035_obj_0001`. Negative means ReCamMaster failed in Guangzhao's scores.
     - **Media:** the team's prepared Dev media (`pb_prepared.zip` on the team Drive), `vmem.data.prepare` output like
       every Dev case.
     - **Conditions:** `free` and `inject10_rotonly`, exactly as in the step-10 run (stop after step 10, step 9
       decoded).
     - **Gate, before any clip** (`e3i_targets.py neg4 neg6`): the builder refuses cameras that do not share a centre.
       The target must match the reference footage on its known pixels at >= 30 dB (mean over video frames 20-80),
       and at >= 10 dB above the same warp with the rotation inverted. On the first pair this gives 36.2 / 9.0 dB
       (kept) and 41.7 / 11.8 dB (lost), with the injected files rebuilt byte for byte. A case that fails is not run.
     - **Readings 1-4 as in amendment 5,** per case. `free` is these cases' first clip with our setup, so whether
       each is bad under seed 0 is read from `free` itself.
     - **Seen before this amendment:** the cases' table rows, ranks and Guangzhao's scores. Not their footage.
   - **(c) Parked, not part of E3I now:** trajectories where the requested camera stands elsewhere than the input
     camera at the same moment. This needs:
     - per-frame depth from the input alone (plane-sweep stereo on `source.mp4` with `input_c2w.npy`);
     - unconfident depth counted as unknown;
     - a validation that reprojects input frame f-k into the requested camera at f, against the reference footage;
     - possibly a per-case travel scale from E3O's assumed depth (20-55 units).

     Not needed for PersistBench, where the two cameras share a centre at every frame.
   - **Budget:** (a) 2 clips, 68 min + 7 min load + 6 decodes (~11 min), ~$1.25, cap $1.60. (b) 4 previews, 36 min
     + 7 min load + 4 decodes, ~$0.70, cap $1.00. Run in one VM session when (b)'s media arrives in time, otherwise in
     two. The VM is shared with Shifeng: start it only while it is stopped.
