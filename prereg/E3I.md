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
8. **The tracker's starting mask (27 Nov 2026, after the 7b clips and their first readout: post hoc).** SAM2 was
   prompted with the input's frame-0 object mask, on the assumption that the output's frame 0 shows the object where
   the input does. In 7b's cases the requested view is already turned at frame 0, so that mask misses the object
   (IoU with the reference frame-0 mask 0.05 and 0.00; the first pair 0.84 and 0.37). Every 7b clip read as "absent"
   from frame 0, which measures the prompt, not the model.
   - **Change:** `track_output_object.py --prompt reprojected` turns the input's frame-0 mask into the requested view
     with the frame-0 camera-to-camera rotation (as the targets; input mask and cameras only). IoU with the reference
     frame-0 mask: 0.99, 1.00, 0.99, 0.99 (kept, lost, neg4, neg6).
   - **Reported:** 7b with the turned prompt; the first pair with both (`e3i_results[_full]_rp.json`). Every in-place
     call on the first pair is the same under both prompts.
9. **Amendment 8 withdrawn; the missing controls (27 Nov 2026, Jiwon. (a) is post hoc. (b) to (e) are registered
   before any clip, or any number, of what they add.)**
   - **(a) Amendment 8 withdrawn (post hoc).**
     - **The output's frame 0 is the input's frame 0.** In all 14 E3I clips, in every condition, injected or not, the
       clip's frame 0 matches the input's frame 0 at 22-35 dB and the reference footage's at 10-17 dB. The injected
       target's frame 0 matches the reference footage at 35-44 dB on its known pixels, so the model overrides the
       injection there.
     - **The model does this, not the code.** ReCamMaster's pipeline only concatenates the source latents
       (`wan_video_recammaster.py`); nothing copies the first frame.
     - **So the input's frame-0 mask is where the object is in the output's frame 0,** and it was the right tracker
       start. Amendment 8's premise, that this mask misses the object, was wrong. A low IoU at latent 0 against the
       reference mask is a real frame-0 error of the model, not of the prompt.
     - **What the turned start actually did.** It starts SAM2 off the object (IoU 0.00-0.05 with the input-view object
       at latent 0), which then loses it by latent 1-2. Its "IoU 0.99 at latent 0" was the prompt compared with
       itself. From the input start SAM2 keeps hold of the object for up to 6 latent frames (neg6 `free`).
     - **Change:** 7b is read with the input start, as registered (`e3i_results_more.json`). The turned-start numbers
       (`*_rp.json`) are withdrawn, including as a sensitivity check on the first pair. No call changes: 7b is not in
       place under either start, and the first pair's registered readings already used the input start.
     - `track_output_object.py --prompt reprojected` stays, off by default, for outputs that do render the requested
       frame 0.
   - **(b) The camera without the injection** (`configs/e3i_control.yaml`, condition `rotonly_full`).
     - **Why.** E3I never ran the rotation-only camera without injection, so 7a's rescue cannot yet be credited to the
       injection. The earlier evidence points both ways:
       - ×0.1794 alone kept the tower in place at seeds 1 and 2 (E3P: 0.41, 0.28);
       - at seed 0 it did not (Hans's E2 preview: off at latent 11);
       - translation 0 alone has never run.
     - **The run:** `inject10_rotonly_full` without `hooks.inject`. Same cases (kept, lost), seed 0, prompt, source
       video and rotation-only camera; 50 steps; estimates decoded at 10, 25 and 40.
     - **Readings:** as 7a, against the same truth: input-mask tracker start; PSNR on the E3I targets' known and
       unknown pixels, frames 20-80.
     - **Decision, lost tower:**
       - `rotonly_full` in place: the rescue is the camera's. The injection's own part is read as
         `inject10_rotonly_full` minus `rotonly_full` on the known pixels: >= 3 dB adds layout beyond the camera,
         <= 1 dB adds nothing measurable, in between partly. The IoU in the hidden frames is reported beside it.
       - Not in place: the rescue needs both. Neither the injection with the dataset's camera (`inject10`, step 10)
         nor this camera alone keeps the tower.
     - **Kept building (descriptive):**
       - in place or not;
       - PSNR on the unknown pixels against the baseline (10.9 dB) and `inject10_rotonly_full` (10.1 dB);
       - eye check of frames 16-48 for people the reference footage does not show. If `rotonly_full` shows them too,
         they come with the camera; if not, with the injection.
     - **Validity:** the record shows `camera_rotation_only`, no inject record, and 50 steps.
   - **(c) Does the filler reach the held cells?** (`e3i_filler_test.py`, in the same VM session.)
     - **Why.** The targets' unknown pixels are filled by inpainting only for the VAE, and they are never held. But a
       latent cell depends on pixels beyond its 8 × 8 block and, through the causal VAE, on earlier frames. `erode: 1`
       trims only one cell.
     - **Test:**
       - Encode each of the four targets with the pipeline's VAE, as `hooks.inject` does, in versions identical on
         the known pixels: as injected; unknown mid-grey; unknown uniform noise. Encode the injected version twice
         more, as the floor.
       - Per known cell: the larger RMS difference (over channels) to the two alternatives, divided by the injected
         latent's RMS over the held cells. Contaminated: > 0.1.
       - Read by the cell's distance to the nearest unknown cell. Erode e holds the cells farther than e. A leak sits
         at the edge, and a whole contaminated ring is only ~1% of the held cells, so the rule is judged ring by ring.
     - **Decision:**
       - Erode e is enough if, at every distance > e, <= 1% of the cells are contaminated.
       - If erode 1 is not enough in some case, those clips held filler in the rings in question (reported per case),
         and later injections use the smallest enough width.
     - **Checked first** on a fake encoder that leaks exactly 2 cells: rings 1-2 read contaminated, none beyond, and
       erode 2 is enough.
   - **(d) Can rotation-only place each object, geometrically?** (CPU, existing footage.)
     - **Why.** This tests the explanation "rotation-only works when the object is far compared with the camera's
       travel". It replaces a bare depth estimate with the quantity that explanation needs.
     - **Method:**
       - A perfect rotation-only render looks from the camera's first position, turned as the requested camera is at
         frame k. It puts the object where its frame-0 direction lands: `K R_k^T d_0`, with `d_0` the world ray
         through the object's reference-mask centroid at frame 0. The truth is the centroid at frame k.
       - Move the reference mask at k by that offset and compare it with itself. The result is the IoU a perfect
         rotation-only render would score; take its mean over the hidden latent frames.
       - Also reported: the object's parallax (the angle between `d_0` and `d_k`) and the depth it implies (the
         camera's travel across the ray / tan of that angle).
     - **Decision:**
       - The explanation accounts for the data if the predicted IoU is < 0.15 where rotation-only failed (neg4,
         neg6) and >= 0.15 where the object stayed in place (lost, kept).
       - A failed case predicted >= 0.15 is not explained by geometry. Then the out-of-range camera, the frame-0 jump
         or the weak injection did it.
     - **Caveats:** a mask centroid is not a fixed 3D point (E3T). The reference mask only measures here; it never
       generates.
   - **(e) Does ReCamMaster always render the input's frame 0?** (CPU, existing clips.)
     - **Data:** every clip on this machine whose case media is here, from E3M, E3R, E3K, E3S, E3B, E3D, E3P and E3I.
       For each: the PSNR of its frame 0 against the input's frame 0 and against the reference footage's, and the
       angle between the two cameras at frame 0. E3O's clips are uninformative: their camera is their own footage's,
       so the angle is 0.
     - **Decision:**
       - General if, in every clip whose cameras differ by >= 3° at frame 0, frame 0 is >= 5 dB closer to the
         input's.
       - Not general if any such clip is >= 5 dB closer to the reference footage's.
       - Clips under 3° are listed, not counted.
       - E3I's 14 clips were seen in (a), so the test is the other clips.
   - **Budget, (b) + (c):**
     - (b): 2 clips, `--dry-run` 68 min + 7 min load, plus 6 decodes (~11 min).
     - (c): a second load (~7 min) + 16 encodes (~5 min).
     - About 1.6 h, ~$1.35; cap $1.80.
     - The VM is shared with Shifeng: start it only while it is stopped.
10. **The high-rise: the camera-only control at step 10, and the injection finished (28 Nov 2026, Jiwon, before
    either clip).**
    - **Why.**
      - The high-rise (neg6) is the failing case where a camera that only turns can still see the object. From the
        first position, turned as requested, it is in front and in frame in every hidden frame (E3W reassessment,
        `e3w_reassess.py`). The tree (neg4) is behind that camera and is left out.
      - 7b ran only `free` and `inject10_rotonly`, both stopped at step 10. The camera-only control that 9b added for
        the kept/lost pair is missing here, and E3I's method was never finished on this case.
    - **Runs** (seed 0, everything else as 7b and 7a):
      - **(a) `rotonly`, stopped after step 10** (`configs/e3i_highrise.yaml`): the requested camera's rotations, no
        translation, no injection. Jiwon chose a step-10 preview for this clip.
      - **(b) `inject10_rotonly_full`, 50 steps** (`configs/e3i_highrise_full.yaml`): 7b's target and camera, not
        stopped, as 7a.
    - **Readings** (`e3i_results.py`, sets `highrise` and `highrise_full`, as 7b: SAM2 from the input's frame-0
      mask; Hans's in-place rule on the hidden frames; PSNR on known and unknown pixels, frames 20-80):
      1. **Primary:** in place or not, for (a) and for (b).
         - 9d predicts neither: a perfect rotation-only render puts the high-rise 88-125 px off its place in the
           hidden frames (predicted IoU 0.00).
         - So in place in either clip would mean that the clip already makes part of the camera's move, as the
           tower's did (E3W amendment 2).
      2. **The injection at step 10, with the camera held fixed:** the known-pixel PSNR of 7b's `inject10_rotonly`
         against (a), read with the words of 9b (>= 3 dB: adds layout beyond the camera; <= 1 dB: adds nothing
         measurable; between: adds partly).
      3. **Descriptive:** (b) against 7b's step-10 `inject10_rotonly` (what the last 40 steps change); eye check.
    - **Validity:**
      - (a): the record shows `camera_rotation_only`, no inject record, and a stop after step 10.
      - (b): inject applied at steps 0-9, gap 0, 50 steps, target hashes as 7b (c4b07e48c08733eb /
        0a571089746fd71d).
    - **Caveat (registered):** step-10 previews read placement, not hidden-frame presence. The tower's preview showed
      it in 5 of 6 hidden frames, the finished clip in 2 of 6. So (a) present in the hidden frames is read as "drawn
      at step 10", not as kept.
    - **Budget:** two runs on vmem-e3m (two model loads, ~7 min each): (a) ~9 min + 1 decode; (b) ~34 min + 3 decodes.
      About 65 min, ~$0.95; cap $1.30. The VM is shared with Shifeng: start it only while it is stopped.

## Result (27 Nov 2026; run 09:03-10:08 UTC on vmem-e3m, vmem 8ebdb13; `$E3M_RESULTS/analysis/e3i_results.json`)

**Validity check: passed.** All four injected clips recorded steps 0-9 applied, `into_model_max_gap` 0.0, sigma
0.952 at release, and target hashes equal to the files built here (kept: video f68a72d5a6f79252, mask
ebfc2bc99d2b9ec4; lost: 51baa45a3219bce7, 0cd0422b6148dc05). The two `rotonly` clips recorded
`camera_rotation_only`.

**Step-10 estimates, against the reference footage:**

| Case | Condition | In place (hidden) | Present | IoU hidden | PSNR known / unknown, frames 20-80 |
|---|---|---|---|---|---|
| kept | free | yes | 1.00 | 0.30 | 12.5 / 11.5 dB |
| kept | inject10 | yes | 1.00 | 0.38 | 15.1 / 12.1 dB |
| kept | inject10_rotonly | yes | 1.00 | 0.32 | 12.9 / 10.2 dB |
| lost | free | no | 0.83 | 0.00 | 12.1 / 14.5 dB |
| lost | inject10 | no | 0.33 | 0.18 | 18.3 / 16.9 dB |
| lost | inject10_rotonly | **yes** | 1.00 | **0.84** | 20.0 / 21.3 dB |

**IoU per latent frame:**

- lost `free`: falls from 0.84 to 0 by latent 6 (the slide, as E3M).
- lost `inject10`: 0.84-0.95 through latent 13 while the target holds the tower, then 0.71 / 0.58 / 0.48 and 0
  from latent 17.
- lost `inject10_rotonly`: 0.84-0.96 through the clip (hidden latents 0.74-0.92).
- kept `inject10`: 0.61-0.95 in latents 1-11 (`free`: 0.38-0.57), back to 0.33-0.42 in the hidden frames.

**Readings:**

1. **Primary.** With the rotation-only camera, the injection keeps the lost tower in place through the hidden frames
   (IoU 0.84, present 1.00), and the kept building stays in place (0.32). With the dataset's camera
   (`inject10`), the tower is placed right only while the target holds it. Once the target no longer sees it, the
   camera's translation carries it out.
2. **The model takes up the injected layout,** even at 0.4-4.8 % of the signal: known-pixel delta vs `free`
   - `inject10`: kept +2.6 dB (partly kept), lost +6.2 dB (kept);
   - `inject10_rotonly`: kept +0.4 dB (snapped back), lost +8.0 dB (kept).

   Step 9 and step 10 agree within 0.3 dB: nothing changes at release.
3. **The camera input decides which case gains.**
   - Far scene (the tower, ~620 units away; its 23-unit path barely shows): removing the translation is decisive.
   - Nearer scene (the building, ~26 units; its 12-unit path shows as clear parallax): removing it costs, and the
     dataset's camera works better.

   This matches the depth-scale reading (E3T, E3O): the translation to tell the model is about (the depth it
   assumes) / (the true depth). That is about 0 for the far tower and about 1 for the building.
4. **What the model supplies:** where the target was unknown, lost `rotonly` matches the reference far better than
   `free` (21.3 vs 14.5 dB), the hidden tower included. Eye: in place and coherent through frame 80. The kept
   building's unknown regions are blurry in every condition (step-10 previews).

**Caveats:**

- Step-10 previews: whether the layout survives the free steps 10-49 is untested. Presence at step 10 can exceed a
  finished clip's.
- One seed and two cases.
- PSNR is low overall because previews are blurry; the comparisons are within a case.

## Result, amendment 7a (27 Nov 2026; run 14:28-15:45 UTC on vmem-e3m, vmem 35833bb; `$E3M_RESULTS/analysis/e3i_results_full.json`)

**Validity check: passed.** Both clips recorded steps 0-9 applied, `into_model_max_gap` 0.0 and the target hashes
above; 50 steps, no early stop.

| Case | Condition | In place (hidden) | Present | IoU hidden | PSNR known / unknown, frames 20-80 | Known at steps 10 / 25 / 40 |
|---|---|---|---|---|---|---|
| kept | baseline (E3M) | yes | 1.00 | 0.33 | 11.8 / 10.9 dB | 12.5 / 12.2 / 11.9 |
| kept | inject10_rotonly_full | yes | 1.00 | 0.33 | 11.9 / 10.1 dB | 12.9 / 12.5 / 12.2 |
| lost | baseline (E3M) | no | 0.83 | 0.00 | 11.7 / 13.8 dB | 12.1 / 11.9 / 11.8 |
| lost | inject10_rotonly_full | **yes** | 1.00 | **0.82** | 19.9 / 20.3 dB | 20.0 / 20.0 / 20.0 |

**Readings:**

1. **Primary.** The rescue survives the free steps: the lost tower is in place in the finished clip's hidden frames
   (IoU 0.82; per latent 0.84-0.97 through latent 17, then 0.80 / 0.72 / 0.71). The kept building stays in place,
   no better and no worse than the baseline.
2. **The layout is kept to the end:** lost +8.2 dB vs the baseline (kept), unchanged from step 10 (20.0 dB at 10, 25
   and 40, 19.9 at the end). Kept +0.2 dB (snapped back), as at step 10.
3. **The camera input:** as at step 10, removing the translation decides the far tower and does nothing for the
   building.
4. **What the model supplies:** lost unknown-region PSNR 20.3 vs 13.8 dB. Eye: coherent and sharp through frame 80.

**Also checked:** a stopped run's step-10 clip and the full run's stored step-10 estimate differ at 37.6 / 39.6 dB,
the same size as the E3M-vs-E3I preview difference, so that difference is the preview path, not generation.

**Caveats:** one seed and two cases. The kept case gains nothing from `rotonly`. The two more bad cases (7b) are not
run yet.

## Result, amendment 7b (27 Nov 2026; run 21:23-22:06 UTC on vmem-e3m, vmem 35833bb; `$E3M_RESULTS/analysis/e3i_results_more.json`)

**Gate:** both targets passed (neg4 31.1 dB vs 13.9 inverted; neg6 34.6 vs 8.6). **Validity:** both injected clips
recorded steps 0-9 applied, gap 0.0, target hashes neg4 06b1b42ab2696653 / 1fb63cd4ed7f37a2, neg6 c4b07e48c08733eb /
0a571089746fd71d, rotation-only camera.

| Case | Camera asked of the model | Condition | In place (hidden) | IoU hidden | PSNR known / unknown, frames 20-80 |
|---|---|---|---|---|---|
| neg4 (snowy forest, one tree) | ends 91 from its start (path 95), turns 118 deg | free | no | 0.00 | 11.8 / 14.6 dB |
| neg4 | | inject10_rotonly | no | 0.00 | 14.0 / 12.6 dB |
| neg6 (city park, a high-rise) | ends 47 from its start (path 47), turns 10 deg | free | no | 0.00 | 12.0 / 11.6 dB |
| neg6 | | inject10_rotonly | no | 0.00 | 13.9 / 12.1 dB |

Read with the input start, as registered (amendment 9a withdrew amendment 8's turned start). Every clip's frame 0
is the input's frame 0, 7° (neg4) and 12° (neg6) away from the requested view's. So the object starts off its
requested place: IoU 0.05 / 0.00 at latent 0. It never reaches the place: IoU <= 0.11 in every latent frame, 0 in the
hidden ones. SAM2 holds the object in the clip for 0-6 latent frames, then loses it in the smear. Same calls under
the withdrawn turned start.

**Readings:**

1. **Primary.** Neither condition puts the object in place in either case: the step-10 rescue of the lost tower does
   not carry over to these two.
2. Known-pixel delta vs `free`: neg4 +2.2 dB, neg6 +1.9 dB (partly kept).
3. **The camera input.** Both cases ask for far more travel than the first pair: their cameras end 91 and 47 units
   from where they start, against 12 and 16 (straight-line distance; vwTFM's path is 23.25, as in E3P), and
   ReCamMaster trained on <= ~10. `free` collapses into a wash after frame 0 in both (eye): a camera failure.
   Without the travel, `inject10_rotonly` keeps a coherent scene (eye: a blurry snowy slope; a blurry park with
   buildings), but turning in place cannot reach a view taken 47-91 units away unless the object is far compared
   with that travel.
4. **What the injection could carry:** the requested view turns away from the input fast. The target knows the tree
   only in the first ~20 frames (0 % from frame 40) and 8 % of the high-rise at frame 40 (the tower: until ~frame 50).

**Caveats:** step-10 previews, one seed. Object depths were not measured, so the reading that rotation-only works
only for objects far compared with the travel is not tested here.

## Result, amendment 9 (d) and (e) (28 Nov 2026; CPU, on existing footage and clips)

**(d) Rotation-only geometry** (`e3i_rotonly_geometry.py`; `$E3M_RESULTS/analysis/e3i_rotonly_geometry.json`):

| Case | Rotation-only outcome | Perfect rotation-only IoU, hidden frames | Offset | Parallax | Depth / camera's end distance |
|---|---|---|---|---|---|
| lost | in place (0.84 step 10, 0.82 at 50) | 0.84 | 10 px | 0.8° | ~695 / 15.6 |
| kept | in place (0.32 / 0.33) | 0.38 | 48 px | 4.9° | ~39 / 12.4 |
| neg4 | not in place | 0.00 | behind the turned camera | 116° | ~55 / 90.8 |
| neg6 | not in place | 0.00 | 106 px | 11.7° | ~194 / 47.1 |

Registered reading: explained, in all four cases. The predicted IoU is < 0.15 exactly where rotation-only failed and
>= 0.15 where the object stayed in place, and the predicted values are close to the observed ones. In neg4 and neg6
no rotation-only render, however good, puts the object in place: there the camera's travel is a large fraction of the
object's distance (neg4: the camera walks past the tree).

**(e) Frame 0** (`e3i_frame0.py`; `$E3M_RESULTS/analysis/e3i_frame0.json`). Registered reading: **general**.

- **Counted:** the 10 non-E3I clips whose cameras differ by >= 3° at frame 0: kept in E3K (4), E3M and E3R; Ll9U
  (21.6°) and YMZw (3.4°) in E3R and E3S.
- **Result:** every one's frame 0 is the input's, 17.5-22.3 dB closer to it than to the requested view's. The E3I
  clips agree (8.8-22.2 dB).
- **Listed, not counted:** the dam tower (1.1°, 42 clips) and E3O (0°).
- **Consequences:**
  - ReCamMaster ignores the first pose's rotation at frame 0, so every case whose requested view starts turned begins
    wrong, in every condition.
  - The tracker's start must be the input's mask.
  - Injecting the requested view at latent 0 is overridden.

## Result, amendment 9 (b) and (c) (28 Nov 2026; run 04:14-05:42 UTC on vmem-e3m, vmem da24897; `$E3M_RESULTS/analysis/e3i_results_control.json`, `e3i_filler_test.json`)

**Validity (b): passed.** Both records show `camera_rotation_only: true`, no inject record, 50 of 50 steps, config
hash 14beb090a70d. The targets (for the readings and the filler test) carry the hashes above. **Cost:** the VM ran
04:13-05:43 UTC, ~1.5 h, ~$1.3 at $0.85/h (cap $1.80).

**(b) The camera without the injection** (`e3i_results.py control`; tracker started from the input's mask):

| Case | Condition | In place (hidden) | Present | IoU hidden | PSNR known / unknown, frames 20-80 | Known at steps 10 / 25 / 40 |
|---|---|---|---|---|---|---|
| kept | baseline (E3M) | yes | 1.00 | 0.33 | 11.8 / 10.9 dB | 12.5 / 12.2 / 11.9 |
| kept | rotonly_full | yes | 1.00 | 0.33 | 10.1 / 10.2 dB | 10.2 / 10.1 / 10.1 |
| kept | inject10_rotonly_full | yes | 1.00 | 0.33 | 11.9 / 10.1 dB | 12.9 / 12.5 / 12.2 |
| lost | baseline (E3M) | no | 0.83 | 0.00 | 11.7 / 13.8 dB | 12.1 / 11.9 / 11.8 |
| lost | rotonly_full | **yes** | 1.00 | **0.86** | 14.5 / 17.4 dB | 14.7 / 14.5 / 14.5 |
| lost | inject10_rotonly_full | yes | 1.00 | 0.82 | 19.9 / 20.3 dB | 20.0 / 20.0 / 20.0 |

**Registered reading, lost tower: the rescue is the camera's.** `rotonly_full` keeps the tower in place without any
injection (IoU 0.86 in the hidden frames, against 0.82 with it; the 9d geometry predicted 0.84). The injection's own
part on the known pixels is +5.4 dB over `rotonly_full`: it **adds layout beyond the camera**. Described, not
registered: between the start and the hidden frames the camera alone lets the tower drift (IoU 0.41-0.49 at latents
5-11, eye: the towers slide right and come back), while the injected clip holds it (0.93-0.97). So 7a's reading 1
("the rescue survives") stands for the clip, but the in-place call is not the injection's doing, and E3I has no case
yet where the injection decides the primary outcome.

**Kept building (descriptive):**

- In place in all three conditions (0.33; per latent the three differ, the hidden-frame means coincide; geometry
  predicted 0.38).
- Unknown pixels: `rotonly_full` 10.2 dB, between `inject10_rotonly_full` (10.1) and the baseline (10.9). Known
  pixels: +1.8 dB with the injection (would read "partly" under the lost tower's rule).
- **Eye check, frames 16-48** (`e3i_control_sheet.py`; `$E3M_RESULTS/figures/e3i_control_kept_16_48.jpg`, rows input / reference / baseline / rotonly_full / injected):
  `rotonly_full` shows **no people**. The injected clip shows several distorted figures from frame 16. Registered
  reading: **the people come with the injection**, not with the camera. (The baseline, with the dataset's camera, also
  shows one figure at frames 24-48. The input has two people at frames 40-48; the reference footage has none.)

**(c) Filler in the held cells** (`e3i_filler_test.py`): the encoding is deterministic (floor 0 in every case).
Contaminated share (> 0.1 of the latent's RMS) by distance from the unknown region, in cells:

| Case | 1 (edge) | 2 | 3 | 4 | 5 | 6-9 | Contaminated share of the held cells, erode 1 | Smallest erode enough |
|---|---|---|---|---|---|---|---|---|
| kept | 97 % | 43 % | 6.4 % | 1.5 % | 0.4 % | <= 0.5 % | 2.6 % | 4 |
| lost | 99 % | 64 % | 1.8 % | 0.2 % | 0.2 % | <= 0.2 % | 2.3 % | 3 |
| neg4 | 73 % | 23 % | 11 % | 9.4 % | 5.3 % | 2.0-5.4 % | 3.8 % | none up to 6 |
| neg6 | 81 % | 15 % | 1.7 % | 0 % | 0 % | 0 % | 0.7 % | 3 |

**Registered reading: erode 1 is not enough in any case.** Every injected clip of E3I held filler in rings 2-3 (kept 2-4; neg4 2-9 and probably beyond):
0.7-3.8 % of its held cells; median change in ring 2 0.04-0.12 of the latent's RMS. Later injections use erode 3
(lost, neg6) and 4 (kept); in neg4 no width tested is enough: its contamination reaches deep into the known region
(5 % at 5-8 cells), which a spatial erode cannot remove. Not tested: the cause of neg4's deep contamination (the
causal VAE's time direction, cells whose pixels were unknown in earlier frames, is the likely one; `TODO: verify`),
and how much the held filler changed any reading above. The streaks in the targets' unknown region are the inpainting
filler, never meant to be held; (c) shows that a rim of it, 1-3 cells wide past the erode, was held.

**Caveats:** one seed, two cases for (b). The kept clips' people are read by eye.

## Result, amendment 10 (28-29 Nov 2026; run 22:41-23:33 UTC on vmem-e3m, vmem 4133fcc; `$E3M_RESULTS/analysis/e3i_results_highrise.json`, `e3i_results_highrise_full.json`, `figures/e3i_strip_highrise.jpg`, `e3i_strip_highrise_full.jpg`)

**Validity: passed.**
- (a) `rotonly`: the record shows `camera_rotation_only: true`, no inject record, and a stop after step 10 (11
  steps taken; step 9 decoded beside it). 10.0 min.
- (b) `inject10_rotonly_full`: inject applied at steps 0-9, gap 0, all 50 steps, target hashes c4b07e48c08733eb /
  0a571089746fd71d (as 7b). 38.2 min.

**Registered readings** (`e3i_results.py highrise` and `highrise_full`; SAM2 from the input's frame-0 mask):
1. **Primary.**
   - (a) **The camera alone, step 10: in place.** Present in 6 of 6 hidden frames, IoU 0.47 (latents 15-20: 0.39,
     0.52, 0.62, 0.58, 0.47, 0.27).
   - (b) **The injection to 50 steps: in place by the rule.** Present in 6 of 6, IoU 0.22 (0.16, 0.16, 0.15, 0.19,
     0.27, 0.38). The eye check below doubts it.
   - 9d predicted 0.00 for a perfect rotation-only render. So, as registered, the camera-only clip already makes part
     of the camera's move, as the dam tower's did (E3W amendment 2).
2. **The injection at step 10, with the camera held fixed: adds layout beyond the camera.** 7b's
   `inject10_rotonly` against (a): known pixels 13.9 against 10.2 dB, +3.7 dB. Its object is not in place: absent in
   every hidden frame (the tracker loses it at latent 3).
3. **Descriptive:** (b) against 7b's step-10 `inject10_rotonly`.
   - Known pixels 14.5 against 13.9 dB; (b)'s estimates at steps 10 / 25 / 40: 13.9 / 15.4 / 14.9 dB. Unknown pixels
     11.8 against 12.1 dB.
   - The object is tracked through all 21 latents in (b) (54-76 tokens), lost at latent 3 in the step-10 preview.

**Eye check (not registered).**
- (a): the track is on a pale tower behind the tree, the input's high-rise. It stays near its frame-0 screen spot
  to about frame 60, and the requested footprint moves onto it in frames 64-80. It is drawn fainter than in the
  requested footage. The in-place call stands.
- (b): inside the requested footprint the finished frames show mostly the tree's branches and sky. The clearest tower
  is drawn to the footprint's right, and the track seems to follow the tree in front. So (b)'s "in place" is doubtful
  by eye. The frames also show artefacts (a duplicated cyclist, warped buildings).
- 7b's step-10 injected clip smears after the injection, where the tracker loses the object.

**So.**
- On the high-rise, too, the camera alone (rotations only) places the object at step 10, against 9d's 0.00 for a
  perfect turn. ReCamMaster's rotation-only clip already carries part of the camera's translation.
- The injection adds known-pixel agreement (+3.7 dB at step 10) but does not place the object better: lost at step
  10, and at 50 steps in place by the rule but not by eye.
- As for the dam tower, the rescue is the camera's. E3I still has no case where the injection decides placement.
- Caveat (registered): a step-10 preview reads placement, not hidden-frame presence. (a) is "drawn at step 10", not
  kept.
