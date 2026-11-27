# E3I — inject the reprojected input into the first denoising steps, then let ReCamMaster run free

Written 26 Nov 2026, before the first clip. Commit before the first clip; changes afterwards go under *Amendments*.

- **Owner:** Jiwon (camera thread; Hans owns camera inputs, H1: he is told). **Config:** `configs/e3i_inject.yaml`.
- **Cases:** `data/cases/e3o_offset.csv`, two of E3O's scenes: near (`Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001`,
  the Christmas tree, median depth 4.5) and far (`Film_Animation_vwTFMeeFads_0000017_obj_0003`, the dam towers,
  ~620). Prompts and media as E3O.
- **New code:**
  - `vmem/data/reproject.py`: camera-to-camera reprojection with depth.
  - `hooks.inject` (`vmem/models/hooks.py`), with its seams (`scheduler_next_sigma`, `encode_video`,
    `latent_known_mask`) and the per-case target (`vmem.models.recammaster.inject_target`).
  - A pre-flight check in `vmem/experiments/run.py`.
  - Tests:
    - `tests/test_reproject.py`: one camera-to-camera matrix equals the trip through the world, even far from the
      origin; a turn is the same homography at any depth; a slide matches the plane homography; a near object
      occludes what is behind it; unseen pixels are unknown.
    - `tests/test_inject.py`, run with ReCamMaster's own FlowMatchScheduler:
      - held cells equal the noised target exactly;
      - unknown cells and the free steps are untouched;
      - holding to the end returns the target;
      - the model is handed exactly what was held (`into_model_max_gap` 0);
      - it chains with tweedie and comes off cleanly.
- **Why.** ReCamMaster places content well under rotation but badly under translation (E3P, E3O, E3T), and layout
  is settled by step 10 of 50 (E3M check; E3P: the camera becomes layout in blocks 9-14). Geometry can do the
  translation exactly where depth is known. So: give the model the right layout for the first 10 steps, and let it
  fill what geometry cannot (the regions a moved camera newly sees) and clean up the rest. Does the layout survive
  once it runs free?

## Target (built before any clip)

`experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_targets.py`, from the INPUT only (AGENTS.md rule
12): the case's source video, its cameras, its stereo depth, and the requested camera.

- **Requested camera:** the footage's own path plus 1 unit right in the first pose's axes, ramped in over video
  frames 0-20 (E3O's `side1`, the same camera the model is given).
- **Reprojection: one camera-to-camera matrix per frame,** `T_f = inv(c2w_requested,f) @ c2w_input,f`. This is the
  same transform as c2w then w2c through the world (tested equal), composed once to stay in the cameras' small
  coordinates.
- **Each target frame comes from the input frame of the same moment.** Nothing moving is smeared across time, and
  nothing depends on depth agreeing between frames. Fusing all frames through a world point cloud would fill more of
  the newly seen regions; it is left for later.
- **Depth:** plane-sweep stereo with the known cameras for every frame, smoothed over ~40 px (E3O's ground-truth
  method).
- **The warp:** for each target pixel it finds the input pixel that lands on it, searching from several starting
  depths, and keeps the nearest surface (so a near object occludes what is behind it). Pixels it cannot fill are
  unknown: past the frame's edge, newly revealed behind a nearer object, or behind the camera.
- **Direction convention:** +x is the camera's right in both the poses and the warp. E3O shows ReCamMaster reads it
  the same way: at side1 the park's and the dam's content moved left.
- **Known pixels, frames 20-80:** near 68 % (the right side, which the shifted camera newly sees, is unknown); far
  100 % (1 unit at 620 barely moves anything). Unknown pixels are filled smoothly only so the VAE sees no hard
  edge; they are never injected. Drawn: `$E3M_RESULTS/figures/e3i_targets.jpg`.

## The injection (`hooks.inject`)

- The target video is VAE-encoded by the pipeline's own encoder, with the tiling it uses for the source video.
- A latent cell is known only if every pixel it encodes is (latent frame 0 = video frame 0, then 4 video frames per
  latent, 8 x 8 px), then one more cell is taken off the known region's edge.
- After each of steps 0-9, the scheduler's output becomes, in known cells,

      x_next = (1 - sigma_next) z_target + sigma_next eps

  This is the scheduler's own noising (`add_noise`), with eps the clip's own starting noise (the latent at step 0,
  where sigma = 1). Unknown cells are untouched. From step 10 the model runs free.
- Known latent cells: near 67 %, far 99 %.
- **How faint the injected layout is.** With ReCamMaster's schedule (shift 5), step 10 of 50 is still at sigma
  0.952, so during the injection the known cells carry 5-12 % of the target and 88-100 % noise. Whether the model
  reads a layout that faint is part of the question. The estimates at steps 9 and 10 show it directly, before the
  free steps. A longer injection (20 steps: sigma 0.88; 30: 0.77) is the follow-up if it does not.
- **Recorded per clip** (`describe()`): the injected steps, the sigma at release, the known share, the target files'
  hashes, and `into_model_max_gap`, the largest difference in the known cells between the latent the model is next
  handed and what was held (0 = the injection reached the model).

## Runs

Six full 50-step clips: seed 0, CFG 5, both passes. Clean-video estimates are kept and decoded at steps 9, 10, 15
and 25.

| Condition | Camera given to the model | Injection |
|---|---|---|
| `free` | requested (footage path + 1 right) | none |
| `inject10` | requested | steps 0-9 |
| `inject10_inputcam` | the input's own camera (no extra shift) | steps 0-9: the shift reaches the model only through the injected layout, so camera input and layout disagree |

## Measurements and readings

`experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_results.py`. For each clip:
- PSNR against the target on known pixels only, per video frame, for the finished clip and for the decoded estimates
  at steps 9, 10, 15 and 25;
- a frame strip (video frames 0, 20, 40, 60, 80) with the holes' edges outlined.

1. **Does the layout survive? (primary, per scene).** Delta = PSNR(`inject10`) - PSNR(`free`), the finished clip,
   mean over video frames 20-80.
   - **Kept** if delta >= 3 dB; **snapped back** if delta <= 1 dB; **partly kept** in between.
   - Also the PSNR at steps 9, 10, 15, 25 and the end: how much of the release-time agreement is lost, and by when.
2. **Does disagreeing with the camera input matter?** `inject10_inputcam` against `inject10`, by the same measure
   and reading. If the requested camera pulls the layout back, `inject10_inputcam` keeps more; if the camera input
   supports it, `inject10` keeps more.
3. **The holes (descriptive, by eye):** whether the newly seen regions in the near scene are filled coherently
   (continuing the scene), smeared, or broken, and whether the seams to the injected region show.

- **What the measure is.** The target is also the yardstick, so this measures whether the injected layout survives,
  not whether the warp's geometry is right. The geometry is nearly exact for the far scene (displacements about
  1 px). For the near scene it is approximate: the depth is smoothed, and some regions are unknown.
- **Expectation (stated, not a rule).**
  - Far: `free` reproduces E3O's over-moved view (PSNR ~12 dB), and the injection holds the input's layout (much
    higher).
  - Near: partly kept, with the holes filled by the model.
- **Seen before this registration:** E3O's clips and ground truths; the two targets and masks; the job set-up (every
  `inject10*` job builds its target: 81 x 480 x 832, known latent cells 67 % / 99 %). No E3I clip.
- **Reviewed before the run:** an independent read of the new code against upstream. It confirmed the injection
  formula and sigma_next (including the last step), the starting noise at step 0, the VAE's frame and pixel grouping
  (`wan_video_vae.py`), dtypes, devices and memory, the camera-to-camera direction, the requested camera, and rule
  12. It found the warp's occlusion order wrong where depth is sharp (fixed and tested above), and the earlier
  validity check testing the model rather than the hook (replaced above).
- **Not verified before the run:**
  - the hook on the GPU at full size (tested on CPU with the real scheduler and latents of the real layout at a
    small size, also in bfloat16);
  - the VAE encoding of the target, which is the pipeline's own call, as for the source video. A known cell still
    depends a little on pixels outside its block (causal convolutions, the encoder's attention); `erode: 1` is a
    heuristic margin.
- **Budget:** 6 clips (`--dry-run`: 204 min + 7 min load), plus 24 estimate decodes (~45 min) and 4 target
  encodes: ~4.3 h, ~$3.70; cap $4.00 (checked before the run). The VM is shared with Shifeng: launch only while it
  is stopped.
- **Stop condition:** a clip fails twice.
- **Validity check (on return, before any reading):** each `inject10*` clip must record steps 0-9 applied,
  `into_model_max_gap` 0, and the target hashes of the files built here. If not, the hook did not act as tested,
  and those clips are not read. Whether the model's step-9/10 estimate follows the target is a reading, not a
  validity check.

## Amendments

### Amendment 1 (26 Nov 2026, 21:48 EST), before any clip

- **Change:** `inject10_inputcam` is replaced by `inject10_rotonly`. The model is given the requested camera's
  rotations with every translation set to 0 (new switch `sampling.camera_rotation_only`, `vmem/data/cameras.py`,
  tested in `tests/test_cameras.py`), plus the same injection.
- **Why (Jiwon):** the input's own camera still carries the input's whole path (23 units for the dam), the very
  translation ReCamMaster misreads. Rotation-only is the formulation's intent: geometry does all the translating
  through the injected layout, and the model only turns and fills.
- **Caveat:** in ReCamMaster's convention, zero translation literally means "stay at the input's first-frame
  position", which a moving input contradicts. For the dam, the model barely perceives the input's movement, so
  this should conflict least. For the near tree, whose movement is plainly visible, it may conflict more.
- **Reading 2 becomes:** `inject10_rotonly` against `inject10`, by the same measure: does a translation-free
  camera input keep the injected layout better than the requested camera's translation?
- **Captured through `generate()`:** `inject10_rotonly` gets |t| = 0 at every pose, the rotations unchanged (the
  tree still turns 67.6 deg).
- **Correction (same day, before any clip):** the section on how faint the injected layout is gave the target's
  weight during the injection as 5-12 %. It is 0.4 % after step 0, rising to 4.8 % after step 9 (1 - sigma_next,
  computed from FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True) at 50 steps). 12 % is reached only
  after step 19, and 23 % after step 29. Nothing else changes.
