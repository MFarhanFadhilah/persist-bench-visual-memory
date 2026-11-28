# E3W — the model turns, we slide: apply the camera's translation to the rotation-only clip by geometry

Written 28 Nov 2026, before any warp was computed. Changes after the first result go under *Amendments*.

- **Owner:** Jiwon (camera thread). Idea: Jiwon, 28 Nov.
- **Config:** none. CPU analysis of existing clips; no GPU, no download. Script:
  `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_warp.py` (written after this file is committed).
- **Clips:** E3I's `rotonly_full` (`configs/e3i_control.yaml`, vmem da24897, seed 0, 50 steps): ReCamMaster given
  the requested camera's rotations and no translation, no injection.
- **Cases** (`data/cases/dev.csv`, seed 0):
  - **primary, the white building:** `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`; hidden frames 64-80.
  - **no-harm check, the dam tower:** `Film_Animation_vwTFMeeFads_0000017_obj_0003`; hidden frames 60-80.

## The idea

For requested frame k, the full camera move `G_k` goes from the input camera's first pose (position P0) to the
requested camera at frame k (position P_k, direction R_k). Split it into two moves:

- **Gr_k, the turn:** stay at P0 and turn to R_k. ReCamMaster's rotation-only camera asks for exactly this, and the
  clip it renders is called vgr below.
- **Gt_k, the slide:** move from P0 to P_k without turning. Pure geometry: exact if the depth is known.

PersistBench's input and requested views share their centre at every frame, so P_k is also the input camera's
position at frame k. Gt_k is therefore the path the 360-degree camera has travelled since frame 0 (white building:
12.4 units by frame 80; dam tower: 15.6).

The model does the turn, which it handles (E3I 9b: the tower in place, IoU 0.86). We do the slide, which it misreads
(E3P, E3T, E3O: translation's scale). E3I scored vgr against the requested footage without the slide, so part of each
miss is the slide that was never applied. 9d predicts that miss: the white building sits about 48 px off, the tower
about 10 px.

## Hypothesis

Sliding the object in vgr by Gt, with its depth triangulated from the input video alone, moves it toward its place in
the requested view. For the white building, the IoU in the hidden frames rises from 0.33 to at least 0.50. This can
come out false in three ways:

- the input-only depth is wrong;
- vgr is not a turn from P0 (for example, if the frame-0 offset of 9e lasts through the clip);
- the model's building is not where a perfect turn would put it.

## Method (fixed now)

1. **The object's depth, from the input only** (rule 12: input frames, input cameras, input-view masks).
   - Frames: the official visible run (`visibility_runs` V: white building 0-41, dam tower 0-54) where the input
     mask (`source_mask.npz`, at the model's 832 × 480 frames) is non-empty and at least 2 px from the image border,
     because a cut-off mask biases its centroid. At least 5 frames are needed.
   - Per frame, a ray from the input camera's centre through the mask centroid (K: the model's intrinsics after the
     crop, `e3o_measure.model_K`; poses: `input_c2w.npy`).
   - The object point W is the least-squares closest point to all rays.
   - **Valid depth:** the median reprojection error of W against the mask centroids is <= 10 px. The parallax (the
     largest angle between two rays) must be >= 0.5 deg, and W in front of every camera. Otherwise W is taken as
     infinitely far, and the slide moves nothing.
   - A mask centroid is not a fixed 3D point (E3T's caveat). Feature-level triangulation is a later refinement.
2. **The cameras of the slide**, per latent frame k (video frame 4k):
   - source (vgr): position P0 = the input camera's frame-0 centre, direction R_k = `target_c2w[4k]`'s rotation;
   - target: `target_c2w[4k]` itself;
   - `T = vmem.data.reproject.c2c(c2w_source, c2w_target)`.
3. **The slide**, with the existing `vmem.data.reproject.warp` (rule 1).
   - Image: vgr's object mask at frame 4k, the SAM2 track started from the input's frame-0 mask
     (`output_masks/e3i_rotonly_full_kept.npz` and `_lost.npz`, as E3I read it).
   - Inverse depth: 1 / z_k on the mask, with z_k = the depth of W in the source camera; 0 (infinitely far) elsewhere.
   - Mask pixels the warp leaves unknown count as not object.
4. **Readout, as E3I:**
   - IoU of the slid mask with the requested view's object mask (`reference_mask.npz`) per latent frame;
   - the mean over the hidden latent frames;
   - Hans's in-place rule (present in >= half of the hidden frames, mean IoU >= 0.15).

## Primary outcome and decision rule

**Primary outcome:** the white building's mean IoU in the hidden frames after the slide, against 0.33 before.

- **The slide works:** IoU after >= 0.50 and a gain >= +0.15.
- **No gain:** gain < +0.05, or a loss.
- **Partly:** in between.
- **No harm (dam tower):** after >= 0.80 (before 0.86) is no harm; < 0.70 is harm.
- **Invalid depth** in a case: its reading is reported, but labelled as not testing the idea.

**Test:** descriptive (one seed, two cases).

## Secondary (exploratory)

- **Oracle depth:** the same slide with the object's depth from 9d, which was triangulated from the requested view's
  masks. This is analysis only, never a method (rule 12). It separates depth error from the model's own error: if
  the oracle also gains nothing, vgr is not a turn from P0.
- **Depth agreement:** the input-triangulated depth against 9d's (~39 and ~695 units).
- **The injected clips** (`inject10_rotonly_full`), slid the same way. Descriptive only: their target was the view
  from P_k while their camera said P0.
- IoU per latent frame, before and after.

## Seen before writing this

- E3I's unslid IoUs (0.33, 0.86) and 9d's predicted offsets and depths.
- Input-side feasibility (no outcome): the building is in the input mask at frames 0-49, over 7.6 units of camera
  travel; the tower at frames 0-58, over 13.1 units.

## Not tested here

- **A full-frame slide:** it needs a dense depth map. No depth model is installed, and downloading one needs Jiwon's
  OK. Hole filling, where the slide reveals what P0 never saw.
- **The high-rise:** it needs a 50-step rotation-only clip. E3I has only a step-10 preview.
- **The tree:** seen from P0, the tree is behind the camera in its hidden frames (9d), so no slide can bring it back.
- **The frame-0 offset (H4).**

**Budget:** CPU, minutes; $0. **Stop conditions:** none beyond the depth validity above.

## Amendments
