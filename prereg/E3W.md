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

### Amendment 1 (28 Nov 2026, after the first result; before any turn is computed): turn, then slide

- **Why.**
  - After the slide, the white building is still ~31 px off in the hidden frames. If only its position were fixed,
    its IoU would be 0.68 (descriptive check, `e3w_warp.json` masks).
  - At frame 0, where the slide does nothing, the clip is already ~70 px off: ReCamMaster renders the input's own
    frame 0 and ignores the requested first turn (E3I 9e; 7.1 deg for the building, 1.1 deg for the tower).
  - H4 says that offset lasts through the clip.
- **The hypothesis about the clip's camera.**
  - The model is given `rel_k = inv(c2w_in,0) @ c2w_req,k` (`vmem.data.cameras.relative_poses`). If it anchors its
    frame 0 at the input's view and applies the motion since frame 0 (`inv(rel_0) @ rel_k`), the clip's camera at
    frame k looks along `R_clip,k = R_in,0 · R_req,0ᵀ · R_req,k`, from P0.
  - Without H4, the clip looks along `R_req,k` (frame 0 alone locked), which is what the slide assumed.
- **Check A, input only: which camera does the clip follow?**
  - The clip and the input's frame 0 stand at the same point (P0), so the input's frame 0 can be turned into either
    candidate camera exactly, with no depth. The scenes are static.
  - Per latent frame k: PSNR of the clip's frame 4k against the input's frame 0 turned into (a) `R_req,k` and
    (b) `R_clip,k`, both on the pixels where both turned images are known (`vmem.data.reproject.warp` with inverse
    depth 0).
  - Over the hidden latent frames: **H4 holds** if (b) beats (a) by >= 1 dB; **fails** if (a) beats (b) by >= 1 dB;
    **undecided** in between. The building is read (7.1 deg); the tower is reported (1.1 deg: too small to decide).
- **Turn + slide.**
  - The same slide as before, but from the camera `(P0, R_clip,k)` instead of `(P0, R_req,k)`: one
    `reproject.warp` per frame, with `T = c2c([R_clip,k | P0], c2w_req,k)`.
  - The object's inverse depth is 1/z, with z its depth in that camera. The depth (W) is unchanged, from the input
    (the method) and from 9d (the oracle).
- **Primary (white building):** IoU in the hidden frames after turn + slide, against 0.4999 after the slide alone.
  - **The turn helps:** gain >= +0.05.
  - **No help:** gain < +0.02, or a loss.
  - **Slight:** in between.
  - Also reported: the remaining centre offset, frame 0's IoU (the turn alone fixes it there, if 9e's frame-0 lock
    is a turn), and the oracle-depth version.
- **Dam tower:** descriptive (1.1 deg; its harm was the depth). **Injected clips:** descriptive.
- **Code:** `scripts/e3w_turn.py`, reusing `e3w_warp.py`'s triangulation, slide and readout. Writes
  `analysis/e3w_turn.json` and `figures/e3w_turn_strip.jpg`. CPU, minutes.

### Amendment 2 (28 Nov 2026, after amendment 1's result; before any tracked depth is computed): depth from tracked points

- **Why.**
  - The tower's harm came from its input-only depth: 288 units against 9d's ~695. With 9d's depth there was no harm
    (0.833).
  - A mask's centroid is not a fixed 3D point. The tower's parallax is under 2 deg, so a few pixels of centroid drift
    move its depth a long way, and the registered checks (reprojection 1.0 px, parallax 1.6 deg) did not catch it.
  - The method named the fix as a later refinement: triangulate points on the object, not its centroid.
- **The tracked depth, from the input only** (rule 12: input frames, input cameras, input-view masks):
  1. **Frames:** the model's 832 × 480 input frames in grey (`e3o_measure.input_rgb`), over the official visible
     run V (white building 0-41, dam tower 0-54). Masks: `source_mask.npz`.
  2. **Seeds:** at every 8th frame of V (0, 8, 16, ...), Shi-Tomasi corners (`cv2.goodFeaturesToTrack`: at most 400,
     quality 0.01, at least 5 px apart) inside the input mask eroded by 4 px (a 9 × 9 kernel). The erosion leaves
     out corners on the outline, which mix in the background. A seed within 3 px of a track still running at that
     frame is dropped, so a point is not tracked twice.
  3. **Tracking:** pyramidal Lucas-Kanade from frame to frame (window 21, 3 levels, as `e3o_measure.sfm_points`),
     checked forward and backward. A track ends at the first frame where:
     - the forward-backward error is >= 0.5 px;
     - the point comes within 2 px of the border;
     - or it leaves the input mask dilated by 4 px.
     It also ends at the end of V.
  4. **Inverse depth per track,** in the camera of its first frame a, by least squares on the projection
     equations, which are linear in the inverse depth rho once multiplied out:
     - for each frame j of the track, with `p = K R_jᵀ R_a K⁻¹ [u_a, 1]` and `t = K R_jᵀ (C_a − C_j)`:
       `rho (u_j,x t_z − t_x) = p_x − u_j,x p_z`, and the same in y;
     - rho may come out <= 0 (at or beyond infinity, within the noise). It is kept, not dropped, because dropping it
       would bias far objects near.
     - **Valid track:** >= 12 frames, and the root-mean-square reprojection error at the fitted rho <= 1.0 px.
  5. **The object's depth for the slide** at latent frame k: the median, over the valid tracks, of the track's
     point's depth in the slide's source camera (P0, R_k) (for turn + slide, (P0, R_clip,k)).
     - A track with rho <= 0 counts as infinitely far, so the median depth is the reciprocal of the median inverse
       depth.
     - A point behind that camera is left out (none is expected).
  6. **Valid depth** (per case):
     - >= 20 valid tracks;
     - the depth is resolved: the bootstrap 90 % interval of the median inverse depth in the camera (P0, R_req,0)
       (2000 resamples of the tracks, seed 0) excludes 0.
     - If the depth is not resolved, the object is taken as infinitely far, and the slide moves nothing. This is the
       rule for far objects: slide only by what the input measures.
     - With fewer than 20 tracks the slide also moves nothing, and the reading is labelled as not testing the idea.
  7. Everything else as before: the slide and the readout of E3W, and the turn + slide of amendment 1.
- **Check first, on synthetic frames (a gate, before any real frame is read):**
  - A textured patch at a known depth, on the plane facing the frame-0 camera, over a textured background at
    infinity, rendered with each case's own input cameras and intrinsics. Depths: 40 and 700 units.
  - The patch starts where that case's frame-0 input mask is.
  - The whole method (seeds, tracking, fit, median) must recover the depth to within 10 %. Otherwise the code is
    fixed before any real frame is read.
- **Primary (the dam tower: a far object):** IoU in the hidden frames after the slide alone, with the tracked depth.
  The bars are E3W's no-harm bars:
  - **far depth fixed:** >= 0.80;
  - **still harm:** < 0.70;
  - in between otherwise.
  - The reading says which case it is: "with a depth", or "by leaving it" (the depth is not resolved, so the slide
    moves nothing and the IoU is the unslid 0.862).
- **Secondary, registered (the white building: a near object):**
  - E3W's primary rule, read again with the tracked depth: works if >= 0.50 and a gain >= +0.15 over 0.325.
  - **No loss** against the centroid depth (0.4999): the tracked depth costs the building if its IoU is < 0.47.
- **Reported:**
  - the tracked depths against the centroid depths (45.4, 287.8) and against 9d's (~39, ~695);
  - the number of tracks, their lengths, and the spread of their inverse depths;
  - turn + slide with the tracked depth;
  - the injected clips.
- **Oracle, analysis only (rule 12):**
  - The same tracked depth from the requested view's footage (`reference.mp4`, `reference_mask.npz`,
    `target_c2w.npy`), over the frames where the reference mask is non-empty. Seeds and rules are the same.
  - For the tower, also E3O's plane-sweep inverse depth of the same footage (`analysis/e3o/stereo_all_far.npz`): the
    median of the valid pixels in the reference mask over the hidden frames.
  - They say whether the method's depth and 9d's centroid depth agree with a point-based depth of the requested
    view. They never feed the method.
- **Seen before writing this** (feasibility, no outcome):
  - the corners inside the eroded input masks at frames 0-48: 178-334 per seed frame for the building, 230-393 for
    the tower;
  - the camera travel over V: 6.3 units by frame 40 for the building, 13.2 by frame 48 for the tower;
  - the focal lengths after the crop (555 and 732 px).
  - No track and no depth was computed.
- **Code:** `scripts/e3w_depth.py`, reusing `e3w_warp.py`'s readout and `e3w_turn.py`'s camera. Writes
  `analysis/e3w_depth.json` and `figures/e3w_depth_strip.jpg`. CPU, minutes.

### Amendment 3 (28 Nov 2026, Jiwon, before the clip; the slide on a failing case): the high-rise

- **Why.**
  - The white building and the dam tower were already kept by the camera-only clip, so E3W has not yet been tested
    where an object is lost.
  - Of the failing cases, the split can reach only the high-rise (neg6). It is in front and in frame of the pure
    turn in every hidden frame, about 88-125 px off its place, so the slide is what it needs.
  - The tree (neg4) is behind the pure turn: the model's camera would have to move 40-43 units before the tree is in
    view, and its poses disagree with its footage. It is left out (E3W reassessment, `e3w_reassess.py`).
- **Clip:** E3I amendment 10a, `rotonly` on the high-rise: the camera-only clip, stopped after step 10 (Jiwon's
  choice). The object is SAM2's track from the input's frame-0 mask (`output_masks/e3i_rotonly_neg6.npz`, made by
  `e3i_results.py highrise`).
- **Depth, from the input only** (rule 12). Amendment 2's tracker fails on this facade: its repeating windows end the
  tracks on the forward-backward check (0 valid; 3 tracks of >= 12 frames). The method is amendment 2's, at a fixed
  order of image scales:
  1. full resolution (amendment 2 as is);
  2. half resolution: frames and masks shrunk by 2 (`cv2.INTER_AREA`; masks > 0.5), K scaled by 0.5 in x and y;
  3. quarter resolution, the same way.
  - Every rule is kept at the working scale: seeds, erosion, dilation, window, levels, forward-backward 0.5 px,
    >= 12 frames, RMS <= 1.0 px, >= 20 valid tracks, the bootstrap.
  - **The first scale with a valid depth (>= 20 valid tracks, resolved) is used.** This is decided from the input
    alone, before the clip is read. If no scale passes, the slide moves nothing, and the reading is "not testing".
  - Mask-centroid depth (E3W's first method) is not used here. Reassessing showed that its point misses the high-rise
    in the requested view's hidden frames. That check used the requested view, so it cannot serve as the method's
    own validity check, and it is declared under "Seen before writing".
  - **Gate:** amendment 2's synthetic check, with the high-rise's input cameras, at the chosen scale (50 and 200
    units, within 10 %).
- **Slide and readout:** E3W's slide from (P0, R_req,k) to the requested camera, at the chosen depth; IoU with the
  requested view's object mask per latent frame; Hans's in-place rule over the hidden frames (60-80).
- **Primary reading:**
  - **The split rescues the high-rise (step 10):** in place after the slide.
  - **No rescue:** not in place after the slide.
  - **Nothing to slide:** the clip's tracked mask is empty in more than half of the hidden frames before the slide.
    The model did not draw it, or the tracker lost it; an eye check of the clip says which, and is reported.
  - **Not testing:** no valid depth.
  - Unslid is reported beside it (9d predicts 0.00).
- **Secondary, registered: how much of the move the clip already makes.** The share carried (`e3w_carried.py`'s
  measure, at the chosen depth; median over the hidden frames where the object is present):
  - >= 0.5: the clip carries most of the move itself (as the tower), and the slide over-applies it;
  - <= 0.2: the clip is a turn, as the split assumes;
  - between: partly.
- **Descriptive:**
  - the same slide on E3I 10b's `inject10_rotonly_full` (50 steps) and on 7b's step-10 `inject10_rotonly`;
  - turn + slide (amendment 1);
  - the slide at the requested view's own point depth (analysis only, as amendment 2's oracle).
- **Caveat (registered):** a step-10 preview reads placement, not hidden-frame presence (the tower: 5 of 6 hidden
  frames in its preview, 2 of 6 finished). A rescue here says the split places the high-rise at step 10, not that a
  finished clip keeps it.
- **Seen before writing this** (`e3w_reassess.py`, the E3W log):
  - the pure-turn geometry above;
  - this case's poses agree with its footage (turn 0.37 deg per 5 frames, heading 3.1 deg);
  - amendment 2's tracker: 234 tracks, 3 of >= 12 frames, 0 valid (those 3: ~181-193 units in their own cameras);
  - the mask-centroid point (~107 deep in the requested camera; it misses the requested mask in every hidden frame);
  - the requested view's own centroid point (~170) and 9d's depths (~190-208).
  - No half- or quarter-scale track has been computed, and no clip of this condition exists.
- **Code:** `e3w_depth.py` gains the scale (a `scale` argument; its result at scale 1 is unchanged). A new
  `scripts/e3w_highrise.py` writes `analysis/e3w_highrise.json` and `figures/e3w_highrise_strip.jpg`. CPU, minutes.
