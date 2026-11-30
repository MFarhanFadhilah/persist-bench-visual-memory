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

## Result (28 Nov 2026; vmem 7186c44 + `e3w_warp.py`; `$E3M_RESULTS/analysis/e3w_warp.json`, `figures/e3w_strip.jpg`)

**Checks first.**
- On synthetic scenes (a sphere at a known point, input cameras moving along a path), the triangulation recovers the
  point to within 0.002 units (near) and 0.12 units (700 away). Sliding a perfect turn from P0 takes the IoU from
  0.00-0.82 to 0.95-0.98.
- The unslid hidden-frame IoUs reproduce E3I 9b (0.325, 0.862).

**The input-only depth:**

| Case | Frames used | Object distance from P0 | Reprojection | Parallax | E3I 9d's depth |
|---|---|---|---|---|---|
| white building | 30 | 45.4 units | 1.7 px | 2.2 deg | ~39 |
| dam tower | 50 | 287.8 units | 1.0 px | 1.6 deg | ~695 |

Both pass the registered validity checks.

**IoU in the hidden frames:**

| Case | Clip | Before | After the slide | Gain | Oracle depth (9d) |
|---|---|---|---|---|---|
| white building | rotonly_full (primary) | 0.325 | **0.4999** | +0.175 | 0.554 |
| white building | inject10_rotonly_full | 0.329 | 0.506 | +0.177 | – |
| dam tower | rotonly_full (no harm) | 0.862 | **0.686** | −0.176 | 0.833 |
| dam tower | inject10_rotonly_full | 0.818 | 0.532 | −0.286 | – |

All of these stay in place by Hans's rule.

**Registered readings:**

1. **Primary: partly.** The gain (+0.175) clears +0.15, but the IoU after the slide is 0.4999, 0.0001 under the 0.50
   bar.
   - The slide moves the building toward its place in every frame from latent 2 on (latents 9-15: 0.28-0.32 to
     0.41-0.44; hidden: 0.31-0.34 to 0.49-0.51).
   - With 9d's depth it reaches 0.55.
2. **No-harm: harm** (0.686 < 0.70), with a depth that passed the validity checks.
   - Mid-clip the slide helps the tower (latents 5-14: 0.41-0.72 to 0.54-0.88). In the hidden frames it over-slides
     (latents 16-20: 0.83-0.92 to 0.59-0.74; eye: the slid tower sits right of the real one).
   - The input-only depth, 288 units, is 2.4 times nearer than 9d's 695. With 9d's depth there is no harm (0.833).
   - So the harm is the input-only depth. Its validity checks (reprojection 1.0 px, parallax 1.6 deg) did not catch
     the error. At under 2 deg of parallax, a few pixels of centroid drift move a mask-centroid triangulation a long
     way.

**Not registered, seen in the figure:**
- At frame 0, where the slide does nothing, the clip's building is already ~70 px right of the real one: the frame-0
  offset of E3I 9e, 7 deg.
- Part of the remaining gap after the slide looks like the same offset persisting (H4, untested).
- Even with 9d's depth, the tower loses a little at the end (0.92 to 0.81 at latent 20). Either 9d's depth is also
  too near, or the clip already carries some of the translation.

**Caveats:** one seed, two cases; mask-centroid depths for both the method and the oracle; the slide moves the
tracked mask, not the frame.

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

## Result, amendment 1 (28 Nov 2026; vmem d7b3b74 + `e3w_turn.py`; `$E3M_RESULTS/analysis/e3w_turn.json`, `figures/e3w_turn_strip.jpg`)

**Checks first** (synthetic):
- An object rendered from the H4 camera: turn + slide recovers it (IoU 0.95-0.98; 0.38 only where the truth is a
  67-pixel sliver at the frame's edge). The slide alone gives 0.00.
- Check A separates a clip that follows H4 from one that follows the requested camera by ~36 dB, each way.
- The slide alone reproduces the registered 0.4999.

**Registered readings:**

1. **Check A, white building: H4 fails.** Over the hidden frames, the clip matches the input's frame 0 turned into
   the requested camera 1.8 dB better than turned into the H4 camera.
2. **Primary: no help.** IoU in the hidden frames: 0.515 after turn + slide, against 0.4999 after the slide alone
   (+0.015). With 9d's depth: 0.511. The centre is still 27 px off.
3. **Dam tower, reported:** Check A undecided (+1.0 dB; the 1.1 deg gap is too small to separate). Turn + slide 0.804
   (slide alone 0.686, before 0.862); with 9d's depth 0.886.

**Described, not registered: the frame-0 offset fades.**
- Check A for the building, by latent frame: +21.7 dB at frame 0, then +7.9, +5.1, +3.6, +2.7, +2.1, +1.5, +1.0, +0.7,
  +0.3, crossing 0 at latent 9-10 (~frame 40), then -1.0 to -1.9 through the hidden frames.
- So ReCamMaster starts at the input's view and eases onto the requested camera over ~40 frames.
- The building's IoU follows this. Turn + slide against the slide alone:
  - latents 0-9: 0.99-0.74 against 0.37-0.48;
  - hidden frames: equal (~0.5).
- In PersistBench's hidden frames, which come late, the offset has already gone. Early-frame scores carry it.

**What is left for the building in the hidden frames** (from E3W's split): neither depth (+0.05 at best) nor the
frame-0 offset (gone by then). The clip's building sits ~27 px off and is ~1.3 times the real one's area: the model's
own drawing, or the tracker's mask. Geometry cannot fix that part.

## Result, amendment 2 (28 Nov 2026; vmem d21bfc7 + `e3w_depth.py`; `$E3M_RESULTS/analysis/e3w_depth.json`, `e3w_depth_tracks.npz`, `figures/e3w_depth_strip.jpg`, `e3w_depth_tracks.jpg`)

**Gate first (synthetic, before any real frame was read): pass.** With each case's own input cameras, the whole
method recovers a patch at 40 units as 40.0 (both cases), and at 700 units as 717.6 (building cameras, +2.5 %) and
699.3 (tower cameras). The script reproduces the registered unslid and centroid-slide IoUs (0.325, 0.4999; 0.862,
0.686).

**The tracked depths:**

| Case | Tracks (>= 12 frames / valid) | Tracked depth, frame-0 camera (90 %) | Hidden frames | Centroid (E3W) | Requested-view tracks (oracle) | 9d |
|---|---|---|---|---|---|---|
| white building | 789 (619 / 136) | 41.6 (39.3-44.1) | 41.3 | 45.2 | 41.4 (151 valid) | 39.3 |
| dam tower | 789 (572 / 51) | 294 (287-351) | 293 | 288 | not enough: 19 valid (< 20); those say 251-290 | 695 |

- Both depths are resolved (the interval excludes 0; no track beyond infinity).
- E3O's plane sweep of the tower's requested-view footage, read over the reference mask in the hidden frames, gives
  132 units. Its baseline is ±12 frames, and the mask mixes surfaces, so it is not used.
- Most real tracks miss the 1 px fit (median RMS of the long tracks: building 1.2 px, tower 2.8 px; requested view
  1.5 and 5.3 px). On the synthetic frames most pass, so the real residuals are pose and tracking noise.
  - The median over all long tracks, filter or not, gives the same depths (~38, ~293). The filter does not drive the
    depth.
- On the tower, the valid tracks sit mostly on its right edge (`e3w_depth_tracks.jpg`). Its face has little texture.

**IoU in the hidden frames:**

| Case | Clip | Unslid | Slide, centroid depth | Slide, tracked depth | Turn + slide, tracked depth |
|---|---|---|---|---|---|
| white building | rotonly_full | 0.325 | 0.4999 | **0.513** | 0.511 |
| white building | inject10_rotonly_full | 0.329 | 0.506 | 0.519 | 0.508 |
| dam tower | rotonly_full (primary) | 0.862 | 0.686 | **0.693** | 0.807 |
| dam tower | inject10_rotonly_full | 0.818 | 0.532 | 0.536 | 0.634 |

**Registered readings:**

1. **Primary, the dam tower: still harm, with a depth** (0.693 < 0.70). "Harm" is the slide's: the camera-only
   clip itself keeps the tower in place (0.862), and sliding it makes it worse.
   - The tracked depth (294) agrees with the centroid depth (288), and the requested view's own tracks (251-290,
     one track short of the registered 20) agree with both.
   - So the centroid was not the problem: by points, from either view, the tower is ~290 units away. 9d's 695, a
     two-ray centroid triangulation, is the outlier.
2. **White building: the slide works by E3W's rule** (0.513 >= 0.50; gain +0.188 over 0.325). **No loss** against
   the centroid depth (0.513 >= 0.47).
   - Its tracked depth (41.6) agrees with 9d (39.3) and with the requested view's tracks (41.4).

**Described, not registered: why the right depth still harms the tower** (`e3w_carried.py` →
`analysis/e3w_carried.json`).
- Per latent frame:
  - "pure turn" = the requested view's object moved back to the pure-turn camera (P0, R_req,k) at the tracked depth;
  - "share carried" = how much of the slide (pure turn → real place) the clip has already made, along the slide.
- **Tower, hidden frames:** the slide needed is 25-29 px.
  - The clip's tower is 10-15 px from the real one and 22-34 px from the pure turn.
  - Median share carried: +0.98. The clip has already made the slide, so the slide applies it twice.
  - Before the hidden frames (latents 2-12) the clip is 20-56 px from both, and the share is negative: other errors
    dominate there.
- **White building, hidden frames:** the slide needed is 31-34 px.
  - The clip's building is ~64 px from the real one and ~36 px from the pure turn.
  - Median share carried: −0.85: it is off in the other direction.
  - It is drawn ~2 times the real one's area (1.9-2.1; the camera moves backward, so a pure turn would draw it
    larger, but not that much larger).
- **So "vgr is a pure turn from P0" holds for neither object in the hidden frames.** The tower's clip already
  follows the translation. The building's clip is placed and sized by the model's own drawing. That is the second
  of the hypothesis's three ways to fail; depth is not the bottleneck in either case.

**Caveats:**
- One seed, two cases.
- The bootstrap interval resamples tracks, so it leaves out pose errors that all tracks share.
- The share carried is computed from mask centroids, against a pure turn built from the reference mask (analysis
  only).

## Result, amendment 3 (29 Nov 2026; `e3w_highrise.py`, `e3w_depth.py` with the scale; `$E3M_RESULTS/analysis/e3w_highrise.json`, `figures/e3w_highrise_strip.jpg`, `e3w_highrise_tracks.jpg`)

**Depth from the input, by scale** (decided before the clip was read):

| Scale | Tracks | >= 12 frames | Valid (>= 20 needed) |
|---|---|---|---|
| full | 234 | 3 | 0 |
| half | 86 | 4 | 1 |
| quarter | 22 | 9 | 2 |

- Full scale reproduces the numbers declared in the amendment (234 / 3 / 0): the scale argument leaves amendment 2's
  result unchanged.
- No scale reaches 20 valid tracks. **Primary reading: not testing.** The slide moves nothing, and no gate was run
  at a chosen scale (none was chosen).
- Unslid (here also "after the slide"): IoU in the hidden frames 0.475, in place (E3I amendment 10a's own reading;
  9d predicted 0.00). The object is present in every hidden frame, so "nothing to slide" does not apply.
- Secondary (share carried): not computed, as it needs the depth.

**Described, not registered:**
- The synthetic gate at every scale, with this case's cameras and mask:
  - full: 50.0 and 199.9 (pass); half: 50.2 and 201.3 (pass);
  - quarter: no depth (11 and 17 valid tracks; fail).
  - So at full and half resolution the method recovers depth from texture, and this facade defeats it. Quarter
    resolution is too coarse for this object even on synthetic frames.
- The requested view's own footage (oracle, analysis only) also fails: 7 / 11 / 5 valid tracks at full / half /
  quarter. The repeating windows defeat the tracker in both views.
- The same no-op on E3I 10b's `inject10_rotonly_full`: 0.219, in place by the rule (E3I's eye check doubts it). On
  7b's step-10 `inject10_rotonly` the object is absent in every hidden frame: nothing to slide.
- Amendment 1's turn, without a slide (no depth): 0.000 on the camera-only clip, 0.123 on 10b's. The clip is not the
  H4 turn either.

**So.**
- E3W could not be tested on the failing case it can reach: no input-only depth exists at any registered scale.
- Separately, E3I amendment 10a's camera-only clip already puts the high-rise in place at step 10. As with the dam
  tower, the model already makes part of the move, so this case leaves no placement failure at step 10 for the slide
  to fix.
- E3W so far: the white building works (+0.19); the dam tower is harmed because its clip already carries the move;
  the high-rise is not testing. There is no case yet where an object is lost and the split rescues it.
