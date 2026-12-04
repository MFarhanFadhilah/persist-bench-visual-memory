# E3W — the model turns, we slide (28 Nov 2026)

- **Question.** If ReCamMaster renders only the turn (the rotation-only camera) and we apply the camera's translation
  ourselves, by geometry, does the object land in its place in the requested view?
- **Pre-registration.** `prereg/E3W.md`, committed before any warp was computed.
- **Run.** Analysis of existing clips, no new clips: E3I's `rotonly_full` (vmem da24897, seed 0, 50 steps; white
  building and dam tower), and secondarily `inject10_rotonly_full`. CPU only.
- **Method, in short** (full detail in the prereg):
  - triangulate the object from the input alone (input-view masks, input cameras);
  - slide each frame's tracked object mask from the clip's camera (first position, turned) to the requested camera
    with `vmem.data.reproject.warp`;
  - score IoU against the requested view's object mask, as in E3I.

## 28 Nov: plan

- **Why.** E3I scored the rotation-only clip against the requested footage without the camera's translation, so part
  of each miss is the slide that was never applied: ~48 px for the white building, ~10 px for the tower (E3I 9d).
- **Primary reading:** the white building's IoU in the hidden frames, 0.33 before the slide. Works if >= 0.50 and
  +0.15.
- **No-harm check:** the dam tower, 0.86 before; no harm if >= 0.80.

## 28 Nov: result (prereg 7186c44; `e3w_warp.py` → `analysis/e3w_warp.json`, `figures/e3w_strip.jpg`)

- **Checks.** Synthetic scenes: the point is recovered to 0.002 units (near) and 0.12 units (700 away); the slide
  takes IoU to 0.95-0.98. The unslid IoUs reproduce E3I 9b.
- **Depth from the input:** building 45.4 units (9d ~39); tower 288 units (9d ~695). Both passed the registered
  checks.
- **White building (primary): partly.** 0.325 → 0.4999, +0.175: 0.0001 under the 0.50 bar. 0.554 with 9d's depth.
  The slide moves the building toward its place in every frame.
- **Dam tower (no harm): harm.** 0.862 → 0.686, because the input-only depth is too near and over-slides it in the
  hidden frames. 0.833 with 9d's depth. Mid-clip the slide helps (latents 5-14: 0.41-0.72 → 0.54-0.88).
- **Injected clips:** building 0.329 → 0.506; tower 0.818 → 0.532.
- **Seen, not registered:** at frame 0 the clip's building is ~70 px off before any slide (the 7 deg frame-0 offset,
  E3I 9e). Part of the remaining gap may be that offset persisting.
- **So.** The missing translation is part of the building's miss, and applying it by geometry recovers about half of
  the gap. The weak link is depth for far objects: mask-centroid triangulation at under 2 deg of parallax, which its
  own checks don't catch. The next questions are a better depth and the frame-0 offset.

## Files

- `scripts/e3w_warp.py`: triangulate the object from the input, slide the tracked mask with
  `vmem.data.reproject.warp`, read IoU; writes `analysis/e3w_warp.json` and `figures/e3w_strip.jpg`.

## 28 Nov: amendment 1, turn then slide (d7b3b74; `e3w_turn.py` → `analysis/e3w_turn.json`, `figures/e3w_turn_strip.jpg`)

- **Checks.** Synthetic: turn + slide recovers an object rendered from the H4 camera (0.95-0.98). Check A separates
  the two cameras by ~36 dB.
- **Check A, building: H4 fails in the hidden frames** (-1.8 dB). **Primary: no help** (0.515 against 0.4999).
- **Seen, not registered: the frame-0 offset fades.** Check A goes from +21.7 dB at frame 0 to 0 at latent 9-10
  (~frame 40) and about -1.8 dB after. ReCamMaster eases from the input's view onto the requested camera over ~40
  frames.
  - Turn + slide fixes the early frames (latents 0-9: 0.74-0.99 against 0.37-0.48), not the hidden ones.
- **Tower (reported):** turn + slide 0.804 (input depth), 0.886 (9d depth), against 0.862 unslid.
- **So.** For the building, what remains in the hidden frames is the model's own placement and size (~27 px, ~1.3
  times the area). Neither depth nor the frame-0 offset explains it.
- `scripts/e3w_turn.py`: Check A, turn + slide, readout.

## 28 Nov: amendment 2, depth from tracked points (d21bfc7; `e3w_depth.py` → `analysis/e3w_depth.json`, `figures/e3w_depth_strip.jpg`, `e3w_depth_tracks.jpg`)

- **Gate (synthetic): pass.** Patches at 40 and 700 units are recovered within 2.5 % with each case's cameras.
- **Depths.**
  - Building: 41.6 (90 % 39.3-44.1). This agrees with 9d (39.3) and with the requested view's own tracks (41.4).
  - Tower: 294 (287-351). This agrees with the centroid depth (288) and with the requested view's tracks (251-290,
    19 valid), not with 9d's 695.
- **Primary, tower: still harm, with a depth** (0.693; centroid 0.686).
  **Building: works by E3W's rule** (0.513, +0.188), no loss.
- **Seen, not registered** (`e3w_carried.py` → `analysis/e3w_carried.json`):
  - In the hidden frames the tower's rotation-only clip has already made ~100 % of the slide (median share +0.98;
    10-15 px from the real tower, 22-34 px from a pure turn). The slide applies it twice.
  - The building's clip is off the other way (−0.85) and drawn ~2 times the real area.
- **So.** Depth is not the bottleneck: points from either view agree.
  - The assumption that fails is "the clip is a pure turn from P0". The tower's clip already follows the
    translation late in the clip, and the building's is the model's own drawing.
  - A fixed geometric slide cannot know how much of the move the clip has already made.
- `scripts/e3w_depth.py`: tracked depth (`check` runs the synthetic gate), slides, readout.
  `scripts/e3w_carried.py`: the share of the slide the clip already carries.

## 28 Nov: the failing cases, reassessed (descriptive; `e3w_reassess.py` → `analysis/e3w_reassess.json`, `figures/e3w_reassess.jpg`)

The building and the tower were already kept, so E3W never tested the cases where the object is lost: the tree
(neg4) and the high-rise (neg6). For both, only step-10 previews exist (`free`, `inject10_rotonly`; IoU 0), and there
is no plain camera-only clip. No generated clip is read here.

- **Tree: the split cannot reach it.**
  - From the first position, turned as requested, the tree is behind the camera in every hidden frame (9d,
    direction only). A point triangulated from the requested view (analysis only) confirms it: it lands on the
    tree's mask in every hidden frame, ~40 units from P0.
  - The model's camera would have to move 40-43 of the 68-91 units toward P_k before the tree is in view. That is
    about 4 times ReCamMaster's training range (~10).
  - This case's poses disagree with its own footage. Input: turn off 1.2 deg per 5 frames (90 %: 9.6), heading 8.6
    deg. Requested view: 0.7 and 5.1 deg. The building's are 0.16 and 2.8 deg.
    - So point tracks do not fit (median 74 px), and the input mask touches the frame edge throughout V: no
      input-only depth is possible.
- **High-rise: the split can reach it; the input-only depth is the problem.**
  - From the first position it is in front and in frame in every hidden frame. The slide needed is 88-125 px (9d,
    depth-free).
  - Its poses are fine: 0.37 / 3.1 deg (input), 0.41 / 2.0 deg (requested).
  - **The point tracks fail on the facade's repeating windows.** Most tracks end on the forward-backward check; 3
    long tracks remain, below the 20 needed. Those 3 say ~181-193.
  - **The mask-centroid depth is ~40 % too near** (~107 in the requested camera, against ~170 from the requested
    view's own point, 9d's ~190-208, and the 3 tracks).
    - The building is still being uncovered during V (its mask grows from 13k to 24k px), which drags the centroid.
    - Its point lands on the high-rise in the requested view at latents 0-12, but in 0 % of the hidden frames. A
      slide with it would overshoot (115-150 px against 88-125).
- **So.**
  - The high-rise is the real test of the split. It needs an input-only depth that copes with repeating texture,
    and one 50-step camera-only clip.
  - The tree is outside what any small-translation camera can show, and its poses are too far off for geometry.
- `scripts/e3w_reassess.py`: the pose-versus-footage check, input points (tracked, else centroid), the pure-turn
  and pivot geometry, and the requested-view point (analysis only).

## Amendment 3: the high-rise (29 Nov 2026; CPU)

- **Code:** `e3w_depth.py` gains `scale` (tracks and fits on shrunk frames and masks, K scaled; points returned in
  full-resolution pixels, so scale 1 is unchanged). `scripts/e3w_highrise.py` runs the amendment.
- **Depth from the input:** no scale passes. Full 234 tracks / 3 long / 0 valid (as declared), half 86 / 4 / 1,
  quarter 22 / 9 / 2. **Reading: not testing.** The slide moves nothing; unslid 0.475 (in place, E3I 10a).
- **Described:** the synthetic gate passes at full and half scale and fails at quarter (11 and 17 valid tracks), so
  the facade, not the method, is what fails at full and half. The requested view's own tracks fail too (7 / 11 / 5
  valid).
- **So:** E3W cannot be tested on the high-rise, and its camera-only clip is already in place at step 10. E3W has no
  case yet where an object is lost and the split rescues it. Full text: prereg/E3W.md, Result, amendment 3.
- **Files:** `analysis/e3w_highrise.json`, `figures/e3w_highrise_strip.jpg`, `figures/e3w_highrise_tracks.jpg`.
