# E3J — the model turns, we translate, inside the sampler

Written 29 Nov 2026, before the first clip. Changes from now on go under *Amendments*.

- **Owner:** Jiwon (camera thread; the idea and the choice of all four cases at 50 steps are Jiwon's).
- **Configs:** `configs/e3j_slide_inject.yaml` (session A: the white building, the high-rise) and
  `configs/e3j_slide_inject_b.yaml` (session B: the dam tower, the tree). They differ only in the cases.
- **Cases:** E3I's four, from `data/cases/dev.csv` (static), seed 0, prompts and settings as their E3I runs:
  - kept, the white building: `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`, hidden latents 16-20;
  - lost, the dam tower: `Film_Animation_vwTFMeeFads_0000017_obj_0003`, hidden latents 15-20;
  - neg6, the high-rise: `Travel_Events_yd5rmt7dn0s_0000035_obj_0001`, hidden latents 15-20;
  - neg4, the tree: `Science_Technology_NCV9Zaha1uY_0000035_obj_0016`, hidden latents 16-20.
- **Why.**
  - ReCamMaster renders a turn well and misreads a translation (E3P, E3O, E3T). E3I's rotation-only camera removes
    the translation from what the model is asked. It never applies it.
  - A near object needs the parallax. The white building is 41 units away and the camera travels 12.4. Its
    rotation-only clip puts it about 64 px off (IoU 0.325 in the hidden frames) and carries none of the move (E3W:
    share carried -0.85).
  - E3W applied the translation by geometry to the tracked outline, after generation: 0.325 to 0.513. No frame was
    ever produced with the object moved.
  - **Here the translation is applied inside the sampler:** the slid object is written into the latents for the
    first 10 steps, with E3I's injection, and the model is then released.
  - E3I's injected layout snapped back on the building (+0.4 dB) while the camera still said "you have not moved".
    So the camera after the release is the second factor.
- **Why object only.** The slide needs a depth for what it moves, and there is one only for the benchmark object.
  Everything the input sees at a frame is already exact in E3I's target, with no depth. Hidden content other than
  the object is left to the model.

## Targets (built before any clip)

`experiments/jiwon/2026-11-29_slide-inject/scripts/e3j_target.py` writes `e3j_target.mp4` and `e3j_mask.npz` into
each case's media folder.

1. **E3I's target, unchanged:** each input frame turned into the requested view; known where the input sees. The
   script reproduces every case's `e3i_mask.npz` exactly (checked).
2. **The object, in the video frames of the hidden latents:**
   - its mask in the case's rotation-only clip: SAM2 over those frames of that clip, started from the registered
     track's mask at the video frame before them.
   - its depth in the turned camera (P0, R_req,f), from points tracked on the object in the input (`e3w_depth.py`),
     by the first rule that gives one:
     - (a) E3W's: full, half, quarter resolution, the first with 20 or more valid tracks and a resolved depth;
     - (b) **weak:** the finest of those scales with 3 or more tracks of 12 or more frames; all of them, whatever
       their fit. No fit filter and no interval: flagged wherever it is used.
     - (c) none.
   - the slide: the clip's frame, inverse depth 1/z on the object and 0 elsewhere, warped by `vmem.data.reproject`
     from (P0, R_req,f) to the requested camera at f. The two share their rotation (largest difference from the
     identity 2e-16), so the step is a pure translation.
   - the slid object's pixels are pasted where E3I's target is unknown, and become known.
3. What is still unknown is filled smoothly and never injected, as in E3I.

A case with no rotation-only clip, no object in it or no depth gets nothing pasted: its E3J target is E3I's files.

| Case | Rotation-only clip slid | Depth (rule) | Shift in the hidden frames | Latent cells added per hidden latent | Target sha256 (video / mask) |
|---|---|---|---|---|---|
| white building | `E3I/rotonly_full`, 50 steps | 41.3 (a: 136 valid tracks) | 36-40 px left, 8-10 down | 146-169 | `63abd26e5979bba1` / `aee8c9078d287f52` |
| dam tower | `E3I/rotonly_full`, 50 steps | 293-294 (a: 51 valid tracks) | 25-30 px right, 5-8 down | 505-589 | `044b92b570fa5537` / `443ca236421efc45` |
| high-rise | `E3I/rotonly`, the step-10 preview | 196-197 (**b, weak:** 3 tracks) | 100-127 px left | 77-111 | `be115b318a58773b` / `28be8f36228644a8` |
| tree | none exists | – | nothing pasted | 0 | E3I's files: `06b1b42ab2696653` / `1fb63cd4ed7f37a2` |

- The dense tracks agree with the registered ones at their frames (IoU 0.97-0.99, 0.96-0.98 and 0.88-0.96).
- Outside the paste frames each known mask is E3I's.
- The high-rise has no depth by rule (a) at any scale (0, 1 and 2 valid tracks; E3W amendment 3). The tree has no
  camera-only clip at all, so there is no object to slide.
- **Input only** (AGENTS.md rule 12): the input frames and masks, the input and requested cameras, and the model's
  own rotation-only clips, tracked from the input's frame-0 mask. No reference pixel or mask enters a target.
- **Seen before this registration (analysis only): where each paste lands.** The pasted footprint's IoU with the
  requested view's object, mean over the hidden latents, against the unslid rotation-only clip:

  | Case | Unslid (camera only) | The paste (the ceiling if the model keeps it) |
  |---|---|---|
  | white building | 0.325 | **0.516** (0.504-0.528) |
  | dam tower | 0.862 | **0.680** (0.585-0.839) |
  | high-rise | 0.475 (step 10) | **0.000** in every hidden latent |

  - Only the building's paste is nearer its place. The tower's and the high-rise's rotation-only clips already
    carry the move (E3W amendment 2; E3I amendment 10), so sliding them moves the object away.
  - So on the tower and the high-rise the paste is known to be at a worse place. Those two cannot show a gain.
    They show whether the model draws the object where it is put.

## Runs

Twelve finished clips (50 steps, CFG 5, both passes, seed 0): three conditions on four cases, in two sessions of six
(one model load each), each under the VM's 6 h run limit. The target is held for steps 0-9 by `hooks.inject` (erode
1, as every E3I clip), then released. Estimates are kept at steps 9, 10, 25 and 40, and decoded at 10, 25 and 40.

| Condition | Camera in steps 0-9 | Camera in steps 10-49 |
|---|---|---|
| `slide10_rotonly` | rotations only (exact) | rotations only |
| `slide10_then_x1` | the requested camera, translations x0.001 | the dataset's camera, x1.0 |
| `slide10_then_x018` | the requested camera, translations x0.001 | the requested camera, translations x0.1794 |

- The switch at step 10 is `swap_camera` (E3P's mode) in every block and both passes, for steps 0-9 only.
  `swap_camera` needs a scale above 0, so the turn-only window is x0.001 there.
- `slide10_rotonly` is E3I's `inject10_rotonly_full` with the new target. For the tree, whose target is E3I's, the
  three conditions test the release camera alone.

## Hypothesis

- **The white building (primary).** With the translated object held for steps 0-9 and a camera after the release
  that agrees with it (`slide10_then_x1` or `slide10_then_x018`), its IoU in the hidden frames reaches 0.45 or more.
  With the rotation-only camera throughout (`slide10_rotonly`) it does not: the layout snaps back, as in E3I.
- **The dam tower and the high-rise.** If the injection decides where the object is drawn, their IoU falls toward
  the paste's (0.68 and 0.00). If it does not, they stay at the camera-only clip's level.
- **The tree.** No prediction of a rescue: under the dataset's camera alone it is lost (E3I `free`, 0.00).

## Readings

`scripts/e3j_results.py`, written before any clip exists. SAM2 tracks each clip from the input's frame-0 mask, one
video frame per latent frame (as E3I and E3P).

1. **The object's IoU with the requested view's object, mean over the hidden latents**, and Hans's in-place rule
   (present in half or more of them, mean IoU 0.15 or more), per case and condition.
   - **The white building (primary),** against 0.325 (`rotonly_full`; `inject10_rotonly_full` 0.329; baseline 0.33)
     and the ceiling 0.516:
     - **works:** 0.45 or more;
     - **partly:** 0.375 to 0.45;
     - **no gain:** 0.275 to 0.375;
     - **harm:** below 0.275.
   - **The other three:** the gain over the camera-only clip (the tower 0.862 at 50 steps; the high-rise 0.475, a
     step-10 preview, the only camera-only clip of it; the tree has none): better at +0.05 or more, worse at -0.05
     or less, otherwise the same.
2. **Is the object where it was put?** In the hidden latents, the tracked object's IoU with the pasted footprint
   and with the rotation-only clip's own footprint (the registered track):
   - **kept where injected:** IoU with the paste 0.5 or more, and above the other;
   - **snapped back:** IoU with the rotation-only footprint is the higher of the two;
   - **elsewhere:** neither.
   - **The injection controls placement** if any pasted case reads "kept where injected" in any condition.
3. **Does the layout survive?** E3I's reading 2: PSNR against the requested footage on E3I's known pixels, frames
   20-80, each condition minus the camera-only clip (3 dB or more: adds layout beyond the camera; 1 dB or less:
   adds nothing measurable; between: adds partly). E3I's `inject10_rotonly_full` read +1.8 dB on the building and
   +5.4 dB on the tower.
4. **Descriptive:** the same PSNR at steps 10, 25 and 40; PSNR on the unknown pixels and on the pasted pixels; an
   eye check of the hidden frames (is the object drawn at the paste, at the old place, or twice?).

- **Reading across conditions:** the release camera matters for the building if a switch condition reads at least
  one class better than `slide10_rotonly` in reading 1.
- **Validity (on return, before any reading):**
  - every clip records the injection at steps 0-9, `into_model_max_gap` 0, its target's hashes above, and 50 steps;
  - `slide10_rotonly` records `camera_rotation_only`; the two switch clips record `swap_camera` at x0.001 in blocks
    0-29, steps 0-9, both passes, with run cameras x1.0 and x0.1794;
  - **per case, the two switch clips' step-9 estimates are identical** (largest difference 0 in `logs.npz`). They
    share everything until the switch, so any difference means the run's own camera reached a block in steps 0-9.
    If they differ, that case's switch clips are not read.
  - `slide10_then_x1` against `slide10_rotonly` at step 9 is reported (x0.001 against exactly 0). If they differ by
    more than 1 % in relative size, the switch clips are read as "x0.001 camera", not as rotation-only.
- **Follow-up, only if a switch condition reads works or partly on the building:** `switch10_then_x1`, the camera
  switch with no injection, to separate the switch from the paste. Not in this launch.
- **Tested before the run** (`tests/test_inject.py`, CPU): with the injection and a step-windowed camera swap
  together, every block reads the other camera in steps 0-9 in both passes and the run's camera from step 10; the
  held cells equal the noised target exactly as without the swap; both come off. Dry runs: 6 clips per session.
- **Not verified before the run:** a step-windowed `swap_camera` on the GPU (E3P swapped at every step); the
  injection with these targets on the GPU.
- **Limits, registered:**
  - one seed; four cases, of which one (the building) can show a gain, two can only show control, and one (the
    tree) has nothing pasted;
  - the high-rise's depth is the weak rule's (3 tracks), and its object pixels come from a step-10 preview;
  - object only: hidden content around the object is not translated;
  - the object is a flat card at one depth, and its pixels are the model's own drawing from the rotation-only clip;
  - the target's weight in a held cell is 0.4 % after step 0 and 4.8 % after step 9;
  - erode 1 leaves a thin rim of filler in the held cells (E3I 9c); it was not re-measured for these targets, and
    each paste has a hard edge against the filler.
- **Budget:** 12 finished clips at about 38 min (E3I's measured time with three decodes) plus two model loads:
  about 7.9 h, about $6.70; cap $3.60 per session. The VM is shared with Shifeng: start it only while it is stopped.
- **Stop condition:** a clip fails twice.

## Amendments

### Amendment 1 (29 Nov 2026, Jiwon, before any clip): stop after step 25

- **Change:** every clip stops after step 25 (26 of 50 steps, `tweedie.stop_after: 25`). Its video is the step-25
  clean-video estimate, not a finished clip. Jiwon's choice, for time and cost.
- **Why step 25 and not 24:** the existing clips the readings compare against saved estimates at step 25 (E3I's
  `rotonly_full` and `inject10_rotonly_full`, E3M's baseline), so the two line up exactly.
- **One session:** at 26 steps the 12 clips plan at 223 min plus one model load, under the VM's 6 h run limit, so
  `configs/e3j_slide_inject.yaml` now holds all four cases and `configs/e3j_slide_inject_b.yaml` is removed.
- **Estimates:** kept at steps 9, 10 and 25; step 10 decoded (step 25 is the video).
- **Readings, adjusted to the stop:**
  - reading 1 compares each clip with the camera-only clip at the same step, tracked the same way: E3I's
    `rotonly_full` step-25 estimate (`tweedie_s25.mp4`) for the white building and the dam tower, and E3I's
    `rotonly` step-10 preview for the high-rise (no later estimate of it exists). The registered comparison values
    (0.325 for the building, 0.862 for the tower) were 50-step values and are replaced by these. The building's
    classes (works 0.45, partly 0.375, harm below 0.275) and the ceiling (0.516) stay.
  - reading 2's "rotation-only footprint" is that same camera-only clip's track.
  - reading 3 compares against that same clip; its "steps 10, 25, 40" become step 10 and the video (step 25).
  - validity: each clip records 26 steps taken and `stop_after` 25 (instead of 50 steps).
- **Caveat (registered):** a step-25 estimate shows placement, but hidden-frame presence can still change in the
  last 25 steps (the dam tower's step-10 preview showed it in 5 of 6 hidden frames, its finished clip in 2 of 6).
- **Budget:** 12 clips, 223 min plus one model load (about 3.8 h, about $3.20); cap $4.00.
- **Not seen before this amendment:** the camera-only clips' step-25 tracks (they are made by the readout).

### Amendment 2 (29 Nov 2026, Jiwon, before any clip): record the attention, for the following ratio

- **Change:** every clip logs `attention_groups.maps` at steps 10 and 25, all 30 blocks, the conditional pass,
  with E3M's groups and sampling (near ring 2 tokens, at most 256 queries per group, seed 0). These are the
  head-averaged maps of every generated-side region (object, near ring, background in each frame) over both videos.
  Logging only observes, so its regions may use the reference mask (AGENTS.md rule 12); nothing changes what is
  generated.
  - **Step 10** is the first step after the release. It is also the step E3M's following ratios were reported at.
  - **Step 25** is the last step these clips take.
  - No masses, states or per-head maps: they are not needed for the following ratio and would cost time.
- **Reading 5 (descriptive): the following ratio,** per block, at steps 10 and 25. It is defined as in E3M
  (`report_figures.py`, `verify_pass2.py`):
  - for each hidden frame's region of the requested view's object (and, as the control, its background), take the
    region's attention over the input video, as a distribution within each input frame;
  - take its enrichment on the input object's position in the same input frame, over its enrichment on the object's
    position taken from another input frame;
  - average over every pair of visible input frames whose object footprints overlap by less than 0.2 IoU.
  - 1 means no following; E3M's white building (the dataset's camera) read 10.0 at block 18 and a median of 6.5 over
    blocks 15-25 at step 10, with its background at 0.44. The readout reproduces these numbers from E3M's logs (checked
    before this amendment).
  - Reported per case and condition: block 18 and the median of blocks 15-25, for the object region and the
    background, beside E3M's baseline at the same steps where it has maps (the building and the tower).
  - A case without at least one pair of visible input frames with separated footprints gets no ratio.
- **Tested before the run** (`tests/test_hooks.py::test_group_logs_at_the_stop_step_are_complete_after_an_early_stop`,
  CPU): logs at the step a run stops after are written in every block, so the clip's files finish.
- **Launch in two rounds of 6 clips**, each followed by an upload to the bucket. If GCP's 6 h run limit stops the VM,
  what finished is already uploaded. The second round reloads the model (about 7 min).
- **Budget:** the dry run plans 264 min of GPU time with the logging (factor 1.2 over E3J's clips, an estimate), plus
  two model loads: about 4.6 h, about $3.90; cap $4.50. 6.2 GiB of logs on a 200 GB disk.

### Amendment 3 (29 Nov 2026, Jiwon, before any clip): the attention at step 10 only

- **Change:** `attention_groups.maps` is logged at step 10 only, not at steps 10 and 25. Step 10 is the step every
  earlier following ratio was compared at (E3M's report figures and findings), and the first step after the release.
- Reading 5 is reported at step 10 only, beside E3M's baseline at step 10.
- **Budget:** 243 min of GPU time plus two model loads (about 4.3 h, about $3.60); cap $4.20. 3.2 GiB of logs.

### Amendment 4 (30 Nov 2026, Jiwon, while running): a second session for the last clips

- **Logistics only; nothing in the design changes** (same code `ae50f30`, config, seed, targets and readings).
  Written after the first clip's record had been checked and its following ratio looked at, before any reading of
  any clip.
- **Why:** the session started two hours late on the VM's clock. The VM came up at 05:55 UTC, but copying the targets
  stalled until 07:57 (the launching laptop slept), and the clips began at 08:13. At 20.9 min a clip, GCP's 6 h run
  limit stops the VM at 11:55 UTC with about two clips left (likely `slide10_then_x018` on the high-rise and the tree).
- **Change:** a second session finishes them. When the VM has stopped it is started again (only if it is stopped),
  and the same launcher runs; `vmem.experiments.run` skips the clips already done. The clip that the stop cuts is
  rerun from the start, with the same seed. Every clip still records its own commit, config hash and seed.
- **Cost:** the first session's VM time is 6 h (about $5.10, of which about 2 h idle before the first clip), over the
  cap of $4.20; the second session adds about 1 h (about $0.85).
