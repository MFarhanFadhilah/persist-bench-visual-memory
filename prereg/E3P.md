> **Merged by hand** for `final-project-submission` (TODO T46). Source lines 1-140 are `prereg/E3P.md` @ `b9c46bb`
> (`origin/model/e3m-attention-maps`: the registration, amendments 1-2 and Jiwon's 19 Nov result of amendment 2).
> They are followed by source lines 129-211 of `prereg/E3P.md` @ `9320664` (`origin/model/e3p-h2-h3`): Shifeng's
> 29 Nov record of amendment 2's result, then amendment 3 and its result. Lines 1-128 are identical in both sources.
> The text is verbatim, in date order; only this header is new.
>
> **TODO T46 (Jiwon + Shifeng):** review this merge. **Shifeng, 4 Dec 2026:** checked against both sources: the text
> is verbatim and complete, in date order; amendment 3 was committed (`7bc56cb`, 30 Nov 00:13 UTC) before its first
> clip (00:16 UTC). Two notes, left in the registered text: the amendment-3 table's `ex_b15-20` seed-2 size 1.44x is
> 1.43x in the data (1.4346), and `analysis/e3p_results.json` is the bucket's path (on this branch:
> `experiments/09_blockwise_camera/results/e3p_results.json` and `e3p_h3_results.json`). Jiwon: pending.

# E3P — camera-prefix patch: which blocks turn the camera into the layout?

Written 16 Nov 2026, before the first clip; revised 17 Nov before the first clip (review: the image-broken guard and
the size ratio below). Changes after the first clip go under *Amendments*.

- **Owner:** Jiwon
- **Configs:** `configs/e3p_camera_patch.yaml` (seed 1, the sweep) and `configs/e3p_ends_s2.yaml` (seed 2, the pair's
  two ends). New extension point: `hooks.ablation.mode: swap_camera` (`vmem/models/ablation.py`), with
  `camera_translation_scale`. The other camera is built by `vmem.models.recammaster.case_camera`, the same function
  that builds the run's camera, through the data layer's `sampling.camera_translation_scale` path
  (`vmem/data/cameras.py`, merged from main for this).
- **Why: patch, not ablation.** E3D removed a group's self-attention and asked what is lost. A patch gives a block
  what it would have computed in a run that works and asks whether that is enough to fix the run that fails. The
  camera reaches a ReCamMaster block in one place only: `cam_encoder` of the requested pose, added to the
  self-attention input, the same 12 numbers for every token of a latent frame, in the generated and the input video
  alike (`wan_video_dit.py`, `DiTBlock.forward`: `cam_encoder`, then `repeat(1, 2, 1)`, then over the frame's tokens).
  So the layout must be built from the camera by the blocks' attention. Jiwon's hypothesis (16 Nov): the early blocks
  decide the overall layout.
- **The minimal pair (Hans's E2, `hans-model-experiments`, `notebooks/hans_e1/PREREG.md`, 16 Nov; Colab, step-10
  previews).** The former lost case at **seed 1**: with the requested camera as given (x1.0) the tower is not in place
  (iou_visible 0.09, iou_hidden 0, off position from latent 2); with its translations scaled by 0.1794
  (`prereg/E0C.md`'s factor; rotations unchanged) it is in place (iou_hidden 0.35, iou_visible 0.74). Seed 2: 0.27 /
  off at latent 7 vs in place (0.26 / 0.84). Seed 0 at x0.1794 is not in place (off at latent 11, iou_hidden 0), so
  seed 0 is not a pair. Hans's clips are not byte-identical to ours (his note: a Colab environment, PSNR 26.8 dB
  against an older clip), so gate 1 re-establishes the pair on this machine.
- **Run.** ReCamMaster @ `fcf98bc`, CFG 5, 50-step schedule, prompt `caption_final` (sha256 `d6e94dd5ee5f…`, identical to
  E3M-E3D's), poses relative to the input camera's first pose, case table `~/e3r_cases.csv`. Every clip stops after
  step 10 (11 of 50 steps); its video is the decoded clean-video estimate at that step. No logging. One NVIDIA L4
  (`vmem-e3m`).
- **Case.** `Film_Animation_vwTFMeeFads_0000017_obj_0003` (static; hidden video frames 60-80 = latent 15-20).
- **Conditions, seed 1.** `baseline` (x1.0); `units` (x0.1794 through `sampling.camera_translation_scale`);
  `pre_b00-b` for b = 2, 5, 8, 11, 14, 17, 23, 29 (`swap_camera`: blocks 0..b encode the x0.1794 camera, blocks
  b+1..29 the run's x1.0 camera; every step the clip runs, both CFG passes); `suf_b09-29` and `suf_b15-29` (x0.1794
  only from block 9 / 15 on). **Seed 2:** `baseline`, `units`.
- **Rule 12.** The patched camera is the case's own requested camera, rescaled: an input of the model. No reference
  pixels or masks touch the generation; the reference mask is used only to read the outcome.
- **Readout, per clip** (`experiments/jiwon/2026-11-16_camera-prefix-patch/scripts/e3p_results.py`; SAM2 track of
  the preview prompted with the input mask at frame 0, one video frame per latent frame, 30 x 52 token grid): IoU of
  the tracked tower with the requested footprint per latent frame; `iou_visible` (mean over latent 1-14),
  `iou_hidden` (mean over latent 15-20), `present_hidden` (share of latent 15-20 where the track covers >= 30
  tokens), `first_off` (first latent >= 1 with IoU < 0.2). **In place** = `present_hidden` >= 0.5 and `iou_hidden`
  >= 0.15 (Hans's E2 rule, so the calls line up with his). **Image broken:** mixing two cameras in one pass is an
  input the model never saw, so a swap clip whose mean PSNR over latent 0-3 is below the lower of 15 dB and the two
  ends' own PSNR over latent 0-3, against *both* ends, is flagged; it is image broken only if its frames confirm it
  by eye (no coherent scene: smeared, foggy or collapsed texture), shown in the log. An image-broken clip's in-place
  call is not read and counts as not in place for b* and the converse; b* is also reported ignoring every flag and
  excluding every flag. Calibration (17 Nov, E3D's step-10 previews of this case against its baseline, latent 0-3):
  eight groups 18-21 dB, `drop_b00-02` 12.5, `drop_b27-29` 13.7, a different scene 10.2; so a fixed 15 dB can catch
  a valid clip when the pair's ends are themselves far apart, hence the relative limit and the eye.
- **Gate 1 (the pair).** At seed 1, `baseline` is not in place and `units` is in place. If not, no switch point is
  claimed: the sweep is reported as IoU curves only, and seed 2's two ends decide whether seed 2 carries a sweep
  next (an amendment).
- **Gate 2 (the mode does what it says).** `pre_b00-29` swaps every block at every step, so it must reproduce
  `units` exactly: the same video file (sha256). If not, stop: no `swap_camera` condition is read until the
  difference is found.
- **Primary outcome.** b* = the smallest b in {2, 5, 8, 11, 14, 17, 23, 29} whose `pre_b00-b` is in place.
- **Decision rule.** b* <= 8: the first nine blocks' reading of the camera sets the layout (H(a) holds). b* in 11-17:
  the layout is set in the middle blocks (where the ledger sees camera-dependent placement, blocks 6-15). b* = 23 or
  29: set late, or only by the stack as a whole (H(a) fails). If a larger prefix is not in place while a smaller one
  is, b* is reported with the exceptions and is not called a clean switch.
- **Converse (secondary decision).** `suf_b09-29` in place: blocks 9-29 can set the layout on their own, overriding
  the early blocks' x1.0 reading. `suf_b09-29` not in place while `pre_b00-08` is: the early blocks are enough and
  are needed (the strongest form of H).
- **Hypothesis (H).** (a) b* <= 8; (b) `suf_b09-29` is not in place.
- **Secondary.** Per-latent IoU curves, `first_off` and `iou_visible` against b (how much of the fix each prefix
  carries); PSNR per latent frame of every preview against the pair's two ends (does the whole picture move toward
  `units`, not only the tower?); the tracked tower's size over the hidden frames against the requested footprint's
  (an IoU rule can pass a tower that is too big: Hans's E2 note); the frames by eye.
- **What "early blocks decide" means here.** A conflict test: blocks after b keep reading the x1.0 camera. A small
  b* says the first blocks' reading wins over everything later; `suf_b09-29` failing says the later blocks cannot
  recover from a wrong early reading. Whether the layout is already *readable* from block b's state in a normal run
  is a different (representational) question, not tested here.
- **Not a memory measurement.** The camera thread (`prereg/E0C.md`, amendment 2026-11-15): E3P locates where a
  camera becomes a layout. The step-10 previews show placement reliably, not whether the tower survives the hidden
  frames (E3D), so "in place" here is a placement call.
- **Next, if b* is found (an amendment, not run now).** Patch only the attention routing at the blocks around b*: the
  `units` run's queries and keys with this run's values. If that alone fixes the layout, the decisive difference is
  in attention, and the `units` run's attention pattern there is the target for a boost; if it takes the whole block
  output, the lever is not attention.
- **Test.** Descriptive. One case, one seed for the sweep, plus seed 2's two ends.
- **Budget.** 14 previews x ~9 min on the L4 (`--dry-run`: 108 + 18 min) plus two model loads, ~2.2 h, ~$1.8; caps
  $2.20 and $0.50.
- **Not verified before the run.** `swap_camera` was checked on CPU only: on ReCamMaster's real `DiTBlock` (swapping
  a block's camera gives exactly that block's output for the other camera) and on the stand-in (swapping every block
  equals generating with the other camera; nothing is left behind). Gate 2 is the check on the GPU.
- **Stop conditions.** Gate 2 fails; a clip fails twice.

## Amendments

### 1 — 17 Nov 2026, 04:31 UTC: a not-in-place swap clip is checked by eye for a collapse

Registered while E3P's first clips were running, before any E3P output was downloaded or seen. E3D's readout
(finished 17 Nov ~04:25 UTC) showed that removing attention can dissolve a step-10 preview after frame 0 - no tower and
no coherent scene (`drop_b12-14`, `drop_b18-20`, `drop_b24-26`, by eye) - while its PSNR over latent 0-3 against the
baseline stays 17-21 dB, so the latent-0-3 flag above cannot catch it; and a sharpness measure (mean |Laplacian| over
video frames 16-80) does not separate dissolved from intact previews (0.78-0.86 vs 0.74-0.96 of the baseline). A
collapse can only turn a call into "not in place". So every swap clip called not in place is also checked by eye on
the readout's frame strip (frames 0, 8, 16, 32, 48, 64, 80; `figures/e3p_strip.png`): no coherent scene -> image
broken, treated as a confirmed flag. The eye cannot remove a clip that is in place and unflagged. b* is still reported
ignoring every flag and eye call, so the effect of this check is visible.

### Result of the registered sweep (read 18 Nov 2026; `analysis/e3p_results.json`)

Gate 1 holds (seed 1: baseline not in place, iou_hidden 0.00; units in place, 0.41; seed 2 holds too: 0.00 / 0.28).
Gate 2 holds (`pre_b00-29` wrote the same file as `units`). No clip was flagged; the eye check of the four swap clips
not in place (`pre_b00-02`, `-05`, `-08`, `suf_b15-29`) found a coherent scene with the tower sliding off in each, so
none was excluded. b* = 11 (0-11 in place but faint: 0.41 of the footprint's size; 0-14 on like `units`), monotone:
the middle reading. Converse: `suf_b09-29` in place, `suf_b15-29` not. H(a) and H(b) are both false: the first nine
blocks' reading of the camera is neither enough nor needed; the switch lies in blocks 9-14.

### 2 — 19 Nov 2026, 02:18 UTC: the x0.1794 camera in a window of blocks only

Registered after the sweep's result above and before any clip of these conditions. `configs/e3p_window.yaml`, seeds 1
and 2, the same settings and code (vmem/ unchanged since d61aebb); the pair's ends are the existing `baseline` and
`units` clips of each seed. Conditions (`swap_camera`, every step, both CFG passes; every other block keeps x1.0):
`win_b09-14` (x0.1794 in blocks 9-14 only), `win_b09-11`, `win_b12-14`, and `ex_b09-14` (x0.1794 in every block except
9-14). Same readout, in-place rule, image-broken flag and eye check (amendment 1).

- **Questions.** Is the window enough on its own (`win_b09-14` in place)? Is it needed (`ex_b09-14` not in place)?
  Which half carries it?
- **Reading, per seed.** `win_b09-14` in place and `ex_b09-14` not: blocks 9-14 are where the camera becomes the
  layout (enough and needed). Both in place: the window is enough but other blocks can do it too. Neither: the window
  only works together with blocks 0-8 (as in `pre_b00-11` / `pre_b00-14`). `win_b09-14` not in place and `ex_b09-14`
  in place: the sweep's switch was a boundary effect, not a window. A half counts as carrying it if it is in place on
  its own. The claim is made for a seed only when that seed's two calls agree with it; two seeds that disagree are
  reported as such.
- **Budget.** 8 previews x ~8.7 min plus a model load, ~1.3 h, ~$1.0; cap $1.50.

### Result of amendment 2 (read 19 Nov 2026; `analysis/e3p_results.json`)

Clips 02:27-03:39 UTC, commit c593663. Seed 1: `win_b09-14` in place (iou_hidden 0.41, iou_visible 0.76, size 0.95;
`units` 0.41 / 0.75 / 0.96), `win_b09-11`, `win_b12-14` and `ex_b09-14` not -> registered reading "blocks 9-14 are enough
and needed". Seed 2: none of the four in place (`win_b09-14` first off at latent 6, as the baseline) -> registered
reading "the window works only together with blocks 0-8" (strictly: needed, not enough on its own; which other blocks
it needs at seed 2 was not tested). The two seeds disagree on sufficiency and agree on necessity: with blocks 9-14 at
x1.0, x0.1794 in every other block keeps the tower in place at neither seed. Neither half is enough on its own at
either seed. Eye check (amendment 1): the seven not-in-place clips are coherent scenes with the tower sliding off; none
excluded. Not in the calls but seen by eye: `win_b09-14_s1` (in place) and `win_b12-14_s1` show green and purple colour
blotches at the tower in the last hidden frames (video frames 64-80), so mixing the two cameras degrades the late
frames even where the placement holds.

### Result of amendment 2 (as reported on Jiwon's E3P page, https://claude.ai/artifact/34ri9iFvai559pL3gSUDjh)

Recorded here on 29 Nov 2026 by Shifeng from that page, not recomputed: `analysis/e3p_results.json` with the window
runs is not in the bucket. Verified 29 Nov 2026 by recomputing it from the bucket's clips with the same readout
(`e3p_results.py`, SAM2.1 hiera-small on CPU): every in-place verdict, b* = 11 and both window readings match the page
(seed 1 `win_b09-14`: iou_hidden 0.41, iou_visible 0.75). Seed 1: `win_b09-14` in
place (iou_hidden 0.41, iou_visible 0.76; green and purple blotches at the tower in frames 64-80), `ex_b09-14` not.
Seed 2: `win_b09-14` not in place (the tower leaves at latent 6, as in the baseline), `ex_b09-14` not. Neither half is
in place at either seed. No clip flagged; the eye check of the seven window clips not in place found a coherent scene
with the tower sliding off in each. Reading: blocks 9-14 are **needed** at both seeds; they are **enough** at seed 1
only. At seed 2 the window works only together with other blocks.

### 3 — 29 Nov 2026: H2 and H3 together, what blocks 9-14 need besides themselves (Shifeng, with Hans)

Registered after amendment 2's result above and before any clip of these conditions. Owner of this amendment:
Shifeng (Hans's H3 draft, `hans_e2` branch `notebooks/hans_e2/drafts/E2-H3.md`, 28 Nov; Jiwon owns E3P and is
informed). Configs: `configs/e3p_h3.yaml` (seeds 1 and 2) and `configs/e3p_h3_s2.yaml` (seed 2 only). Same case,
settings, readout, in-place rule, image-broken flag and eye check (amendment 1); vmem/ unchanged since d61aebb, so the
pair's ends and the amendment-2 clips are reused, not regenerated.

- **H2 (Shifeng):** the camera reading that decides where the object is placed is made in blocks 9-14: they are needed
  (supported at both seeds, amendment 2) and, with blocks 0-8 also on x1.0, enough (seed 1 only).
- **H3 (Hans):** block 18, or blocks 15-20 around it, also take part in placement. hans_e1's deferred head-blurring
  guidance targets block 18 heads 5, 8, 10, 11 (chosen on the kept clip's attention), and block 18 is where the E3M
  analysis found the strongest direct reading of the input object.
- **Conditions** (`swap_camera`, x0.1794, every step the preview runs, both CFG passes; every other block keeps x1.0):

  | condition | x0.1794 in blocks | seeds | question |
  |---|---|---|---|
  | `ex_b15-20` | all but 15-20 | 1, 2 | are 15-20 needed? |
  | `ex_b18` | all but 18 | 1, 2 | is block 18 alone needed? |
  | `win_b09-20` | 9-20 | 1, 2 | do 9-14 plus 15-20 make a window that is enough at seed 2? |
  | `win_b09-14_b18` | 9-14 and 18 | 1, 2 | does block 18 alone add what 9-14 lack at seed 2? |
  | `pre_b00-14` | 0-14 | 2 | the comparison: do 9-14 plus 0-8 suffice at seed 2 (in place at seed 1 in the sweep)? |

  9 previews. Windows of 15-20 or 18 alone (Hans's `win_b15-20`, `win_b18`) are not run: `suf_b15-29` (x0.1794 in
  15-29) was not in place at seed 1, so a window inside it adds little for its cost.
- **Reading, per seed** (the pair holds at both seeds):
  - `ex_b15-20` not in place: blocks 15-20 are needed (H3 supported for placement). In place: not needed, placement
    is made before block 15 (H2 alone). The same for `ex_b18` and block 18 alone.
  - Seed 2 (where 9-14 alone is not enough): `win_b09-20` in place and `pre_b00-14` not: what 9-14 lack comes from
    15-20 (H3 supported). `pre_b00-14` in place and `win_b09-20` not: it comes from 0-8 (H2 with early blocks, not H3).
    Both in place: either side can complete 9-14. Neither: the placement needs a wider stretch. `win_b09-14_b18`
    against `win_b09-20` tells whether block 18 alone carries 15-20's share.
  - Seed 1 (where 9-14 alone is enough): `win_b09-20` and `win_b09-14_b18` should be in place; not in place means
    adding later blocks undoes it, which is reported, not explained.
  - A claim is made only when both seeds agree; otherwise reported as split. A clip that is image broken
    (amendment 1) counts as not in place and is listed.
- **Expected** (written before any clip): `ex_b15-20` and `ex_b18` in place at both seeds (H3 not supported for
  placement, given `suf_b15-29`), and at seed 2 `pre_b00-14` in place. Then block 18's heads remain a candidate for
  keeping the object in the hidden frames, which step-10 previews cannot show (E3D; E2-G2 or full-step clips).
- **Not a memory measurement.** As the rest of E3P: placement at step 10, one case, two seeds.
- **Budget.** 9 previews x ~8.8 min (amendment 2's L4 timing) plus two model loads, ~1.5 h, ~$1.3; caps $1.50 and
  $0.50.

### Result of amendment 3 (read 29 Nov 2026; `analysis/e3p_results.json`, `figures/e3p_strip.png`)

Run on vmem-e3m (L4) 30 Nov 00:16-01:40 UTC, 9 previews, both configs exited 0; recomputed locally with the same
readout. No clip image broken (PSNR flag); the eye check of the four new clips not in place (all seed 2) found a coherent
scene in each, `win_b09-20` blurrier than the baseline in frames 48-80 but not collapsed, so none is excluded.

| condition | seed 1 in place (iou_hidden) | seed 2 in place (iou_hidden; present_hidden; size) |
|---|---|---|
| `ex_b15-20` | yes (0.76) | **no** (0.02; 1.00; 1.44x) |
| `ex_b18` | yes (0.41) | yes (0.25) |
| `win_b09-20` | yes (0.36) | **no** (0.00; 0.00; as the baseline) |
| `win_b09-14_b18` | yes (0.46) | **no** (0.00; 0.67; as `win_b09-14`) |
| `pre_b00-14` | yes (0.30, sweep) | **no** (0.01; 1.00; 1.37x) |

References: `units` in place at both seeds (0.41, 0.28); `baseline` not (0.00, 0.00).

- **Block 18 alone: not needed at either seed** (`ex_b18` in place at both). The seeds agree: H3's block-18 claim is not
  supported for placement, and adding block 18 to 9-14 changes nothing at seed 2.
- **Blocks 15-20: split.** Not needed at seed 1 (`ex_b15-20` in place, the highest iou_hidden of the sweep); needed at
  seed 2 (`ex_b15-20` not in place). By the registered rule no claim is made.
- **What completes 9-14: seed 1 either side; seed 2 neither.** At seed 2 neither 0-14 nor 9-20 is enough; only all
  30 blocks (`units`) place the object. The placement at seed 2 needs a wider stretch than either side of 9-14.
- **Against the expectation.** `ex_b18` came out as expected; `ex_b15-20` and `pre_b00-14` at seed 2 did not.
- **Observed, not registered.** At seed 2 the two kinds of missing blocks fail differently. Without 0-8 (`win_b09-20`)
  the tower leaves at latent 6 as in the baseline. Without 15-20 (`pre_b00-14`, `ex_b15-20`, nearly the same numbers)
  the tower stays in the hidden frames but is drawn ~1.4x too large and off its place (first off at latent 12). One
  case and one seed: a lead for which stage sets scale versus presence, not a finding.
