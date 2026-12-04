# E3M lab notes

Running notes on E3M (`prereg/E3M.md`): what ran, what we found, how each finding was checked, and what was
corrected. Two cases only: everything here is descriptive, and a mechanism is a hypothesis until an ablation
tests it. Each finding is marked **verified** (recomputed by separate code or checked against a control that
could have refuted it), **visual** (seen in rendered maps or frames, not quantified) or **hypothesis**.

## The run

- 28 Oct 2026, GCP VM `vmem-e3m` (NVIDIA L4), repo `8863939`, ReCamMaster `fcf98bc`, seed 0 (identical
  starting noise for both clips: no `input_video` is passed, so the latents start as the seeded noise), 50 steps,
  CFG 5, conditional pass logged. Kept clip 76 min, lost clip 93 min, peak 17.1 GB; VM stopped itself after upload.
- Cases (amendment 1): kept `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (hidden latent frames 16-20), lost
  `Film_Animation_vwTFMeeFads_0000017_obj_0003` (hidden 15-20). Media converted from Guangzhao's second archive
  with `vmem.data.prepare --layout dataset`; hidden frames, out-of-view windows and turn angles identical to the
  committed tables.
- Data: `gs://persistbench-e3m-outputs/vmem-e3m/` (10.2 GiB) and a local copy in `~/e3m_results/outputs/`.
  Analysis tables, figures, tracked masks and page sources: `gs://persistbench-e3m-outputs/vmem-e3m/analysis/`
  (`analysis/`, `figures/`, `output_masks/`, `site/`). The scripts that made them: `scripts/e3m/` (README there).
  Below, `~/e3m_results/<folder>` is the local copy of `.../vmem-e3m/analysis/<folder>`.
  Analysis tables: `~/e3m_results/analysis/` (`python -m vmem.analysis.e3m`; also `looking_back.json`,
  `frame_matrix.json` from the scripts below). One-off check scripts and figures:
  `scripts/e3m/`, `~/e3m_results/figures/`. Results page with a map explorer:
  https://claude.ai/artifact/2rF3Csb1sgFKfi8hb4MyH4 (private): readout, `findings.html` (one figure per
  claim), `explorer.html` (every saved map).

## Data checks (verified, 28 Oct)

- Regions rebuilt from the case masks equal the run's token groups; hidden frames match `dev.csv`.
- Region-to-region attention rows sum to 1 (error <= 4e-6); empty regions are NaN exactly where expected.
- The three saved attention arrays agree: head-averaged maps summed per region reproduce the head-mean
  region-to-region attention within 2e-5; per-head maps match per head within 1.4e-5. This also confirms the
  array layouts the analysis assumes.
- R, P and the decision rule recomputed by separate code match the analysis tables to rounding.
- Independent code review of `vmem/analysis/e3m.py`: primary measures correct; value-weighted rollout was not
  normalised (fixed; no claim rested on it); block labels and unwritten-cell checks fixed; tests strengthened.

## Pre-registered outcome

- Decision rule (amendment 3): blocks 2-29 pass, under both readings. **The rule does not single out a block.**
  Kept R 2-39 and P 4-50 in every block from 1; lost R 0.4-4, P mostly < 1. Verified.
- Block 18 has the highest R in the kept case at every decision step and the lowest in the lost case. Verified.

> **Where the scripts live (5 Nov 2026):** the `scripts/e3m/...` paths named below moved to
> `experiments/jiwon/<date>_<slug>/scripts/` - see `experiments/jiwon/README.md` for the index and each folder's
> `log.md` for the run record that owns the findings.

## Findings

1. **The kept case's hidden-frame object reads the input object, and follows it as it moves.** Verified.
   In frames that show the object, attention lands on the object's position in that same frame 3.9x (step 0),
   6.5x (step 10), 7.5x (step 30) more than on the object's positions from other frames (median blocks 15-25;
   block 18 about 10x; 94 frame pairs with mask IoU < 0.2, the object moves about 11 tokens). Control: the kept
   case's hidden-frame background queries do the opposite (0.3-0.6x), so this is specific to the object's
   queries, not the object being salient. Centroid view: 4-7 tokens from the object against 13 for reading the
   query's own spot. Blocks 3, 8 and 28 instead favour the query's own spot (3-5x vs 1.5-2.9x on the object); corrected
   29 Oct from the per-block view (`analysis/blocks.json`): at step 10 *every* block 0-9 does (block 4 5.2x vs 2.4x), and
   blocks 20, 27 and 28; blocks 10-26 favour the object (block 18 8.5x vs 3.9x). Early blocks read by position, middle
   blocks read the object.
   Immune to spatial position effects by construction: every object position is counted once as "same frame" and
   once as "other frame", so a spatial preference that is the same in every frame gives exactly 1 (checked: the
   mean distance from the query region is 12.7 tokens for both sets in the kept case, 7.2 in the lost).
   Corroborated by MVTrack4Gen (arXiv 2606.26087, section 4.3): ReCamMaster's cross-view correspondence has
   "a dominant peak around the 18th diffusion layer" (indexing not stated, so our block 17 or 18).
2. **The kept case's object reads earlier input frames than its background does; the lost case's does not.**
   Verified (from the region-to-region masses, a different array than the maps first used), with a caveat
   corrected 29 Oct: ReCamMaster numbers generated frames 0-20 and input frames 21-41 for RoPE, so for a late
   generated frame the earliest input frames are the *nearest* in temporal position. The raw early-frame share is
   therefore inflated (kept background queries also lean early, 0.57-0.63 against 0.43 for an even spread). The
   clean comparison is object vs background queries of the same frames (same RoPE distances): kept object above
   background in 10-11 of 11 blocks at every step (median 0.59-0.68 vs 0.44-0.63); lost about equal (+0.03),
   both at or below an even spread (0.57).
3. **The contrast is present at step 0, when the generated latent is pure noise.** Verified (tracking ratio 3.9
   at step 0, block 18 8.7). What it shows: retrieval needs no content from earlier denoising steps; one forward
   pass over the input video, positions and target camera produces it. Corrected 29 Oct: it does *not* show that
   appearance matching is absent - by block 18, earlier blocks of the same pass (e.g. blocks 3 and 8, which read
   the query's own spot in the input) have already copied input content into the generated tokens.
   Tracking strengthens over steps (3.9 -> 6.5 -> 7.5), as DiffTrack (arXiv 2506.17220) reports for temporal
   matching in video DiTs ("increasingly prominent during the denoising process").
4. **Partly fixed from the start.** Verified, corrected 29 Oct: most blocks read the same input frames from step 0
   to 49 (profile correlation median 0.83-0.89), but the key blocks change: kept blocks 18 and 22-25 (and lost
   22-25) fall below 0.5. In the kept case block 18 moves from early frames (0.66 at step 0) to late ones (0.30
   at step 49). Tracking itself grows with steps (finding 1).
5. **In the lost case the roles flip.** Verified (new, from the control in finding 1). Its object queries avoid
   the object's current position (0.2-0.7x; block 18 0.2-0.5x) while its *background* queries track it
   (1.2-1.9x; block 18 up to 1.9x). Which background tokens do this is not resolvable from group averages: it
   needs single-token maps.
6. **The lost output copies the input's current content and redraws the tower in the wrong place.** Visual, with a
   rough number. Layout correlation (blurred greyscale): kept generated frames match the reference view from frame
   24 on (0.4-0.5) and not the input (<= 0); lost generated frames drop away from the reference early (0.17 at
   frame 24, 0.06 at 40) and are closer to the input in frames 24-56 (0.25-0.50). In the frames: the input's people
   and railing enter the lost output around frames 32-48, where the reference shows only the towers, and by
   frames 64-80 a smeared tower appears lower and off to the side. Consistent with findings 2 and 5: the lost case
   reads the input "now" instead of the past, and the tower content lands where the reference says background.
7. **The lost case's middle blocks read the people and walkway near the hidden time.** Visual only (no masks for
   the people).
9. **Visible frames read the present; hidden frames reach back - with the same blocks.** Verified (29 Oct; kept
   case, block 18, step 10, head-averaged maps, generated frame x input frame). Object regions of frames the input
   still shows read the same-moment input frame and its neighbours (2-3x an even share on the same frame; mean
   offset -3 to +2 frames, although RoPE's numbering favours earlier input frames, so the alignment is learned) and
   land on the object (block 18: 11x in the same-moment frame, 10x in other frames). Hidden-frame object regions
   use the same blocks with about the same focus on the object (8.5x) but read about 10 frames back. Background
   regions of visible frames avoid the object (0.3-0.7x). Hypothesis: "memory" here is the ordinary view-to-view
   correspondence, aimed at the past when the present no longer holds the object.
   Precisely (29 Oct, kept, block 18, step 10, share of all the region's attention over both videos): generated
   frame 6 (visible) puts 5.4% on the input object at the same moment, 14.6% on it in the four neighbouring frames,
   19.0% on it in frames further away, 29.7% on the rest of the input, 31.3% on the generated video; within input
   frame 6, 69% of what that frame receives is on the object, which covers 9% of it. Generated frame 18 (hidden):
   0% / 0% / 25.3% / 31.0% / 43.7%. So the "11x" is focus *within* a frame; across frames the object attention is
   spread, tilted toward the region's own moment - not "copying the object from the same moment".
10. **The lost case locks on at first, then lets go while the tower is still visible.** Verified; corrected 29 Oct
    (first written as "never locks on", from a within-frame average that hid the timing). See finding 13.
11. **The lost case looks back in time, but not at the tower.** Verified (step 10, median blocks 15-25, x an even
    share): input tower 0.37x (kept's object 4.0x; block 18 10.7x); its own earlier drawing of the tower 1.6x
    (kept 6.6x); its own frames 3.1x (kept 3.4x: local attention is common to both). Block 18 in the lost case
    spends a third of its attention on the input frames that show the tower, but on everything except the tower.
    Single heads: 0 of 360 both look at the tower (> 2x) and follow it (score > 2); kept 152 (85 in blocks
    15-25; strongest block 18 heads 5, 8, 10, 11 and block 22 head 4). The lost heads that land on the tower
    (about 4x) hold one spot (following score about 1). Tracking inside the generated video is not testable: the
    object hardly moves in the requested view.
12. **Tracking rises, then fades.** Verified. Kept following score, median blocks 15-25: 3.8 at step 0, about 7.5
    at steps 20-30, 3.3 at step 49; block 18: 8.7 at step 0, 13.1 at step 5, 3.4 at step 49. The lost case's
    background tracking of the tower fades the same way (2.2 at step 5, 0.4 at step 49).
13. **When the lost case lets go, and what takes over.** Verified (29 Oct; share of all the region's attention that
    lands on the input object, per generated frame; steps 0, 10, 30; block 18 and median of blocks 15-25; script
    `breakdown.py`). Lost tower region at block 18, step 10: 58% at generated frame 0, 42% at 2, 20% at 4, 7% at 6,
    2% at 8, about 1% from frame 9 on (chance about 6%) - nine frames before the tower leaves the input (frame 15).
    Same shape at steps 0 and 30 and for blocks 15-25. Over the same frames the lost case's *background* region
    picks the tower up (1% at frame 0, 11-15% at frames 6-9). Kept object region: 34-43% through frame 13, 17-27%
    in the hidden frames (chance about 2%); its background about 1% throughout. The lost output stops following
    the requested camera over the same frames (generated vs requested layout correlation 0.92 at frame 0, 0.52 at
    latent frame 2, 0.17 at latent frame 6). Two readings this data cannot separate: the model lets go of the
    tower, or it stops following the requested camera and draws the tower elsewhere, so the reference-mask region
    no longer contains its tower. Test: a mask of where the tower is in the *generated* video (e.g. SAM2 on our
    output), then ask whether those tokens read the input tower.
19. **E3K and E3S ran (29 Oct).** GCP L4, commit `431e300`, 12:08-15:33 UTC, all six clips done (33-34 min each),
    outputs in `gs://persistbench-e3m-outputs/vmem-e3m/outputs/{E3K,E3S}/`; the launcher powered the VM off after the
    upload. The E3K baseline is byte-identical to E3M's kept clip: generation is deterministic, so the knockout runs
    differ from the baseline only through the cut. Every cut output differs from the baseline. Jiwon reviews the
    generated clips by eye (the results artifact's "Generated clips" page); the pre-registered SAM2 scoring is
    finding 20.
20. **E3K: the cut does not remove the object; it redraws it.** Verified (29 Oct; pre-registered outcome, SAM2.1
    small on CPU, same settings as finding 17 via `scripts/e3m/track_clip.py`, which reproduces the E3M kept track
    exactly on the byte-identical baseline; `scripts/e3m/e3k.py`, `~/e3m_results/analysis/e3k.json`,
    `figures/e3k_frames.png`). Hidden-frame tracked area (latent 16-20) vs baseline: cut block 18 0.98, cut blocks
    15-25 0.98, random control 1.00; visible frames 1.00-1.01. **Decision rule: neither cut removes the object**
    (needs <= 0.5). By eye: the building is drawn inside its track in every hidden frame of every run. Secondary:
    inside the baseline's object in the hidden frames, SSIM 0.70 (cut 15-25), 0.88 (cut 18), 0.94 (random), PSNR
    17.2 / 23.0 / 27.7 dB; whole frames differ much less (hidden 27.7 / 30.2 / 30.8 dB), and every run moves from
    frame 0 on, visible frames included (31.7-32.9 dB). So the cut specifically redraws the object region but the
    object survives. Hypothesis (untested): the second route (hidden frames read the object already drawn in
    earlier generated frames, finding 8's hop 2 and finding 11's 6.6x) stays open under this cut. Test: also drop
    the visible-frame generated object from the hidden frames' keys.
21. **Flow composed block by block (29 Oct; `scripts/e3m/flow_paths.py`, `analysis/flow_paths.json`).** Two dynamic
    programs on head-averaged region-to-region attention, steps 0/10/20. (a) Rollout split by the block where a path
    first enters the generated video and the region it enters: *not discriminating* - the input object's flow enters at
    the same blocks as the input background's (kept, step 10: blocks 0-9 52% vs 54%, 15-25 26% vs 25%) and lands mostly
    in background regions in both cases (69% kept, 63% lost; direct into the hidden object 4-5%, via the object in
    earlier frames 14-20%). The region-level composition is dominated by generic mixing. (b) The two-step route input
    object -> generated object in earlier frames (block b1) -> hidden object (later block b2), summed over the earlier
    frames, against an even spread at both steps: kept up to 112x (b1 18 -> b2 26; the top pairs all start at block 18,
    second step at blocks 19-26), median over pairs 11x; lost at most 2.6x, median 0.9x. Verified: (a) sums to the
    rollout entry exactly. A product of two steps; not on a single step's scale.
22. **Early blocks anchor each region to its own spot at the start of the input - in kept, not in lost (hypothesis,
    29 Oct; `scripts/e3m/early_blocks.py`, `analysis/early_blocks.json`).** From the head-averaged maps of all 63
    generated regions: where in the input a region's reading of its own screen spot (footprint minus the input object)
    comes from, per token (a raw sum was biased by the spot's changing size and first suggested lost "reads ahead" -
    retracted). Step 10, hidden frames: kept's object region centres at input frame ~3 at block 3 (flat across
    generated frames; share in input frames 0-2: 0.73, background region 0.69), lost's at ~11, moving forward with the
    generated frame (0.37 / 0.42). Already at step 0 (3.8 vs 7.5, mean over generated frames). The start-anchoring is an
    early-block feature in both cases (blocks 0-8), strongest for kept's object region (block 3 0.78 vs 0.23, block 6 0.83
    vs 0.19; even spread 0.14). Hidden frame 18, step 10, own spot x share in input frames 0-2 vs 8-12: kept blocks 1-8 peak
    at the start (blocks 3, 4, 6: ~7.6x vs 1.5-3.7x; block 0 none), lost none (1.0-2.3x). Block 3: own spot 9.2x its share in input frame 0, ~2x by frame 8 (kept);
    lost about 2x throughout, 4.3x at frame 17. Fits "early blocks decide whether the layout stays put" (kept holds still,
    lost turns with the input), but: two cases with different input camera timing, and lost's drift starts at latent
    frames 1-4 while its input camera is still, which this does not explain. E3K: cutting blocks 15-25 moved the
    building's centre 2.5 px in the hidden frames (overlap with baseline 0.90; random 0.7 px) - position is set outside
    the middle blocks' object reading. Direct test (not run): cut each generated token's view of the input at its own
    screen position in input frames 0-2 at blocks 0-8 (position-defined, no mask), with a random control; prediction:
    kept's output turns with the input camera.
23. **Seen from the key side: where the input object's information goes (4 Nov; `scripts/e3m/key_view.py`,
    `analysis/key_view.json`).** Key = the input object (every input frame that shows it); for every query region of both
    videos, the share of its attention on that key (head-averaged region masses), as x an average token and as the
    region's share of all the key receives. Step 10: block 3 keeps 84% inside the input video (the object reads itself
    in other frames, ~20x an average token; kept's hidden object 0.9x). Block 18 sends more than half to the generated
    video (kept 56%, lost 50%) but kept puts 30% into the generated object regions (hidden object 3.7%, 7.8x) against
    lost's 10% (hidden object 0.6%, 0.3x). Same at step 30. Verified only by the readout matching the printed sums.
    Site item 4.1 draws it as an X1-style frame grid (every token painted with its region's value, so region
    resolution only; the run saved this direction per region, a per-token map would need a new run) at the 11 map
    steps. Strongest generated-video reader at block 18, step 10: kept 14.1x (object, frame 9), lost 5.4x (object,
    frame 0).
17. **Where each output actually draws its object (SAM2).** Verified (29 Oct; SAM2.1 small, CPU, prompted with the
    input mask at frame 0, which the output copies; one video frame per latent frame; masks in
    `~/e3m_results/output_masks/`, figure `figures/tracked_objects.png`, script `scripts/e3m/track_output_object.py`; masks
    checked by eye). Kept: the output holds the building near the requested position all clip (overlap 0.35-0.59,
    centre 2.4-4.3 tokens off, the offset already present at frame 0 because the output's frame 0 is the input view),
    while the input's building slides from x 30 to 51 and leaves. Lost: the output draws the tower sharply through
    frame 14 but slides it right from frame 1 (x 25 -> 48), overlap with the requested position 0.86, 0.43, 0.13, 0 from
    frame 6; it meets the input's tower position around frames 11-14 and leaves the frame: 49, 30, 20, 14, 12, 0 tokens in
    hidden frames 15-20.
18. **Both requested cameras hold nearly still; only the kept output does.** Verified (29 Oct; rotation from the
    input camera's first pose, `target_c2w.npy` / `input_c2w.npy`). Kept: requested 7.1 -> 3.2 deg, input pans to 62
    deg; output holds still. Lost: requested 1.1-4.1 deg, input still until video frame ~24 then pans to 55 deg; the
    output starts turning at video frame 4, when both cameras are still (input 0.4 deg, requested 1.4 deg), drifting
    steadily toward where the input camera ends up. **So this lost case is mainly a camera-following failure, not a
    memory failure:** its output stops looking where the requested camera looks after the first frames, and in the
    hidden frames its view holds no tower. The "role flip" (finding 5) is explained: the drawn tower had moved into
    the background region. The kept-vs-lost contrast is therefore not the memory contrast we wanted; the kept
    findings stand (measured at about the right place, diluted by the ~0.5 overlap).
    Open: why it drifts - its requested camera is nearly identical to the input's start, which the model may handle
    poorly, or our camera convention (H1) may be at fault for it. Test: generate it once with the other convention.
16. **Measurement validity: the object region must be where the output draws the object.** Visual (29 Oct;
    `~/e3m_results/figures/kept_object_frames.png`). Every object region so far is the requested view's mask. The
    kept output draws its object (the white building) inside that outline in every frame (0-20), so the kept
    measurements are at the right place (pixel correlation inside the region is low, 0.02-0.24, from rendering
    differences, not position). The lost output matches only in frames 0-2 (finding 15), so the lost numbers from
    frame 3 on describe rock and railing, not the tower. The saved data cannot fix this on the query side (queries
    were saved as averages over the requested-view regions); key-side measures can use any mask.
    Plan (not started, needs Jiwon's go: model download and GPU): (1) mask the object in each output with SAM2,
    seeded by the input mask at frame 0 (the output's frame 0 copies the input's), which is also what PersistBench's
    scoring tracks; (2) a logging option to take generated-side regions from a mask file (logging only observes,
    rule 12), then rerun both clips with seed 0 and lighter logging (~45-60 min each on the L4), checking the video
    matches the saved one; (3) recompute share on the input object, tracking and the side-by-side table under both
    region definitions.
15. **The lost output does not draw the tower where the requested view has it after latent frame ~2.** Visual, with
    a rough number (29 Oct; figure `~/e3m_results/figures/lost_tower_frames.png`). Only latent frames 0-2 show the
    tower inside its requested position. From about frame 4 the output's view has swung: the tower appears shifted
    right (corrected: first written as left) (frames 4-8 - where the background region picks the tower up, finding 13), and by frames 10-14 the region
    holds rock and the input's railing and people, the tower only a smear at the top. Inside the requested tower
    region (blurred greyscale correlation): generated vs requested view 0.46 at frame 0, 0.07-0.26 at frames 1-8,
    about 0 from frame 10; generated vs input 1.00 at frame 0 (frame 0 copies the input), up to 0.45 at frame 12.
    Consequence: the "tower region" drop in attention over frames 3-14 (findings 13-14) is largely the region no
    longer holding a tower. Leaning reading: the lost case's camera drifts off the requested path around latent
    frames 2-4, the tower is drawn elsewhere for a while, then dissolves - not forgetting an object that stayed
    put. Not settled until the tower is masked in the output itself (SAM2) and those tokens' attention is read.
14. **Reference table: visible vs hidden, both cases, one set of measures** (29 Oct; block 18, step 10, the
    object's region, averaged over the frames of each column; `~/e3m_results/analysis/side_by_side.json`).
    A = share of all the region's attention (both videos = 100%) on the input's object; B = focus within an input
    frame on the object, x the object's size. Earlier figures quoted A for single frames (35%, 42%, 58%) and B for
    frame groups (11x, 8.5x); keep the two apart.

    | | Kept, input shows object (0-13) | Kept, hidden (16-20) | Lost, tower visible 0-2 | Lost, tower visible 3-14 | Lost, hidden (15-20) |
    |---|---|---|---|---|---|
    | A: on the input's object | 38% | 24% | 50% | 7% | 2% |
    | ... same moment / +-2 frames / further | 6 / 14 / 18 | 0 / 0 / 24 | 7 / 13 / 30 | 0.4 / 1.5 / 5 | 0 / 0 / 2 |
    | rest of the input | 31% | 31% | 21% | 53% | 46% |
    | its own generated video | 31% | 45% | 29% | 40% | 52% |
    | B: focus within a frame | 10x | 8.5x | 5x | 0.9x | 0.6x |
    | chance for A | 2.2% | 2.2% | 5.6% | 5.6% | 5.6% |

    Kept frames 14-15 (object just gone from the input, not yet officially hidden): 32%, 9.8x.
8. **Not discriminating:** group-level attention rollout through 30 blocks (29 Oct, against token shares,
   `scripts/e3m/flow.py`: input object 0.52-0.68x kept vs 0.52-0.60x lost over steps; generated visible object
   1.83-1.90x vs 1.65-1.79x); clean-estimate settling curves;
   per-region state similarity before centring on the object direction. Object-direction alignment of block 18's
   attention write: kept 0.81-0.89 vs lost 0.14-0.44 at steps 0-20, equal by step 40. Verified.

## Model facts that matter for reading the attention (from `extern/ReCamMaster`, checked 29 Oct)

- RoPE splits head dim 128 into 44 temporal, 42 height, 42 width dims (`precompute_freqs_cis_3d`). Temporal
  positions run over the concatenated sequence: generated frames 0-20, input frames 21-41
  (`wan_video_recammaster.py` builds `freqs` with `f` = 42). Generated frame i and input frame j are 21 + j - i
  apart: the same frame index is always 21 apart, and earlier input frames are nearer to later generated frames.
- The camera embedding is one vector per frame, identical at every spatial position, and identical for generated
  frame j and input frame j (`cam_emb.repeat(1, 2, 1)` in the block): the input tokens carry the *target*
  camera, never their own. It can bias which frame is read, not where within it.
- Our "attention write" is `gate_msa * projector(self_attn(...))`, the quantity the ablations remove.

## Corrections log

- 16 Nov (from Hans's work: `prereg/E0C.md` amendment 2026-11-15, branch `hans-model-experiments`,
  `notebooks/hans_e1/PREREG.md` checks A-C and the camera-units run): finding 18 ("both requested cameras hold nearly
  still") measured **rotation only**. The lost case's requested camera *translates* 23.25 units over the 21 latent
  poses (3.8 left and 5.2 forward by latent 5) where ReCamMaster's presets move 1-2 m; the output tower grows 2.3x
  while it keeps its size in the requested view, i.e. the model moves its camera much further than the requested view
  does. With translations scaled by 0.1794 the early drift goes (the tower holds through latent 5-8 and grows 1.2x),
  though from latent 8 it slides with the input's turn. So at x1.0 the lost case's drift is mostly a translation-scale
  effect, not a memory failure. Findings 17-36 stand as measurements of x1.0 clips; the readings that call the drift
  "the model's own placement" (29, 32-33, 35-36) are readings of how the model applies an oversized camera move.
  Across 1,903 archive cases ReCamMaster's hidden-object permanence falls with camera path length (Spearman -0.45),
  GEN3C's does not (Hans, exploratory).

- 28 Oct: "the lost case is misplaced in time" retracted after the time-matched P (0.59) - its avoidance of the
  object is not explained by reading nearer frames. Finding 2 later showed it does not reach back either: both hold.
- 28 Oct: amendment 3 said R >= 2 in 28 of 30 blocks at the kept step 0; it is 29 (amendment 4).
- 28 Oct: localization medians first quoted over all blocks; corrected to blocks 2-27. Object size ratio is
  2.5-2.75x, not 2.3x.
- 29 Oct: "fixed from step 0" holds for most blocks but not blocks 18 and 22-25 (finding 4).
- 29 Oct: "lost reads the same frames as background" - it is slightly earlier than its background (+0.03), still
  at or below an even spread.
- 29 Oct: "reaches back in time" - the raw early-frame share is inflated by RoPE's frame numbering; only the
  object-vs-background contrast is clean (finding 2).
- 29 Oct: "at step 0 the queries carry only position and camera, so retrieval is not appearance matching" -
  wrong for deep blocks, which already hold input content copied by earlier blocks (finding 3).
- 29 Oct: "tracking strengthens over steps" - true up to steps 20-30; it fades over the last 15 steps (finding 12).
- 29 Oct: "the lost case never locks on" - it does, at generated frames 0-2, and lets go by frame 6 (finding 13).
- 29 Oct: "the lost output draws the tower shifted left" - it slides right (finding 17).
- 29 Oct: "the lost case lets go of the tower" / "looks back but not at the tower" - its output's camera drifts and
  the tower leaves its view; the lost attention numbers from frame 3 on describe regions with no tower (findings
  17-18). Kept-case findings unaffected.
- 29 Oct: the results page's line charts dropped values at or below 0 (written for log axes), so the negative
  correlations of blocks 18 and 24 in the stability chart were not drawn. Fixed with the switch to linear axes.
- 29 Oct: "blocks 3, 8 and 28 read the query's own spot" - it is all of blocks 0-9 (and 20, 27, 28) at step 10 (finding 1).
- 29 Oct: the results page's map viewer and its block-18 strips showed attention as x keys of one video (the saved
  units), so every "x uniform" there was half the true multiple of an even share over both videos' 65,520 keys, and
  cells between 1x and 2x were blank. Fixed (`build_explorer.py`, the page's strip decoding). The measures in these
  notes are ratios or shares against token counts, which the units do not affect.
- 29 Oct: "visible frames land squarely on the object at their own moment" - the 11x is focus within a frame; across
  frames the object attention is spread, tilted toward the region's own moment (finding 9).

## Caveats

- Two cases; the lost object is 2.5-2.75x larger in tokens; the kept and lost scenes and camera paths differ.
  Differences present at step 0 and in visible frames belong to the case, not only to a failure during denoising.
- Attention is not causation. Region averages treat a region's tokens as exchangeable.
- The reference mask marks where the object should be in the target view; in the lost case the output does not
  follow that view well (finding 6), so "object queries" there are tokens where the object should be, not where
  the model put it.
- Unconditional (CFG) pass not logged.

## Next steps (proposed, not started)

- **Causal test:** in the kept case, cut attention from hidden-frame generated tokens to input-object tokens
  (defined from the input view only, rule 12) at blocks 15-25, then at block 18 alone, all steps and steps 0-10
  only. Prediction: the object disappears or smears.
- **Find a genuine memory failure:** generate a few failure candidates without logging, then screen each with the
  camera check (finding 18) and SAM2 tracking (finding 17); keep a case whose output follows the requested camera
  but still loses or changes the object. Then log it like E3M.
- **Lost case, camera convention:** generate it once with poses relative to the target's own first pose, to see
  whether the drift is ours.
- **Re-log with output-based regions** (finding 16 plan): now lower priority for the lost case (no tower in its
  hidden frames); optional refinement for the kept case.
- **Single-token maps** (existing `attention_maps` hook) for the lost case's hidden frames, on the blocks that
  matter, to see which background tokens read the tower (finding 5).
- **Camera following:** score how closely each output follows the reference camera (both cases, and the other
  E0 clips), since a lost case can be a camera-following failure as well as a memory failure.
- **More pairs**, ideally matched for object size and camera path.
- Move the second-pass measures (tracking ratio, early-frame share, own-spot enrichment) into `vmem/analysis/e3m.py`
  with tests, so the numbers above come from the tested module.

## TODO (Jiwon, 5 Nov): the placement mechanism

> 16 Nov: partly answered by Hans's camera-units run (see the Corrections log): at x1.0 the placement follows an
> oversized camera translation. E3D (block-group removal) and E3G (oracle at the retrieval blocks) are prepared to
> locate where that placement is made and whether it can be overridden.

- The model decides where the output's object lands very early: in kept the readers of the input object are at the
  requested spot by block 3 (weakly by block 2), and the camera-dependent relocation appears at blocks 6-9. We do not yet
  know *how* blocks 0-5 compute that placement from the camera trajectory input (one vector per frame, the same for
  generated frame j and input frame j; input tokens never carry their own camera). Needed: a mechanism-level account
  of blocks 1-5 - what the camera embedding does to q/k at those blocks, and whether placement is read off the
  conditioning (camera + position) or off the input pixels' motion.
- Open whether the failures are one problem or two interrelated ones: (a) a weak first read of the input object at
  block 1 (idea 1 / E3B targets this) and (b) a wrong camera-dependent relocation at blocks 6-9 (seen in all three
  failures). E3B's two conditions (block 1; blocks 2-3) probe (a) and whether strengthening the early read fixes (b).
- Candidate probes (cheap, step 0 only): camera-embedding swap kept <-> lost; zero camera at blocks 1-5; read where the
  block 6-9 readers land.

## Other analyses from the literature (search of 29 Oct)

From a literature search. Only the two items marked *checked* were read by us (abstracts, and section 4.3 of
MVTrack4Gen); the rest are as reported, from abstracts or partial text, and costs are estimates. "1 gen" = one
ReCamMaster generation (50 steps x 2 CFG passes).

1. **Score correspondence like the ReCamMaster analysis did.** MVTrack4Gen (Lee et al., arXiv 2606.26087, 2026;
   *checked*: analyses ReCamMaster, peak around layer 18) and DiffTrack (Nam et al., NeurIPS 2025, arXiv 2506.17220;
   *checked*: matching strengthens over denoising) score PCK with cycle consistency against pseudo ground-truth
   tracks, plus attention and confidence scores. Runs on saved maps, no GPU. Score visible and hidden frames in both
   cases: if the lost case also fails on visible frames, the failure is correspondence, not memory.
2. **Separate RoPE, camera and content.** Barbero et al., "Round and Round We Go!" (ICLR 2025, arXiv 2410.06205):
   high RoPE frequencies form positional heads, low ones carry content. Split the hidden-object -> input-object
   logit into temporal / height / width bands and a no-RoPE term (one new run, aggregate inside the hook). Step-0
   counterfactuals: zero the camera encoder, inpaint the object out of the input, shift the input spatially (a few
   single forward passes each).
3. **Careful knockout.** Windowed attention knockout (Geva et al., EMNLP 2023, arXiv 2304.14767). Zeroing after the
   softmax without renormalising (DiffTrack's choice) and masking before it are different interventions: run both.
   Esmati et al. (arXiv 2606.05328, 2026, Wan-1.3B) report probes peaking at block 22 but the output most sensitive
   to blocks 0-8: sweep windows over all 30 blocks with a position-matched random-key control (~40 gens per case).
4. **Activation patching within one case.** Causal tracing (Meng et al., NeurIPS 2022, arXiv 2202.05262); prefer
   realistic corruptions and sliding windows (Zhang & Nanda, ICLR 2024, arXiv 2309.16042). Our two cases are
   different scenes, so pair within a case: seeds that keep vs lose the object (try ~8 seeds), or the input with the
   object inpainted out. Patch attention outputs at hidden-object tokens by block window and step range (~18 gens).
5. **When is the object decided?** Critical windows (Li & Chen, ICML 2024, arXiv 2403.01633): re-noise at step k
   and resample. First decode the saved Tweedie estimates and run SAM2 per step (VAE only); then k in
   {0, 5, 10, 20, 30} x 4 draws (~14 gens per case).
6. **Input-frame knockout with random controls.** Dua, "How and What Does a World Model Remember?" (NeurIPS 2026
   workshop, openreview w9BYZ4xLus): random memory slots recover most of the benefit. Block the input frames that
   show the object vs the same number of random frames; separately, mismatched target cameras.
7. **From two cases to a predictor.** PersistBench (arXiv 2609.20819) has no mechanistic analysis; ReCamMaster's
   invisible-segment permanence is 70.1% static / 45.0% dynamic. Log only region masses at blocks 15-25 on ~40
   cases and test whether hidden-object -> input-object mass predicts permanence, controlling for camera rotation and
   time out of view. Echo-Memory (arXiv 2606.09803) reports replay fidelity does not predict remembering.
8. **Residual vs attention flow.** Kobayashi et al. (EMNLP 2021, arXiv 2109.07152): attention mixing is small next
   to the residual. On saved data: ratio of attention write to residual for the hidden region, by block.
9. **Per-block lens readout** (Diffusion Lens, Toker et al., ACL 2024; arXiv 2504.13763): apply the output head to
   intermediate residuals. Needs full-token states (~200 MB per block-step); may be meaningless for a DiT.
10. **Head ranking** (HALO, arXiv 2607.11081; Wen et al., arXiv 2504.10317 on attention sinks in Wan2.1-1.3B):
    rank the 360 heads from the saved per-head maps, then ablate top-k vs random-k (2-6 gens).

Closest to what we already have: 1 (correspondence scoring, CPU), 8 (CPU), 10 (ranking on CPU), and 2's band split
needs one run. Most directly decisive: 3 and 4.
24. **Early blocks: "own position + input frame 0" is positional, not the output locating its object in the input
    (4 Nov; checked from the E3M maps, hidden frame 18's object region, blocks 1/3/4/6/7, steps 0-49).** Jiwon's
    hypothesis: at blocks 3-7 (and 1) the hidden-frame object reads the same screen position in the input and input
    frame 0 because the model locates the object it is currently drawing in the input, to track it. Against it: (a) the
    reading is fully present at step 0, when the generated frame is pure noise (kept, block 3: 52% of its input
    attention in frame 0, same at step 10/30), so the query carries no object content to match; (b) the background
    region of the same frame reads input frame 0 just as much (block 3: 52-59% vs the object region's 52-57% at every
    step) - it is a property of the block and the frame (input frame 0 is the nearest position to every generated frame;
    the output's frame 0 is the input view), not of the object; (c) at blocks 1-7 the object region reads the input
    object below an even share per token (0.3-0.8x) and does not follow it as it moves - the following is blocks 15-25
    (block 18: 5.7x at step 10, finding 11). What is object-related at early blocks: within input frame 0 (one
    temporal distance), the object region's own-position reading prefers input-object keys over non-object keys by
    ~1.3-1.5x (block 3: 15.7x vs 11.0x at step 0), already at step 0 and growing to ~1.5-2x by step 30 - the KEY's
    content (the input object is salient at those positions), not the query's current output. Lost: input frame 0 share
    at those blocks 11-18% (block 3), no start anchoring, same as finding 22. Caveat for P (amendment 3): for both
    cases the input frames that show the object are the nearest positions to the hidden frames (input frame 0 = position
    21), so at early blocks P > 1 is confounded with nearness; the frame-by-frame following in blocks 15-25 (finding
    11) is the evidence that does not share this confound. E3R's hop maps will show where the early-block reading goes
    next, but a content-matching test needs a different manipulation (e.g. shift the input's object), not more maps.
    **Addendum (4 Nov): which early blocks, quantitatively.** Jiwon's refined hypothesis: the early blocks do not track
    the object; they are where the model "decides" tracking is needed, which then drives blocks 15-25. Ranking the
    blocks by the kept-minus-lost gap in start anchoring (share of the own-position reading in input frames 0-2, hidden
    frames' object region, `analysis/early_blocks.json`): step 10 - block 6 +0.65, block 3 +0.55, block 11 +0.53,
    block 7 +0.48, block 10 +0.47, blocks 12-14 +0.42-0.44; blocks 0-2 +0.07-0.12, block 4 +0.25, block 5 +0.24. Same
    order at steps 0 and 30. The background control splits them: at blocks 3-5 kept's background anchors too (0.65 /
    0.47 / 0.57 vs object 0.78 / 0.56 / 0.64) - whole-frame, layout-level; from block 6 on the anchoring is
    object-specific (block 6: object 0.83 vs background 0.46; blocks 10-14: 0.48-0.69 vs 0.19-0.25) and runs straight
    into the tracking blocks 15-25. Lost: neither region anchors anywhere (0.07-0.39). The visible frames' object
    region shows the same gap (blocks 6, 10-14: +0.40-0.46), so it is a property of the object's whole track, not of the
    hidden frames. Blocks 1 and 4, named by eye, are weak. All of this is correlational: a "decision" is a causal claim,
    and the maps cannot show that removing the early reading removes the tracking. Test (not run): position-defined
    cut of each generated token's view of input frames 0-2 at its own screen position, at blocks 3-5 and at 6-14
    separately, with E3M-style logging, random control; prediction: block-18 R/P and the frame-by-frame following
    collapse and the kept output turns with the input camera.

    **Table: start anchoring by block (step 10; `scripts/e3m/early_blocks.py`, `analysis/early_blocks.json`).**
    *Definition.* For a region g of generated frame f (object or background, from the requested view's mask), take
    its saved head-averaged map over the input video, a[t, h, w] (t = input frame; attention of g's sampled queries,
    up to 256, averaged, as x an even share). Its *own spot* is the set of (h, w) the region occupies in frame f; in
    each input frame t, own(t) = that spot minus the input object's tokens in t. Per-token reading of the own spot:
    w(t) = mean over own(t) of a[t, h, w] (per token, so the spot's changing size does not weigh in; the input
    object is excluded, so this is the position, not the object). **Start share = (w(0) + w(1) + w(2)) /
    sum_t w(t)**; an even spread over the 21 input frames would give 3/21 = 0.14. Reported: the mean of the start
    share over the hidden frames' object regions (kept frames 16-20, lost 15-20) and, as the frame-level control,
    over the background regions of the same frames; gap = kept - lost. Input frame 0 is the nearest position to every
    generated frame (positions 21-41), so some start preference is positional; the lost case shows it is not automatic.

    | block | kept object | lost object | gap | kept background | lost background | reading |
    |---|---|---|---|---|---|---|
    | 0 | 0.39 | 0.31 | +0.07 | 0.37 | 0.31 | none |
    | 1 | 0.50 | 0.38 | +0.12 | 0.40 | 0.34 | weak |
    | 2 | 0.43 | 0.31 | +0.12 | 0.37 | 0.39 | none |
    | **3** | **0.78** | 0.23 | **+0.55** | **0.65** | 0.33 | strong; background anchors too: whole-frame (layout) |
    | 4 | 0.56 | 0.31 | +0.25 | 0.47 | 0.43 | moderate, frame-level |
    | 5 | 0.64 | 0.39 | +0.24 | 0.57 | 0.40 | moderate, frame-level |
    | **6** | **0.83** | 0.19 | **+0.65** | 0.46 | 0.22 | strongest; object-specific |
    | **7** | 0.70 | 0.23 | +0.48 | 0.49 | 0.25 | object-specific |
    | 8 | 0.57 | 0.22 | +0.35 | 0.45 | 0.28 | dip |
    | 9 | 0.44 | 0.12 | +0.32 | 0.25 | 0.17 | dip |
    | **10** | 0.60 | 0.12 | +0.47 | 0.23 | 0.14 | object-specific |
    | **11** | 0.69 | 0.15 | +0.53 | 0.25 | 0.13 | object-specific |
    | **12** | 0.58 | 0.16 | +0.42 | 0.24 | 0.18 | object-specific |
    | **13** | 0.48 | 0.07 | +0.42 | 0.19 | 0.09 | object-specific |
    | **14** | 0.58 | 0.15 | +0.44 | 0.24 | 0.14 | object-specific, into blocks 15-25 |

    Step 0 and step 30 give the same ordering (block 6 +0.63 / +0.39, block 3 +0.47 / +0.46, blocks 10-14 +0.50 to
    +0.61 / +0.31 to +0.41). Visible frames' object region, step 10, gap: blocks 6, 10-14 +0.40 to +0.46, block 3
    +0.30, blocks 0-2 <= +0.16 - the same blocks, so a property of the object's whole track.

    **Same time vs the start (4 Nov).** Does any early block read the own spot both at the same-time input frame f
    and at the start, as a "has it moved?" comparison would need? Same calculation, share of the own-spot reading in
    input frame f alone (even share 0.05) next to the start share, hidden frames' object region, step 10:

    | block | kept start | kept same-time | lost start | lost same-time |
    |---|---|---|---|---|
    | 1 | 0.50 | 0.09 | 0.38 | 0.14 |
    | 3 | 0.78 | 0.03 | 0.23 | 0.14 |
    | 4 | 0.56 | 0.09 | 0.31 | 0.10 |
    | 6 | 0.83 | 0.02 | 0.19 | 0.20 |
    | 7 | 0.70 | 0.02 | 0.23 | 0.06 |
    | 10 | 0.60 | 0.01 | 0.12 | 0.11 |
    | 11 | 0.69 | 0.00 | 0.15 | 0.09 |
    | 18 | 0.45 | 0.00 | 0.01 | 0.04 |

    No block in kept reads the same-time frame at its own spot (<= 0.09 everywhere, mostly ~0.01, below the even
    share); kept reads the start only. Lost reads the present at blocks 1, 3, 4, 6, 10, 11 (0.09-0.20, 2-4x even) and
    the start weakly. So the two cases differ in *which* time the own spot is read from, not in one of them reading
    both: no attention-level "now vs start" comparison is visible in either case. Consistent with finding 22 (kept
    anchored to the start, lost moving with the generated frame) and with lost being a camera-following failure. If a
    "does the object need following" decision exists, the maps do not show it as a within-block comparison; it may be
    carried by the camera embedding (the same per frame for both videos) rather than by attention, or be a
    consequence of the layout anchoring rather than its cause. Only an intervention (finding 24's proposed cut) can
    separate these.

    **Verification of the two results (5 Nov).** (i) Steps: kept's start anchoring holds at every saved step
    (block 6: 0.77 / 0.83 / 0.64 / 0.59 at steps 0 / 10 / 30 / 49; block 3: 0.71-0.78, 0.61 at 49) and its same-time
    reading never exceeds 0.09; lost's start share stays 0.08-0.44 (block 6 rises to 0.44 only at step 49) with
    same-time up to 0.27 (block 6, step 0). (ii) The within-case prediction of a "decision gates the tracking"
    mechanism - frames with a stronger early signal should track more - fails in kept: block-6 start share is flat
    across the 21 generated frames (0.79-0.93, frame 0: 0.93) while the block-18 share on the input object varies
    0.36-0.61; r = +0.07 (block 3: r = -0.53). In lost both decay from frame 0 together (r = +0.95 / +0.80) but
    share the same driver (distance from frame 0 as the tower drifts), so it is not evidence. The early signal is a
    case-level state, the same in every frame, not a per-location gate. (iii) Confound checked: lost's input object
    is nearly still through input frames 0-7 (centroid drift < 2 tokens) and then moves; kept's moves from frame 3.
    So in lost the start and same-time content at the own spot are nearly identical, yet lost reads the present and
    kept the start: the preference is positional/temporal, not content. Conclusion: the maps approach is exhausted
    for the hypothesis; it co-occurs at case level and is not a per-token gate. Deciding "cause of the tracking"
    versus "co-occurring consequence of the layout anchoring" needs the cut (E3Q, below).

    **Does lost look at input frame 0 at all, and where (5 Nov; hidden frame 18's object region, step 10)?** Yes, at
    blocks 1 and 4: 39% / 31% of its input attention goes to frame 0 (kept 37% / 40%), and it is localised at its own
    spot (block 1: 83% on the own spot; block 4: 34% own + 21% within 3 tokens). What lost lacks is the frame-0 reading
    at blocks 3, 6, 7 (18% / 16% / 11% vs kept 57% / 36% / 28%) and 10-14, and at those blocks what it does read in
    frame 0 is diffuse (top-20 tokens hold 8-9% vs kept's 22-32%; centroid 5-7 tokens left of the own spot). Where
    lost's attention goes instead at blocks 3-6: the same-time input frame, and there it IS localised at its own spot
    (own-spot share 59% / 52% / 49% at blocks 3 / 4 / 6; the input shows no object in frame 18, so this is the input's
    present background at that position) - not another object. So lost = "same time, same place"; kept = "start,
    same place". The proposed E3Q cut (own-spot keys in input frames 0-2 removed at blocks 3-5 or 6-14) removes
    kept's start reading at those blocks and lets the softmax redistribute, which is close to lost's pattern at 3,
    6-14 but not identical: lost keeps its frame-0 reading at blocks 1 and 4. Lost is therefore the reference for the
    output under "no anchoring at 3, 6-14", with that caveat.
25. **The input video reading itself at the early blocks (5 Nov; region level, from E3M masses, step 10, heads
    averaged; reader = input object / background of frame t, mean over t = 3..last visible; values x the key set's
    token share).** Blocks 1-5 are frame-local grouping: the input object reads itself within its own frame at
    hundreds of x (kept 376 / 590 / 512 / 410 / 273x at blocks 1-5; lost 84 / 140 / 115 / 94 / 77x, 3-4x weaker
    throughout blocks 1-14), the background reads its own frame's background (both cases 14-22x), and attention to
    the generated video falls from 50-60% at blocks 0-1 to 14-20% at blocks 3-5. The input object also anchors to its
    own start (input frames 0-2) at blocks 3, 6, 10 - in BOTH cases (kept 7.2 / 14.4 / 21.6x; lost 6.2 / 10.0 /
    11.3x), kept 1.5-2x stronger; the input background does not (<= 1.8x). So on the input side the start anchoring
    is a shared feature of the object, and the kept/lost gap is much smaller than on the generated side (finding 24),
    where lost anchors nothing. Lost's weaker within-frame object self-attention could be a size effect (its object
    is ~2.3x larger per frame) - not separable at region level. Per-token input-to-input is not in E3M (maps were
    saved for generated-side queries only); E3R's key maps give it per token for the input-object direction (every
    input token's attention on the input object, by input frame).
26. **What the attention writes (5 Nov; E3M states: group means of each block's attention write, gate x projector
    (attention), and of the residual, 1536-d; each video centred on its own mean, otherwise a generated-vs-input axis
    dominates every cosine).** (a) Early blocks write the same thing into the hidden frames' object region as into
    their background (cos 0.5-0.95, norm ratio ~1.0) in both cases - the early attention output is frame-global at
    region level - with one exception: kept's block 6 at steps 10 / 30 (cos 0.25 / 0.01, norm 1.07 / 1.24; lost 0.67 /
    0.82, 0.98), matching its object-specific anchoring (finding 24). (b) Kept's block 18 (and 17) writes into the
    hidden object a vector distinct from the background's (cos +0.14 / -0.26 / +0.05 at steps 0 / 10 / 30; block 17
    at step 10: -0.02) and ~50% larger (norm ratio 1.59 / 1.47 / 1.18); lost's block 18 writes the same as into the
    background (0.51 / 0.40 / 0.36, norm ~1.0). This is the state-level counterpart of the block-18 retrieval.
    (c) That write is NOT along the input's object direction (input object mean minus input background mean): cos
    0.0-0.1 at every block in both cases, for the hidden object, the visible generated object and the background
    alike. So at region-mean level the retrieval does not copy the object's state vector; what it carries is not
    resolvable from 126 group means (projector space, means over ~70 tokens). (d) The hidden object's residual does
    become object-like relative to its background through blocks 14-19 (cos with the object direction: kept 0.23 ->
    0.52 -> 0.40 at blocks 16 / 17 / 18, step 10; lost 0.32 / 0.35 / 0.32; step 30 kept 0.36-0.42 vs lost 0.22-0.27)
    - modestly more in kept. (e) Input side: cross-frame coherence of the input object's write is high at blocks 0-1
    (0.9), falls to 0.3-0.5 by blocks 5-7 (frame-specific writes), and spikes at block 18 in both cases (0.76 / 0.74):
    block 18 also writes one shared vector into the input object in every frame. Limits: group means only; two
    cases; to say what is carried needs per-token states (e.g. the hidden-frame object tokens' residuals, ~140 MB
    per clip) and a probe trained on the visible frames - not in E3M or E3R.
27. **E3R launched (5 Nov 04:59 UTC, commit 2da7d69, GCP L4; `configs/e3r_key_maps.yaml`, prereg amendment 6).**
    Clip 1 (kept) 47.1 min; video byte-identical to E3M's kept clip (md5). Pre-registered cross-check passed: the
    per-token key maps averaged over E3M's sampled tokens of each region reproduce E3M's head-averaged region masses
    (steps 0/10/30 x blocks 3/18/26, 112 regions each: max relative error 2e-4, correlation 1.000000); the hop-1 map
    after block 0 equals the block-0 key map; NaN layout of the hop maps as designed (24 of 35 columns at block 5).
    Files per clip: key_maps 0.95 GB, hop_maps 1.51 GB. Four clips expected done ~08:15 UTC (~$2.7).
    **Done (08:09 UTC, run exited 0; VM powered itself off after the rsync).** Four clips, 47.13 / 47.10 / 47.12 /
    47.17 min (kept, lost, Ll9U, YMZw): 3 h 11 min of sampling, ~3.3 h billed with boot and upload (~$2.8). Every
    video is byte-identical to its E3M (kept, lost) or E3S (Ll9U, YMZw) clip. Checks on all four: hop-1 after block
    0 equals the block-0 key map (max abs diff <= 0.004, float16); NaN layout as designed. Mass cross-check on the
    two E3M clips at steps 0/10/30/49 x blocks 3/18/26: max relative error 1.4e-4 (kept, 110 regions) and 1.3e-4
    (lost, 116 regions), correlation 1.000000 - E3R's per-token maps are the same numbers E3M saved per region.
    Ranges: key map (all input-object frames, 1 = even) mean 0.96-1.04, max 16-39; the 30-hop map's mean is
    0.35-0.39 at block 29 (so a 30-hop path keeps ~37% of the seed's mass under the 0.5 residual weighting).
    Outputs: ~/e3m_results/outputs/E3R/baseline/<uid>_s0/ (local) and gs://persistbench-e3m-outputs/vmem-e3m/.
    Checker: scratchpad check_e3r.py (not in the repo). Next: the per-token viewer (site item 4.1) and the hop maps.
28. **E3R analysed: the input object's information goes to the object the output draws - in both cases - and the
    lost case's hidden frames have nothing left to receive it (5 Nov; `scripts/e3m/e3r_flow.py`,
    `scripts/e3m/e3r_frames.py`; `analysis/e3r_flow.json`, `analysis/e3r_frames.json`; step 10 unless said, step 30
    agrees).** Per token now, instead of per region. Regions: the reference footprint (the case mask, where the
    requested view has the object), the *drawn* object (SAM2 track of the output, finding 17), the rest.
    (a) **Same blocks, a third of the amount.** Mean one-hop reading of the input object (x an average token) by the
    drawn object in visible frames, kept / lost: block 18 22.1 / 6.9, block 22 16.6 / 4.0, block 24 15.5 / 3.0,
    block 15 13.0 / 3.7, block 23 12.2 / 3.0, block 13 10.3 / 3.0, block 10 9.9 / 2.5; early blocks 3 and 6: 4.5 / 1.0
    and 4.1 / 1.5. The ranking of blocks is the same in both cases; lost reads 3-5x less per token. Share of all the
    input object receives that lands on the drawn object at block 18: kept 0.39, lost 0.28 (the input object itself
    takes 0.32 / 0.37, the input background 0.09 / 0.08; the reference-only region 0.035 / 0.030).
    (b) **It lands on the drawn object, not on the reference position.** Kept, hidden frames 16-20 at block 18: drawn
    object 14-18x, reference footprint 8-12x (they overlap; the reading's x-centre 29.1-29.9 sits on the drawn object,
    x 28.2-28.7, not the reference, x 26.2-26.8), rest of the frame 0.34-0.42x; top-1% tokens 100% in drawn-or-
    reference. Lost, frames 4-10 at block 18: the drawn (sliding) tower reads the input object 5.0-8.9x, the
    reference footprint 0.16-3.5x, and 88-100% of the frame's top-1% tokens are inside the drawn tower and 0% on the
    reference; the reading's x-centre follows the tower right (30.5 -> 39.2 as the drawn centre goes 30.9 -> 40.8).
    From frame 12 the drawn tower shrinks (196 -> 12 tokens, x 47-50) and the reading no longer follows it: it stays
    at x ~39 at 2-3x on the remnant (frames 12-15), then 0.6-1.1x (16-19); the reference position stays at
    0.1-0.5x throughout. In the hidden frames 15-20 nothing reads the input object above ~1x anywhere (top-1% tokens
    81-100% in the background; in `e3r_flow` the hidden-frame footprint is x0.96 of even at the best block, kept x10.2).
    (c) **Short paths in kept, only long ones in lost.** Hidden-frame object after block 29, mass arriving in exactly
    k hops (x the seed's share): kept drawn 3.6 / 3.8 / 3.2 / 2.5 / 2.0 for k = 1-5 (reference footprint 2.5 / 2.8 /
    2.5 / 2.1 / 1.8); lost drawn remnant 0.40 / 0.65 / 0.78 / 0.84 / 0.85, i.e. below even until k >= 5 and then the
    same ~0.8 every token gets - diffusion, not a route. Kept's two-hop mass splits as: via the input object itself
    2.02 (53%; the object reads its other frames 17-30x at every block, then is read), via generated rest 0.64, via the
    visible generated object 0.55, via the hidden generated object 0.43, via input rest 0.18. Lost: 0.17 / 0.31 /
    0.02 / 0.01 / 0.15 - the "object in earlier frames" route (finding 8's hop 2) is 0.02 because the earlier drawn
    tower is not where the hidden frames look.
    (d) **The 0.5-residual rollout saturates:** after ~12 blocks every region is at 0.6-0.7x in both cases and the
    per-block arrival into the hidden object is +0.01 at block 18 (kept), because by then the marker is already
    everywhere; the earliest arrivals (blocks 0, 3, 6; +0.16, +0.16, +0.09) are the self-reads inside the input
    spreading out. Use the exact-k profile, not the rollout, to read routes.
    (e) **Which input frame.** Kept's hidden object reads the first three input frames' object almost only at blocks
    1-8 (share 0.80-0.96, centre of mass at input frame 0.3-1.5) while the amount is small (0.2-1.3x), and the later
    frames at the retrieving blocks (block 18: start share 0.20, last-three-visible 0.13, centre frame 6.2; block 22:
    0.16 / 0.11 / 6.2). Lost: start share 0.43-0.64 at blocks 0-5, centre 3-5, then 0.16-0.35 with centre 6-8.
    (f) E3S candidates (Ll9U, YMZw; unscreened, no output track): at the reference footprint their hidden-frame
    profile is lost-like (1 hop 0.16, rising to 0.6-0.9 at 6-8 hops; best one-hop block x0.7-1.4 of even). Without
    knowing where their outputs draw the object this says nothing about memory; `track_output_object.py` on them first.
    Reading: in both cases the circuit (blocks 10-25, 18 strongest) sends the input object's information to wherever
    the model is currently drawing the object. Kept draws it at the right place through the hidden frames, so the
    hidden frames receive it directly (1-2 hops). Lost draws the tower in the wrong place from frame 1, the circuit
    follows the wrong drawing until it leaves the frame, and the hidden frames then have no object token to receive
    anything - the failure is upstream of the retrieval, in where the object is placed (finding 17/18's camera
    failure), not in the retrieval itself. Limits: two cases; the drawn region is a SAM2 track at one video frame per
    latent frame; per-token values are float16; the conditional pass only.
    **Addendum (5 Nov, E3S candidates tracked):** `track_output_object.py` now takes the four cases (clips read from
    E3R, byte-identical to E3S). Both candidates lose the *drawn* object before the hidden frames: Ll9U's track drifts
    off the requested position from frame 4 (IoU 0 from frame 7, centre 15-27 tokens off) and shrinks to 3 tokens at
    frame 16, 0 after; YMZw's is 0-25 tokens from frame 8 and 0 from frame 14 (its track is also jittery, 96 tokens at
    frame 12). So both are placement failures of the lost kind, not memory failures (the object is never drawn in the
    hidden frames), and the E3S screen found no genuine memory-failure case. Their per-token numbers (block 18, step
    10): the drawn object in visible frames reads the input object 8.4x (Ll9U) and 15.2x (YMZw) - the circuit works on
    the drawn object there too - and the reference footprint in the hidden frames 0.1x. Page: `scripts/e3m/build_e3r.py`
    + `e3r_template.html` -> `site/e3r/` (analysis/e3r_page.json), published as the "Where the Input Object Goes" artifact.
29. **The three failing cases: one symptom, two settings (5 Nov; `scripts/e3m/e3r_compare.py`, `analysis/e3r_compare.json`;
    cameras from `input_c2w` / `target_c2w`, rotation from the first pose per latent frame; tracks from finding 17/28).**
    Symptom shared by all three: the output draws the object away from the requested position from the first frames
    (IoU with the reference footprint < 0.2 from latent frame 4 / 1 / 2 for lost / Ll9U / YMZw; kept stays at 0.35-0.59
    throughout) and keeps moving it in one direction until it leaves the frame (< 30 tokens from frame 17 / 15 / 8),
    before or at the hidden frames. The retrieval circuit then has no object token to send the input object to.
    Settings differ. (a) **Lost** is the same camera task as kept (static scene; the input camera pans 55-62 deg while
    the requested camera holds, <= 5.6 deg): the input is still for the first 6 latent frames and the request is still,
    yet the output moves the tower right from frame 1 (x 25 -> 28 -> 31 -> 34 at frames 0/2/4/6, 3-9 tokens before
    anything moves in the input) and keeps going (x 48-50 by frames 14-19) - a hallucinated motion, in the direction
    the input object will later take when the input camera pans (it meets the input object's position at frames
    12-14, IoU 0.23). (b) **Ll9U and YMZw** are dynamic cases with large requested rotations (target camera 34 deg and
    88 deg from its first pose; input 43 deg and 18 deg) and a moving object (input object x 33 -> 50 and 22 -> 2; the
    requested view keeps it at x 20-27, or moves it 19 -> 34 -> 10 while it grows 81 -> 575 tokens). Their outputs move
    the object in the requested direction at first (Ll9U left, YMZw right) but far too much, and it exits (Ll9U x 33 ->
    1 by frame 12; YMZw x 22 -> 49 by frame 12, never enlarged). So: lost = drift under a static request; the E3S pair =
    overshoot under a large rotation with object motion. All three are placement failures; none is a retrieval failure.
    Attention (drawn object in the visible frames, step 10): the reading of the input object at block 18 is 22.1
    (kept) / 6.9 / 8.4 / 15.2 (lost / Ll9U / YMZw), so the amount does not predict failure (YMZw reads 70% of kept's).
    Which input frame is read does differ: kept's drawn object reads the first three input frames at the early blocks
    (share 0.90 at block 3, 0.78 at 6, falling to 0.28 at 18) and the same-time frame at about even (0.10-0.19 vs even
    0.07); the three failing cases read the same-time input frame 2-6x even (lost 0.22 at blocks 3-6, Ll9U 0.25-0.45,
    YMZw 0.22-0.35) and the start less (lost 0.48 -> 0.15; Ll9U 0.66 -> 0.42; YMZw 0.71 -> 0.34); lost alone also reads
    the last three input frames (0.11-0.13), where the input object sits at the right - where lost draws it. This
    matches finding 24 ("now, same place" in lost) and is now seen on the drawn object itself in all three failures.
    Not discriminating: whole-frame SSIM of the output against the input view and the reference view (0.13-0.53,
    both similar in every case) - too coarse to say which camera an output follows. Two static cases with the same
    camera task and opposite outcomes (kept, lost) is the clean pair; the dynamic pair adds large rotations and object
    motion at once, so their failure cannot be pinned on one factor without more cases.
30. **Failure scenarios at block 18 and at the early blocks, per case (5 Nov; `scripts/e3m/e3r_scenarios.py`,
    `analysis/e3r_scenarios.json`).** Jiwon's four scenarios for a failing case against kept: (1) signal at block 18
    but badly localised, (2) no signal at the right spot at block 18, (3) signal localised at the right spot but weak,
    (4) the same three at the early blocks of the tracking hypothesis (1, 3, 4, 6, 7). Scored per generated frame on
    the one-hop map (who reads the input object): peak (none if < 3x even), focus (share of the frame's mass in its
    top 5% of tokens; localised if >= 0.25), value and enrichment at the requested spot (the reference footprint)
    and at the drawn spot (the track), distance of the mass centre to each; RIGHT if >= 2x enrichment within 5
    tokens of the requested spot, RIGHT-WEAK if also < 1/3 of kept's value, DRAWN if at the drawn spot instead,
    ELSEWHERE if localised at neither. Steps 0, 10, 30 (10 quoted; 30 agrees).
    **Block 18, hidden frames.** Kept: RIGHT in 5/5 (peak 28x, focus 0.75, 10.7x at the requested spot, 10x
    enrichment, centre 4 tokens off because the drawing sits 3 tokens right of the request). Lost: scenario 1 -
    ELSEWHERE in 6/6: a localised signal exists (peak 7.4x, focus 0.30) but 12 tokens from the requested spot, which
    gets 0.39x (0.5x enrichment, below the frame mean); it sits at x ~45, the right edge where the tower exits.
    Ll9U: scenario 2 - NONE in 5/5 (peak 1.3x; 0.14x at the spot). YMZw: scenario 2 - NONE/ELSEWHERE (peak 1.6x,
    0.10x at the spot; at step 0 ELSEWHERE 6/6 with peak 7.4 at x ~45, the exit edge, fading by step 10).
    **Block 18, visible frames.** All three failures are localised at the DRAWN spot, not the requested one (lost
    DRAWN 8/15, 6.9x at drawn / 2.8x at requested; Ll9U DRAWN 5 + ELSEWHERE 6, 9.0x / 3.4x; YMZw DRAWN 8/13, 14.7x /
    3.3x); kept RIGHT 14/14 (22x). Strength relative to kept: lost 0.31, Ll9U 0.40, YMZw 0.66 - scenario 3 holds for
    lost and Ll9U only if "the spot" means where they draw. **Early blocks (1, 3, 4, 6, 7), hidden frames.** Kept has
    a small, localised signal at the requested spot at blocks 3, 6, 7 (1.2-1.8x at the spot, 3-5x enrichment, centre
    within 2-3 tokens; RIGHT in 4-5 of 5 frames) at step 0 as at step 10; block 1 and 4 weak. All three failures:
    scenario 2 (NONE: peaks 0.4-3.8x, enrichment at the spot 1-2x, diffuse). In the visible frames the failures'
    early readers follow the INPUT object's own position (block 3 reading centre: lost x 28-32 with the input object
    at 25-34; Ll9U 32 -> 44 with the input object 33 -> 50; YMZw 21 -> 13 with the input object 22 -> 4) while kept's
    stay at the requested spot (x 29-31 while the input object moves 30 -> 45) - finding 24's "now, same place",
    now in all three failures and already at step 0.
    **The decisive observation: the wrong placement is present at step 0.** At step 0 the generated video is noise;
    only the camera and position conditioning and what earlier blocks copied from the input can place anything. Yet
    block 18's strongest readers of the input object already sit where the object will finally be drawn (x-centre of
    the top-10% tokens, step 0 vs the final drawn centre): lost 25.5 / 30.3 / 36.7 / 41.7 / 44.3 at frames 0 / 2 / 4 /
    6 / 8 against the drawing's 25.1 / 28.1 / 30.9 / 33.5 / 36.9 (the reading leads; the drawing catches up by frame
    12) and 45 in the hidden frames; YMZw 22 -> 47 against 22 -> 49; Ll9U 32 -> 13 against 33 -> 5 (same direction,
    less far); kept 28-31 against 28-30, with the requested spot at 25-26 in every step. The block-3 readers at step 0
    are not there: they sit at the input object's input-frame position. So the placement is decided by the
    conditioning path before any denoising, upstream of the early-block anchoring and of the retrieval; the missing
    early-block signal in the failures is a consequence as much as a cause and cannot be separated by observation.
    Check still possible from E3M: decode the lost case's Tweedie x0 at steps 0-5 and track it - the tower should
    already sit right of the request. Causal test: E3Q (a position-defined cut) or a camera-embedding swap.
31. **The scenarios in both attention directions (5 Nov; `scripts/e3m/e3m_scenarios_q.py`, `analysis/e3m_scenarios_q.json`;
    kept and lost only - E3S saved no maps).** Direction A (finding 30, E3R key maps): query = every token, key = the
    input object; "who reads the input object, and where do the readers sit". Direction B (this finding, E3M maps):
    query = the object region at the requested position (the reference footprint, E3M's sampled tokens), keys = all
    tokens; "what does the requested spot read". Scored per generated frame on the query's attention over the input
    video: share on the input video; share on the input object and its enrichment over the tokens' share; focus
    (top-5% share of the input-half mass); mass-weighted distance to the input object's centre per input frame;
    own-spot enrichment (the query's own screen footprint across the input frames, minus the object); share by input
    frame. Classes ON-OBJECT (>= 3x enrichment, within 5 tokens), ON-OBJECT-WEAK (< 1/3 of kept), OWN-SPOT
    (localised at its own position), ELSEWHERE (localised, neither), NONE/DIFFUSE. Step 10 (0 and 30 agree).
    **Block 18, hidden frames, direction B.** Kept: ON-OBJECT - 0.55 of the query's attention goes to the input video,
    0.43 of it onto the input object (10.7x enrichment), focus 0.80, 4.4 tokens from the object's centre; per input
    frame the attention follows the input object across the frames (x 27 -> 44 while the object goes 30 -> 51, frames
    0-12), i.e. the requested spot tracks the object through the input. Lost: ELSEWHERE 6/6 - the same share goes to
    the input (0.48) and it is localised (focus 0.58), but only 0.05 lands on the input object (0.4x, below even), 14
    tokens from it: in input frames 8-12 it reads x 16-22 while the tower is at x 28-42 (the ground the tower has
    left, to its left), then drifts right late and slowly (x 27 -> 41 at frames 13-17, where the tower is at 45-51 or
    gone). A signal of normal strength, localised, following the wrong thing - scenario 1 in direction B as in A.
    **Block 18, visible frames, direction B.** Kept ON-OBJECT 16/16 (16.9x). Lost ON-OBJECT 4/15 (frames 0-3, where the
    drawing still overlaps the request), ELSEWHERE 11 (2.8x): the requested-spot queries in frames 4-14 are not where
    lost draws the tower, and they do not read the input object.
    **Early blocks (3, 4, 6, 7), hidden frames, direction B.** Kept: OWN-SPOT 5/5 at blocks 3, 4, 7 - localised at its
    own screen position in the input (own-spot enrichment 3.9-4.7x, focus 0.54-0.65), 57% of it in input frame 0
    at block 3 (start share 0.46-0.66), on the input object only 0.6-1.3x: the position anchoring of finding 24,
    present at step 0. Lost: ELSEWHERE 4-6/6 with OWN-SPOT 2/6 at block 3 - the own-spot reading exists but is
    weaker and less focused (2.1-3.0x, focus 0.29-0.44), spread over all input frames (frame 0 only 23% at block 3;
    frames 13-20 take 0.03-0.07 each; start 0.24-0.41; same-time up to 0.16 at block 6), at x ~24-26 = its own spot in
    every frame, i.e. "now, same place" over all times. On the input object 0.4-0.5x. So at the early blocks lost is
    not scenario 2 (the position reading is there) and not scenario 1 (it is at its own spot, as in kept); it is a
    weaker, time-smeared version of kept's anchoring - closest to scenario 3, with the time axis as the difference.
    **Joint reading of A and B.** At block 18 the two directions agree: in lost the requested spot is not read by anything
    reading the input object (A: 0.39x, readers sit at x ~45) and does not itself read the input object (B: 0.4x, reads
    x 16-22 then drifts); the attention strength into the input is normal (B: 0.48 vs 0.55) - the target is wrong, not
    the amount. At the early blocks the anchoring is weaker and smeared over time in lost (B) and nothing at the
    requested spot reads the input object in any failure (A; also true of kept's early blocks beyond 1.2-1.8x). Since
    direction A at step 0 already places block 18's readers where the object will be drawn (finding 30), the
    block-18 "wrong target" in B is the same placement seen from the other side, and the early-block smear is its
    companion, not shown to be its cause.
    **E3K cut re-verified (5 Nov, on Jiwon's question).** Queries = every generated token of the hidden latent frames
    (5 x 1560 = 7800, from the input-view visibility labels; meta `num_ablated_tokens` 7800 in all three cut runs); keys
    = the input object's tokens in every input frame that shows it, from the input mask (`knockout_keys`; the control
    draws the same count per frame away from the object); mechanism = `KeyDroppedKernel` on the real model's
    `block.self_attn.attn` (called after RoPE), which recomputes the kernel for the chosen queries with the dropped
    keys removed from k and v - an exact masked softmax, tested against brute force; window = all 50 steps, both CFG
    branches (meta); acted on the real model: baseline byte-identical to E3M, every cut output different, the change
    concentrated inside the object (finding 20). `pytest tests/test_ablation.py tests/test_hooks.py`: 56 passed.
    What the cut did not cover: the other retrieving blocks (10-14 in cut_b18 and cut_b15_25), the two-hop routes
    (the input object pooled into other input frames, the object drawn in visible generated frames), and the object
    already present in x_t from earlier steps - which is why "redraws but does not remove" is the expected result of
    a one-block cut, not evidence against block 18 reading the object.
32. **Where the camera gets applied: blocks ~6-10 move the readers from the input object's own position to the
    output position (5 Nov; E3R key maps, direction A, step 0 and 10).** Per block, over the generated frames where the
    drawn, input and requested positions differ by >= 3 tokens, the mean distance (tokens) from the x-centre of the
    frame's strongest readers of the input object (top 10%) to the drawn object / the input object in the same frame /
    the requested spot. Step 0, lost: blocks 0-5 sit at the INPUT object's position (3.3-5.8 from it, 7-10 from the
    drawn), blocks 6-7 jump to the drawn position (2.7 / 4.6), block 8 back to the input (4.6), blocks 9-26 at the
    drawn (2.2-6.2), blocks 27-28 at the input again (5.8 / 6.1); step 10 the same with blocks 10-26 within 0.9-1.7
    of the drawn. YMZw: input-side at blocks 0-5 (except 4), drawn from block 6-7 on (1.2-3.9 at blocks 10-26),
    blocks 5, 8, 27-28 input-side. Ll9U: input-side through block 9 at step 0, drawn from block 10 (7.7 at 18, 4.6
    at 26); at step 10 from block 6. Kept: from block 2 on at the drawn (= requested + 3) position, 9-11 tokens from
    the input object; blocks 0, 6, 8 mixed. So the position transform that the camera asks for is computed inside the
    joint attention, and it appears between blocks 5 and 10 - the early blocks of the tracking hypothesis are where
    the camera is applied to position; in the failures that transform is wrong (drift, overshoot), not absent. Blocks
    8 and 27-28 are same-position blocks in every case. Consequence for the tests: a camera-embedding swap or any
    conditioning change can be read at step 0 from one forward pass (key maps at blocks 0-29: where do the block
    6-10 readers sit?) - about a minute per probe instead of a 47-minute clip.
    **Addendum to (c) (5 Nov, on Jiwon's point): two valid hop counts.** Counting attention edges (what the run saved) is
    correct but treats each input-object token as its own source, so pooling between object tokens counts as hops; counting
    stations outside the input object treats the object as one source and is the count that answers "how does it reach the
    output". The "2 hops via the input object" split is not a second entrance under the second count: its
    second edge is the same hidden-token -> input-object read the one-hop count uses; the first edge is the object
    pooling across its own frames. So it is folded into the direct read (`e3r_hops.py`, `folded`), and k = 2 keeps the
    four routes whose last hop reads something other than the input object. Hidden drawn object, step 10: kept direct
    read 5.66 (3.64 + 2.02 pooled), two-hop routes 1.79 (visible drawn object 0.55, hidden object 0.43, output rest
    0.64, input rest 0.18), three hops 3.18; lost direct 0.65 (0.46 + 0.19), routes 0.51 (output rest 0.34, input rest
    0.15, drawn object 0.02), three hops 0.82. Reference footprint: kept 3.70 / 1.51 / 2.47; lost 0.48 / 0.44 / 0.72;
    Ll9U 0.22 / 0.30 / 0.55; YMZw 0.22 / 0.26 / 0.45. k >= 3 cannot be folded from the saved data (only the two-hop
    amount was split by first-hop region); a future run would split every k by the region of the last input-side hop.
    (Jiwon, 5 Nov: keep the page on the attention-edge count throughout for consistency; the folded numbers above are
    an analysis note only. A run with the hop counter reset on the input object is deferred.)
    **Finding 32 revised with IoU (5 Nov, on Jiwon's question whether IoU beats the centroid).** Data 2 now uses the
    IoU of the frame's top-N readers (N = the larger footprint) with the drawn footprint and with the input object's
    footprint, called "moved" / "input" with a 0.05 margin (`e3r_depth.py`, `build_ledger.py`). It agrees with the
    centroid call on 24-29 of 30 blocks per case; where it differs the reader set is split between the two footprints
    and IoU says tie where the centroid, landing between them, said moved. Revised transitions at step 0: lost tie at
    6-7, moved from 9; YMZw moved at 7 and from 10 (ties at 4, 6, 9); Ll9U ties 11-14, moved from 15; kept moved
    from block 1 (IoU with drawn 0.33-0.69 vs input 0.06-0.15). Absolute overlap at block 18: kept 0.62, lost 0.33,
    Ll9U 0.22, YMZw 0.38 with the drawn footprint; 0.13 / 0.13 / 0.07 / 0.01 with the input footprint. So "the
    camera-dependent placement is visible from blocks 6-10" becomes "it emerges between blocks 6 and 15, earlier in
    lost and YMZw (6-10) than in Ll9U (11-15), with split reader sets in between".
33. **The early blocks localise the object at the requested spot in lost as well; lost loses it at blocks 6-7 (5 Nov,
    on Jiwon's observation in the Data 1 viewer that kept "already has the localisation right by block 3").** IoU of the
    frame's top-N readers of the input object (N = the largest of the three footprints) with the REQUESTED footprint,
    per generated frame, step 0 (step 10 agrees). Kept, blocks 1-5: 0.13-0.47 in the visible frames, 0.24-0.33 in the
    hidden frames (16-20). Lost, blocks 1-5: 0.25-0.70 in the visible frames, 0.33-0.62 in the hidden frames - as good
    as kept or better (its requested spot coincides with the frame-0 object position, x 24-25). So by block 3 both
    cases have their strongest readers at the requested spot. The divergence is at blocks 6-7: lost's readers leave the
    requested spot (IoU 0.10-0.18 in frames 4-10, 0.12-0.29 in the hidden frames) for the position the clip will
    wrongly draw (IoU with the drawn footprint 0.24-0.34 at frames 4-10) and never return (block 18: 0.00 at the
    requested spot in every frame from 4 on; 0.5-0.8 at the drawn position in the visible frames); kept's readers
    stay (0.11-0.48 at blocks 6-7, 0.27-0.52 at block 18). Reading: the early-block localisation is the position-matched
    copy of the input's frame 0 (finding 24/31), which is the right answer under a still requested camera in both
    cases; what fails in lost is the camera-dependent relocation applied at blocks 6-9, which moves the readers off a
    correct spot. This puts the causal target at blocks 6-9, not 0-3: the question is what blocks 6-7 read in lost that
    makes them move. Data 2 on the ledger now carries the requested-footprint IoU as its third number.
34. **E3B prepared, not run (5 Nov).** Jiwon's idea 1: boost the lost case's first read of the input object -
    queries = generated frame-0 tokens at the input mask's frame-0 position, keys = the input object in every input
    frame, block 1 only, Attend-and-Excite style (per query and head, lift the attention mass on the keys to kept's
    block-1 level, target_ratio 3.5 x the key set's share; never lower it). New mode `boost_key_attention`
    (`vmem/models/attention_scale.py::attention_with_key_boost`, exact float32 softmax for the chosen queries;
    `vmem/models/ablation.py::KeyBoostedKernel`; `vmem/data/tokens.py::boost_queries`; hooks wiring and record), 6
    new tests (70 pass in the three affected files), `configs/e3b_boost.yaml` (boost + random-key control, light
    key-map logging at steps 0/10/30, cap $1.50), `prereg/E3B.md`. Data check behind it: at block 1, generated frame
    0, the tokens at the input object's position read the input object 2.55 / 3.57x (kept, steps 0 / 10) vs 1.27 /
    1.45 (lost), 1.18 / 2.05 (Ll9U), 1.82 / 2.18 (YMZw), with the same contrast (22-53x over the rest of the frame)
    and near-perfect localisation (IoU 0.8-1.0) in all four; in raw attention mass lost's frame-0 readers put MORE on
    the input object (7.2% vs 5.7%) because its object is 2.5x larger, so the boost is defined on the logits (odds)
    and both the ratio and the mass will be reported. Launch only on Jiwon's go.
    **Launched (5 Nov ~17:45 UTC, commit 8c0573e, vmem-e3m).** Two clips, lost only, no control (amendments 1-3):
    `boost_b1_t3.5` (test 1) and `localize_b23_t7` (test 2: one contiguous structure per generated frame at blocks 2-3,
    steps 0-9, seeds and structure mean >= 1x even, lifted with one factor per structure to 7x even, rest of the
    frame lowered to <= 1x even). Plan numbers (`scripts/e3m/e3b_plan.py`, after fixing a frame misalignment in the
    script - the kernel was never affected): test 2 lifts lost's frames 1 (block 2) and 1-3, 14 / 1-7 (block 3, steps
    0 / 10), structures of 100-330 tokens reading 1.0-2.2x, factors 5-11. Ledger artifact gained Test 1 / Test 2 tabs
    (three steps each; equations in MathML); the standalone E3B page was deleted at Jiwon's request. ~$1.1.
35. **E3B test 1 result: boosting the first read does not move the placement (5 Nov, clip
    `E3B/boost_b1_t3.5`, 37.0 min, commit 8c0573e; `scripts/e3m/e3b_results.py`, `analysis/e3b_results.json`).** The
    intervention was active (meta: 205 queries, 3699 keys, target mass 0.198, all 50 steps, both passes) and the clip
    differs from the baseline (md5), but the SAM2 track is the baseline's to two decimals: IoU with the requested
    footprint 0.86 / 0.59 / 0.44 / 0.29 / 0.13 / 0.05 / 0.00 at frames 0-6 (baseline 0.86 / 0.59 / 0.43 / 0.29 / 0.13 /
    0.05 / 0.00), mean over frames 4-14 0.017 -> 0.017, hidden frames with >= 30 drawn tokens 2 -> 0 (the remnant
    vanishes after frame 12 instead of tapering to frame 19). Decision rule not met: H1 falsified for this boost. The
    logged maps say why: downstream of block 1 the read did not get stronger - the frame-0 tokens at the object's
    position read the input object 2.6x at block 2 (baseline 4.4x), 4.8x at block 3 (5.5x), 10.7x at block 18 (10.6x);
    the requested footprint's read in frames 1-14 and 15-20 is unchanged at every block (e.g. block 18: 2.19 / 0.40 vs
    2.22 / 0.39), and Data 2 (where the top readers sit, step 0) is identical block for block (block 2: 0.51, block 6:
    0.17 vs 0.18, block 18: 0.04). Reading: block 1's first read is not the lever; lifting it is absorbed by block 2
    (which reads less), and the placement decided at blocks 6-9 is untouched. Test 2 (blocks 2-3, localised) ran into
    a CUDA OOM at its first boosted call (the whole-structure logits, 1 GiB, on top of the model's 18 GB); fixed by
    chunking (commit 62bec66) and relaunched. Cost so far ~$0.7 (37 min + the failed start).
36. **E3B test 2 result: the localised lift keeps the tower drawn longer but does not move it (5 Nov, clips
    `E3B/localize_b23_t7` 37.5 min and `E3B/boost_b1_audit_s0` 3.6 min, commit f8fe635; `e3b_results.py`,
    `analysis/e3b_results.json`).** The audit (amendment 4) shows both interventions did what they say on the real
    model: test 1's probe lifted its 205 queries' mass on the object keys from 0.072 to 0.25 (target 0.198 per head,
    heads already above left alone); test 2 found 1-5 structures per call (212-2056 tokens), lifted them from 0.067
    to 0.41 (target 0.395) and lowered the rest of their frames from 0.063 to 0.019, at 34 of 36 calls (two steps
    had no qualifying frame). Track of test 2's clip: the placement is the baseline's to two decimals (IoU with the
    requested footprint 0.86 / 0.60 / 0.44 / 0.30 / 0.15 / 0.05 / 0.00 at frames 0-6; mean over frames 4-14 0.017 ->
    0.019) but the tower persists: drawn tokens at frames 12-19 are 368 / 290 / 248 / 189 / 146 / 108 / 69 / 36 against
    the baseline's 196 / 140 / 61 / 49 / 30 / 20 / 14 / 12, so 5 of 6 hidden frames hold the object (baseline 2, test
    1 0) and the last frame with it is 19 (baseline 16). Decision rule (both clauses): not met - the first clause
    (+0.15 IoU) fails, the second (+2 hidden frames) is met with +3. Reading: strengthening and concentrating the
    early read of the input object changes how long the model keeps drawing it, not where; placement is decided
    elsewhere (blocks 6-9, finding 32-33) and neither the first read (test 1) nor the frames-1+ read at blocks 2-3
    (test 2) feeds it. The persistence effect is the one positive signal of E3B and is a secondary outcome, not
    pre-registered as such; it would need the random-key control before being called an object-specific effect.
    Data 2 at block 18 (step 0) for test 2: IoU of the top readers with the drawn footprint 0.34 (baseline 0.24),
    with the requested 0.04 (0.04) - the readers follow the (wrong) drawing more, as the drawing lasts longer.
    E3B total ~$1.3 (three clips, one failed start). Ledger v19 has both tests' step 3 filled, with the audits.
37. **E3D: no group of three blocks, its self-attention removed for the first 11 steps, stops the lost case's
    camera-driven slide (16-17 Nov, 11 step-10 previews, commit 565d008, `outputs/E3D/`, `e3d_results.py`,
    `analysis/e3d_results.json`; camera thread, x1.0).** Registered calls (prereg/E3D.md): baseline first_off 4,
    IoU(4-14) 0.017; *leaves it* 03-05, 06-08, 09-11, 15-17, 21-23 (first_off 3-4, IoU 0.000-0.035); *moves it earlier*
    12-14, 18-20, 24-26 (first_off 1); *image broken* 00-02 (12.5 dB over latent 0-3), 27-29 (13.7 dB). No group fixes
    the placement: H5(a) is false; H5(b) (15-17 to 27-29 leave it) is false for 18-20, 24-26 and 27-29. Determinism:
    the baseline preview against E3M's `tweedie_s10.mp4` 40.3 dB (expected >= 40). **Eye check (17 Nov, frame strips):**
    the three "moves it earlier" groups are not earlier relocations: after frame 0 their previews dissolve into a
    featureless blur with no tower anywhere (12-14, 18-20) or blur plus speckle (24-26). 00-02 is a different garbled
    scene and 27-29 noise from frame 8. So, in Stable Flow's sense, five groups are vital to the step-10 image (00-02,
    12-14, 18-20, 24-26, 27-29); the latent-0-3 PSNR rule caught only two, because frame 0 survives (a sharpness
    measure does not separate them either: mean |Laplacian| 0.78-0.86 of the baseline vs 0.74-0.96 for intact
    previews). The five groups that keep the image all keep the tower's slide; 09-11 keeps the tower on screen longer,
    but at the wrong spot. Reading: the camera's push is not carried by any single group of three blocks (removal
    cannot take it away without taking the image with it), which is what a patch (E3P) can test and a removal cannot.
    The prereg's image-broken rule had a blind spot; E3P's readout now checks every not-in-place clip by eye (E3P
    amendment 1).
