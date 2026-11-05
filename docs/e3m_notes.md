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

## Findings

1. **The kept case's hidden-frame object reads the input object, and follows it as it moves.** Verified.
   In frames that show the object, attention lands on the object's position in that same frame 3.9x (step 0),
   6.5x (step 10), 7.5x (step 30) more than on the object's positions from other frames (median blocks 15-25;
   block 18 about 10x; 94 frame pairs with mask IoU < 0.2, the object moves about 11 tokens). Control: the kept
   case's hidden-frame background queries do the opposite (0.3-0.6x), so this is specific to the object's
   queries, not the object being salient. Centroid view: 4-7 tokens from the object against 13 for reading the
   query's own spot. Blocks 3, 8 and 28 instead favour the query's own spot (3-5x vs 1.5-2.9x on the object).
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
8. **Not discriminating:** group-level attention rollout through 30 blocks; clean-estimate settling curves;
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
