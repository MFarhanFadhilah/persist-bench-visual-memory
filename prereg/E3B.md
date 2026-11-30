# E3B — boosting the lost case's first read of the input object

Written 5 Nov 2026, before the first clip. Not yet committed or run.

- **Owner:** Jiwon
- **Config:** `configs/e3b_boost.yaml`; intervention: `boost_key_attention` in `vmem/models/ablation.py` /
  `vmem/models/attention_scale.py` (exact: a float32 softmax over all keys for the chosen queries, with the chosen
  keys' logits raised per query and head by exactly the amount that lifts the attention mass on them to the target;
  never lowered). Tests: `tests/test_ablation.py` (brute-force match for a fixed factor; target mass reached; other
  queries untouched; refusals), `tests/test_knockout_tokens.py` (query set from the input mask only; the stand-in run
  changes the output and restores the baseline; the record carries the derived target mass).
- **Why:** E3R per-token maps (`docs/e3m_notes.md` findings 30–33, the block ledger) show that at block 1 the generated
  frame-0 tokens at the input object's position read the input object about 2.5× less (× even) in the three failing
  cases than in kept (lost 1.27 / 1.45 vs kept 2.55 / 3.57 at steps 0 / 10), that the localisation at the requested
  spot is present in lost through blocks 1–5, and that lost's readers leave the requested spot at blocks 6–9. The
  hypothesis under test is Jiwon's: the first read of the input object (block 1, frame 0) sets how strongly the object
  is carried, and a weak first read lets the later placement drift. Attend-and-Excite-style boosting of that one read
  is the cheapest intervention that could falsify it. Observation so far is correlational; this is the first
  intervention on the early blocks.
- **Run:** ReCamMaster @ `fcf98bc`, 50 steps, CFG 5, seed 0, target poses relative to the input camera, prompt
  `caption_raw` — all as in E3M / E3R. One NVIDIA L4 on the GCP VM `vmem-e3m`, which stops itself. Light logging:
  per-token key maps (keys = input object) at steps 0, 10, 30, every block, conditional pass.
- **Case:** lost `Film_Animation_vwTFMeeFads_0000017_obj_0003` (hidden latent frames 15–20). The E3R baseline
  (byte-identical to E3M's lost clip) is the comparison; no new baseline clip is generated.
- **Intervention:** queries = the generated video's frame-0 tokens at the screen position of the input object in input
  frame 0 (the input mask; 205 tokens); keys = the input object's tokens in every input frame that shows it (input
  mask; 3699 tokens); block 1 only; every step; both CFG passes. Per query and head, the keys' logits are raised by
  log s with s chosen so the attention mass on the keys equals `target_ratio × share` = 3.5 × 3699 / 65,520 = 0.198
  (kept's block-1 value in × even units, converted to a mass for this case's key set); where the mass is already
  above the target, s = 1. Input view only (AGENTS.md rule 12).
- **Conditions:** `boost_b1_t3.5`. (The random-key control was dropped before the first clip: amendment 1.)
- **Hypothesis (H1):** the boosted clip draws the object nearer the requested position than the baseline in the
  visible frames and keeps it into the hidden frames; the random control does not.
- **Primary outcome:** SAM2 track of the output (SAM2.1 hiera small, prompted with the input mask at frame 0, one
  video frame per latent frame, `scripts/e3m/track_output_object.py`): mean IoU of the drawn object with the
  requested footprint over latent frames 4–14 (baseline 0.00–0.13) and the number of hidden frames (15–20) with
  ≥ 30 drawn tokens (baseline 2 of 6).
- **Decision rule:** the boost *helps* if the visible-frame IoU rises by ≥ 0.15 over the baseline and the hidden-frame
  count rises by ≥ 2, and the random control changes neither by more than half of that. Frames are also inspected by
  eye; a tracked blob that is visibly not the object is reported as such.
- **Secondary:** ledger Data 1 / Data 2 (where the strongest readers sit at step 0) re-read from the logged key maps
  at blocks 2–29: does the boost move the block 6–9 readers back onto the requested spot? Note block 1's own logged
  map shows the unboosted attention (the log recomputes from q and k).
- **Test:** descriptive. One case, one seed, one clip.
- **Budget:** 1 clip at ~37 min on the L4 (34 min + light logging), about $0.55 with model load; cap $0.80.
- **Stop conditions:** if the boost produces a visibly broken clip (artefacts outside the object), report it as out
  of distribution and do not extend to the other cases. Out of memory: none expected (205 queries × 65,520 keys ×
  12 heads in float32 is 0.6 GB, chunked).
- **Extension (only if H1 holds, separately pre-registered by amendment):** Ll9U and YMZw at the same target; a
  fixed-factor variant; blocks 1–3.

## Amendments

1. **5 Nov 2026, before the first clip (Jiwon):** the random-key control `random_b1_t3.5` is dropped; one clip,
   the boost only. Consequence for the decision rule: the control clause is void, so a positive result shows that
   this boost changes the placement but not that the change is specific to the object's keys; that specificity would
   need the control (or a different key set) in a later run.

2. **5 Nov 2026, before the first clip (Jiwon, idea 2):** a second condition, `localize_b23_t7`, blocks 2 and 3,
   denoising steps 0-9 only, both CFG passes. Queries are chosen at every call from the generated video's frames 1-20
   by the model's own attention: on each frame's 30x52 grid of p(t) (head-averaged mass on the input object's keys),
   seeds are tokens with p >= max(0.5 x the frame's peak, 0.5 x even); each seed grows through 8-connected neighbours
   with p >= 0.2 x peak; the seed-containing region with the largest mass is the frame's structure. One factor per
   structure and head (bisection) lifts the structure's MEAN mass to 7 x even, so the structure's profile is kept;
   the frame's other tokens above 1 x even are lowered to 1 x even (the localisation term); frames without a seed are
   untouched, as are frame 0 and the input video. Code: `contiguous_queries_per_frame`, `_common_scale` in
   `vmem/models/attention_scale.py`; tests in `tests/test_ablation.py` / `tests/test_knockout_tokens.py`.
   Hypothesis (H2): concentrating and strengthening the early read of the input object in every generated frame
   keeps the tower nearer the requested position than the baseline. Same primary outcome and decision rule as H1
   (visible-frame IoU with the requested footprint +0.15, hidden frames with the object +2), judged per condition;
   no control clip (amendment 1 applies). Budget: +1 clip, about +$0.55; cap raised to $1.50.

3. **5 Nov 2026, before the first clip (Jiwon):** no lift from nothing. Seeds must already read the object at
   >= 1 x even (floor 1 x even instead of 0.5), and a frame's structure is lifted only if its mean reading before the
   lift is >= 1 x even (`min_structure_ratio: 1.0`); otherwise the frame is left entirely alone. Computed on the E3R
   maps of the lost clip (`scripts/e3m/e3b_plan.py`) this lifts frame 1 at block 2 and frames 1-3 and 14 (step 0) /
   1-7 (step 10) at block 3, structures of 100-330 tokens reading 1.0-2.2 x even, with factors 5-11 - instead of
   12-20 frames with factors up to 80 under amendment 2. Kept would be lifted in frames 1-5 (block 2) and every
   frame (block 3), structures of 70-170 tokens reading 1.0-6.5 x, factors 1.1-8.

4. **5 Nov 2026, after test 1's clip (Jiwon's question whether the maps show the boost):** the logged key maps are
   recomputed from q and k, so block 1's own map cannot show the boost. An audit is added to the boosted kernel
   (default on): at every boosted call it records the chosen queries' head-averaged mass on the keys before and after
   the boost (the after through the boosted attention itself), the lowered rest's, and the counts, into `meta.json`
   (`hooks.ablation.boost.audit`). Test 2's rerun carries it. For test 1 a one-step probe condition
   `boost_b1_audit_s0` (early stop after step 0, ~1.5 min) supplies the same audit; it is a check, not an outcome.
   Test 1's outcome (finding 35) stands: no change in the track, decision rule not met.
