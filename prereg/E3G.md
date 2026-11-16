# E3G — ground-truth-l18-replace: an oracle sanity check on the lost case

Written 16 Nov 2026, before the first clip. Commit before the first clip; changes afterwards go under *Amendments*.

- **Owner:** Jiwon
- **Config:** `configs/e3g_ground_truth_l18.yaml`. Intervention: `boost_key_attention` with
  `queries: reference_footprint` and `oracle: true` (`vmem/models/hooks.py`, `vmem/models/ablation.py`,
  `vmem/data/tokens.py::oracle_queries`). Tests: `tests/test_ablation.py`
  (`test_boost_with_fixed_queries_and_a_rest_set_moves_the_reading`, refusals), `tests/test_knockout_tokens.py`
  (`test_oracle_queries_are_the_generated_tokens_inside_the_reference_mask`,
  `test_reference_footprint_queries_need_the_oracle_flag`,
  `test_the_oracle_boost_runs_records_itself_and_undoes_itself_on_the_stand_in`).
- **ORACLE - AGENTS.md rule 12 is broken on purpose.** The queries come from the reference mask (where the
  requested view has the object), which rule 12 forbids for an ablation. The hooks refuse it unless the config sets
  `oracle: true`; `meta.json` records `oracle: true`. The result is a sanity check about the model's mechanism. It is
  never reported as a method, never placed in a table with input-view interventions, and every figure says "oracle".
- **Why.** E3R (`docs/e3m_notes.md` findings 28-33): in the lost case the retrieval blocks (18 strongest, 15-25) send
  the input object's information to wherever the output draws the tower, which leaves the requested spot from latent
  frame ~2; the requested spot itself reads the input object at 0.4x even in the hidden frames, aimed 14 tokens away
  (direction B). E3B (findings 35-36): lifting the early reads (block 1; blocks 2-3) changed how long the tower is
  drawn, not where. Hans (`prereg/E0C.md`, amendment 2026-11-15): at x1.0 the lost case's drift is a translation-scale
  effect (the requested camera moves 23 units where ReCamMaster expects 1-2 m). The open question here: can the
  retrieval blocks *place* the object if they are told where it belongs?
- **Run.** ReCamMaster @ `fcf98bc`, 50 steps, CFG 5, seed 0, camera translation x1.0, poses relative to the input
  camera, prompt `caption_raw` as E3M-E3B (`~/e3r_cases.csv` on the VM). One NVIDIA L4 (`vmem-e3m`), which stops
  itself. Light logging: per-token key maps (keys = input object) at steps 0, 10, 30, every block, conditional pass.
  Baseline: the E3R lost clip (byte-identical to E3M's; generation is deterministic).
- **Case.** lost `Film_Animation_vwTFMeeFads_0000017_obj_0003` (hidden latent frames 15-20).
- **Intervention.** Queries: the 4,654 generated tokens inside the reference mask, all 21 latent frames. Keys: the
  input object's 3,699 tokens (input mask, every input frame that shows it). At every boosted call, per query and
  head, the keys' logits are raised by log s with s = m*(1-p)/(p(1-m*)) so that the attention mass on them is
  m* = 0.297; s >= 1 (never lowered). m* is kept's own mass at its requested footprint at block 18 in E3R (0.232 /
  0.351 / 0.309 at steps 0 / 10 / 30, mean 0.297), i.e. 5.26x even for this case's key set
  (`experiments/jiwon/2026-11-16_ground-truth-l18-replace/scripts/e3g_plan.py`). The queries' other keys lose that mass
  in proportion: their attention moves from where they look now onto the input object (the "replace"). Every other
  token, block and step is the model's own.
- **Conditions.** `gt_b18`: block 18. `gt_b15_22`: blocks 15-22. All 50 steps, both CFG passes. No control clip:
  the oracle has no input-view counterpart to compare with.
- **Computed beforehand on the E3R maps (`e3g_plan.py`).** At block 18 the queries read the keys at 0.068 / 0.115 /
  0.114 (steps 0 / 10 / 30); median factor 28-41, largest 230-450. Not included: lowering the frame's other readers of
  the input object to even (`rest_ratio: 1.0`): it would lower 5,000-8,300 tokens per call at block 18, of which only
  30-47% sit on the wrongly drawn tower; it needs an amendment before it is run.
- **Hypothesis (H4).** With the requested spot reading the input object at kept's level in the retrieval blocks, the
  lost output draws the tower at the requested spot.
- **Primary outcome.** SAM2 track of the output (SAM2.1 hiera small, prompted with the input mask at frame 0, one
  video frame per latent frame; `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/track_output_object.py`):
  mean IoU of the tracked tower with the requested footprint over latent frames 4-14 (baseline 0.017; kept 0.4-0.6),
  and the number of hidden frames 15-20 where that IoU is >= 0.15 (baseline 0).
- **Decision rule (per condition).** *Places the object*: IoU(4-14) >= 0.25 and >= 3 of 6 hidden frames at IoU >= 0.15.
  *Partial*: exactly one of the two. *Does not*: neither.
- **Readings.** Places: the retrieval blocks can drive placement when aimed at the right spot, so the lost case's
  failure is in where they are aimed (upstream, the camera-driven placement of blocks 6-9). Does not, with the audit
  showing the lift reached m*: the layout is fixed before or independently of these blocks; reading the object at the
  right place is not enough to draw it there (consistent with E3K's "cut redraws, does not remove" and E3B).
- **Known measurement gap.** The tracker follows one object from frame 0. If the oracle draws a second tower at the
  requested spot while the first still drifts, the track may follow the drifting one. Frames are inspected by eye
  (strip on the ledger page) and a second object at the requested spot is reported as such, not scored.
- **Secondary.** The audit (`hooks.ablation.boost.audit` in `meta.json`, steps 0/10/30/49): the queries' mass before and
  after; Data 1/Data 2 (ledger definitions) from the logged maps at the non-boosted blocks; PSNR against the baseline.
- **Test.** Descriptive. One case, one seed, two clips.
- **Budget.** ~40 and ~46 min on the L4 (the boost recomputes 4,654 queries against all keys at each boosted call;
  TODO: verify on the first clip), ~$1.2; cap $1.80.
- **Stop conditions.** If `gt_b18` produces a visibly broken clip (artefacts across the frame), report it and still
  run `gt_b15_22` only if the audit shows the lift was as specified. Out of memory: chunks of 64 queries.

## Amendments
