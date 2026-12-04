# E3B - boosting the lost case's early read of the input object

- **Owner:** Jiwon · **Started:** 2026-11-05 · **Status:** closed (both tests negative on the rule; test 2 shows a persistence effect)
- **Question:** does lifting the lost case's early read of the input object - (1) the generated frame-0 tokens at the
  object's position at block 1, to kept's level; (2) one contiguous structure per generated frame at blocks 2-3,
  steps 0-9, to 7x even with the rest of the frame flattened - keep the tower nearer the requested position?
- **Pre-registration:** `prereg/E3B.md`, amendments 1-4 (no control clip; test 2's selection; no lift from nothing;
  the audit).
- **Run:** E3B, `configs/e3b_boost.yaml`, lost case, conditions `boost_b1_t3.5` (done, 37.0 min),
  `boost_b1_audit_s0` (one-step audited probe, 3.6 min) and `localize_b23_t7` (37.5 min; the first attempt OOMed at
  its first boosted call, fixed by chunking, commit `62bec66`, rerun at `f8fe635`). GCP L4. Outputs `gs://.../outputs/E3B/`, locally
  `$E3M_RESULTS/outputs/E3B/<condition>/<uid>_s0/`. Baseline = the E3R lost clip (generation is deterministic).
- **Code state:** vmem `8c0573e` (test 1 clip); `f8fe635` for the rerun. New mode `boost_key_attention`
  (`vmem/models/attention_scale.py`, `vmem/models/ablation.py`, `vmem/data/tokens.py::boost_queries`), tests in
  `tests/test_ablation.py`, `tests/test_knockout_tokens.py`.
- **Checks:** `meta.json` records 205 queries, 3699 keys, target mass 0.198, all steps, both passes; the clip differs
  from the baseline (md5); block 2's logged map changed. The logged maps recompute attention from q, k, so the
  boosted block's own map is unboosted: the audit (amendment 4) records before/after mass per boosted call.
- **Results (test 1):** no effect. SAM2 track identical to the baseline to two decimals (IoU with the requested
  footprint over frames 4-14: 0.017 -> 0.017; hidden frames with the object 2 -> 0; the remnant vanishes after frame
  12). Downstream reads did not strengthen (frame-0 tokens at the object position: 2.6x at block 2 vs 4.4x; block
  18 10.7x vs 10.6x). Decision rule not met; H1 falsified.
- **Results (test 2):** audit: 1-5 structures per call lifted 0.067 -> 0.41 mass (target 0.395), rest lowered 0.063 ->
  0.019, 34 of 36 calls. Track: placement identical to the baseline (IoU over frames 4-14 0.017 -> 0.019) but the
  tower persists (5 of 6 hidden frames hold it vs 2; last frame 19 vs 16). Rule not met (one clause of two).
- **Findings:** 34-36 in `docs/e3m_notes.md`; the TODO section there holds the open mechanism question.
- **Files:** `scripts/e3b_plan.py` (what each intervention touches, computed on the E3R maps -> `analysis/e3b_plan.json`),
  `scripts/e3b_results.py` (each boosted clip against the baseline -> `analysis/e3b_results.json`). Page: the
  ledger's Test 1 / Test 2 tabs.
- **Follow-ups:** the camera-path probes (step 0, one forward pass each) before any further boost; the random-key
  control if the persistence effect is to be claimed.
