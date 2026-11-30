# E3G - ground-truth-l18-replace (ORACLE): given the right place, does the model draw the tower there?

- **Owner:** Jiwon · **Started:** 2026-11-16 · **Status:** prepared, held: to be run on the lost case E3S2 confirms (memory thread), not on vwTFM
- **Question:** if the retrieval blocks (18; 15-22) read the input object from the requested spot at kept's own level,
  does the lost output draw the tower at the requested spot?
- **Pre-registration:** `prereg/E3G.md` (commit before the first clip). **ORACLE**: the queries come from the reference
  mask, which AGENTS.md rule 12 forbids for an ablation. The hooks refuse it unless `oracle: true` is set and
  `meta.json` records it. A sanity check about mechanism, never a method.
- **Run (planned):** E3G, `configs/e3g_ground_truth_l18.yaml` with `--set cases.table=~/e3r_cases.csv` (E3M's
  captions), lost case, conditions `gt_b18` and `gt_b15_22`, seed 0, 50 steps, CFG 5, camera x1.0, light logging
  (key maps at steps 0/10/30), audit at steps 0/10/30/49. GCP L4 `vmem-e3m`. Dry run: 74 min plus the boost's
  recomputation (est. +1-2 and +8-12 min), ~$1.2. Baseline: the E3R lost clip.
- **Code state:** new in `vmem/` (tests in `tests/test_ablation.py`, `tests/test_knockout_tokens.py`):
  `queries: reference_footprint` for `boost_key_attention`, refused without `oracle: true`
  (`vmem/data/tokens.py::oracle_queries`, `vmem/models/recammaster.py`, `vmem/models/hooks.py`); a rest set for fixed
  queries (the replace term, not used here); `audit` limited to chosen steps.
- **Computed beforehand** (`scripts/e3g_plan.py` -> `analysis/e3g_plan.json`, on the E3R maps): target m* = 0.297 =
  kept's mass at its requested footprint at block 18 (0.232 / 0.351 / 0.309 at steps 0 / 10 / 30) = 5.26x even for
  lost's key set. 4,654 oracle queries; at block 18 they read the input object at 0.068 / 0.115 / 0.114; median
  factor 28-41, largest 230-450. The replace term on other tokens would lower 5,000-8,300 tokens per call at block 18,
  only 30-47% of them on the wrongly drawn tower; left out (needs an amendment).
- **Checks before reading any number:** `meta.json` says `oracle: true`; the audit's "after" equals m* for the queries;
  the clip differs from the baseline.
- **Results:** pending. **Findings:** none yet.
- **Files:** `scripts/e3g_plan.py` (what the oracle touches), `scripts/e3g_results.py` (the pre-registered readout:
  track, call, audit, reading at the footprint by block, PSNR).
- **Follow-ups:** if the oracle places the object: the failure is in where retrieval is aimed (the camera-driven
  placement upstream); if it does not: the layout is fixed before or independently of these blocks.
