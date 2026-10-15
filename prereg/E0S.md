# E0-S — seed-noise floor — DRAFT, commit before first run

- **Owner:** Jiwon
- **Config:** `configs/e0s_seed_noise.yaml`
- **Cases:** 4 of the E0 cases (2 positives, 2 negatives) (uids: TODO)
- **Seeds:** 1, 2 (seed 0 from E0) → 8 runs
- **Primary outcome:** verdict flip rate between seeds (descriptive).
- **Also required:** seed-to-seed spread of the quality score.
- **Decision rule:** if more than 1 in 4 verdicts flip between seeds, permanence is too noisy for single-seed experiments → take the §12 fallback (fewer cases × 2 seeds in E1; permanence as a rate over seeds) before E1.
- **Use downstream:** sets the E1 flip threshold and quality tolerance, and the E4 noise floor.
- **Budget line:** #3, $0.95 planned; ~$1.46 at measured timing.

## Amendments
