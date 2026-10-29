# E0-S — seed-noise floor — pre-registration

Commit this file before the first E0-S clip. Changes after that go under *Amendments*, dated, with
the reason.

- **Owner:** Jiwon
- **Config:** `configs/e0s_seed_noise.yaml` (commit: `<hash of the commit that adds this file>`)
- **Cases:** 4 of the E0 cases (2 positives, 2 negatives; 2 static / 2 dynamic):
  - `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (static, positive)
  - `People_Blogs_p5g7R15lp9M_0000024_obj_0033` (dynamic, positive)
  - `Entertainment_Ll9U_MyJ-fw_0000007_obj_0002` (dynamic, negative)
  - `Film_Animation_vwTFMeeFads_0000017_obj_0003` (static, negative)
- **Seeds:** 1 and 2 (seed 0 comes from E0) → 8 new clips, 12 with E0's seed 0.
- **Inputs, settings, scorer tier:** exactly as in `prereg/E0.md` (same media, captions, camera
  convention, 50 steps, same tier). Only the seed changes.
- **Hypothesis:** the invisible-permanence verdict is stable across seeds: at most 1 of the 4
  cases changes verdict between seeds 0, 1 and 2.
- **Primary outcome:** number of the 4 cases whose verdict (invisible permanence ≥ 0.5) is not the
  same for all three seeds.
- **Also required:** seed-to-seed spread (max − min over the 3 seeds) of invisible permanence and
  of the quality score, per case.
- **Test:** descriptive (n = 4 × 3).
- **Decision rule:** if more than 1 of the 4 cases flips between seeds, permanence is too noisy for
  single-seed experiments → take the §12 fallback (fewer cases × 2 seeds in E1; permanence as a
  rate over seeds) before E1.
- **Use downstream:** sets the E1 flip threshold and quality tolerance, and the E4 noise floor.
  E0-S clips are also part of the human check (14 clips with E0).
- **Budget line (§7):** #3, about $1.46 (8 × 12.3 min at $0.89/h); capped at $1.60 in the config.
- **Stop conditions:** as in `prereg/E0.md`.

## Amendments

(none yet)
