# E0-T — step-count check (30 vs 50 denoising steps) — pre-registration

Commit this file before the first E0-T clip. Changes after that go under *Amendments*, dated, with
the reason. **Needs the team's agreement before it runs** (it spends about $0.78 of the $20 cap).

- **Owner:** Hans (config, analysis) · Jiwon (runs, scoring)
- **Config:** `configs/e0t_steps.yaml` (commit: `<hash of the commit that adds this file>`)
- **Cases:** the 6 E0 cases (`data/cases/dev.csv`, same uids as `configs/e0_baseline.yaml`)
- **Seed:** 0
- **What changes:** only `sampling.steps`, 50 → 30. Same media, captions, camera convention, CFG,
  σ-shift and seed as E0 (`prereg/E0.md`). The 50-step clips are E0's own; only 6 clips are new.
  No attention logging or Tweedie here. E0 has them on, but they only observe (`tests/test_hooks.py`),
  so E0's clips are a fair 50-step baseline.
- **Why:** playbook §7, budget option 4 ("fewer sampling steps for every condition, only if E0
  shows verdicts unchanged at the reduced step count"). 30 steps cut a clip from about 12.3 to
  about 7.6 minutes, roughly 40 % of the later GPU budget.
- **Hypothesis:** at 30 steps the verdicts and scores on the 6 cases are the same as at 50, up to
  seed noise. It comes out false if any check below fails.
- **Primary outcome:** number of the 6 cases whose invisible-permanence verdict (≥ 0.5 succeeded)
  differs between 50 and 30 steps.
- **Decision rule:** 30 steps may be used for later experiments only if all hold:
  1. 0 of 6 verdicts flip;
  2. visible permanence ≥ 0.8 in all 6 cases at 30 steps;
  3. the largest change in invisible permanence (|30 − 50|, per case) is no larger than the
     largest seed-to-seed spread E0-S measures (max − min over seeds 0, 1, 2 on its 4 cases).

  Otherwise every experiment stays at 50 steps. Read with `python -m vmem.analysis.steps_check`,
  which prints the three checks and the decision; it says "pending" until E0-S is scored.
- **Scope of a pass:** each later experiment then runs *all* its conditions, baseline included, at
  30 steps, so comparisons stay like with like. E0, E0-S and the final test (E4) stay at 50.
- **Test:** descriptive (n = 6).
- **Scorer tier:** the same tier as E0 (`prereg/E0.md`); the script refuses two different tiers.
- **Secondary (exploratory):** the change in the other five official scores; PSNR/SSIM of the
  30-step clip against the 50-step clip, whole clip and from the frame the object leaves
  (`vmem.analysis.run_diff`); measured minutes per clip (run manifest).
- **Budget line (§7):** option 4. About $0.67 of GPU time for 6 clips plus 7 minutes of model load
  (~$0.78); `compute.max_usd` is $0.90. Best run in the same pod session as E0, after it, to share
  the model load. Check with `python -m vmem.experiments.run --config configs/e0t_steps.yaml --dry-run`.
- **Order:** after E0 passes its sanity checks. If E0 is "investigate", E0-T waits.
- **Stop conditions:** as in `prereg/E0.md`.
- **Not verified:** `TODO: verify` that ReCamMaster's scheduler at 30 steps behaves as the
  50-step one does (same σ-shift, evenly spaced timesteps); the step count is passed through
  `sampling.steps` and nothing else changes.

## Amendments

(none yet)
