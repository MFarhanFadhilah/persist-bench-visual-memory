# <Experiment ID> — pre-registration

Commit this file **before the first GPU run** of the experiment (playbook §1).
Results are judged against the committed version; changes after the first
run go in a dated "Amendments" section and are reported.

- **Owner:**
- **Config:** `configs/<file>.yaml` (commit: `<hash>`)
- **Cases:** `data/cases/<file>.csv`, uids: …
- **Seed(s):**
- **Hypothesis:** (stated so it can come out false)
- **Primary outcome:** (one; count-based where the outcome is succeeded/failed)
- **Decision rule:** (fixed now; absolute thresholds)
- **Test:** (exact test / descriptive)
- **Secondary outcomes (exploratory):**
- **Budget line (§7) and estimate:** `python -m vmem.experiments.run --config … --dry-run`
- **Stop conditions:**

## Amendments
