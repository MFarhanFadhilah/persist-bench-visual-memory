# Log conventions

A `log.md` inside `experiments/<person>/YYYY-MM-DD_<slug>/` is the durable record of what was run or analysed and
what came of it. The test: six months later, could someone reach the same numbers from this file alone?

Record, in this order:

- **Question** - the one sentence the work exists to answer.
- **Pre-registration** - the `prereg/<E>.md` entry and amendment numbers that cover it (AGENTS.md rule 13), or
  "analysis of existing data, no new clips".
- **Run** - experiment name, config, every `--set` override, cases (uids), conditions, seed, steps, CFG; machine and
  GPU; minutes per clip and the cost; where the outputs landed (bucket path and `$E3M_RESULTS` path).
- **Code state** - the `vmem` commit (and the ReCamMaster commit), and whether the tree was dirty.
- **Checks** - what was verified before any number was read (byte-identical videos, cross-checks against earlier
  runs, token counts in `meta.json`).
- **Results** - the headline numbers with their definitions, the scorer tier where PersistBench metrics are quoted,
  and the baseline each is compared to (rule 10).
- **Reading** - what the numbers mean against the pre-registered reading; say plainly when the outcome was not one
  that was pre-registered.
- **Findings** - the finding numbers this folder owns in `docs/e3m_notes.md`.
- **Files** - every script in `scripts/` with one line each, and the analysis files they write.
- **Follow-ups** - what this changes about the next question; what it forecloses.

Failures are recorded as carefully as results, with the failure mode, the fix, and whether it was a science or a
launch failure. Never edit a result after the fact: append a dated correction (the notebook's *Corrections log*
does the same).
