# DRAFT, NOT REGISTERED: E2-C: the conditional camera rule (prepared 28 Nov 2026 by Claude Code for Hans)

**Status (28 Nov 2026): not run (no compute budget before the report).**

*The smaller alternative to E2-S. Becomes a registration only when Hans copies it into `PREREG.md` and commits it.*

**Question.** E2C (hans_e1, 17 Nov) found, after the result, that x0.1794 put long forward moves in place (0/8 -> 6/8
clip-seeds, step-10 tower.py proxy) while breaking backward ones, and noted that the rule "x0.1794 only for forward
moves with path > 10" would have passed E2C's rule on those cases. It was never registered. On fresh static cases
where the rule applies (forward, path > 10), does x0.1794 raise PersistBench's hidden motion continuity for
ReCamMaster without lowering the visible-frame scores? (Elsewhere the rule leaves the camera unchanged, so those
cases are not drawn.)

**Arms.** `x1.0` and `fwd_long_0.1794` (every requested translation x 0.1794 about the input camera's first pose,
rotations unchanged; `camera_units.py`). No guidance, no depth. Finished 50-step clips, seed 0.

**Cases: 20 + 6 spares**, Phase 6's filters 1, 2, 4b, 5, 6 (used videos as E2-S), 7 (one case per video), plus
dir_primary forward and path > 10; filters 3-4 (s, Z_input) are dropped because no depth is used. E2C's
start_overlap >= 0.5 filter is dropped too (with it only 23 fresh videos remain; Phase 6 did not use it). Stratified
by path: 10-25 and > 25 (E2C's cells), 15 + 5 cases, 4 + 2 spares, a short stratum filled from the other; seed 8.
*Pool (count only, 28 Nov 2026): 75 cases in 50 fresh videos (path 10-25: 66 cases / 41 videos; > 25: 9 / 9).*
Replacement rule (a) and captions as Phase 6; rules (b) and (c) do not apply (no guide).

**Clips.** 20 x 2 = 40 finished clips, one RunPod A100 80GB, both arms of a case in one session.

**Outcome and rule** (Phase 6's, unchanged): primary hidden motion continuity (no track = 0); confirmed if the
one-sided Wilcoxon p < 0.05 and the mean difference > 0; no harm if the three visible-frame guardrails are each
>= -0.05. Tier A. Secondary: by path stratum; tower.py labels.

**Limits.** E2C's evidence was a step-10 position proxy on 8 clip-seeds, chosen after seeing the results, so the
prior is weak. One constant (0.1794 from prereg/E0C.md) for every case. Forward long moves only.

**Budget.** 40 clips, no guides: **~$19-20** (Phase 6: 40 clips, ~$19.9, including guided clips).
