**hans_e1 → hans_e2 update (Hans, 28 Nov)** — for Shifeng and Jiwon

Where hans_e1 ended (details in `notebooks/hans_e1/PREREG.md`):
- **Phase 2** (6 cases, screen): Time-to-Move put the object in place 4/6 vs 2/6.
- **Phase 3** (24 cases × 2 seeds): hidden motion continuity +0.124 (p = 0.019), but visible appearance −0.060 failed the guardrail. Most of the gain is the camera following better.
- **Phase 4** (625 archive cases): this was Jiwon's E3T confirmatory test. Permanence FAIL (M(15) doesn't beat path); motion continuity PASS.
- **Phase 5** (12-case screen): 15/Z scale + masked-start Time-to-Move was carried forward, 8/12 in place vs 4/12.
- **Phase 6** (20 fresh cases): not confirmed (+0.074, p = 0.19); visible permanence −0.055.
- **S1** (start-view fix) is superseded by Time-to-Move.

Near objects fail at shorter travel (≈10 units at Z = 5, ≈24 at Z = 50), so H1 should be two-sided: loss grows as depth moves away from ~15 either way. Today's archive check suggests the same (+1.14 [+0.12, +2.08]).

E2-R does not support rotation as a cause: the highest-loss cell is high path, low rotation, high depth.

**Labelling (G2)** checks Guangzhao's full-step clips by eye: camera failure / disappeared / misplaced / correct, mapped to kept / lost. It's blind: anonymous ids, no scores, buckets or model names. The buckets are Phase 4's fixed cuts (path > 10, turn > 30°). 20% of clips get a second labeller for kappa. The VLM judge is compared only after all labels are in.

**Decision needed:** the next confirmation is E2-S (shrink-only 15/Z, 40 cases, ~$54) or E2-C (×0.1794 for long forward moves, ~$20). Shifeng: can we word H2 (blocks 9–14) and my block-18 H3 draft together?
