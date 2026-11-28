**hans_e1 → hans_e2 update (Hans, 28 Nov)** — for Shifeng and Jiwon

Where hans_e1 ended (all registered, details in `notebooks/hans_e1/PREREG.md`):
- **Phase 2** (6 cases, step-10 screen): Time-to-Move put the object in place 4/6 vs 2/6; the 1/s camera scale did not pass.
- **Phase 3** (24 cases × 2 seeds, tier A): Time-to-Move raised hidden motion continuity (+0.124, p = 0.019) but cost visible appearance (−0.060), so the guardrail failed. Most of the gain came from the camera following better.
- **Phase 4** (625 archive cases, tier B): this was Jiwon's E3T confirmatory test. Permanence FAIL: M(15) does not beat the plain path. Motion continuity PASS: M(15) explains where the object ends up.
- **Phase 5** (12 known cases, screen): 15/Z scale plus masked-start Time-to-Move was carried forward, 8/12 in place vs 4/12.
- **Phase 6** (20 fresh cases, 1 seed): not confirmed (+0.074, p = 0.19), and visible permanence fell (−0.055).
- **S1** (start-view fix) is superseded by Time-to-Move and will not run.

Distance: near objects fail at shorter travel (T50 ≈ 10 units at Z = 5, ≈ 24 at Z = 50). So H1 should be two-sided: loss grows as depth moves away from ~15 in either direction. Today's E2-R check on the archive suggests the same: |log Z − log 15| raises loss, +1.14 [+0.12, +2.08]. Input-camera rotation adds nothing (not established).

**Labelling (G2).** Guangzhao's full-step clips get human labels: camera failure / disappeared / misplaced / correct, mapped to kept / lost / camera failure. It is blind: anonymous ids, no scores, no buckets, no model names. The buckets are Phase 4's fixed cuts (path > 10, turn > 30°). 20% of clips get a second labeller for kappa. Only after the labels are in do we check the VLM judge against them.

**Decision needed.** The next confirmation is either E2-S (shrink-only 15/Z, 3 arms, 40 cases, ~$54) or E2-C (×0.1794 for long forward moves, 40 clips, ~$20). Shifeng: can we word H2 (blocks 9–14) and the block-18 H3 draft together?
