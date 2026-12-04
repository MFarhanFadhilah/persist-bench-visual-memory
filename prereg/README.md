# Pre-registrations

Each experiment's hypothesis, cases, primary outcome and decision rule were committed before its first clip
([TEMPLATE.md](TEMPLATE.md)); later changes go into the file's *Amendments* section, dated. The files are copied
verbatim from their source branches. They still name the paths of those branches, which
[`docs/path_map.md`](../docs/path_map.md) translates to this branch. Exceptions: `E3P.md` is merged by hand from two
branches (T46), and per-case benchmark scores are redacted in `E3M.md` ([`docs/redactions.md`](../docs/redactions.md), T44).

"Registered?" says whether the claim the report makes was decided by a registered rule, or is exploratory.

| Experiment | File → section | Report | Registered? | Folder |
|---|---|---|---|---|
| Case draw; start check | [`hans_e1_PREREG.md` → Start check](hans_e1_PREREG.md#start-check-registered-16-nov-2026-before-any-start-offset-is-computed-hans); rules in [`data/cases/README.md`](../data/cases/README.md) | §3.1, Tables 1, 5 | rules fixed before generation | [01](../experiments/01_case_selection/) |
| E3M, E3R (attention analysis) | [`E3M.md`](E3M.md), E3R = [amendment 6](E3M.md#amendments) | §4.1, §5.1 | pre-registered; Φ and the head count not assessed against it (T19) | [02](../experiments/02_attention_tracking/) |
| E3K (block-18 knockout) | [`E3K.md`](E3K.md) | §4.2 | pre-registered | [03](../experiments/03_block18_knockout/) |
| E3B (attention boosts) | [`E3B.md`](E3B.md), [amendments 1–3](E3B.md#amendments) | §5.1 | pre-registered | [04](../experiments/04_lost_object_displaced/) |
| E0C (camera-follow check) | [`E0C.md` → 15 Nov amendment](E0C.md#2026-11-15-outcome-2-withdrawn-for-vwtfm-translation-not-rotation-hans) | §5.2 | amendment | [04](../experiments/04_lost_object_displaced/) |
| E3O (depth test) | [`E3O.md`](E3O.md), [amendment 2](E3O.md#amendment-2-19-nov-2026-1111-est-after-the-output-measurement-before-any-correspondence-or-probe-result-was-read), [result](E3O.md#result-19-nov-2026-e3m_resultsanalysise3oe3o_resultsjson-e3o_amendedjson) | §5.3, Table 2 | pre-registered, primary changed by amendment 2 before it was read | [05](../experiments/05_depth_test/) |
| Path length across the archive | none | §5.4, Figure 6 | exploratory (T19) | [06](../experiments/06_path_length_archive/) |
| Camera-units run; Steps 4, 5, 5b | [`hans_e1_PREREG.md` → 15 Nov (second)](hans_e1_PREREG.md#2026-11-15-second-check-c-and-the-camera-units-run-done-new-working-setup-for-step-3-hans), [Step 4](hans_e1_PREREG.md#step-4--a-static-failure-at-in-range-camera-size-registered-15-nov-2026-before-any-clip), [Step 5](hans_e1_PREREG.md#step-5--a-short-path-static-failure-camera-following-registered-15-nov-2026-before-any-clip) | §6.2 | pre-registered | [07](../experiments/07_translation_downscaling/) |
| E2 (pilot screen; length cap) | [`hans_e1_PREREG.md` → E2](hans_e1_PREREG.md#e2--camera-scale-fix-on-six-clips-registered-16-nov-2026-before-any-e2-clip-hans), [amendment](hans_e1_PREREG.md#e2-amendment-16-nov-2026-before-any-e2-clip-hans), [result](hans_e1_PREREG.md#e2--result-16-nov-2026-hans) | §6.2, §7.1 | pre-registered; verdict "no setting passes" | [07](../experiments/07_translation_downscaling/), [08](../experiments/08_scaling_ablations/) |
| E2C (balanced screen; forward-only) | [`hans_e1_PREREG.md` → E2C](hans_e1_PREREG.md#e2c--camera-size-on-clean-cases-registered-16-nov-2026-before-any-e2c-clip-hans), [result](hans_e1_PREREG.md#e2c--result-17-nov-2026-hans), [by cell](hans_e1_PREREG.md#exploratory-not-pre-registered-e2c-by-selection-cell) | §6.2, Table 3, §7.1 | pre-registered; verdict "no setting passes"; the by-cell split is exploratory | [07](../experiments/07_translation_downscaling/), [08](../experiments/08_scaling_ablations/) |
| E3I amendment 9b (rotation-only) | [`E3I.md` → result of 9b](E3I.md#result-amendment-9-b-and-c-28-nov-2026-run-0414-0542-utc-on-vmem-e3m-vmem-da24897-e3m_resultsanalysise3i_results_controljson-e3i_filler_testjson) | §8.2 | amendment; diagnostic | [07](../experiments/07_translation_downscaling/) |
| Depth check | [`hans_e1_PREREG.md` → Depth check](hans_e1_PREREG.md#depth-check-registered-16-nov-2026-before-any-depth-is-computed-hans), [result](hans_e1_PREREG.md#depth-check--result-16-nov-2026-hans) | §7.2 | pre-registered; verdict "NOT BETTER"; the log-odds split is exploratory | [08](../experiments/08_scaling_ablations/) |
| Phase 4 (displacement measure) | [`hans_e1_PREREG.md` → Phase 4](hans_e1_PREREG.md#phase-4-translation-distance-limit-registered-25-nov-2026-before-any-outcome-value-is-read-hans), [result](hans_e1_PREREG.md#phase-4--result-25-nov-2026-hans) | §7.2 | pre-registered | [08](../experiments/08_scaling_ablations/) |
| Phases 5–6 (per-case scaling with guidance) | [`hans_e1_PREREG.md` → Phase 5](hans_e1_PREREG.md#phase-5-depth-matched-camera-scale--masked-start-guidance-screen-registered-25-nov-2026-before-any-phase-5-clip-hans), [result](hans_e1_PREREG.md#phase-5--result-26-nov-2026-hans), [Phase 6](hans_e1_PREREG.md#phase-6-depth-matched-camera-scale--masked-start-guidance-confirmation-on-persistbench-registered-26-nov-2026-before-any-phase-6-case-is-drawn-hans), [result](hans_e1_PREREG.md#phase-6--result-27-nov-2026-hans) | §7.3 | pre-registered; Phase 6 verdict "not confirmed"; the s < 1 / s > 1 split is exploratory | [08](../experiments/08_scaling_ablations/) |
| E3P (block-wise camera substitution) | [`E3P.md`](E3P.md), [amendment 2](E3P.md#2--19-nov-2026-0218-utc-the-x01794-camera-in-a-window-of-blocks-only), [amendment 3](E3P.md#3--29-nov-2026-h2-and-h3-together-what-blocks-9-14-need-besides-themselves-shifeng-with-hans) | §7.4, Table 4 | pre-registered, with amendments 1–3; the window is enough at seed 1 only (T51) | [09](../experiments/09_blockwise_camera/) |
| Object direction; head circuits | none | §8.2 | exploratory | [10](../experiments/10_residual_stream/) |
| E3U (removing the object direction) | [`E3U.md`](E3U.md), [amendment 2: result](E3U.md#amendments) | §8.2 | pre-registered; decision rule not met, stage 2 not run | [10c](../experiments/10_residual_stream/e3u_direction_removal/) |
| E3W (translation by geometry) | [`E3W.md`](E3W.md) | §8.2 (proposal; no number) | pre-registered, amendments 1–3 | [11](../experiments/11_geometry_translation/) |
| E3J (reprojected object held in the sampler) | [`E3J.md`](E3J.md) | §8.2 (preliminary: 6 of 12 clips) | pre-registered, amendments 1–4 | run folder on `model/e3m-attention-maps` @ `a8a508c` |

The report's Appendix A table lists these, with the E3I, E3J, E3U and E3W rows, the "Depth check; Phase 4" entry and the
`prereg/` paths added on 4 Dec; T18 and T19 in [`TODO.md`](../TODO.md) track the remaining checks.

Not on this branch: E0, E1 and E3F (on `main` @ `492d68f`, see the root README's *Other branches*).
