# 08 · Ablations of the scaling: length cap, direction, depth, per-case scale with guidance

| | |
|---|---|
| **Question** | Which aspects of translation downscaling help and which hurt: which trajectories are scaled, and how the scale is chosen? |
| **Answer** | **Length cap:** no harm, no gain (2 of 15 failure generations placed, against 1 of 15). **Direction:** full downscaling recovered long forward trajectories (0 to 6 of 8) but degraded backward 10–25-unit ones (3 to 0 of 4); forward-only scaling gave 1 of 8. **Depth:** ρ = −0.449 for path length and ρ = −0.484 for path ÷ depth, a gain of only +0.035 (95% bootstrap CI [−0.003, +0.070]). Depth instead predicts hidden motion continuity (gain +0.13 to +0.29), not permanence (−0.034). **Per-case scale 15/Z with guidance:** 8 of 12 placed in the screen; on 20 further cases +0.074 hidden continuity (95% CI [−0.075, +0.226], one-sided Wilcoxon p = 0.19), and visible permanence fell by 0.055. |
| **Report § / Slide** | §7.1, §7.2, §7.3; Table 3 (forward-only row) · no slide |
| **Pre-registration** | [`prereg/hans_e1_PREREG.md`](../../prereg/hans_e1_PREREG.md): [E2 amendment (cap)](../../prereg/hans_e1_PREREG.md#e2-amendment-16-nov-2026-before-any-e2-clip-hans), [E2C by cell](../../prereg/hans_e1_PREREG.md#exploratory-not-pre-registered-e2c-by-selection-cell), [Depth check](../../prereg/hans_e1_PREREG.md#depth-check-registered-16-nov-2026-before-any-depth-is-computed-hans) and [its result](../../prereg/hans_e1_PREREG.md#depth-check--result-16-nov-2026-hans), [path and depth as separate predictors](../../prereg/hans_e1_PREREG.md#exploratory-not-pre-registered-path-and-depth-as-separate-predictors-16-nov-2026-hans), [Phase 4](../../prereg/hans_e1_PREREG.md#phase-4-translation-distance-limit-registered-25-nov-2026-before-any-outcome-value-is-read-hans) and [its result](../../prereg/hans_e1_PREREG.md#phase-4--result-25-nov-2026-hans), [Phase 5](../../prereg/hans_e1_PREREG.md#phase-5-depth-matched-camera-scale--masked-start-guidance-screen-registered-25-nov-2026-before-any-phase-5-clip-hans) and [its result](../../prereg/hans_e1_PREREG.md#phase-5--result-26-nov-2026-hans), [Phase 6](../../prereg/hans_e1_PREREG.md#phase-6-depth-matched-camera-scale--masked-start-guidance-confirmation-on-persistbench-registered-26-nov-2026-before-any-phase-6-case-is-drawn-hans) and [its result](../../prereg/hans_e1_PREREG.md#phase-6--result-27-nov-2026-hans) |
| **Registered?** | Cap: pre-registered (E2). Direction split: exploratory (by cell, after the result). Depth check: pre-registered (verdict "NOT BETTER"); log-odds of path and depth: exploratory; continuity vs permanence: pre-registered (Phase 4, part A and its secondary outcome). Phases 5 and 6: pre-registered (Phase 6 verdict "not confirmed"); the s < 1 / s > 1 split: exploratory, after the result |
| **Author** | Hans |
| **Source** | `origin/hans_e2` @ `6d4fb77`: `notebooks/hans_e1/` (`depth_check.py`, `p4/`, `p5/`, `p6/`, `ttm_loader.py`, `warp_guide.py`, `p3_*`, `runpod_common.sh`) |
| **Review** | pending (T56, Hans) |

## Run

On a GPU; the case tables carry the cameras (see [07](../07_translation_downscaling/README.md#run)):

```bash
python -m vmem.experiments.run --config configs/e2_cap.yaml --set cases.table=<e2_cases.csv> --yes     # length cap
python -m vmem.experiments.run --config configs/e2c_fwd.yaml \
    --set cases.table=experiments/07_translation_downscaling/scripts/e2c_cases.csv --yes               # forward-only
bash experiments/08_scaling_ablations/scripts/p5/p5_vm.sh <step>                                       # Phase 5 (GCP VM)
bash experiments/08_scaling_ablations/scripts/p6/p6_runpod.sh <step>                                   # Phase 6 (RunPod)
```

Phases 5 and 6 use Time-to-Move guidance through the config's `model.loader`
([`scripts/ttm_loader.py`](scripts/ttm_loader.py)) and depth-warped guides
([`scripts/warp_guide.py`](scripts/warp_guide.py)). Their configs are `configs/p5_*.yaml` and `configs/p6_*.yaml`.
Runbooks: [`scripts/p5/p5_vm.md`](scripts/p5/p5_vm.md), [`scripts/p6/p6_runpod.md`](scripts/p6/p6_runpod.md).

The notebooks in [`notebooks/`](notebooks/) (`depth_check`, `p5_colab`, `p6_colab`, `p6_smoke_colab`) are how the
depth check, Phase 5 and the Phase 6 smoke run were made on Colab. `p6_colab` was drafted but never run: Phase 6 itself
ran on RunPod through [`scripts/p6/p6_runpod.sh`](scripts/p6/p6_runpod.sh), because Colab had no L4 and GCP then had an
L4 stockout.

> **Run record; reproduce at `origin/hans_e2` @ `6d4fb77`.** The notebooks are kept unmodified and expect the old
> `notebooks/hans_e1/` layout: `git worktree add ../at-src 6d4fb77`, then open `notebooks/hans_e1/<name>.ipynb`
> there ([docs/reproducibility.md](../../docs/reproducibility.md#ro-hans-notebooks)).

## Analyse

| Script | What it does |
|---|---|
| [`_shared/depth_check.py`](../_shared/depth_check.py) | the depth check: Depth Pro on first input frames, path ÷ depth vs path (`compare`) |
| [`scripts/p4/scripts/analyse.py`](scripts/p4/scripts/analyse.py) and the other [`p4/scripts/`](scripts/p4/scripts/) | Phase 4 exactly as registered: cohorts, object depth, the displacement measure, parts A–G |
| [`scripts/p5/p5_prepare.py`](scripts/p5/p5_prepare.py), [`p5_read.py`](scripts/p5/p5_read.py) | Phase 5 case rule, tables and registered read-out |
| [`scripts/p6/p6_prepare.py`](scripts/p6/p6_prepare.py), [`p6_media.py`](scripts/p6/p6_media.py), [`check_guides.py`](scripts/p6/check_guides.py), [`p6_read.py`](scripts/p6/p6_read.py), [`explore/explore_p6.py`](scripts/p6/explore/explore_p6.py) | Phase 6 slots, media, replacement rule, registered read-out, and the exploratory split |
| [`scripts/p3_prepare.py`](scripts/p3_prepare.py), [`scripts/p3_read.py`](scripts/p3_read.py) | Time-to-Move Phase 3 (not in the report; `p3_prepare` builds tables that Phase 6 reuses) |
| [`_shared/tower.py`](../_shared/tower.py), [`_shared/e2_diag.py`](../_shared/e2_diag.py), [`_shared/camera_units.py`](../_shared/camera_units.py), [`_shared/build_e2c_table.py`](../_shared/build_e2c_table.py), [`_shared/prepare_spare.py`](../_shared/prepare_spare.py), [`_shared/side_by_side.py`](../_shared/side_by_side.py) | shared with [07](../07_translation_downscaling/) |
| [`scripts/p6/draw_p6.py`](scripts/p6/draw_p6.py), [`extract_used_uids.py`](scripts/p6/extract_used_uids.py) | the Phase 6 draw, already made (`p6_draw_log.txt`); they audit the old folder, so run them at `6d4fb77` ([docs/reproducibility.md](../../docs/reproducibility.md#ro-draw-p6)) |

Phase 4 log: [`scripts/p4/log.md`](scripts/p4/log.md).

## Outputs

Hans's clips are on the team Drive (E2, E2C), the GCP VM `vmem-e3m` (Phase 5) and a RunPod volume (Phase 6), not in
the bucket. Phase 5's per-clip read-outs (`p5_<arm>_<case>_s0.csv` / `.json`), SAM 2 masks (`*_masks.npz`) and frame
sheets (`sheets/*.png`) stay on the team Drive in `hans_e1_ttm_p5_checks`; only the verdict and summary are in `results/`.

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and record the paths here.

## Results

| File | Origin | Matches report? |
|---|---|---|
| cap 2/15 vs 1/15; by cell 0/8 → 6/8, 3/4 → 0/4, fwd-only 1/8 | `e2_read.py`, `e2c_read.py`; text in the prereg's E2 result and E2C by cell | yes |
| [`results/depth_stats.csv`](results/depth_stats.csv) | Hans, from the team Drive (downloaded to `~/e3m_results/drive_results/`, 4 Dec 2026); the `depth_check.py` output behind the prereg's Depth check result (16 Nov; Depth Pro, first input frame). Depths only, no scores | the inputs match: 1,903 rows (one per archive case and subset; 5 cases appear in both subsets), `depth_p20` is the report's "20th percentile within the visible region", focal-estimate ratio median 1.14 as in the prereg. ρ −0.449 / −0.484, gain +0.035 [−0.003, +0.070] and the log-odds −1.35 / +0.26 match the report as the prereg records them (`depth_check.py compare`'s pasted output); they cannot be recomputed from this file alone, because `compare` joins Guangzhao's per-case scores (T44) |
| [`scripts/p4/analysis/phase4_results.md`](scripts/p4/analysis/phase4_results.md), [`phase4_results.json`](scripts/p4/analysis/phase4_results.json), [`g1_results.json`](scripts/p4/analysis/g1_results.json) | `p4/scripts/analyse.py`, 25 Nov (tier B) | yes: permanence gain −0.034 as reported; continuity gains 0.132 and 0.285 round to the report's +0.13 to +0.29 |
| [`results/p5_verdict.txt`](results/p5_verdict.txt), [`p5_verdict.csv`](results/p5_verdict.csv), [`p5_summary.csv`](results/p5_summary.csv) | Hans, from the team Drive folder `hans_e1_ttm_p5_checks` (downloaded to `~/e3m_results/drive_results/p5_checks/`, 4 Dec 2026); written by `p5_read.py` (file time 25 Nov). Per-case SAM 2 IoUs and in-place calls, no benchmark or judge scores | yes: in place ×1.0 4/12, `scale_15_over_Z` 5/12, `ttm_masked` 5/12, `ttm_masked_scale` 8/12 are the report's "requested camera … 4 cases, 15/Z alone 5, guidance alone 5, and the combination 8"; registered verdict "ttm_masked_scale carried to a confirmation phase" matches the prereg |
| [`results/p6_verdict.txt`](results/p6_verdict.txt) | Hans, from `~/e3m_results/p6/pod/p6/p6_verdict.txt` on his Mac (written 27 Nov 2026 by `p6_read.py` on the RunPod pod; tier A). Per-case judge scores redacted ([`docs/redactions.md`](../../docs/redactions.md)) | yes: mean +0.074, CI [−0.075, +0.226], 12 up / 7 down / 1 tied, n = 20 as reported; Wilcoxon p = 0.1868 rounds to the report's 0.19; `object_permanence_visible` −0.055 is the report's "fell by 0.055"; factor side < 1 +0.185 and > 1 −0.060 are the report's +0.185 and "lost 0.060"; verdict "not confirmed" matches the prereg. Not in the report: the guardrail on visible permanence (−0.055, needs ≥ −0.05) reads FAIL |

## Known issues

- See [`TODO.md`](../../TODO.md) for T18 (all): the report's Appendix A cites "Phases 3–4" for §7.2; it should be the
  depth check and Phase 4 (Time-to-Move Phase 3 is not used).
- `notebooks/p6_colab.ipynb` cell 6 does not parse: the notebook was drafted but never run (T48, answered). Phase 6
  ran on RunPod (see *Run*).
- The tier-A scores of Phase 6 are not comparable with tier-B numbers elsewhere ([`docs/evaluation.md`](../../docs/evaluation.md)).
