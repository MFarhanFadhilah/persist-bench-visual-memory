# DRAFT, NOT REGISTERED: E2-S: shrink-only depth scale (prepared 28 Nov 2026 by Claude Code for Hans)

**Status (28 Nov 2026, decided by Hans): E2-S and E2-S2 are NOT RUN: no compute budget before the report (due Monday 30 Nov). No draw, no clip, no GPU. Kept as a ready design for later work.**

*Becomes a registration only when Hans copies it into `PREREG.md` and commits it, before the draw.*

**Question.** Phase 6's exploratory split suggested that the 15 / Z_input camera scale helps when it SHRINKS the
camera move (factor < 1, n 11: +0.185 on hidden motion continuity) and hurts when it enlarges it (factor > 1, n 9:
-0.060); E2C pointed the same way (shrinking fixed long forward moves). On fresh static cases, does capping the
factor at 1, factor = min(1, 15 / Z_input), raise PersistBench's hidden-frame motion continuity for ReCamMaster where
it shrinks the camera, alone or with masked-start Time-to-Move, without lowering the visible-frame scores?

**Arms** (training-free; generation uses input-view information only, AGENTS.md rule 12):
- `x1.0`: plain ReCamMaster, requested cameras as given (regenerated in the same session).
- `shrink_15_over_Z`: every requested translation x min(1, 15 / Z_input) about the input camera's first pose,
  rotations unchanged (`camera_units.py`, as Phase 5's scale arm). For Z_input <= 15 the factor is 1 and the clip is
  the x1.0 clip by construction: it is not generated again; its scores are copied from x1.0 (`e2s_read.py`).
- `ttm_masked_shrink`: Time-to-Move tweak 3 / strong 7 with masked_start (`ttm_loader.py`), guides built by
  `warp_guide.py` on the Mac and drawn at the TRUE requested cameras; conditioning x min(1, 15 / Z_input).
Z_input = s x the median Depth Pro radial depth inside the INPUT frame-0 mask (`input_depth_all.py`), as Phase 6.
Settings exactly as Phase 6 (50 steps, CFG 5, 832x480, 81 frames, seed 0); no tuning on E2-S cases.

**Cases: 40 static cases + 12 spares, drawn by `scripts/draw_e2s.py` (seed 7) from input-only data.** Phase 6's
filters 1-7 unchanged (`draw_p6.py`: status ok, static with hidden frames, s in [0.5, 15] and not at the edge,
frame-0 mask usable and inside the image with the border fallback below 60, no Test video, no used video, one case
per video), with filter 6's used videos = every video in hans_e1, Phase 6's selection, spares and replacements
included (`scripts/used_cases.py`: 187 videos), and data/cases' dev / smoke / request_46. **Strata, factor side x
path:** shrink side (Z_input > 15): 16 long (path > 10) + 16 short, 4 + 4 spares; unchanged side (Z_input <= 15):
4 long + 4 short, 2 + 2 spares; category-balanced inside each stratum. A stratum short of cases is filled from the
other path stratum of the same factor side (logged), never across sides. *Pool after filters 1-6 (count only, 28 Nov 2026, no generator; 187 used videos and 14 Test videos excluded;
PersistBench's hidden frames):*

| stratum | cases | videos with a case here (upper bound) | videos with cases only here (lower bound) |
|---|---|---|---|
| shrink, long (Z > 15, path > 10) | 81 | 45 | 27 |
| shrink, short | 32 | 26 | 17 |
| unchanged, long (Z <= 15) | 23 | 17 | 5 |
| unchanged, short | 50 | 43 | 29 |

102 videos in all, 67 with a shrink-side case. Filter 7 keeps one case per video, so a stratum gets between its two
bounds; shrink-short (16 + 4 needed) may fall short and be filled from shrink-long, as the rule says.
Replacement rules (a) media, (b) guide's s at
the edge or > 5% from the draw's, (c) night/crowd from the input video (Hans): as Phase 6, decided before any clip,
listed in `e2s/e2s_replacements.csv`. Captions drafted by Claude Code from input frames, reviewed by Hans, committed
before any clip.

**Clips.** Shrink side: 32 x 3 arms = 96; unchanged side: 8 x 2 = 16; **112 finished clips**, one seed (0), one
RunPod A100 80GB, all arms of a case in one session (4 blocks of 10 slots; per block ttm first, then shrink, then
x1.0). Experiment `hans_e2_e2s`. Configs `e2s/e2s_x1.yaml`, `e2s_shrink.yaml`, `e2s_ttm_masked_shrink.yaml`;
runbook `e2s/e2s_runpod.md`.

**Scoring.** PersistBench's three metrics through `vmem.metrics.pipeline`, judge `qwen3vl-8b-local` (tier A, bf16 on
the A100 as Phases 3 and 6), one run per arm. Compared only between E2-S's own arms.

**Hidden frames, everywhere in E2-S:** PersistBench's own definition (model frames whose official input label is
< 0.3; `engine.py:161-171`), in the draw (`draw_e2s.py` replaces the case table's window with it), in the case tables
and tower.py checks (`e2s_prepare.py check` refuses any other window), and in the scores (the scorer's own). On the
archive this equals Phase 4's window in all 945 static cases (hans_e1 PREREG, Phase 4 amendment of 28 Nov 2026).

**Primary outcome** (Phase 6's). Hidden-frame motion continuity, no track = 0. **Primary population:** the 32
shrink-side cases, where the arms change the camera.

**Decision rule** (`e2s/e2s_read.py`, p3_read's functions), two comparisons, each at **one-sided alpha 0.025**
(Bonferroni over the two):
- A. `shrink_15_over_Z` - `x1.0`; B. `ttm_masked_shrink` - `x1.0`.
- **Confirmed** if the per-case difference is > 0 by a one-sided Wilcoxon signed-rank test (zero differences
  dropped) at 0.025 AND its mean > 0.
- **No harm** (each, mean per-case difference over the shrink-side cases): visible motion continuity, visible
  object permanence, visible appearance preservation each >= -0.05 (Phase 6's three guardrails).
- Verdict per arm: confirmed + no harm -> "<arm> confirmed"; confirmed + a guardrail fails -> "helps hidden frames,
  harms visible ones" (which); otherwise "not confirmed" (mean and 95% bootstrap interval).
**Secondary** (no verdict): both comparisons on all 40 cases; B on the unchanged side (masked-start guidance alone);
by path stratum; hidden permanence and appearance; tower.py camera-follow labels and their changes; same-session
check as Phase 6.

**Power** (exploratory, from Phase 6's 11 shrunk-factor differences of `ttm_masked_scale`, resampled; Hans's
`p6/explore` bootstrap rerun at alpha 0.025, 28 Nov 2026): n = 24: 0.64, 28: 0.71, **32: 0.78**, 40: 0.87. These
differences come from the TTM + scale arm, so they size comparison B; A (scale alone) was weaker in Phase 5's screen
(+0.061 iou_hidden vs +0.208), so A is likely underpowered at 32. The split itself was found after Phase 6's
result, so this is optimistic.

**Limits.** One seed. Tier A judge (lenient on permanence). Z_input only as good as s (the [0.5, 15] filter is Phase
5/6's). The guide is drawn at the true cameras while the conditioning is scaled. Filter 4b keeps small, central
objects. The shrink side has larger Z_input by construction, so A and B are tested on far objects only; the result
does not carry to near objects (where factor 1 leaves the camera unchanged).

**Budget.** ~112 clips at Phase 6's all-in rate (0.23 A100-hours per clip, $2.00/h): **~27 h, ~$54; cap $60.** Mac
work free. Stop rules as Phase 6 (watchdog, one GPU type).

## Variant E2-S2: two arms (for comparison; Hans to choose)
Everything above, minus the `shrink_15_over_Z` arm: **x1.0 vs ttm_masked_shrink** only.
- **One comparison, so one-sided alpha 0.05** (Phase 6's level; no Bonferroni). Primary population: the shrink side.
- On the shrink side `ttm_masked_shrink` is exactly Phase 6's `ttm_masked_scale` (factor 15 / Z < 1 there), so E2-S2
  is a confirmation of Phase 6's arm restricted to the cases where its scale shrinks the camera, decided before the
  draw from an input-only rule (Z_input > 15). On the unchanged side it is masked-start guidance alone (secondary).
- **Clips:** 32 + 8 cases x 2 arms = **80**. **Cost:** 80 x 0.23 A100-hours (Phase 6's all-in rate) + ~1 h =
  **~19.5 h, ~$39; cap $45.**
- **Power** (same exploratory bootstrap from Phase 6's 11 shrunk-factor differences, alpha 0.05): n = 24: 0.76,
  28: 0.81, **32: 0.86**, 40: 0.92. Optimistic: the split was found after Phase 6's result.
- If all 40 cases were drawn from the shrink side instead (no unchanged stratum), power at n = 40 would be 0.92 for the
  same 80 clips, but shrink-short has only 17-26 videos, so most extra cases would come from shrink-long; and nothing
  would check the arm where it leaves the camera unchanged.
- Code: `e2s_read.py --two-arm`; `E2S_TWO_ARM=1 bash e2s_runpod.sh ...` skips the shrink arm.
- What is given up: whether the scale alone (without guidance) helps. Phase 5's screen had it weak (5/12 vs 4/12 in
  place, +0.061 iou_hidden), and at n = 32 that comparison was likely underpowered anyway.
