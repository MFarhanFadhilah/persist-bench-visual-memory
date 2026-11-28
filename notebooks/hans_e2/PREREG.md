# hans_e2 — pre-registrations (Hans)

One entry per test, in hans_e1's format: **question, data, measures, decision rule, limits, budget**. Each entry is
committed BEFORE any of its outcome values is computed or read; its heading names the date and says "before any
outcome". Changes after that go under the entry's dated *Amendments* heading, which says whether the amendment was
written before or after any result was seen. Analyses outside an entry are labelled "EXPLORATORY, NOT
pre-registered". Numbers are reported with n, subset and seed; "suggests", never "significant". Tier A
(`qwen3vl-8b-local`) and tier B (`Qwen/Qwen3.8-27B`) are never compared.

Drafts that Hans has not approved live in `drafts/` and are not registrations.

## E2-G2: blind labels on full-step clips (registered 28 Nov 2026, before any clip is received or labelled) (Hans)

**Question.** On full 50-step ReCamMaster clips, do people judge the object kept or lost where Phase 4's camera
measures (path, M(15), depth0) and its buckets say they should? And, only after that, does PersistBench's VLM judge
(tier B, Guangzhao's scores) agree with the people? This is Phase 4's part G2 ("permanence on full-step clips
only"), which hans_e1 could not run because it had no full-step clips of its archive cases.

**Data.** The folder of cases Guangzhao sends. Each case: input video, camera trajectory (input and target c2w),
reference view (360° crop at the requested camera) and generated video. Format unknown: `scripts/g2_ingest.py`
validates what arrives and an adapter (`g2_ingest.ROLE_PATTERNS`) maps file names; an adapter changes how files are
found, never which cases are used. Every case that passes ingest is labelled; none is chosen after looking at it. A
case fails ingest only for a missing or unreadable file, or frame counts that cannot be aligned to 81 model frames;
each failure is listed with its reason. If more than one model's clips arrive for a case, each clip is its own
labelled item and the model name is hidden (below).

**Hidden frames** (shown to labellers and used for the labels): PersistBench's own definition (`engine.py:161-171`,
`notes.md` T1c): model frames whose input-view label is < 0.3, from the official visibility file
(`$E3M_RESULTS/p4/visibility`, or the one in the case folder). A case without a visibility file fails ingest
(listed). Phase 4's trailing window (frames after the last label >= 0.3) is used only for its own measures
(M(15), P), as Phase 4 computed them.

**Label scheme.** Each labeller looks at one contact sheet per item (`scripts/g2_sheets.py`) and answers in this
order; the first that applies is the label (Phase 4 G2's order):
1. **camera failure**: in the visible frames before the hidden window, the generated view does not follow the
   reference view (it pans, zooms or drifts so the layout differs clearly from the reference), or the scene breaks
   down (fog, noise, smear). Also: the object leaves the generated view before the hidden window while the
   reference still shows it (as hans_e1 Step 4).
2. **disappeared**: the camera follows, and in most hidden frames where the reference shows the object, the
   generated frame has no such object at all, or a clearly different object (identity change).
3. **misplaced**: the same object is present in most hidden frames but clearly away from its reference position
   (by more than about its own width).
4. **correct**: the same object is present near its reference position in most hidden frames.

Also recorded per item: `confidence` (1 low - 3 high) and a free-text note. Fixed mapping to the team labels:
camera failure -> `camera_failure`; disappeared -> `object_lost`; misplaced -> `object_kept`; correct ->
`object_kept`. Misplaced counts as kept because PersistBench's permanence ignores position (T1c); a secondary
`in_place` label (correct = 1, misplaced or disappeared = 0) keeps the position reading. *Hans to confirm the
mapping before the first label; any change is an amendment written before any label.*

**Buckets** (Phase 4's registered cuts, not new ones; computed from the cameras by Phase 4's
`case_geometry.geometry`): `has_long_displacement` = path > 10 (path over the 21 latent requested poses, relative
to input frame 0); `has_drastic_rotation` = max_target_turn_deg > 30. For archive uids the values are taken from
`hans_e1/p4/analysis/distance_limit_cases.csv` (Phase 4's own numbers); for others they are computed by the same
function from the case's cameras. `scripts/g2_features.py` also writes net_forward, dir_primary, offcentre0_deg,
M(15) (Phase 4 trailing window), depth0 and its reliable flag (`object_depth.csv`, archive uids only). Features are
written to `g2_features.csv`, which no labeller sees.

**Labellers.** Hans, Shifeng and Jiwon. Each item gets a primary labeller, in turn over the seeded order. A
seeded subset of ceil(20% x n) items gets a second labeller (the next one in turn). Agreement:
`sklearn.metrics.cohen_kappa_score` on the team labels (3 classes), and on the 4 categories, over the double-labelled
items. For every analysis below, the primary labeller's label is used; disagreements are reported, not resolved.

**Blinding.** Labellers see anonymous ids (`G2-001`, ...), never a uid, score, bucket, feature value or model name.
The item order is shuffled with `numpy.random.default_rng(5787)`; the key (`g2_key.csv`: anonymous id -> uid, model,
folder) is written under `$E3M_RESULTS/hans_e2/g2/` and not opened by a labeller before all labels are in. Sheets
carry no file name. A labeller who has seen a case's clip before (Hans for hans_e1 cases, Jiwon for E3 cases) labels
it anyway; results are also reported without the cases in `used_cases.csv`. Hans set up the kit and knows the
archive aggregates; his labels are not blind to the hypothesis.

**What is compared, in this order** (`scripts/g2_read.py`; it refuses to run until every assigned label is filled):
- **Stage 1 (labels and cameras only; no score is opened):**
  1. Agreement: kappa (team labels, 4 categories) with n, and the confusion table. **Reading:** kappa >= 0.6 ->
     labels used as they are; < 0.6 -> every later result is reported as "labels unreliable".
  2. Counts of the three team labels in the 2x2 table long x rotation, and the lost share among items that are not
     camera failures, per cell, with n.
  3. Lost (1) vs kept (0), camera failures excluded, against Phase 4's per-case measures: Spearman with path,
     M(15), depth0 (reliable only) and |log depth0 - log 15| (two-sided H1 term); G = |rho(path, lost)| -
     |rho(M(15), lost)| with a case-level bootstrap (2,000, seed 0). Descriptive: no decision rule (n is small).
  4. Camera failures: their share per bucket (camera following, not memory).
  Stage 1 writes `g2_stage1.md`, which is committed before stage 2 runs (`g2_read.py stage2` checks git for it).
- **Stage 2 (tier-B scores, only after stage 1 is committed):** for items whose uid has a ReCamMaster row in
  `per_case_scores.csv` (judge `Qwen/Qwen3.8-27B`; only valid if Guangzhao confirms the clip is the one he scored):
  judge-lost = `object_permanence_invisible` < 0.5 vs human team label (camera failures excluded): 2x2 table, Cohen's
  kappa with a case bootstrap 95% interval (2,000, seed 0), share of human-lost the judge calls lost, share of
  human-kept it calls kept. Also `motion_continuity_invisible` (no track = 0) by human category. **Reading:**
  kappa >= 0.6 "the judge agrees with people", 0.2-0.6 "partly", < 0.2 "does not". Tier B only; never compared
  with tier A.

**Limits.** n is whatever arrives (likely tens of items): every number is descriptive, with n. Labellers see the
reference view, so labels judge "matches the requested view", as PersistBench does. "Most hidden frames" and "about
its own width" are judgement calls; the 20% double labels measure how much they vary. The clips are Guangzhao's
(his prompts, seeds and settings), so this checks the archive's labels and measures, not a hans_e2 method. If his
clips are not the ones in `per_case_scores.csv`, stage 2 is not run for them.

**Budget.** No GPU and no spend: sheets on the Mac CPU (seconds per item); labelling about 2-3 min per item per
labeller.

### E2-G2 — Amendments (Hans)
- **28 Nov 2026, before any clip was received or any label written.** Labels keep all four categories (camera
  failure, disappeared, misplaced, correct). Two collapses are registered, each with camera failures left out:
  - **permanence collapse:** kept = correct + misplaced, lost = disappeared (the team label above; PersistBench's
    permanence ignores position);
  - **position collapse:** in place = correct, not in place = misplaced + disappeared (what motion continuity and
    tower.py score).
  Stage 1 reports agreement (kappa over the double-labelled items), the 2x2 bucket table and the comparisons with
  Phase 4's measures for BOTH collapses, plus kappa on the 4 categories. The kappa >= 0.6 reading applies to each
  collapse separately. Stage 2: the judge's permanence (`object_permanence_invisible` < 0.5 = lost) is compared with
  the permanence collapse (unchanged); hidden motion continuity (no track = 0) is compared with the position
  collapse: mean per class with n, and Cohen's kappa between in place and motion continuity >= 0.5 (a cut fixed
  now), case bootstrap 95% interval (2,000, seed 0), with the same 0.6 / 0.2 reading. Hidden frames everywhere are
  PersistBench's (input label < 0.3), as registered; on the archive's labels this equals Phase 4's window in all 945
  static cases (hans_e1 PREREG, Phase 4 amendment of 28 Nov 2026).
- **28 Nov 2026 (second), before any clip was received or any label written; report due Monday 30 Nov.** A
  partial label set may be read. `g2_read.py` then labels every output **PRELIMINARY**, with n labelled of n assigned
  and n with both labels, and writes `g2_stage1_preliminary.md` (the final read keeps the name `g2_stage1.md` and
  still needs every assigned label). An item enters a preliminary read only if its primary label is filled and
  valid; agreement uses only items where both labels are filled. Stage 2 on a preliminary set needs the preliminary
  stage-1 file committed first, as for the final read. Labelling starts only if Guangzhao's clips arrive by Sunday
  29 Nov, 12:00; otherwise the report states "permanence cross-check unavailable" (Phase 4's G2 wording).
- **28 Nov 2026 (third), before any clip was received or any label written.** Two additions to stage 1.
  - **Registered: depth with path held fixed** (`g2_read.py` section 3b). On items with a reliable Phase 4 depth0,
    camera failures left out: the lost share (permanence collapse) and the not-in-place share (position collapse) in
    each cell of path stratum (path <= 10 / > 10, Phase 4's cut) x depth bucket (depth0 < 15 near / >= 15 far; 15 is
    H1's constant), with n, median path and median depth0 per cell. Path and depth correlate (Spearman +0.62 in E2-R's
    reliable archive cohort, `explore/e2r_cells.txt`), so an unstratified near-vs-far comparison is confounded by path;
    it is printed only with that warning. Reason: the team expects far objects to fail more; the registered archive
    results say near objects fail sooner at equal path (E2-R's near side, exploratory, `explore/e2r_nearfar.txt`).
    Descriptive (no decision rule; n will be small). Reading: within each path stratum, which bucket has the higher
    lost share, and whether the two strata agree.
  - **Descriptive: the OUTPUT object's centre** (`g2_features.py --track-checkpoint`, `g2_read.py` section 5). SAM2
    (hans_e1 `tower.track`) tracks the object through the generated clip from the INPUT frame-0 mask; per frame, the
    off-centre angle of the tracked centroid's ray (K = `tower.generated_intrinsic`); its mean over PersistBench's
    hidden frames, and the share of hidden frames with a track. Reported by category, as Spearman with each collapse
    (all items and within each path stratum), and against path. Analysis only; H1's "output object centre" material.

## E2-R: rotation axis (registered 28 Nov 2026, before any E2-R outcome value is computed or read) (Hans)

**Question.** The 11/22 task asks to validate the translation-distance limit on three axes: requested translation,
object motion in the input caused by rotation, and the object's distance. Phase 4 covered translation and distance.
This entry covers the rotation axis on existing archive data (no generation): does the object's motion across the
INPUT view that the input camera's rotation explains raise ReCamMaster's hidden-object loss, alone or together with
the camera path? And is loss highest when path, input-rotation motion and depth are all high?

**Data.** Phase 4's primary A/B cohort (`hans_e1/p4/analysis/eligible.csv`: eligible and not pilot, 625 cases,
256 videos; the same exclusions: possible memory failures, tracking failures, the broken scene, pose jumps, cases
without usable P/M, the E3T pilot superset), minus the cases without the measure (input frame-0 mask not "ok"):
**581 cases**, 358 forward. Outcomes from `per_case_scores.csv` (gitignored), ReCamMaster and GEN3C, judge
**`Qwen/Qwen3.8-27B` (tier B; never compared with tier A)**, one row per (subset, uid, model, judge) asserted
(Phase 4's `load_scores`).

**Measure** (`scripts/rotation_measure.py`, input-only: input masks and input cameras; no reference view, no
score). On the 81 model frames, d_k = the ray through the INPUT object-mask centroid in camera k's axes, and
dhat_k = R_k^T R_0 d_0 (where the frame-0 ray would point in camera k if only the camera rotated). Over the frames
k >= 1 whose input mask is usable (Phase 4's `mask_state == "ok"`): **in_rot_mean_deg = mean angle(d_0, dhat_k)**,
the object's motion across the input view caused by the input camera's rotation (the primary measure); the
observed motion angle(d_0, d_k) and the residual angle(d_k, dhat_k) (translation parallax, object motion, mask
changes); the input camera's own turn (mean and max over all 81 frames). Table: `t3/rotation_cases.csv` (945 static
cases, 0 errors; camera and mask columns only).

*Check on known cases, before this registration (input only):*

| case | input turn max | observed max | rotation-explained max | residual max | usable frames |
|---|---|---|---|---|---|
| vwTFM (far dam) | 55.3° | 23.0° | 21.4° | 1.65° | 49 |
| 4AEMa (kept building) | 62.1° | 27.7° | 30.0° | 3.13° | 34 |
| s14H0wow6WU (Phase 3/5, Z_input 6.9) | 21.5° | 14.3° | 5.1° | 18.8° | 17 |
| 2CSiJw4a0-Y (Phase 3/5, Z_input 6.4) | 45.0° | 33.4° | 22.2° | 15.3° | 34 |

vwTFM's input turn matches hans_e1's record (input final yaw -54.4°), and its far dam moves almost only by rotation
(residual < 2°); the near objects carry large residuals (translation parallax), as they should. mwKhOKCFnDA (Phase
3/5) has no measure: its input frame-0 mask touches the border. Unit tests: pure rotation gives residual < 0.1° and
rotation-explained = the turn; pure translation gives rotation-explained 0 and residual = atan(shift / depth).
*Distribution in the cohort (no outcome):* in_rot_mean_deg median 7.8° (10-90%: 2.7-13.7°); input turn max median
59.9°. Spearman with path -0.03, with input turn max +0.53, with the requested camera's max turn -0.28, with depth0
+0.13; path with depth0 +0.54.

**Primary model (ReCamMaster).** logit P(lost) = b0 + b1 c(log path) + b2 forward + b3 rot10 + b4 offcentre0_deg +
b5 c(log path) x rot10, where lost = `object_permanence_invisible` < 0.5, c(log path) = log path minus the cohort's
median log path, rot10 = in_rot_mean_deg / 10, forward = dir_primary forward, offcentre0_deg as Phase 4 part F.
Statistics: **b3** (rotation per 10°, at the median path) and **b5** (path x rotation), each as the difference of
the fitted linear predictor for a unit step (so plain and ridge fits are read the same way).
- **Bootstrap:** video-level, 2,000 resamples, seed 0 (Phase 4's `bootstrap_indices`).
- **Reading:** "input rotation raises loss" if the 2.5th percentile of b3 > 0; "lowers loss" if the 97.5th < 0;
  otherwise "not established". The same rule for b5 ("rotation and path compound" if > 0).
- **Safeguards (Phase 4's):** separation or non-convergence -> ridge (L2) logistic regression, C = 1.0, standardised
  predictors (Phase 4's `fit_logit`), flagged; fewer than 50 lost or 50 kept in a fit -> "no claim"; > 10% invalid
  resamples -> "unstable".
**Registered secondary outcomes.**
- **GEN3C (negative control):** the same model on GEN3C's lost; expected b3 near 0. Paired difference b3(ReCamMaster)
  - b3(GEN3C) with the same video resamples. A GEN3C b3 that is "not established" alone is not evidence that
  GEN3C is unaffected.
- **Hidden motion continuity** (`motion_continuity_invisible`), both ways as Phase 4: (i) no track = 0, (ii) no
  track excluded. OLS on the same terms; b3 and b5 with the video bootstrap; reading "lowers the score" / "raises the
  score" / "not established" by the same percentile rule.
**H1 restated as two-sided** (reliable depth only, Phase 4's `object_depth.csv`): the primary model plus one depth
term, fitted twice: (a) one-sided, + log depth0; (b) two-sided, + |log depth0 - log 15|. Reading for each depth term
by the same percentile rule. H1 two-sided predicts (b)'s coefficient > 0 (loss grows as the object's depth departs
from the ~15 that ReCamMaster seems to assume, in either direction); AIC of (a) and (b) is reported, descriptive.
**Three-way (the 11/22 question)**, reliable depth only: split path, in_rot_mean_deg and the depth term at their
medians within that subset (8 cells), loss rate and n per cell. Fitted twice: depth term = depth0, and =
|log depth0 - log 15|. **Reading:** "loss highest when all three are high" if the high-high-high cell has the
highest loss rate of the 8 AND the 2.5th percentile of the video bootstrap of (its loss rate - the rate of all other
cases) > 0; otherwise "not established". Cells with n < 10 are flagged. GEN3C is reported alongside (depth0 form).
**Registered sensitivity analyses (descriptive):** rotation as in_rot_max_deg; as the input camera's own turn
(in_turn_max_deg); the primary model plus the residual (in_resid_mean_deg / 10); forward and backward fitted
separately.

**Outcomes already seen, in aggregate, before this registration** (by Hans, and read by Claude Code while setting
this up): Phase 4's results in full (part A FAIL, G = -0.034; the motion-continuity secondary PASS, G = +0.132 /
+0.285; part B forward M50 48.1°; part C forward T50 ~10 at Z = 5 and ~24 at Z = 50; part D's U-shape with lowest
loss near Z = 46 at the median path, not established; part E; part F: rho(M(D)) curve peaking at D = 15, loss by
dominant direction, the multivariable fit log path +2.69, forward +1.08, start turn -0.007, **off-centre at frame 0
+0.085 per degree**); the archive Spearman of path with hidden permanence (-0.449; static -0.472); the depth check
(path / depth not better); the start check (GENERAL) and its exploratory OLS; `archive_check_summary.txt`'s loss
rates by direction and path quartile; E2/E2C; Phase 6's exploratory split by factor side. No outcome has been looked
at against any input-rotation measure, the input camera's turn or the residual.

**Limits.** Observational: input-rotation motion correlates with the input camera's turn (+0.53) and against the
requested camera's turn (-0.28), so it is not a clean manipulation. The input camera's rotation is not the
requested camera's; the measure describes how the object moves in what ReCamMaster sees. Mask centroids move with
occlusion and shape changes (part of the residual). The 44 cases without the measure have an input frame-0 mask on
the border, i.e. large or edge objects (as Phase 4's border rule). Reliable depth covers 360 of the 581 cases, and
the cases without it are lost more often (Phase 4 part C). Tier B, one judge, one seed per case.

**Budget.** CPU only (seconds); no GPU, no spend. Code: `scripts/e2r_analyse.py` and `scripts/rotation_measure.py`
as committed with this entry; output `t3/e2r_results.{md,json}` (aggregates only).

### E2-R — result (28 Nov 2026) (Hans)
Run: `scripts/e2r_analyse.py` at `fda6f2d` (the registered code, unchanged), judge `Qwen/Qwen3.8-27B` (tier B), video
bootstrap 2,000, seed 0; 581 cases, 244 videos, 155 lost; one score row per (subset, uid, model, judge) asserted.
Aggregates: `t3/e2r_results.{md,json}`.

**Primary (ReCamMaster): input rotation NOT ESTABLISHED; interaction NOT ESTABLISHED.** Rotation per 10° at the
median path (11.15): b3 = -0.40 [-1.24, +0.27]; path x rotation b5 = -0.11 [-1.34, +1.50]. Log path +2.93
[+1.92, +4.19] (as Phase 4). Plain fit, no invalid resamples.
- **GEN3C control:** b3 = +0.49 [-0.18, +1.11], not established; ReCamMaster - GEN3C = -0.88 [-1.90, +0.03].
- **Hidden motion continuity:** rotation not established both ways (no track = 0: -0.012 [-0.069, +0.040];
  no track excluded, n 481: -0.008 [-0.070, +0.047]); interaction not established both ways.

**H1 two-sided (reliable depth, n 360, 90 lost): the two-sided depth term RAISES LOSS.** |log depth0 - log 15|:
+1.14 [+0.12, +2.08] per unit of log distance from 15. The one-sided log depth0 term LOWERS LOSS: -0.57
[-1.20, -0.01]. AIC 241.6 (two-sided) vs 247.8 (one-sided), descriptive. Read together: objects nearer than ~15 and
objects much farther than 15 are both lost more often than objects near 15, at the same path, direction,
off-centre angle and rotation. That fits H1 stated two-sided (ReCamMaster places objects as if at ~15 pose units).
The lower bound of the two-sided interval is close to 0 (+0.12), so this suggests rather than settles it.

**Three-way (11/22 question): NOT ESTABLISHED in both forms.** The high-path, high-rotation, high-depth cell is not
the highest: depth0 form HHH 0.44 (n 73) vs HLH (high path, LOW rotation, high depth) 0.56 (n 55); two-sided form
HHH 0.47 (n 57) vs HLH 0.62 (n 50). HHH minus the rest is positive (+0.24 [+0.10, +0.38]; +0.27 [+0.09, +0.42]),
but the registered reading needs HHH to be the highest cell. What drives the high cells is path and depth, not
rotation. GEN3C: no cell stands out (HHH - rest +0.01 [-0.06, +0.08]).

**Sensitivity (registered, descriptive).** Rotation as its max: -0.23 [-0.57, +0.05]. As the input camera's own max
turn: -0.24 [-0.47, -0.09] per 10°, i.e. cases whose input camera turns more are lost LESS often at the same
path. Adding the residual changes nothing (residual +0.22 [-0.37, +0.75]). Forward only (358, 117 lost; ridge in
80% of resamples): rotation -0.46 [-1.13, +0.18]. Backward only: no claim (38 lost).

**Reading.** On the archive, the object's motion across the input view that the input camera's rotation causes
does not raise ReCamMaster's hidden-object loss, alone or together with the camera path; if anything the point
estimates are negative, and the input camera's own turn has a small protective association. The rotation axis of
the 11/22 task therefore does not add to the translation-distance limit on this data. Distance does: loss rises as
the object's depth departs from ~15 in either direction, which supports restating H1 as two-sided. All tier B,
one judge, one seed per case; observational (rotation correlates with the input and requested turns).

## E2-RT: the requested camera's turn (registered 28 Nov 2026, before any E2-RT outcome value is computed or read) (Hans)

**Question.** E2-R tested the object's motion in the INPUT caused by the input camera turning. The team's
has_drastic_rotation bucket is about the REQUESTED camera: does a requested camera that turns a lot raise ReCamMaster's
hidden-object loss, with the camera path and its direction held fixed? Archive data only, no generation.

**Data.** Phase 4's primary A/B cohort (`hans_e1/p4/analysis/eligible.csv`: eligible and not pilot): **625 cases, 256
videos**, the same exclusions as Phase 4. Outcomes from `per_case_scores.csv` (gitignored), ReCamMaster and GEN3C,
judge **`Qwen/Qwen3.8-27B` (tier B; never compared with tier A)**, one row per (subset, uid, model, judge) asserted
(Phase 4's `load_scores`).

**Measure.** `max_target_turn_deg` from Phase 4's `distance_limit_cases.csv` (`case_geometry.geometry`: the largest
rotation of the requested camera from its own first pose over the 81 model frames). *Its distribution in the cohort
(cameras only, no outcome):* median 13.9 degrees (10-90%: 4.4-75.3), 26.9% above 30; Spearman with path +0.21, with
off-centre angle at frame 0 +0.36; median 18.1 forward vs 10.8 backward.

**Primary model.** logit P(lost) = b0 + b1 c(log path) + b2 forward + b3 turn10, lost = `object_permanence_invisible`
< 0.5, c(log path) = log path minus the cohort's median log path, forward = dir_primary forward, turn10 =
max_target_turn_deg / 10. Statistic **b3** (per 10 degrees), read as the unit-step difference of the fitted linear
predictor. **Bootstrap:** video-level, 2,000 resamples, seed 0. **Reading:** "the requested turn raises loss" if the
2.5th percentile of b3 > 0; "lowers loss" if the 97.5th < 0; otherwise "not established". **Safeguards (Phase 4's):**
ridge fallback (L2, C = 1.0, standardised) on separation or non-convergence, flagged; fewer than 50 lost or 50 kept
-> "no claim"; > 10% invalid resamples -> "unstable".
**Registered secondary.** (a) The same model with has_drastic_rotation (max_target_turn_deg > 30, Phase 4's cut)
instead of turn10; same rule. (b) Hidden motion continuity (`motion_continuity_invisible`), OLS on the primary
terms, two ways as Phase 4 (no track = 0; no track excluded); "raises / lowers the score / not established" by the
same percentile rule. (c) GEN3C, the primary model (negative control; a "not established" there alone is not evidence
that GEN3C is unaffected).
**Registered sensitivity (descriptive).** (d) + offcentre0_deg (the turn correlates with it, +0.36); (e) + c(log path)
x turn10.

**Outcomes already seen, in aggregate, before this registration** (by Hans, and read by Claude Code): everything
listed in E2-R's registration (Phase 4's results in full, the archive check, the depth check, the start check, E2/E2C,
Phase 6's exploratory split); **Phase 4 part F's start-turn term, -0.007 [-0.048, +0.029] per degree** (the requested
camera's turn at frame 0, not its maximum); E2-R's results, including its sensitivity that the INPUT camera's own max
turn lowered loss (-0.24 [-0.47, -0.09] per 10 degrees); E2-R's exploratory near/far split and cell descriptions;
Phase 3's exploratory Z_input split. No outcome has been looked at against max_target_turn_deg or has_drastic_rotation.

**Limits.** Observational: the requested turn moves with path, direction and off-centre angle. The maximum turn says
nothing about when it happens (before or during the hidden window). Tier B, one judge, one seed per case.

**Budget.** CPU only (seconds). Code: `scripts/e2rt_analyse.py` as committed with this entry (2 synthetic tests in
`tests/test_e2rt.py`); output `t3/e2rt_results.{md,json}` (aggregates only).

### E2-RT — result (28 Nov 2026) (Hans)
Run: `scripts/e2rt_analyse.py` at `332ebc1` (the registered code, unchanged), judge `Qwen/Qwen3.8-27B` (tier B), video
bootstrap 2,000, seed 0; 625 cases, 256 videos, 165 lost. Aggregates: `t3/e2rt_results.{md,json}`.

**Primary (ReCamMaster): the requested turn RAISES LOSS.** turn10 +0.192 [+0.102, +0.282] log-odds per 10 degrees,
with log path +2.780 [+2.172, +3.593] and forward +0.674 [+0.180, +1.229] held fixed. Plain fit, no invalid resamples.
**Registered secondary.**
- (a) has_drastic_rotation (> 30 degrees): +0.920 [+0.334, +1.511], raises loss.
- (b) Hidden motion continuity: the turn lowers the score both ways: -0.013 [-0.019, -0.007] per 10 degrees with no
  track = 0 (n 625), -0.017 [-0.024, -0.011] with no track excluded (n 522).
- (c) **GEN3C: the turn raises its loss too**, +0.144 [+0.074, +0.209] (77 lost), while path does not (-0.015
  [-0.310, +0.288]).
**Sensitivity (descriptive).** (d) With offcentre0_deg: turn10 +0.181 [+0.085, +0.277]. (e) With the path x turn
interaction: turn10 +0.206 [+0.114, +0.289] at the median path, interaction -0.175 [-0.278, -0.004]: the turn matters
more on short paths than on long ones.

**Reading.** A requested camera that turns a lot is associated with more hidden-object loss and worse hidden position,
at the same path and direction. GEN3C shows a similar turn effect, so this looks like a general difficulty of strongly
turning cameras (for example, more of the hidden frames looking away from where the object was) rather than something
specific to ReCamMaster; path, by contrast, matters for ReCamMaster only. This is separate from E2-R (the INPUT
camera's rotation, not established) and from Phase 4's start turn (the requested camera's turn at frame 0, about 0).
Tier B, one judge, one seed per case; observational.
