# DRAFT, NOT REGISTERED: Phase 6 confirmation of `ttm_masked_scale` on fresh cases (Hans)

> Status: draft for Hans's review (written 26 Nov 2026). It becomes the registration only when it is copied into
> `notebooks/hans_e1/PREREG.md` and committed. No Phase 6 case has been drawn and no Phase 6 clip generated.
> The open questions are settled (26 Nov 2026); the order is: register, then draw, then amend with the drawn uids.

## Phase 6: depth-matched camera scale + masked-start guidance, confirmation on PersistBench (registered <date>, before any Phase 6 case is drawn) (Hans)

**Order.** This registration (the filters, the draw rules and seed 6) is committed to `PREREG.md` BEFORE
`draw_p6.py` runs. The drawn uids (selection and spares, with the draw log's sha256) then go into a dated entry under
*Phase 6 — Amendments*, committed before any Phase 6 caption, guide or clip. The draw scans hans_e1 files for used
cases, so no Phase 6 uid is written outside `p6/` before it runs.

**Question.** On 20 fresh static cases, does `ttm_masked_scale` (the arm the Phase 5 screen carried) raise
PersistBench's hidden-frame scores for ReCamMaster, without lowering its visible-frame scores? Phase 5 was a screen
(12 known Phase 3 cases, 1 seed, step-10 previews, tower.py as a proxy). This is the confirmation: fresh cases,
finished 50-step clips, PersistBench's own metrics.

**Arms** (training-free; generation uses input-view information only, AGENTS.md rule 12):
- `x1.0`: plain ReCamMaster, requested cameras as given (translation scale 1.0).
- `ttm_masked_scale`: Time-to-Move tweak 3 / strong 7 with `masked_start: true` (`ttm_loader.py`), guided by
  `warp_guide.py` guides built for these cases (input frames, input cameras, Depth Pro on input frames), drawn at the
  TRUE requested cameras; the camera conditioning given to ReCamMaster has every translation multiplied by
  15 / Z_input about the input camera's first pose, rotations unchanged (`camera_units.py --scales-json`, as Phase 5).
  Z_input = s x the median Depth Pro radial depth inside the INPUT frame-0 mask (`p4/scripts/input_depth_all.py`).
  Settings exactly as Phase 5; no tuning on Phase 6 cases.

**Cases: 20 static cases + 6 ranked spares, drawn by `p6/draw_p6.py` (seed 6) from input-only data.**
The draw reads `$E3M_RESULTS/p4/input_depth_all.csv` (all 945 static cases of the distance-limit table) and refuses
to run unless that table has >= 945 rows and its log shows the run finished. Filters, in order, each logged with
the count removed (`p6/p6_draw_log.txt`):
1. **status ok**: no `error`; s, mask_frac and the Depth Pro median present.
2. **static with hidden frames**: subset static, n_hidden >= 1 and a hidden window in
   `p4/analysis/distance_limit_cases.csv` (the official window: frames after the last frame whose `view_0_visibility`
   is >= 0.3, as `data/cases/README.md` defines it; only `subset, uid, video, hidden_frames, n_hidden` are read).
3. **s in [0.5, 15] and not at the edge of its fit range** (the CSV's own `scale_at_edge`).
4. **frame-0 mask usable**: mask area 0.5%-40% of the frame, a finite Depth Pro median inside it, Z_input > 0.
   4b. **frame-0 mask inside the image**: `frame0_state == "ok"` (the input frame-0 mask touches no image border;
   the rule of `input_depth_all.py`'s `usable` flag, as Phase 4). **Fallback:** if fewer than 60 cases would remain
   after all seven filters, border masks are allowed (`frame0_state` in {ok, border}; tiny or empty masks stay out)
   and the log says so. The fallback is decided from counts alone, before the seeded generator is created.
5. **not from a Test video** (`data/cases/test_candidates.csv`), following Phase 3 ("none from a Test video"): E4's
   cases stay untouched.
6. **not from a used video**: a source video (YouTube id) is excluded entirely if ANY of its cases appears in an
   earlier hans_e1 study (Phase 0/1/2/3/4/5 selections, alternates and replacements, G1, E2 / E2C / S1 / Step 4 /
   Step 5 lists, every case named in the hans_e1 code, configs, notes and notebook sources) or in
   `data/cases/dev.csv`, `smoke.csv` or `request_46.csv` (whose static rows are the E3T pilot that suggested
   D = 15). The files read are listed in the log. The earlier lists that carry score columns
   (`e2c_selection.csv`, `short_path_failures.csv`, `step5_results/step5b_screen.csv`) are never opened by the
   draw: `p6/extract_used_uids.py` copied their `uid` column once (pandas `usecols=["uid"]`, no other column loaded)
   to `p6/used_uids/<name>.txt`, and `draw_p6.py` reads only those copies. On the Mac count of 26 Nov 2026
   (before the depth filters), this removes 129 of the 322 static videos, leaving 392 cases in 193 videos.
7. **one case per source video** (the YouTube id in the uid): one per video, picked by the seeded generator.
Then a seeded draw (`numpy.random.default_rng(6)`): 20 cases stratified as evenly as possible across the categories
present (the uid prefix: each category gets the same count unless it runs out; the remainder goes to categories in
a seeded order), ranked by a seeded shuffle; then 6 spares, drawn the same way from the rest, ranked 1-6.
Outputs `p6/p6_selection.csv`, `p6/p6_spares.csv` (uid, category, video_id, s, z_input, factor = 15 / z_input,
mask_area, rank). Rerunning gives the same files. No score enters the draw.

- **Replacement, input-only reasons only, decided before any clip of that case:** a case is replaced by the
  best-ranked unused spare of its category (if none: the best-ranked unused spare) if (a) its media are not in the
  archive or `prepare_spare.py` / the scoring dataset's `check()` fails; (b) its guide's depth-scale fit
  (`warp.json`) is at the edge of its range, or its `depth_scale` differs from the draw's s by more than 5%
  (`input_depth_all.py --check-ttm`); (c) its input frames show a night or crowd scene (Hans, from the input video
  only; the Phase 0 rule for guided arms). Every replacement is listed with its reason in
  `p6/p6_replacements.csv`.
- **Prompts:** a caption per case drafted by Claude Code from the input video's frames only, reviewed by Hans,
  committed before any Phase 6 clip (as E2C and Phase 3).

**Clips.** One seed: 20 cases x 2 arms x seed 0 = 40 finished 50-step clips, 832x480, 81 frames, on a Colab L4
(~33 min per clip: ~22 h of generation over 2-3 resumable sessions). All generation first, then scoring.
Experiment `hans_e1_ttm_p6`. Budget: ~55 of the 77 Colab units left (generation ~46, guides / scoring / checks the
rest; the scoring cost per clip is measured by the Phase 6 smoke test first). **Why one seed:** two seeds (80 clips)
would need ~90-100 units (2 x ~46 for generation, plus scoring), more than the 77 available.

**Scoring.** PersistBench's own three metrics through `vmem.metrics.pipeline`, judge `qwen3vl-8b-local` (tier A;
never compared with tier B or the paper's numbers), served by vLLM in fp8 on the same L4 (settings as the smoke
test found to work), one run per arm, on a scoring dataset built from the 20 cases with `vmem.data.scoring_dataset`
(`build_cases` + `write_index` into a new folder). tower.py runs on every clip as a cross-check.

**Unit of analysis.** The case (one seed, so one clip per case and arm).

**Primary outcome** (as Phase 3). Hidden-frame motion continuity (`motion_continuity_invisible`), with a missing
value (no track in the hidden frames, i.e. the object was not found) counted as 0.

**Decision rule** (`p6/p6_read.py`, reusing `p3_read.py`'s functions with arms `x1.0`, `ttm_masked_scale` and
seed 0):
- **Confirmed** if the per-case difference (ttm_masked_scale minus x1.0) of the primary outcome is greater than 0 by
  a one-sided Wilcoxon signed-rank test at alpha 0.05 (zero differences dropped), AND its mean is > 0.
- **No harm** (each must hold, case means):
  - mean visible-frame motion continuity difference >= -0.05;
  - mean visible-frame object permanence difference >= -0.05;
  - mean visible-frame appearance preservation difference >= -0.05.
  A guardrail metric missing for a case in one arm is averaged over the cases where both arms have it, and the count
  is reported (as decided for `p3_read.py` before Phase 3).
- **Verdict:** confirmed and no harm -> "ttm_masked_scale confirmed"; confirmed but a guardrail fails -> "helps
  hidden frames, harms visible ones" (name which); not confirmed -> "not confirmed" (report the effect and its 95%
  bootstrap interval over cases).

**Secondary outcomes** (reported, not part of the verdict; as Phase 3):
- hidden-frame object permanence and hidden-frame appearance preservation (null reported as missing, with counts);
- per clip, a camera-follow label from tower.py, for both arms: **kept** (present_hidden >= 0.5 and
  iou_hidden >= 0.15); **camera failure** (not in place and iou_visible < 0.3); **lost** (not in place,
  iou_visible >= 0.3); the table of label changes from x1.0 to ttm_masked_scale;
- the same results split by category and by factor (15 / Z_input > 1: camera moves enlarged; < 1: shrunk).

**Limits.**
- **Where 15 comes from.** The constant was fixed before any Phase 4 outcome was read: it is hypothesis H1 (ReCamMaster
  renders as if objects sat at ~15 pose units), from the E3T pilot ("the pilot suggested D = 15"; its cases, the
  static rows of `data/cases/request_46.csv`, were excluded from Phase 4 parts A and B and their videos are excluded
  here by filter 6; the E3O scenes were H1's geometry check in G1). Phase 4 registered it as the predictor M(15)
  (a780aa7, before any outcome value was read) and tested it there; it was not tuned on Phase 4's outcomes.
  Phase 4's later exploratory rho(D) curve also peaked at D = 15 (the wording in the Phase 5 registration), which
  agrees with H1 but is not its source. Phase 6 cases are fresh for generation (no hans_e1 clip, guide or tower.py
  check, and no case from a video used before).
- One seed (Phase 3 had two; two would not fit the budget): case-level noise and seed noise are not separated.
- **Small-object skew.** Filter 4b drops objects whose frame-0 mask touches the image border; large objects and
  objects near the frame edge are the ones most likely to touch it, so the cases lean towards smaller, more central
  objects than the static population. The log reports how many filter 4b removed (and whether the fallback was used);
  the result holds for that kind of case and may not carry over to large or edge objects.
- Static scenes only; tier A judge (8B), lenient on permanence, so permanence is secondary.
- Z_input is only as good as s. The [0.5, 15] filter on s (filter 3) was first noticed post hoc in Phase 4 (s x
  Depth Pro vs triangulation, Spearman 0.92 on the 9 reliable cases inside the range), pre-registered as a filter in
  Phase 5, and is inherited here unchanged; within the range, s still has its own error.
- The guide is drawn at the true cameras while the conditioning is scaled; the two may disagree (part of the arm).

### Phase 6 — Amendments (Hans)

(none)

---

## Decisions taken on this draft (26 Nov 2026; delete this section when registering)

- Exclusion by source video, not uid; the "no Test video" filter kept, following Phase 3; score-bearing lists read
  only as uid-only copies (`p6/extract_used_uids.py`); the provenance of 15 stated (fixed before Phase 4 outcomes as
  H1, registered and tested in Phase 4 at a780aa7, not tuned; amendment under Phase 5 in `PREREG.md`).
- Frame-0 rule: `frame0_state == "ok"` required (filter 4b), with the border fallback below 60 cases.
- Order: register (rules + seed) -> draw -> amendment with the drawn uids -> captions, guides, clips.
- One seed (seed 0), 20 cases x 2 arms: two seeds ~90-100 units (2 x ~46 generation + scoring) > 77 available.

## Checklist: remaining steps (planned, not built)

Times are estimates; units on a Colab L4 at ~2.1 units/h (Phase 5: 7 h ~ 15 units).

- [ ] **0. Depth job finishes.** `input_depth_all.py` stopped at 266 of 945 rows (26 Nov, ~02:46) and was
      restarted; it skips done uids. Its log counts the cases to do: 942 = 945 minus 3 done before the first start,
      so the finished CSV has 945 rows and the draw's 945-row check is correct. ~679 cases x ~64 s on MPS ~ 12 h. Then run it once with
      `--check-ttm <Phase 3 guides>` (the 5% check against the Phase 0/3 guides).
- [ ] **1. Register**: this draft into PREREG.md (without the decisions section and this checklist), commit, push,
      BEFORE the draw. 10 min.
- [ ] **2. Draw.** (`p6/used_uids/*.txt` already written by `extract_used_uids.py`, 26 Nov.)
      `python notebooks/hans_e1/p6/draw_p6.py` -> `p6_selection.csv`, `p6_spares.csv`,
      `p6_draw_log.txt`; Hans reads the log (filter 4b count, fallback or not); then a dated amendment under
      *Phase 6 — Amendments* listing the 20 + 6 uids and the log's sha256, committed with the three files, before
      any caption, guide or clip. < 1 min to run, 15 min to review.
- [ ] **3. Media prep** (Mac, CPU): `prepare_spare.py` for the 20 + 6 cases from the archive (prepared media under
      a new `data/static/<uid>/`, as Phase 3's spares), then the scoring dataset (`vmem.data.scoring_dataset`
      `build_cases` + `write_index` + `check`, into `~/pb_p6_dataset`). Replacement rule (a) applied here. ~1-1.5 h.
- [ ] **4. Captions** drafted by Claude Code from input frames only (`extract_first_frames.py` -> frames, then a
      caption per case in `p6/p6_captions.csv`, in the format of `p3_captions.csv`), for Hans's review. ~1 h to
      draft + Hans's review; committed before any clip.
- [ ] **5. Case tables and the factor table**: `p6/p6_prepare.py` (adapting `p5/p5_prepare.py`: `table` from the
      prepared media + `p6_captions.csv`; `scaled` with factor = 15 / z_input from `p6_selection.csv`, cameras under
      `<data>/p6_scaled/<uid>/`; `check`; `registry`) + `p6/test_p6_prepare.py`. ~2 h to build and test.
- [ ] **6. Guides** on the Mac with Depth Pro on MPS, after the depth job ends: `warp_guide.py build` per case into
      `<data>/ttm/<uid>/`, then the gate (rule (b): `scale_at_edge`, depth_scale vs the draw's s within 5%; replace
      and redo 3-6 for a replaced case). Depth Pro runs on 21 input frames per guide: at the depth job's ~60 s per
      frame on MPS, ~20 min per case, ~7-9 h for 26 cases (alternative: build them on the Colab L4, ~2 min per case,
      ~1 h, ~2 units).
- [ ] **7. Bundle**: `hans_p6.tar` (`data/static/`, `data/ttm/`, `data/p6_scaled/` for the 20 cases + any
      replacements) and `hans_p6_dataset.tar` (the scoring dataset), copied to `MyDrive/vmem_e3m/`. ~20 min.
- [ ] **8. `p6/p6_colab.ipynb`** (adapting `p5_colab.ipynb` + `p6_smoke_colab.ipynb`), with configs
      `p6/p6_x1.yaml` and `p6/p6_ttm_masked_scale.yaml` (no `stop_after`), generation resumable from Drive:
      - Session 1: setup ~25 min + `x1.0`, 20 clips ~11 h (or split over two sessions);
      - Session 2: `ttm_masked_scale`, 20 clips ~11.5 h;
      - Session 3: tower.py on 40 clips (~1 h) + scoring both runs (time per clip from the smoke test; the judge
        setup ~30 min) + `p6_read.py`.
      ~22 h generation + ~3-5 h checks and scoring: ~55 units. ~3 h to build.
- [ ] **9. `p6/p6_read.py`** (the registered rule via `p3_read.py`'s `case_means` / `paired` / `wilcoxon_greater` /
      `bootstrap_ci` / `verdict` / `camera_table`, with arms `x1.0`, `ttm_masked_scale`, seeds (0,), N = 20) +
      `p6/test_p6_read.py` on synthetic results. Committed before any Phase 6 clip. ~1.5 h.
