# TODO

Tag `v1.0-report` only when every item here is checked or explicitly marked won't-do.

Each item has a stable ID. The same ID appears inline, in the README where the gap is, as
`> **TODO T## (owner):** …` or as a Results-table row `TODO T## — requested from <owner>`.
Find them all with `grep -rn "TODO T" .`.

Owners: Hans = Muhammad Farhan Fadhilah · Jiwon = Jiwon Jeong · Shifeng = Shifeng Hong.

T50 is not used: Hans's Phase 4 pre-registration already names a statistic T50(Z).

## Handoff (Hans, 4 Dec)

Hans's part is complete. Everything needed from his side is committed on this branch; `~/e3m_results` on his Mac
is a local working copy only, not a source anyone else needs. His clips stay where they are (see T26).

- **Handed off:** T08, T09, T57 (the deck: whoever maintains the Google Slides) · T56 (Hans's READMEs: to the
  reviewers of T54 and T55) · T28 (whoever tags `v1.0-report`) · T26, Hans's part (his clips stay on the team Drive and
  the RunPod volume)
- **Waiting on others:** T44 (Guangzhao He's reply) · T27 (the team's decision) · T25 (whoever tags last)
- **Won't do (Hans's call; the report is left as is):** T22, T24, T29, T31
- **To Jiwon:** T07 and T11 (were Hans + Jiwon), Hans's rows of T18 and T19, and the edit in T21

## Hans

### Result files
- [x] **T49** (Hans) — §7.2–7.3 result files: `depth_stats.csv`, `p5_verdict.txt` / `.csv`, `p5_summary.csv` (team Drive) and `p6_verdict.txt` (Mac) are in `experiments/08_scaling_ablations/results/`; every number checks against the report. The depth check's ρ values cannot be recomputed from `depth_stats.csv` without Guangzhao's scores (T44); they stand as the prereg's pasted output
- [x] **T35** (Hans) — `e2c_readout.csv` is in `experiments/07_translation_downscaling/results/` and matches Table 3, §7.1 and the curved-roof example. §6.2's per-case count 8 / 8 / 2 had no rule behind it (tallied 30 Nov from per-cell totals, before the file was downloaded); 5 improved / 8 unchanged / 5 worse under the in-place-seed rule; the AI-made §6.2 edit was reverted on 4 Dec, so the report still prints 8 / 8 / 2 until it is fixed by hand (T60) (same criterion as Table 4): `experiments/07_translation_downscaling/scripts/e2c_per_case.py` → `results/e2c_per_case.csv`. The deck: T57

### Figures & media
- [x] **T29** (Hans) — won't do: not done by Hans; the join stays as the 06 README describes it. Fig. 6 reads `archive_camera_paths_scored.csv`, i.e. the score-free `archive_camera_paths.csv` joined with Guangzhao's `per_case_scores.csv` by `archive_scores.py`; the scored file must not be committed (see T44) — document the join and the data request in `experiments/06_path_length_archive/README.md`
- [ ] **T08** (whoever maintains the Google Slides deck; handed off by Hans) — the deck `Final Project Presentation.pptx` is 101 MB, above GitHub's 100 MB limit and the 5 MB rule, so it is not committed. Needed: a PDF export with the GIFs flattened (< 5 MB) → `report/`, and the `.pptx` itself in the media home (T26); slide images not in any branch → `report/figures/`
- [ ] **T09** (whoever maintains the Google Slides deck; handed off by Hans) — the GIFs of slides 5, 19 and 20 → host externally (GitHub attachments) and link them from `README.md`

### Answers needed
- [ ] **T44** (waiting on Guangzhao He; Hans asked) — permission to publish Guangzhao's per-case benchmark scores: awaiting Guangzhao's explicit reply. His public release has only per-model aggregates (leaderboard `scores.csv`) and the case IDs (`benchmark_cases.json`), which need no permission; the per-case reports are only hashed in `audit.json`, not published (checked by Hans, 4 Dec 2026). Until he replies they are redacted in place (`[redacted: per-case PersistBench score, pending permission (T44)]`) in `prereg/E3M.md`, `configs/e3_maps.yaml`, `data/cases/contrast_cases.csv`, `human_check_40.csv`, `selection_manifest.csv`, and Hans's `e2c_selection.csv` and `short_path_failures.csv` — the list is in [`docs/redactions.md`](docs/redactions.md). Also confirm the classes derived from his scores, which are kept: `pool` (positive / negative / partial) in `data/cases/dev.csv`, `test_candidates.csv`, `smoke.csv`, `e3_pairs.csv` and Hans's `*_cases.csv`; `csv_success`, `other_models_succeeding` and the `why_not` labels — unblocks T45

### Report fixes
- [x] **T22** (Hans) — won't do: not done by Hans; the current §3.2 makes no annotation claim. §3.2: report the inter-annotator and judge kappa, or remove / soften the §3.2 annotation claim if the blind labelling was never done
- [x] **T24** (Hans) — won't do: not done by Hans; the `\todo` stays (the case-study numbers are seed 0, E3P's are seeds 1 and 2: `prereg/hans_e1_PREREG.md` lines 99–124 and 434, `prereg/E3P.md` lines 28–32). §6.2: reconcile the case-study paragraph with E3P (which runs?) — `\todo` at `report/main.tex:635`
- [x] **T25** (whoever tags last; waiting) — Reproducibility line: add the repo URL and the `v1.0-report` tag — `\todo` at `report/main.tex:943` **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [ ] **T57** (whoever maintains the Google Slides deck; handed off by Hans) — the deck still says 8 / 8 / 2 per case on slide 19 and in slide 23's notes; change it to 5 improved / 8 unchanged / 5 worse (§6.2, T35) before the PDF export (T08)
- [x] **T58** (Hans) — the current report source is this branch's `report/main.tex`. The PDF with a different §6.2 ("these two counts measure different quantities") and §7.3 ("decreased by 0.055, exceeding the −0.05 limit") was an older build (4 Dec, 00:39) of the same source, which was edited before the 01:56 rebuild. `report/README.md` now says this branch's `report/` is the only copy to edit. Whether to restore any of the older sentences is Hans's call; until then the `p6_verdict` guardrail note in `experiments/08_scaling_ablations/README.md` stays ("Not in the report")
- [x] **T31** (Hans) — won't do: not done by Hans; `report/README.md` is left as is. `report/README.md`: figure numbering is stale ("Figure 2" = following-by-block, now Figure 4), and its build notes should say the deck stays out of git (T08)
- [x] **T60** (Hans) — §6.2 `main.tex:656`: the per-case count (8 / 8 / 2, no rule behind it) was reverted to the human text; write the 5 / 8 / 5 fact by hand — see [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) R2 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T64** (Hans) — §7.3: optionally state that visible permanence (−0.055) fails the registered −0.05 guardrail — see [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) F1 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T65** (Hans) — §6.2 `main.tex:635`: the red "[TO DO for next review …]" note still prints; resolve or remove it by hand — see [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) §2 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**

### Reviews
- [x] **T56** (the reviewers of T54 and T55; handed off by Hans, whose own check of 4 Dec found no errors) — review the READMEs of `experiments/01_case_selection/`, `06_path_length_archive/`, `07_translation_downscaling/` (the downscaling parts) and `08_scaling_ablations/`, and the root README, `prereg/README.md`, `docs/setup.md` and `docs/reproducibility.md` **Done (Jiwon), confirmed by Shifeng 5 Dec.**

### Infrastructure
- [ ] **T27** (the team; waiting) — decide the repo's visibility (public or private) before the URL goes into the report. This branch inherits `main`'s history, which holds Guangzhao's per-case scores (T44), and so do other branches (`model/e3m-attention-maps`, `hans-model-experiments`, `hans_e2`). If the repo goes public, rebuild this branch as an orphan branch by replaying these commits onto an empty root (authors kept), and handle the other branches first. The local `src/*` tags must not be pushed to any public copy; they point into history that holds the scores
- [ ] **T28** (whoever tags `v1.0-report`; handed off by Hans) — after merging, check every "matches report?" cell in the Results tables
- [x] **T48** (Hans) — `p6_colab.ipynb` cell 6 does not parse because the notebook was drafted but never run: Phase 6 ran on RunPod through `p6/p6_runpod.sh` (Colab had no L4, then a GCP L4 stockout). Recorded in `experiments/08_scaling_ablations/README.md`
- [x] **T38** (Hans) — Hans's tests against this branch's `vmem/` (from `b9c46bb`, not `main`'s): checked 4 Dec. The 161 copied test ids give the same result at `origin/hans_e2 @ 6d4fb77` on `main`'s `vmem/` and in `tests/experiments/` here (160 passed, 1 skipped for missing archive data). Hans: review — `docs/reproducibility.md`

## Jiwon

### Result files
- [x] **T01** (Jiwon) — `e3o_results.json`, `e3o_amended.json` (absent from git and the bucket) — `experiments/05_depth_test/results/`; backs §5.3, Table 2. The `stereo_*.npz` arrays are media-sized and go to the media home (T26). **Done 4 Dec (Jiwon):** both JSONs in `experiments/05_depth_test/results/` (from the bucket mirror `~/e3m_results/` (taken before billing closed)). Table 2's geometry column and the dam's 7–11 check; the tree's 4–8 and the park's 3.6–4.8 are tighter than the per-block file (see the README row and T33). `stereo_*.npz` (85 MB) wait for T26
- [x] **T02** (Jiwon) — `e3i_results_control.json` and `e3i_rotonly_geometry.json` — `experiments/07_translation_downscaling/results/`; backs the rotation-only hidden IoU 0.00 → 0.86 (slide 5, §8.2). **Done 4 Dec (Jiwon):** both in `experiments/07_translation_downscaling/results/`; lost case hidden IoU 0.00 → 0.86 checks
- [ ] **T05** (Jiwon) — `e3d_results.json` — only if T12 puts E3D into the report
- [x] **T34** (Jiwon) — κ 10.7 (peak at block 18; §2, §4.1, slides 10 and 23): done, it is `fig1` in `experiments/02_attention_tracking/results/numbers.json` (Phase 0 missed it)
- [ ] **T41** (Jiwon) — "152 of 360 heads attend and follow, 85 in blocks 15–25" (§4.1): the numbers are in `docs/e3m_notes.md` finding 11, but no result file holds them — export one into `experiments/02_attention_tracking/results/`. **4 Dec (Jiwon):** not closed. No saved file holds 152 / 85: `looking_back.json` has the per-head attention half only (305 heads above 2×); the per-head following score was printed, not saved. Needs a re-run of the per-head count from the E3M head maps
- [x] **T42** (Jiwon) — lost-tower attention shares 58% / 20% / 2% / ~1%, chance ~6% (§4.1, slide 13): in `docs/e3m_notes.md` finding 13 (`breakdown.py`), but no result file holds them — export one into `experiments/02_attention_tracking/results/`. **Done 4 Dec (Jiwon):** `breakdown.json` in `experiments/02_attention_tracking/results/`; 58 / 42 / 20 / 7 / 2 / 1 % at block 18, step 10 checks

### Figures & media
- [ ] **T36** (Jiwon) — inputs to rebuild figures with `report/figures/scripts/make_figures.py`: Fig. 1 needs the `outputs/E3P` step-10 clips and `p4/g1_masks`; Fig. 3 needs the bucket's `analysis/figures/obj_s10.png`; Figs. 5a and 7 crop the deck — put them in the media home (T26) and list them in `report/README.md`. **4 Dec (Jiwon):** `obj_s10.png` (Fig. 3) and `e3p_strip.png` are in the bucket mirror; they go to the media home with T26. Fig. 5a is no longer a deck crop: Jiwon's report edit redraws Fig. 5 in TikZ (`report/figures/projection.tex`, `depth_evidence.tex`)

### Reviews
- [ ] **T54** (Jiwon) — review the READMEs of `experiments/02_attention_tracking/`, `03_block18_knockout/`, `04_lost_object_displaced/`, `05_depth_test/`, `07_translation_downscaling/` (the E3I 9b parts), `09_blockwise_camera/` and `11_geometry_translation/` (E3W is Jiwon's): numbers, registered status, run steps

### Answers needed
- [x] **T52** (Jiwon) — the report spelled the author "Jiwon Jong"; it is "Jiwon Jeong". Fixed in `report/main.tex` (lines 52, 56, 934), then reverted on 4 Dec because GenAI may not edit report text; to be fixed by hand (T59)
- [ ] **T13** (Jiwon, provisional) — who owns the bucket and its billing? The billing account is closed: does that block downloads, and how long will the bucket stay up?
- [x] **T10** (Jiwon) — push `prereg/E3J.md` and `experiments/jiwon/2026-11-29_slide-inject/` (with `e3j_target.py`): slide 22 cites them and no remote branch has them. Confirm E3J is §8.2's "four cases at one seed". E3J stays out of this branch until then. **Done 4 Dec (Jiwon):** `prereg/E3J.md` and `experiments/jiwon/2026-11-29_slide-inject/` (with `e3j_target.py`) are on `origin/model/e3m-attention-maps` @ `a8a508c`. E3J is §8.2's "four cases at one seed" (seed 0; 6 of 12 clips finished, which §8.2 now reports). `prereg/E3J.md` is added to this branch for Appendix A
- [ ] **T12** (Jiwon) — Is E3D (the per-block sweep, §4.2) in the report or not?
- [ ] **T45** (Jiwon) — remove the redactions if Guangzhao agrees (T44): restore `prereg/E3M.md` and `configs/e3_maps.yaml` from `b9c46bb`, and the case tables from their sources, as listed in [`docs/redactions.md`](docs/redactions.md)

### Report fixes
- [x] **T15** (Jiwon) — §5.3: plane-sweep median 4.5 vs "5–6" (5.6 is from mask-track triangulation) **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T16** (Jiwon) — §5.3: "6–10 px at 1 unit" covers the 0.5 and 1 unit offsets **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T17** (Jiwon) — Table 4: "fades" → "slides off" (the E3P eye checks) **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T20** (Jiwon) — §7.4 / §8.2: resolve the `\todo` at `report/main.tex:881` (source: E3I amendment 9b). **Done 4 Dec (Jiwon):** §8.2 now cites E3I, seed 0, and the `\todo` is gone
- [x] **T23** (Jiwon) — §1 / §4.1: tracking was logged on the downscaled run (×0.1794, seed 1) — `\todo` at `report/main.tex:139`. **Done 4 Dec (Jiwon):** the §1 `\todo` is removed
- [x] **T30** (Jiwon) — §8.2: `\todo{Add a one-line preliminary result}` at `report/main.tex:888` (E3J / E3W). **Done 4 Dec (Jiwon):** §8.2 gives the E3J preliminary result (6 of 12 clips; checks against `e3j_results.json`)
- [ ] **T32** (Jiwon) — deck speaker notes: slide 23 cites old slide numbers (18, 28, 24, 26); slides 14 and 16 cite a "backup slide at the end" that is not in the 23-slide deck
- [ ] **T33** (Jiwon) — slide 17 gives 28.6 / 10.6 / < 1 vs 4–7 tokens (median over blocks ≥ 6); Table 2 gives 29 / 11 / 0.5 vs 4–8 / 3.6–4.8 / 7–11. Same experiment, different summaries: align them or label both
- [x] **T59** (Jiwon) — the author's surname prints as "Jong" (`main.tex:52`, `56`, `934`); the AI-made fix was reverted, so correct it by hand — see [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) R1 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**

## Shifeng

### Result files
- [x] **T04** (Shifeng) — E3U stage-1 readout (its PSNR table exists only as text in `prereg/E3U.md`) → `experiments/10_residual_stream/e3u_direction_removal/results/`; head-circuit figures `a1–a4_*.png` → `experiments/10_residual_stream/head_circuits/results/`. The object direction's `object_direction_summary.json` is in git and is copied. **Done 4 Dec (Shifeng):** `e3u_direction_removal/results/e3u_stage1_readout.json`, written by the new `scripts/e3u_readout.py` from the four E3U clips (Shifeng's local copy); it reproduces amendment 2's PSNR table, manipulation check and write-back. `head_circuits/results/figures/a1–a4_*.png` with their inputs `data.json.gz` (5.0 MB raw, gzipped) and `wts_data.json`; `report_figures.py` redraws the four PNGs pixel-identically from them

### Answers needed
- [x] **T53** (Shifeng) — `prereg/E3U.md` (copied verbatim) names Shifeng's Cornell email address twice ("Open before the first clip" and amendment 1). Keep it, or redact it in place as `[redacted: email address (T53)]` and add it to [`docs/redactions.md`](docs/redactions.md). **Done 4 Dec (Shifeng):** redacted in place (both places) and listed in `docs/redactions.md`; the address is also dropped from `docs/report_fixes_for_hans.md`. Earlier commits on this branch (`c6c67f8`) still hold it in history (see T27 if the repo goes public)

### Reviews
- [x] **T55** (Shifeng) — review the READMEs of `experiments/09_blockwise_camera/` (amendment 3) and `experiments/10_residual_stream/` (the index, `object_direction/`, `head_circuits/`, `e3u_direction_removal/`): numbers, registered status, run steps. **Done 4 Dec (Shifeng):** every number in those READMEs checks against the result files; one wording fix (`head_circuits`: "every block-18 head anti-aligned" has two small exceptions in the copy score; the report's heads 5, 8, 11 hold); the 09 amendment-3 notes are under T46

## Jiwon + Shifeng

### Result files
- [ ] **T03** (Jiwon + Shifeng) — `e3p_results.json`, `figures/e3p_strip.png`, and the amendment 2 and 3 readouts — `experiments/09_blockwise_camera/results/`; backs Table 4, slides 20–21. **4 Dec (Jiwon):** Jiwon's part: `e3p_results.json` (sweep + amendment 2, 22 runs) in `09_blockwise_camera/results/`, Table 4's values check. `e3p_strip.png` is 5.2 MB → media home (T26). Amendment 3 (`ex_b18`) is not in it: Shifeng. **4 Dec (Shifeng):** Shifeng's part done: `09_blockwise_camera/results/e3p_h3_results.json` (the 9 amendment-3 runs and reading `h3`, from Shifeng's 29 Nov readout); §7.4's block-18 and blocks 15–20 statements check. Open: `e3p_strip.png` (T26)

### Answers needed
- [ ] **T46** (Jiwon + Shifeng) — review the merged `prereg/E3P.md` (amendment 2 from `b9c46bb`, amendment 3 from `9320664`, joined by hand in date order). **4 Dec (Shifeng):** Shifeng's review done (see the note at the top of `prereg/E3P.md`); Jiwon's pending

### Infrastructure
- [x] **T47** (Jiwon + Shifeng) — `vmem/analysis/e3m.py` `Clip.load` was changed two ways: Jiwon's E3R `key_maps` lookup (in this branch's `vmem/`, from `b9c46bb`) and Shifeng's `grid` argument (`441e3bd`), which the object-direction script needs. They touch the same lines, so the `vmem.patch` saved in `experiments/10_residual_stream/object_direction/` applies to `vmem @ 492d68f` only. Reconcile them in `vmem/` on `main` — until then the object direction runs on `vmem @ 441e3bd` and its test is not in `tests/`. **Done 4 Dec (Shifeng), on this branch:** `Clip.load(path, grid=None)` takes the caller's grid, else reads it from `maps` or, for E3R, `key_maps`, and checks it against the token count; `vmem/analysis/object_direction.py` and `tests/test_object_direction.py` are back in place (`vmem.patch` removed), plus a test for the merged lookup. `main` itself is not changed. Jiwon: glance at the E3R path

### Report fixes
- [x] **T51** (Jiwon + Shifeng) — the seed-2 caveat for blocks 9–14 is stated in §7.4 (Table 4's caption: seed 1), §8.1 (`main.tex:857–858`: "needed but not sufficient") and §8.2, but these lines claim blocks 9–14 without it: abstract `main.tex:72` ("localise its effect to blocks 9--14"); §1 `main.tex:141` ("needed only in blocks 9--14") and `main.tex:159` (contributions: "localise object placement to blocks 9--14"); §2 `main.tex:202` ("depends instead on the camera signal received by blocks 9--14"); conclusion `main.tex:921` ("concentrated in blocks 9--14"). Also unqualified: §8 `main.tex:821` and `main.tex:846`, and Table 6 `main.tex:1072` and `main.tex:1076`. Qualify them (at seed 1; needed at both seeds) or say why not. **4 Dec (Shifeng):** the line numbers above are stale; the current lines and the per-seed facts are in [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) §5 (GenAI may not write the text) **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**

## Hans + Jiwon

### Result files
- [x] **T43** (Hans + Jiwon) — 26.8 dB PSNR between sessions at the same seed (§8.1): E2's determinism check, 16 Nov — the kept clip at x1.0, seed 0, regenerated in the E2 Colab session against the old E3M baseline's `tweedie_s10.mp4`: PSNR 26.76 dB, worst frames 69–77, likely the Colab environment (Python 3.13). Recorded in `prereg/hans_e1_PREREG.md:441` ("Exploratory, NOT pre-registered: observations from the E2 checks"); pointed to from `docs/reproducibility.md`

### Figures & media
- [ ] **T07** (Jiwon; handed off by Hans) — inputs needed to regenerate the report figures. Every included figure exists in `report/figures/`, but `make_figures.py` cannot rebuild them from this repository — see T29 (Fig. 6) and T36 (Figs. 1, 3, 5a, 7)

### Answers needed
- [ ] **T11** (Jiwon; handed off by Hans) — Do E0 / E0S produce "our own baseline generations" (§8.1)? If yes, their preregs and a folder come into this branch. Hans's reading (4 Dec): §6–7 compare against each experiment's own ×1.0 arm (`e2_x1`, `e2c_x1`, `p5_x1`, `p6_x1`, E3P's `baseline`); no §6–7 config uses E0. (The 26.8 dB part is answered: it comes from E2, not E0S; see T43)

## All three

### Result files
- [ ] **T06** (all; Jiwon for the two named here) — every other result file the preregs and logs cite but which is not in git. Named so far: `e3k_results.json` (`experiments/03_block18_knockout/results/`; tracked area 0.98, SSIM 0.70 / 0.88 / 0.94) and `e3b_results.json` (`experiments/04_lost_object_displaced/results/`). Phase 0 split the rest into T35, T41, T42, T43 and T49. **4 Dec (Jiwon):** Jiwon's two are in: `03_block18_knockout/results/e3k.json` (the file is named `e3k.json`, not `e3k_results.json`; area 0.98 and SSIM check) and `04_lost_object_displaced/results/e3b_results.json` (IoU 0.0168 / 0.0167 / 0.0186 check)

### Answers needed
- [x] **T14** (all; each confirms their own line) — confirm the author-contributions division ("[All three: confirm]", `report/main.tex:938`). **4 Dec (Jiwon):** Jiwon's edit rewrites the paragraph and adds "All three authors contributed equally"; Hans and Shifeng: confirm your lines **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T39** (all) — license: decided to keep the existing `LICENSE`; the README notes that the submodules in `extern/` keep their own licenses
- [x] **T40** (Jiwon) — is E3S2 one of §5.1's "two further failure cases"? No: they are E3S's two candidates (Ll9U, YMZw; `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/log.md` lines 9–19 @ `b9c46bb`). E3S2 was skipped on 17 Nov (case media not on the VM) and never ran, so it stays behind

### Report fixes
- [x] **T18** (all; each fixes their own rows; Hans's rows, incl. "Depth check; Phase 4", handed to Jiwon) — the Appendix A table: "Phases 3–4" → "Depth check; Phase 4"; add E3I, E3U and E3W rows; update every path to the new layout **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T19** (Jiwon: §5.4, §7.2 (handed off by Hans) and §8.2 E3I / E3J; Shifeng: §8.2 residual stream) — Appendix A: mark §5.4 and parts of §7.2 and §8.2 as exploratory, not pre-registered (includes the `\todo{file}` at `report/main.tex:967`) **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T21** (Shifeng confirms, Jiwon edits; handed off by Hans) — Author contributions: credit Shifeng for E3P amendment 3 (§7.4). **4 Dec:** the line now credits Shifeng with designing the block-18 and blocks 15–20 conditions; facts for the confirmation in [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) §5 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T61** (all, each their own) — title block: add each author's e-mail (`\email{…}`; none present) — see [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) §3 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T62** (all) — switch `\drafttrue` to `\draftfalse` (`main.tex:38`) once every red note is resolved, so no draft text prints — see [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md) §2 **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**
- [x] **T63** (all) — write the report appendix acknowledging GenAI use and listing the code collected online, from [`docs/genai_use.md`](docs/genai_use.md) and [`docs/code_sources.md`](docs/code_sources.md) **Closed 5 Dec (won't do): the final report was submitted; report text is no longer edited.**

### Infrastructure
- [ ] **T26** (Jiwon: the bucket's E3 clips. Hans's clips stay where they are: E2 and E2C on the team Drive, Phase 5 in the Drive folder `hans_e1_ttm_p5_checks`, Phase 6 on the RunPod volume) — a permanent home for the clips behind reported numbers (Hugging Face / Zenodo / Drive); then replace the `gs://` paths in the READMEs. **4 Dec (Shifeng):** Shifeng has local copies, taken before billing closed, of the E3U clips (`outputs/E3U/`, 4 clips, 2.5 MB) and of the E3P previews and `e3p_strip.png` (`~/e3m_results/`), and can hand them to whoever sets up the media home
- [x] **T37** (all) — won't do: no `archive/main-nov15` branch. The README's "Other branches" table points at `main @ 492d68f` for E0, E1 and E3F
