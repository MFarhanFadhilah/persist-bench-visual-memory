# TODO

Tag `v1.0-report` only when every item here is checked or explicitly marked won't-do.

Each item has a stable ID. The same ID appears inline, in the README where the gap is, as
`> **TODO T## (owner):** …` or as a Results-table row `TODO T## — requested from <owner>`.
Find them all with `grep -rn "TODO T" .`.

Owners: Hans = Muhammad Farhan Fadhilah · Jiwon = Jiwon Jeong · Shifeng = Shifeng Hong.

## Hans

### Result files
- [ ] **T35** (Hans) — `e2c_readout.csv`, the per-case IoUs behind slide 19 (on the team Drive, not in git) — `experiments/07_translation_downscaling/results/`

### Figures & media
- [ ] **T29** (Hans) — Fig. 6 reads `archive_camera_paths_scored.csv`, i.e. the score-free `archive_camera_paths.csv` joined with Guangzhao's `per_case_scores.csv` by `archive_scores.py`; the scored file must not be committed (see T44) — document the join and the data request in `experiments/06_path_length_archive/README.md`

### Answers needed
- [ ] **T44** (Hans, asking Guangzhao He) — permission to publish Guangzhao's per-case benchmark scores. Until then these files are left out of this branch because they hold per-case scores: `data/cases/contrast_cases.csv`, `data/cases/human_check_40.csv`, `data/cases/selection_manifest.csv`, `configs/e3_maps.yaml` (comments at lines 18–19), `prereg/E3M.md` (lines 19, 21, 81, 82, 121), and from `notebooks/hans_e1/`: `e2c_selection.csv`, `short_path_failures.csv`. Also confirm the derived per-case `pool` class (positive / negative / partial, from hidden-frame permanence) kept in `data/cases/dev.csv`, `test_candidates.csv`, `smoke.csv`, `e3_pairs.csv` and Hans's `*_cases.csv` tables — unblocks the E3M prereg links (02, 03, 04), 02's run config, and the selection files of 06 and 07

### Report fixes
- [ ] **T22** (Hans) — §3.2: report the inter-annotator and judge kappa
- [ ] **T24** (Hans) — §6.2: reconcile the case-study paragraph with E3P (which runs?) — `\todo` at `report/main.tex:635`
- [ ] **T25** (Hans) — Reproducibility line: add the repo URL and the `v1.0-report` tag — `\todo` at `report/main.tex:943`
- [ ] **T31** (Hans) — `report/README.md`: figure numbering is stale ("Figure 2" = following-by-block, now Figure 4), and its build notes should say the deck stays out of git (T08)

### Infrastructure
- [ ] **T38** (Hans) — Hans's tests had only run against `main`'s `vmem/`; this branch uses the `vmem/` of `origin/model/e3m-attention-maps @ b9c46bb`. Review the Phase 4 result recorded in `docs/reproducibility.md` — `tests/experiments/`

## Jiwon

### Result files
- [ ] **T01** (Jiwon) — `e3o_results.json`, `e3o_amended.json` (absent from git and the bucket) — `experiments/05_depth_test/results/`; backs §5.3, Table 3. The `stereo_*.npz` arrays are media-sized and go to the media home (T26)
- [ ] **T02** (Jiwon) — `e3i_results_control.json` and `e3i_rotonly_geometry.json` — `experiments/07_translation_downscaling/results/`; backs the rotation-only hidden IoU 0.00 → 0.86 (slide 5, §8.2)
- [ ] **T05** (Jiwon) — `e3d_results.json` — only if T12 puts E3D into the report
- [ ] **T34** (Jiwon) — κ 10.73 (peak at block 18; §2, §4.1, slides 10 and 23) exists only on a claude.ai result page (E3R) — export it as a file into `experiments/02_attention_tracking/results/`
- [ ] **T41** (Jiwon) — "152 of 360 heads attend and follow, 85 in blocks 15–25" (§4.1) exists only on a claude.ai result page — export it as a file into `experiments/02_attention_tracking/results/`
- [ ] **T42** (Jiwon) — lost-tower attention shares 58% / 20% / 2% / ~1%, chance ~6% (§4.1, slide 13) exist only on a claude.ai result page (E3R) — export them as a file into `experiments/02_attention_tracking/results/`

### Figures & media
- [ ] **T36** (Jiwon) — inputs to rebuild figures with `report/figures/scripts/make_figures.py`: Fig. 1 needs the `outputs/E3P` step-10 clips and `p4/g1_masks`; Fig. 3 needs the bucket's `analysis/figures/obj_s10.png`; Figs. 5a and 7 crop the deck — put them in the media home (T26) and list them in `report/README.md`

### Answers needed
- [ ] **T10** (Jiwon) — push `prereg/E3J.md` and `experiments/jiwon/2026-11-29_slide-inject/` (with `e3j_target.py`): slide 22 cites them and no remote branch has them. Confirm E3J is §8.2's "four cases at one seed". E3J stays out of this branch until then
- [ ] **T12** (Jiwon) — Is E3D (the per-block sweep, §4.2) in the report or not?
- [ ] **T45** (Jiwon) — `configs/e3_maps.yaml` (02's run config) and `prereg/E3M.md` (the record for E3M, E3R and E3S) are left out for per-case scores (T44). If permission is refused: push a copy of the config without the score comments, and a redaction note for the prereg — unblocks 02 and 04, and the tests that load `configs/e3_maps.yaml` (`test_attention_groups.py`, `test_attention_maps.py`, `test_notebooks.py`)

### Report fixes
- [ ] **T15** (Jiwon) — §5.3: plane-sweep median 4.5 vs "5–6" (5.6 is from mask-track triangulation)
- [ ] **T16** (Jiwon) — §5.3: "6–10 px at 1 unit" covers the 0.5 and 1 unit offsets
- [ ] **T17** (Jiwon) — Table 6: "fades" → "slides off" (the E3P eye checks)
- [ ] **T20** (Jiwon) — §7.4 / §8.2: resolve the `\todo` at `report/main.tex:881` (source: E3I amendment 9b)
- [ ] **T23** (Jiwon) — §1 / §4.1: tracking was logged on the downscaled run (×0.1794, seed 1) — `\todo` at `report/main.tex:139`
- [ ] **T30** (Jiwon) — §8.2: `\todo{Add a one-line preliminary result}` at `report/main.tex:888` (E3J / E3W)
- [ ] **T32** (Jiwon) — deck speaker notes: slide 23 cites old slide numbers (18, 28, 24, 26); slides 14 and 16 cite a "backup slide at the end" that is not in the 23-slide deck
- [ ] **T33** (Jiwon) — slide 17 gives 28.6 / 10.6 / < 1 vs 4–7 tokens (median over blocks ≥ 6); Table 3 gives 29 / 11 / 0.5 vs 4–8 / 3.6–4.8 / 7–11. Same experiment, different summaries: align them or label both

## Shifeng

### Result files
- [ ] **T04** (Shifeng) — E3U stage-1 readout (its PSNR table exists only as text in `prereg/E3U.md`) → `experiments/10_residual_stream/e3u_direction_removal/results/`; head-circuit figures `a1–a4_*.png` → `experiments/10_residual_stream/head_circuits/results/`. The object direction's `object_direction_summary.json` is in git and is copied

## Jiwon + Shifeng

### Result files
- [ ] **T03** (Jiwon + Shifeng) — `e3p_results.json`, `figures/e3p_strip.png`, and the amendment 2 and 3 readouts — `experiments/09_blockwise_camera/results/`; backs Table 6, slides 20–21

### Answers needed
- [ ] **T46** (Jiwon + Shifeng) — review the merged `prereg/E3P.md` (amendment 2 from `b9c46bb`, amendment 3 from `9320664`, joined by hand in date order)

### Infrastructure
- [ ] **T47** (Jiwon + Shifeng) — `vmem/analysis/e3m.py` `Clip.load` was changed two ways: Jiwon's E3R `key_maps` lookup (in this branch's `vmem/`, from `b9c46bb`) and Shifeng's `grid` argument (`441e3bd`), which the object-direction script needs. They touch the same lines, so the `vmem.patch` saved in `experiments/10_residual_stream/object_direction/` applies to `vmem @ 492d68f` only. Reconcile them in `vmem/` on `main` — until then the object direction runs on `vmem @ 441e3bd` and its test is not in `tests/`

## Hans + Jiwon

### Result files
- [ ] **T43** (Hans + Jiwon) — 26.8 dB PSNR between sessions at the same seed (§8.1) is not in git — whoever ran it exports it as a file into the matching `results/` once T11 names the experiment

### Figures & media
- [ ] **T07** (Hans + Jiwon) — inputs needed to regenerate the report figures. Every included figure exists in `report/figures/`, but `make_figures.py` cannot rebuild them from this repository — see T29 (Fig. 6) and T36 (Figs. 1, 3, 5a, 7)

### Answers needed
- [ ] **T11** (Hans + Jiwon) — Do E0 / E0S produce "our own baseline generations" and the 26.8 dB PSNR? If yes, their preregs and a folder come into this branch (see T43)

## All three

### Result files
- [ ] **T06** (all) — every other result file the preregs and logs cite but which is not in git. Phase 0 split it into T34, T35, T41, T42 and T43; tick this when they are done

### Figures & media
- [ ] **T08** (slides owner — to confirm) — the deck `Final Project Presentation.pptx` is 101 MB, above GitHub's 100 MB limit and the 5 MB rule, so it is not committed. Needed: a PDF export with the GIFs flattened (< 5 MB) → `report/`, and the `.pptx` itself in the media home (T26); slide images not in any branch → `report/figures/`
- [ ] **T09** (slides owner — to confirm) — the GIFs of slides 5, 19 and 20 → host externally (GitHub attachments) and link them from `README.md`

### Answers needed
- [ ] **T13** (bucket owner — to confirm) — Does billing block downloads? Who owns the bucket, and how long will it stay up?
- [ ] **T14** (all) — confirm the author-contributions division ("[All three: confirm]", `report/main.tex:938`)
- [x] **T39** (all) — license: decided to keep the existing `LICENSE`; the README notes that the submodules in `extern/` keep their own licenses
- [x] **T40** (Jiwon) — is E3S2 one of §5.1's "two further failure cases"? No: they are E3S's two candidates (Ll9U, YMZw; `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/log.md` lines 9–19 @ `b9c46bb`). E3S2 was skipped on 17 Nov (case media not on the VM) and never ran, so it stays behind

### Report fixes
- [ ] **T18** (all) — Table 7: "Phases 3–4" → "Depth check; Phase 4"; add E3I, E3U and E3W rows; update every path to the new layout
- [ ] **T19** (all) — Appendix A: mark §5.4 and parts of §7.2 and §8.2 as exploratory, not pre-registered (includes the `\todo{file}` at `report/main.tex:967`)
- [ ] **T21** (all) — Author contributions: credit Shifeng for E3P amendment 3 (§7.4)

### Infrastructure
- [ ] **T26** (all) — a permanent home for the clips behind reported numbers (Hugging Face / Zenodo / Drive); then replace the `gs://` paths in the READMEs
- [ ] **T27** (all) — decide the repo's visibility (public or private) before the URL goes into the report. Note: removing the score files from this branch's tip (T44) does not remove them from history. This branch's history (via `main @ 492d68f`) and other branches (`model/e3m-attention-maps`, `hans-model-experiments`, `hans_e2`) still hold Guangzhao's per-case scores. A public repo would need those branches and that history handled first
- [ ] **T28** (all) — after merging, check every "matches report?" cell in the Results tables
- [x] **T37** (all) — won't do: no `archive/main-nov15` branch. The README's "Other branches" table points at `main @ 492d68f` for E0, E1 and E3F
