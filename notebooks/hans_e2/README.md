# hans_e2: follow-up to hans_e1 (Hans)

hans_e2 picks up the work hans_e1 left open: Phase 4's missing G2 cross-check (blind labels on full-step clips), the
rotation axis of the 11/22 distance-limit task, the next camera-scale fix to confirm, and the design notes the team
asked for. Everything new lives in this folder, so the study changes nothing else in the repo, as hans_e1 did.

- `PREREG.md`: one entry per test, committed before any outcome value is computed or read. hans_e1's format:
  question, data, measures, decision rule, limits, budget. Amendments go under a dated heading that says whether
  they were written before or after any result was seen.
- `notes.md`: the working log (like `hans_e1/p4/log.md`): every step, with its commit.
- `drafts/`: registrations not yet approved by Hans (T4, T6). A draft becomes a registration only when it is copied
  into `PREREG.md` and committed.
- `scripts/`: hans_e2's code. `tests/`: pytest on synthetic data (no GPU, no network, no real data):
  `pytest notebooks/hans_e2/tests`.
- `e1.py`: the one door to hans_e1. It loads a hans_e1 module by its path (`load("p6/draw_p6.py")`) without
  changing it.

## Task map (the team's asks -> what covers them; 28 Nov 2026)

| ask (who) | covered by (files, commits) | status |
|---|---|---|
| Guangzhao's full-step clips + hand labels kept / lost / camera failure (Shifeng's pairs; Phase 4 G2) | E2-G2 in `PREREG.md` (`0333580`, amendments `78d742b`, `e01ff30`, `4bcff7a`: depth with path held fixed, output object centre); kit `scripts/g2_*.py` (`036d76b`, partial labels + dry run `e01ff30`) | **waiting** on Guangzhao's clips (label only if they arrive by Sunday 29 Nov, 12:00); kit done and tested |
| Buckets has_long_displacement / has_drastic_rotation on labelled clips (Shifeng) | `g2_features.py`, `g2_read.py` stage 1 table (Phase 4's cuts: path > 10, turn > 30) | **waiting** (needs the labels) |
| Shifeng's rotation question: does rotation drive the loss? | E2-R (`fda6f2d`, result `64d2e26`; `t3/`, `figures/fig4_e2r_cells.png`): object motion in the INPUT caused by the input camera's rotation. E2-RT (`332ebc1`, result in the next commit; `t3/e2rt_results.md`): the REQUESTED camera's max turn and has_drastic_rotation. Summary finding 4 | **done** on the archive: input rotation not established; requested turn raises loss, for GEN3C too. On clips: waits for G2's bucket table |
| H1 (Hans, Jiwon): a fixed implied depth (~15) | hans_e1 Phase 4 (registered `a780aa7`, result `31f4421`, amendment `45e4509`); E2-R depth terms (`64d2e26`); near/far split `explore/e2r_nearfar.txt` (`3d62f6f`); summary finding 2 | **done** (permanence FAIL, position PASS; near side fails sooner, far side not established) |
| H2 (Shifeng): the camera reading sits in blocks 9-14 | Jiwon's E3P (`prereg/E3P.md` on `origin/model/e3m-attention-maps`), not hans_e2 | **not covered by hans_e2** (Shifeng's and Jiwon's); referenced in `drafts/E2-H3.md` |
| H3: is block 18 important? | `drafts/E2-H3.md` (`5d43ee2`) | **drafted**, not run (no GPU before the report); wording with Shifeng open |
| 11/22 three axes on existing data (translation, input rotation, distance) | translation and distance: Phase 4; rotation: E2-R; summary findings 1, 2, 4 | **done** on the archive |
| 11/22 three axes on our own input videos and trajectories | `drafts/E2-O2.md` (`56d19cf`) | **drafted**, not run (design, ~7.7 L4-hours) |
| 11/22 demo: low / in-distribution translation, then correct to the true camera | `notes.md` T5 (`5d43ee2`) | **drafted** (design only), not built |
| Next fix to confirm (shrink-only 15/Z) | `drafts/E2-S.md` incl. E2-S2, `e2s/`, `scripts/draw_e2s.py` (`60a7c19`, `c9dfd21`) | **drafted**, not run: no compute budget |
| Report core | `summary.md` (`589741e`, `3d62f6f`), `team_update.md` | **done** (export by Hans) |

## Rules carried over from hans_e1

- **hans_e1 is read-only.** Its modules are imported through `e1.py`. A module that needs a change is copied into
  hans_e2 with a header line that names the source path and commit and says in one line what changed. The single
  exception is task T1a (the score-free `archive_camera_paths.csv`), which waits for Hans's OK.
- **AGENTS.md rule 12.** Generation uses input-view information only. The reference view is read for analysis and
  evaluation only.
- **Scores stay hidden.** `per_case_scores.csv` and every PersistBench score are gitignored and never committed. No
  score column is printed or opened before the matching registration is committed. Draws read uid columns only.
- **Tier A and tier B are never compared.** Tier A: `qwen3vl-8b-local`. Tier B: `Qwen/Qwen3.8-27B` (archive scores).
- **Known measurement traps** (from hans_e1):
  - step-10 previews show position only, never presence or kept/lost;
  - tower.py's "in place" tracks motion continuity, not permanence;
  - clips from different sessions differ, so a baseline is regenerated in the same session as its arm;
  - the camera-follow check fails on blurry previews;
  - an eye check overrules the automatic screen and is recorded as not blind unless it is blind.

## What hans_e2 reuses from hans_e1

hans_e1 as read at commit **`f6e1ace`** (branch `hans-model-experiments`, 27 Nov 2026). Nothing is copied yet: every
module below is imported unchanged through `e1.py`.

| hans_e1 file | used for | how | why |
|---|---|---|---|
| `p6/draw_p6.py` | uid parsing, the lists of earlier studies, text scanning, the seeded stratified draw, Phase 6's filters | imported | T0 `used_cases.py`; T4's draw reuses its filters and draw functions |
| `p6/extract_used_uids.py` and its outputs `p6/used_uids/*.txt` | uid-only copies of the score-bearing lists | imported / read | so no score-bearing CSV is opened |
| `p6/p6_read.py`, `p3_read.py` | the Phase 3/6 read-out (Wilcoxon, guardrails, camera-follow labels) | imported (T4 drafts) | the same read-out for a later confirmation |
| `p6/p6_runpod.sh`, `p6/p6_runpod.md`, `runpod_common.sh` | the RunPod runbook | referenced by the T4 runbook draft | the same pod setup, scoring and stop rules |
| `p4/scripts/case_geometry.py` | path, net_forward, dir_primary, max_target_turn_deg, offcentre0_deg, M(D) | imported | T2 features and the T3 measure use Phase 4's own geometry |
| `p4/scripts/object_depth.py` | depth0 and its reliability rule | imported | T2 features |
| `p4/scripts/analyse.py` | `fit_logit` (ridge fallback), video bootstrap, `pct`, score loading with the duplicate-row check | imported | T3 uses Phase 4's safeguards unchanged |
| `p4/analysis/distance_limit_cases.csv`, `eligible.csv`, `object_depth.csv` | Phase 4's per-case cameras, cohorts and depths (no scores) | read | T2 bucket and M(15) lookups, T3 cohort |
| `camera_units.py`, `warp_guide.py`, `ttm_loader.py` | camera scaling, Time-to-Move guides and loader | referenced by T4 / T5 drafts | the arms of a later confirmation |
| `prepare_spare.py`, `select_*.py` | case media and earlier selections | referenced | T4's media step |

Not yet tracked by git in hans_e1 (seen at `f6e1ace`): `p4/scripts/input_depth_all.py` (Phase 6's draw depends on
its output), `p6/caption_review.html`, `p6/p6_captions_draft.csv`. hans_e2 reads `input_depth_all.py`'s output
only; committing the script is Hans's call (it is inside hans_e1).

## Data and paths (never committed)

| what | where |
|---|---|
| PersistBench archive (`motion_persistence_v7_sampled_2k`) | `$ARCHIVE`, on the Mac `~/pb_archive/motion_persistence_v7_sampled_2k` |
| heavy hans_e1 outputs (visibility, Depth Pro, guides) | `$E3M_RESULTS`, on the Mac `~/e3m_results`; Phase 4 under `p4/` |
| Guangzhao's tier-B scores | `data/raw/per_case_scores.csv` (gitignored); Colab: `/content/drive/MyDrive/vmem_e3m/per_case_scores.csv` |
| Colab Drive root used by hans_e1 notebooks | `/content/drive/MyDrive/vmem_e3m` (`data/`, `outputs/`) |
| RunPod Phase 3/6 results (slim tars) | `~/hans_e1_runpod/{p3,p6}`, `~/e3m_results/p6/pod` |
| hans_e2 heavy outputs (G2 sheets, features of Guangzhao's clips) | `$E3M_RESULTS/hans_e2/` |

## Scripts

| script | task | reads | writes |
|---|---|---|---|
| `scripts/used_cases.py` | T0 | hans_e1 uid lists (uid columns), hans_e1 text and notebook cell sources, `data/cases/{dev,smoke,request_46,test_candidates}.csv` (uid) | `used_cases.csv`, `used_videos.txt` |
| `scripts/g2_common.py` | T2 | - | the case-folder adapter (`ROLE_PATTERNS`), label scheme, paths |
| `scripts/g2_ingest.py` | T2 | Guangzhao's case folders, official visibility | `$E3M_RESULTS/hans_e2/g2/g2_manifest.csv` |
| `scripts/g2_features.py` | T2 | manifest, Phase 4 tables or the case cameras/masks (no score) | `.../g2/g2_features.csv` (not for labellers) |
| `scripts/g2_sheets.py` | T2 | manifest, videos, input frame-0 mask | `.../g2/share/` (sheets, templates, assignment, INSTRUCTIONS.md), `.../g2/g2_key.csv` (not shared) |
| `scripts/g2_read.py` | T2 | filled templates, key, features; stage 2 only: `per_case_scores.csv` | `g2_stage1.md` (committed before stage 2) |

### E2-G2 run order (when Guangzhao's folder arrives)
Dry run first if in doubt: `python notebooks/hans_e2/scripts/g2_fake_cases.py --out /tmp/g2_fake --n 2`, then the
same steps with `--root /tmp/g2_fake --visibility /tmp/g2_fake` and a scratch `--out`. A partial label set gives
`g2_stage1_preliminary.md` (marked PRELIMINARY, with n); the final `g2_stage1.md` needs every assigned label.
```bash
export E3M_RESULTS=~/e3m_results
python notebooks/hans_e2/scripts/g2_ingest.py --root <folder>          # fix ROLE_PATTERNS if files are not found
python notebooks/hans_e2/scripts/g2_features.py
python notebooks/hans_e2/scripts/g2_sheets.py --mp4                     # send ~/e3m_results/hans_e2/g2/share/ only
# labellers fill share/g2_label_template_<name>.csv; put them back in share/
python notebooks/hans_e2/scripts/g2_read.py stage1 && git add notebooks/hans_e2/g2_stage1.md && git commit
python notebooks/hans_e2/scripts/g2_read.py stage2 --same-clips-confirmed   # only after Guangzhao confirms
```
| `scripts/rotation_measure.py` | T3 | archive input masks and input cameras | `t3/rotation_cases.csv` |
| `scripts/e2r_analyse.py` | T3 | Phase 4 tables, `t3/rotation_cases.csv`, `per_case_scores.csv` (tier B) | `t3/e2r_results.{md,json}` (aggregates) |
| `scripts/draw_e2s.py` | T4 | `input_depth_all.csv`, Phase 4 case table (uid columns), used cases | `e2s/e2s_selection.csv`, `e2s_spares.csv` (not run) |
| `e2s/` | T4 | - | E2-S configs, prepare, read-out, RunPod script and runbook (drafts; nothing run) |
| `drafts/` | T4, T6 | - | `E2-S.md`, `E2-C.md`, `E2-H3.md`: registrations waiting for Hans |
| `summary.md` | report | PREREG.md files, result files | the report's core (numbers sourced in hidden comments) |
| `figures/make_figures.py` | report | `archive_check_summary.txt`, `t3/e2r_results.json` | `figures/fig1_path_quartiles.png`, `fig4_e2r_cells.png` |
| `explore/p3_zsplit.py` | report | Phase 3 tier-A results, `input_depth_all.csv` | `explore/p3_zsplit.txt` (exploratory) |
| `scripts/g2_fake_cases.py` | T2 | - | fake case folders for a dry run |
| `scripts/e2rt_analyse.py` | E2-RT | Phase 4 tables, `per_case_scores.csv` (tier B) | `t3/e2rt_results.{md,json}` (aggregates) |
