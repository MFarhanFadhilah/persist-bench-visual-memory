# E2-S on RunPod: runbook (DRAFT; nothing here runs before Hans registers E2-S and approves the spend)

Copied in spirit from `notebooks/hans_e1/p6/p6_runpod.md` (f6e1ace); the script is `e2s_runpod.sh`, a copy of
`p6/p6_runpod.sh` with E2-S's arms, cases and files (its header lists the changes). Not executed: TODO: verify.

## 0. Before any spend (Mac, no GPU)
1. Hans registers E2-S: copy `drafts/E2-S.md` into `PREREG.md`, commit.
2. The draw: `python notebooks/hans_e2/scripts/draw_e2s.py` -> `e2s/e2s_selection.csv`, `e2s_spares.csv`,
   `e2s_draw_log.txt`. Commit them in a dated amendment with the log's sha256 (as Phase 6), before any caption,
   guide or clip.
3. Media for the 40 cases + spares: `hans_e1/prepare_spare.py`, as `p6/p6_media.py` did (input-only; replacement
   rule (a) if a case's media fail).
4. Guides on the Mac (MPS, fp32, as Phase 6): `hans_e1/p6/build_guide_mps.py` / `build_guides.sh` pointed at E2-S's
   uids, then rule (b) (`p6/check_guides.py`: s not at the edge, within 5% of the draw's s). About 40 guides; Phase 6's
   20 took an evening on the M3 (TODO: verify the time per guide in `~/e3m_results/p6/guides.log`).
5. Night/crowd check by Hans from the input videos (rule (c)); replacements into `e2s/e2s_replacements.csv`.
6. Captions: drafted by Claude Code from input frames only, reviewed by Hans -> `e2s/e2s_captions.csv`; commit.
7. `python notebooks/hans_e2/e2s/e2s_prepare.py slots`, then `table`, `scaled`, `check` with `--data-root`; commit
   `e2s_slots.csv`, `e2s_cases.csv`, `e2s_cases_scaled.csv`.
8. Bundle and scoring dataset: as `p6/make_bundle.sh` (media, guides, `e2s_scaled/`; the 40-case scoring dataset
   with `vmem.data.scoring_dataset`). Note the two sha256 sums for `E2S_TAR_SHA` / `E2S_DATASET_TAR_SHA`.

## 1. On the pod (one RunPod A100 80GB; same as Phase 6)
```bash
tmux new -s e2s
export GITHUB_TOKEN=...   # read -rs GITHUB_TOKEN && export GITHUB_TOKEN
export VMEM_PERSON=hans E2S_TAR_SHA=<sum> E2S_DATASET_TAR_SHA=<sum> E2S_USD_PER_HOUR=<RunPod's price>
bash /root/vmem/notebooks/hans_e2/e2s/e2s_runpod.sh setup
cd /root && runpodctl receive <code>   # twice: the bundle and the dataset
bash /root/vmem/notebooks/hans_e2/e2s/e2s_runpod.sh unpack
bash /root/vmem/notebooks/hans_e2/e2s/e2s_runpod.sh prepare      # rebuilt tables must equal the committed ones
bash /root/vmem/notebooks/hans_e2/e2s/e2s_runpod.sh all          # generate 1-4 -> checks -> score -> read -> pack
```
Per block (10 cases): `ttm_masked_shrink` first clip alone + tower.py look, the rest of the block, then
`shrink_15_over_Z` for the block's shrink-side cases only, then `x1.0`; all in one session. Second tmux window:
`e2s_runpod.sh progress` / `cost`. Then send the results tar and STOP THE POD (the watchdog stops it after 30 idle
minutes).

## 2. Cost estimate (Phase 6 actuals: 40 clips + 9 loads + setup + checks + scoring = 9.22 h logged, $2.00/h)
| item | clips | basis | hours | $ |
|---|---|---|---|---|
| shrink side (32 cases x 3 arms) | 96 | 0.23 h per clip, all-in (Phase 6) | 22.1 | 44 |
| unchanged side (8 cases x 2 arms; shrink = x1.0 by construction) | 16 | same | 3.7 | 7 |
| read-out, idle watchdog, a restart | - | Phase 6: ~0.7 h | 1.0 | 2 |
| **total** | **112** | | **~27** | **~$54** (cap asked: $60) |

Two-arm variant E2-S2 (`export E2S_TWO_ARM=1` before every step; no shrink-only arm): 40 x 2 = **80 clips,
~19.5 h, ~$39 (cap $45)**. Mac work (media, 40 guides, captions, bundle) is free either way. E2-C instead: 40 clips,
~$20.
