# Phase 4: translation-distance limit — working log (Hans)

Guide: `hans_distance_limit_guide.md`, revision 5 (25 Nov 2026). Branch `hans-model-experiments`.
Paths: `ARCHIVE=~/pb_archive/motion_persistence_v7_sampled_2k`, `E3M_RESULTS=~/e3m_results` (heavy outputs under
`$E3M_RESULTS/p4/`). No outcome value has been read for Phase 4 (scores stay closed until the Phase 4 registration in
`PREREG.md` is committed).

## Question
How far can the requested camera translate, for an object at a given depth, before ReCamMaster loses it
(hans_e1 Phase 4)?
Everything is in pose units (the numbers ReCamMaster receives), never metres.

## Step 0 — decisions (25 Nov 2026)
- **Hidden window: official labels, rebuilt for all 945 static cases** (the rebuild passed; no mask-based fallback).
  `scripts/rebuild_visibility.py --real ~/pb_archive_v2/persistbench_data --out $E3M_RESULTS/p4/visibility
  --metadata ~/pb_hf_meta --cases $E3M_RESULTS/p4/static_945.csv` (case list: `subset, uid` only).
  22 real files reproduced exactly (22/22, max |d window_ratio| = |d window_move_ratio| = 0), 923 rebuilt,
  945 written. Every file's length equals the archive case's frame count (0 mismatches).
  Window = `matching.case_features(..., official=...)`: model frames (`round(linspace(0, n-1, 81))`) after the
  last frame whose official label is >= 0.3.
- **Bootstrap unit: source video** (`vmem.data.splits.video_id`): 322 videos for 945 static cases, 1-50 cases per
  video (median 2; 151 videos with one case). Each case is its own clip with its own camera path (no two cases
  share a path). Because one video holds 50 cases, leave-one-video-out is registered alongside.
- **E3T pilot = all 23 static `data/cases/request_46.csv` cases, excluded from parts A and B as a superset.** The
  exact E3T list is unconfirmed ("E3T" appears nowhere in the repo); results are also reported with these cases
  included, as a sensitivity check. 22 of the 23 are in the 945 camera table:
   - `Film_Animation_vwTFMeeFads_0000017_obj_0003` (A)
   - `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (A)
   - `Science_Technology_ZliGc5gke4A_0000002_obj_0000` (A)
   - `Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001` (B)
   - `Entertainment_Q55ClWf3RSk_0000010_obj_0001` (B)
   - `Film_Animation_WdsXZqv1Rrg_0000009_obj_0002` (B)
   - `Film_Animation_rRQpSzaQwHU_0000007_obj_0020` (B)
   - `People_Blogs_S2Kyfh8ik3w_0000024_obj_0001` (B)
   - `People_Blogs_SOWQaWkOdnc_0000008_obj_0000` (B)
   - `People_Blogs_XDpeNwRxKUs_0000000_obj_0014` (B)
   - `People_Blogs_p5g7R15lp9M_0000007_obj_0067` (B; not in the 945 camera table)
   - `People_Blogs_qY303rKYWwM_0000007_obj_0005` (B)
   - `People_Blogs_r9Cw76zHxLY_0000221_obj_0015` (B)
   - `Science_Technology_el2VkHe_wEI_0000012_obj_0012` (B)
   - `Science_Technology_oTYuVJg758o_0000007_obj_0006` (B)
   - `Travel_Events_R_rM_y5P9KY_0000001_obj_0025` (B)
   - `Travel_Events_SpLyi5kIacs_0000094_obj_0011` (B)
   - `Travel_Events_maIVxjn8Hzs_0000347_obj_0012` (B)
   - `Travel_Events_u651Di24YAI_0000142_obj_0005` (B)
   - `Travel_Events_v9EwEzC4aj0_0000001_obj_0024` (B)
   - `Travel_Events_wTtUmUE0eko_0000010_obj_0002` (B)
   - `Travel_Events_ySWQRS2EZZY_0000032_obj_0000` (B)
   - `Travel_Events_yd5rmt7dn0s_0000251_obj_0009` (B)
- **Other exclusions** (cases used in earlier hans_e1 experiments; all static):

  | short | uid |
  |---|---|
  | yd5rm (E2/E2C) | `Travel_Events_yd5rmt7dn0s_0000035_obj_0001` |
  | yd5rm (request_46; also in the E3T list) | `Travel_Events_yd5rmt7dn0s_0000251_obj_0009` |
  | VmhpQ | `People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001` |
  | 6qYUT | `Travel_Events_6qYUTQMay3Q_0000132_obj_0002` |
  | sjaI08 | `Autos_Vehicles_sjaI08l3M1I_0000000_obj_0005` |

- **Scores:** `data/raw/per_case_scores.csv` (gitignored; identical to `~/per_case_scores.csv`), 12 models x 2,000
  cases, one judge **`Qwen/Qwen3.8-27B` = tier B**. ReCamMaster = `recammaster`, GEN3C = `gen3c`.
- **Packages:** statsmodels 0.15.0 and scikit-learn 1.9.1 installed locally into `.venv` (not repo dependencies;
  scipy 1.17.1 comes with scikit-image).
- **Outcome columns in `notebooks/hans_e1/archive_camera_paths.csv`** (`rcm_inv, rcm_vis, gen3c_inv, gen3c_vis`,
  committed in 661a227): not stripped, because `depth_check.py`, `depth_check.ipynb`, `select_cases.py`,
  `start_check.py` and `start_motion.py` read them from that file by default. A scored copy is at
  `$E3M_RESULTS/p4/archive_camera_paths_scored.csv`. Phase 4 code reads only the camera columns
  (`subset, uid, path, sideways, up, forward, net_*, direction`) until registration.

## Depth validation plan (step 3)
- Validate the triangulated depths on the E3O scenes, as the guide says.
- In addition, an independent ordering and scale check: depth in pose units = s x Depth Pro, where s is the
  per-case `depth_scale` fitted in the Phase 0/3 guides (`warp.json`). Available locally: 26 Phase 3 guides under
  `~/hans_e1_runpod/p3/data/ttm/<uid>/warp.json` (s 0.08-20.0, median 3.52; 2 at the search edge, `scale_at_edge`,
  which are left out). The 9 Phase 0 guides are on Drive (`data/ttm/phase0_check.csv`), not on this Mac.
  - The guide folders hold `warp.json`, `warp.mp4`, `warp_mask.npz` and `warp_object.npz`, but not Depth Pro's
    depth maps or the fused point cloud, so the object's Depth Pro depth must be recomputed (Depth Pro on the
    input frames) or recovered from the guide. TODO: verify which.
  - 6 of the 26 cases are E3T-list cases (Q55ClWf3RSk, WdsXZqv1Rrg, ZliGc5gke4A, oTYuVJg758o, v9EwEzC4aj0,
    ySWQRS2EZZY). Depth validation uses cameras and masks only, so they can serve here even though they are
    excluded from parts A and B.

## Step 1 — units (25 Nov 2026)
`p4/scripts/check_units.py` (vwTFM, 4AEMa, 4 random static uids, seed 5787):

| uid | frames | path (ref, 21 latent, rel. input f0) | path (csv) | max \|in - ref pos\| | input path |
|---|---|---|---|---|---|
| vwTFMeeFads_0000017_obj_0003 | 75 | 23.25 | 23.25 | 0 | 23.25 |
| 4AEMa_Zt4_4_0000007_obj_0000 | 75 | 12.49 | 12.49 | 0 | 12.49 |
| S2Kyfh8ik3w_0000021_obj_0010 | 75 | 3.399 | 3.399 | 0 | 3.399 |
| 4CzCre5OOHA_0000004_obj_0006 | 60 | 4.768 | 4.768 | 0 | 4.768 |
| f5sQBYkk0eU_0000005_obj_0007 | 75 | 11.43 | 11.43 | 0 | 11.43 |
| 0eNt0Skpdbs_0000123_obj_0022 | 76 | 10.14 | 10.14 | 0 | 10.14 |

- Paths are 3.4-23.3 pose units, match the csv (|diff| < 5e-5, rounding), and equal the input camera's own path.
- Input and reference centres coincide exactly (one 360° camera, two crops).
- **Conclusion:** the "translations ~1e-4, rotation only" notes in `vmem/data/archive.py:15` and
  `vmem/data/prepare.py:40` are stale. Most likely they describe the size of the first pose's translation (the
  world origin sits at the start: frame-0 |t| is 1e-4-3e-3) or the input-vs-reference offset (exactly 0), not the
  camera's motion (median per-frame step 0.17-0.91). Reported to the owner, not edited.

**Follow-up (score columns in the repo).** Move the scored `archive_camera_paths.csv` out of the repo
(`$E3M_RESULTS/p4/archive_camera_paths_scored.csv` already holds it); make the five hans_e1 readers
(`depth_check.py`, `depth_check.ipynb`, `select_cases.py`, `start_check.py`, `start_motion.py`) take that path from
`$E3M_RESULTS`; then commit a score-free `archive_camera_paths.csv`. Not done yet: needs your go-ahead (it edits
existing hans_e1 files).
**Done (hans_e2 T1a, with Hans's OK):** `archive_camera_paths.csv` now carries camera columns only; the scored copy is
`data/raw/archive_camera_paths_scored.csv` (gitignored, next to `per_case_scores.csv`). `depth_check.py`, `depth_check.ipynb`,
`select_cases.py` and `start_check.py` join the scores in memory from `per_case_scores.csv` (`archive_scores.py`, `--scores`);
`start_motion.py` already read only camera columns from the table. `start_check.py compare` reproduces
`start_check_result.txt` exactly.

## Step 2 — case geometry, vwTFM check (25 Nov 2026)
`p4/scripts/case_geometry.py --uid Film_Animation_vwTFMeeFads_0000017_obj_0003 --extra-depths 1e4`, official hidden
window 60-80 (21 model frames), masks 768x1024 matching K (cx 512, cy 384), no border, empty or undefined frames:

| quantity | target (E3T) | got |
|---|---|---|
| path | 23.25 | 23.25 |
| P | 0.88° | 0.887° |
| M(5) | 114° | 114.2° |
| M(100) | 6° | 5.66° |
| M(10⁴) | within 0.1° of P | 0.831° (0.056° below P) |

All four match on the first run; nothing was changed to reach them. M(100) = 5.66° rounds to the E3T "6°".
Other columns: net forward +10.56, sideways -11.19, y -2.26 (up); net_disp 15.55, loopiness 1.50; dir_primary
forward, dir_dominant sideways; max turn-away 52.4°, requested camera's own turn 3.6°, start turn 1.06°;
off-centre 1.3° at frame 0, 2.4° over the hidden frames.
Tests: `notebooks/hans_e1/test_p4_distance_limit.py`, 8 passed (7 synthetic + vwTFM with $ARCHIVE set).
Not yet run on all 945 cases (waiting for confirmation).

## Step 2 — all 945 static cases (25 Nov 2026)
`case_geometry.py --out p4/analysis/distance_limit_cases.csv` (static rows of `archive_camera_paths.csv`, read
`subset, uid` only; official hidden window from `$E3M_RESULTS/p4/visibility`; about 2 min on the Mac CPU). The
script now records a failing case and carries on; none failed. No score columns in the table.

- **945 cases, 0 errors, 322 videos, vis_source official 945.** Hidden window 16-56 model frames (median 24).
- **frame0_flag:** border 247, empty 0, tiny 0 (698 usable). No empty reference mask in frame 0 or any hidden
  frame of any case. n_undefined_M 0 everywhere.
- **n_border** (hidden frames left out of P/M): 6,384 frames in total, in 309 cases (median 0, mean 6.8, max 55).
  44 cases with a usable frame 0 have no usable hidden frame at all, so **P and M are missing for 291 cases**
  (247 + 44; 148 videos; forward 164, backward 127); 654 cases have P and M.
- **The border cases are the large objects.** Frame-0 masks that touch the edge cover a median 17.9% of the image
  (quartiles 9.0-29.5%), against 5.2% for usable frame-0 masks (150 sampled); 127 of 247 span top-to-bottom or
  left-to-right. Their camera paths are typical (median 10.9 vs 11.0). So the border rule removes big objects
  rather than odd cameras; step 3d (coverage) must report this.
- **Looping:** 28 cases, all by loopiness > 2; none with net displacement ~0.
- **Direction:** dir_primary forward 553, backward 392. dir_dominant sideways 438, forward 311, backward 192,
  vertical 4.

  | dir_primary \ dir_dominant | backward | forward | sideways | vertical | all |
  |---|---|---|---|---|---|
  | backward | 192 | 0 | 198 | 2 | 392 |
  | forward | 0 | 311 | 240 | 2 | 553 |
  | all | 192 | 311 | 438 | 4 | 945 |

- **Quantiles** (P and M(15) over the 654 cases that have them):

  | q | path | P_deg | M_15_deg | start_turn_deg | max_target_turn_deg |
  |---|---|---|---|---|---|
  | 0% | 1.439 | 0.328 | 0.300 | 0.145 | 0.899 |
  | 10% | 4.322 | 2.482 | 2.154 | 2.013 | 4.594 |
  | 25% | 7.181 | 4.993 | 5.118 | 3.632 | 7.815 |
  | 50% | 11.002 | 11.943 | 12.533 | 6.457 | 17.227 |
  | 75% | 14.706 | 31.348 | 30.269 | 11.451 | 39.399 |
  | 90% | 38.040 | 73.448 | 71.670 | 19.281 | 86.564 |
  | 100% | 1605.304 | 153.111 | 167.802 | 49.321 | 179.991 |

  8 paths exceed 100; the largest is `Film_Animation_7IC0h59Voeg_0000001_obj_0001` (1,605, net 1,538, not
  looping), then `People_Blogs_YXByjYP6iac_0000006_obj_0000` (267) and `People_Blogs_WH96J7hUHSA_0000027_obj_0016`
  (132).

## Step 2 additions (25 Nov 2026, cameras only)
- `case_geometry.py` now also writes `frame0_area_frac`, `n_hidden_used`, `P_deg_incl_border` and
  `M_<D>_deg_incl_border` (same computation, keeping border-touching and tiny nonempty frames, frame 0 included).
  New columns come last; the existing columns are unchanged in order and value (checked against the first run).
- **All 291 cases without primary P/M get P/M in the incl_border version** (247 border frame 0 + 44 with no usable
  hidden frame). Where both exist, 76 cases differ (max |P - P_incl| 25.2°).
- `frame0_area_frac` quantiles (0/10/25/50/75/90/100%): usable frame 0 (698) 0.011/0.021/0.032/0.057/0.104/
  0.176/0.554; border frame 0 (247) 0.021/0.052/0.090/0.179/0.295/0.385/0.567.

## Path outliers (path > 100), for an eye check (25 Nov 2026)
`p4/scripts/path_outliers.py`; contact sheets of 6 input frames in `$E3M_RESULTS/p4/path_outliers/<uid>.png`.

| uid | path | net | max step | median step | max/median | max at |
|---|---|---|---|---|---|---|
| Film_Animation_7IC0h59Voeg_0000001_obj_0001 | 1605 | 1538 | 215.6 | 43.7 | 4.9 | 15->16 |
| People_Blogs_YXByjYP6iac_0000006_obj_0000 | 266.9 | 230.9 | 55.0 | 8.5 | 6.4 | 11->12 |
| People_Blogs_WH96J7hUHSA_0000027_obj_0016 | 131.9 | 121.8 | 9.1 | 6.8 | 1.3 | 9->10 |
| People_Blogs_SZn8oHsbhPc_0000143_obj_0010 | 108.9 | 80.2 | 35.5 | 0.33 | 107.2 | 13->14 |
| People_Blogs_cj9lsW8a3RA_0000025_obj_0008 | 102.5 | 101.7 | 6.3 | 5.7 | 1.1 | 14->15 |
| Entertainment_-M2ngayOvPM_0000005_obj_0003 | 102.1 | 95.6 | 6.5 | 5.2 | 1.3 | 5->6 |
| People_Blogs_3WPXR3gSdyg_0000009_obj_0016 | 101.7 | 97.9 | 6.8 | 4.9 | 1.4 | 15->16 |
| People_Blogs_47gm7LDEXwM_0000015_obj_0000 | 100.5 | 98.3 | 8.5 | 5.3 | 1.6 | 18->19 |

Verdicts: see the pose-failure rule below.

## Step 3·0 — eligible cohort (25 Nov 2026)
**Decisions.**
- **Primary cohort = the guide's border rule:** cases with no usable P/M (frame-0 reference mask empty, touching
  the border or under 0.1% of the image, or no usable hidden frame) are excluded.
- **Registered sensitivity = incl_border:** the same analysis on the incl_border columns, where border-touching and
  tiny frames are kept (column `eligible_incl_border`).
- **Path > 100:** eye-checked for pose failure; confirmed pose failures go into `EXCLUDE["pose failure"]` in
  `eligible.py` (placeholder, empty now); results are reported with and without the path > 100 cases.
- Exclusions: VmhpQ, 6qYUT (possible memory failure), both yd5rm cases (tracking failure), sjaI08 (known broken
  scene); test-split videos (none left: `archive_camera_paths.csv` already dropped them); path < 0.01 flagged
  `no_translation` (part C only); the 23 static request_46 cases flagged `pilot` (excluded from parts A and B).

**Result** (`p4/scripts/eligible.py` -> `p4/analysis/eligible.csv`; first matching reason wins):

| excluded_reason | primary | incl_border |
|---|---|---|
| (eligible) | 650 | 940 |
| no usable P/M | 290 | 0 |
| possible memory failure | 2 | 2 |
| tracking failure | 2 | 2 |
| known broken scene | 1 | 1 |

(sjaI08 also has a border frame 0; its listed reason wins, so "no usable P/M" is 290, not 291.)

| cohort | cases | videos | forward | backward | pilot | path > 100 | looping | no_translation |
|---|---|---|---|---|---|---|---|---|
| primary | 650 | 262 | 386 | 264 | 18 | 6 | 16 | 0 |
| incl_border | 940 | 321 | 550 | 390 | 21 | 8 | 28 | 0 |

Parts A/B (eligible, not pilot): primary 632 (forward 376, backward 256); incl_border 919 (538 / 381).
Part C: all eligible cases (no case has path < 0.01). The pilot list has 23 uids; 22 are in the table.
object_depth (3a) not run yet.

## Disclosure: score values seen by accident (25 Nov 2026)
While looking for the E3O scene names, a `grep` over `data/cases/*.csv` printed rows that include score values
(ReCamMaster's, and for the dynamic case also GEN3C's) for three cases. The values are deliberately not repeated here:
- `Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001` (static), in `data/cases/human_check_40.csv`;
- `Travel_Events_R_rM_y5P9KY_0000001_obj_0025` (static), in `data/cases/human_check_40.csv`;
- `Autos_Vehicles_w4-_aKB8W7s_0000015_obj_0021` (dynamic), in `data/cases/contrast_cases.csv`.

The two static cases are E3O scenes and E3T pilot cases (excluded from parts A and B); the dynamic case is outside
Phase 4 (static only). Nothing computed in Phase 4 used these values. The Phase 4 registration will disclose this.
**From now on:** no grep or read over any file that contains score columns; lookups use uid-only lists.

## Pose-failure rule (registered 25 Nov 2026, before any outcome)
- **Rule:** a case is excluded as a pose failure if its largest step between the 21 latent requested poses is more
  than 20x its median step (`max_step_ratio`, now a column of `distance_limit_cases.csv`) AND its input frames show
  no matching jump (eye check by Hans on the contact sheets). Only eye-confirmed cases go into
  `EXCLUDE["pose failure"]` in `eligible.py`; `pose_jump` flags every case above 20x.
- **Applied:** `People_Blogs_SZn8oHsbhPc_0000143_obj_0010` -> pose failure (confirmed by eye). The other 7 path > 100
  cases are kept; a registered sensitivity analysis excludes path > 100.
- **The 20x screen flags 12 cases in all**, not only path > 100. 11 are not eye-checked yet (contact sheets in
  `$E3M_RESULTS/p4/pose_jump_candidates/`). Several are stop-and-go cameras (near-zero median step) rather than a
  single spike; clear single spikes: `Entertainment_SfP7jCNvCXs_0000001_obj_0001` (12.3 among ~0.1 steps),
  `Autos_Vehicles_lNWTIBEbqlk_0000072_obj_0003` (31.5). Until checked they stay in, flagged `pose_jump`.

  | uid | ratio | path | primary cohort now |
  |---|---|---|---|
  | Autos_Vehicles_xXbw5zHG5K4_0000002_obj_0005 | 298.7 | 8.88 | no usable P/M |
  | Autos_Vehicles_lNWTIBEbqlk_0000072_obj_0003 | 170.9 | 57.09 | eligible |
  | Entertainment_SfP7jCNvCXs_0000001_obj_0001 | 157.4 | 13.91 | no usable P/M |
  | People_Blogs_EbVLtISoU7k_0000001_obj_0002 | 135.3 | 16.65 | no usable P/M |
  | Travel_Events_maIVxjn8Hzs_0000397_obj_0005 | 59.4 | 17.35 | eligible |
  | People_Blogs_QUIrwIh3UzQ_0000012_obj_0001 | 41.1 | 3.81 | no usable P/M |
  | People_Blogs_6QHspJjfR9U_0000022_obj_0010 | 38.1 | 3.27 | eligible |
  | Education_nAwosdGl_f0_0000000_obj_0004 | 33.3 | 3.08 | eligible |
  | People_Blogs_QUIrwIh3UzQ_0000014_obj_0013 | 29.2 | 1.99 | eligible |
  | People_Blogs_tDkln9o7FNw_0000000_obj_0002 | 24.1 | 19.73 | eligible |
  | Education_nAwosdGl_f0_0000001_obj_0003 | 21.6 | 4.27 | eligible |

**Counts after the rule** (`eligible.py`): primary 650 eligible (SZn8 had no usable P/M already, so the primary
count is unchanged: no usable P/M 289, pose failure 1, plus the 5 listed); incl_border 939 (forward 550, backward
389). Parts A/B: primary 632 (376 / 256), incl_border 918 (538 / 380).

## Step 3a-3b — object depth on the E3O scenes (25 Nov 2026)
`p4/scripts/object_depth.py` (imports rays, centroids and `load_case` from `case_geometry.py`). Frames: frame 0 +
the hidden window. No reliability rule applied.

| column | vwTFM (dam) | w4-_aKB8W7s | R_rM_y5P9KY |
|---|---|---|---|
| hidden frames | 60-80 | 57-80 | 65-80 |
| depth0 | 301.9 | unconstrained (0 usable frames) | 30.23 |
| max_ray_angle_deg | 1.534 | - | 33.68 |
| perp_baseline | 11.58 | - | 16.64 |
| cond_A | 3.34e4 | inf | 36.5 |
| reproj_err_deg | 0.196 | - | 3.204 |
| ray_noise_deg | 0.127 | 0.106 | 0.117 |
| depth_sens_5px / 10px | 168.4 / 70.4 | - | 30.21 / 30.15 |
| in_front | True | False | True |
| n_frames_used | 22 | 0 | 11 |
| approx_far_indicator | 346.3 | - | 24.6 |
| depth0_incl_border | 301.9 | 5.65 | 30.38 |
| (incl_border: angle / cond / reproj / sens 5, 10 / frames) | same | 79.7° / 21.0 / 1.03° / 5.65, 5.64 / 25 | 40.3° / 35.2 / 2.43° / 30.34, 30.38 / 17 |

- **Scene identity:** vwTFM is the dam (caption: "a massive concrete dam overlook"; object "pillar"). The other two
  are both trees by their HF labels (w4-_aKB8W7s "Christmas tree", R_rM_y5P9KY "tree"); which one is E3O's "tree"
  and which is the "park" can't be told from the repo. Question for Jiwon.
- **Dam vs plane-sweep ~620:** 301.9 is a factor 2.05 low, just outside 2x. Its depth is also unstable under
  perturbation (168 at 5 px, 70 at 10 px): with a 1.5° ray spread the fit is weak and noise pulls the depth in.
- **Ordering:** 5.65 (w4-, incl_border only) < 30.2 (R_rM) < 302 (dam). This matches tree < park < dam only if
  w4-_aKB8W7s is the "tree" and R_rM_y5P9KY the "park".
- w4-_aKB8W7s gets no primary depth: frame 0 touches the border and so does every hidden frame (a large object).

## Pose-failure rule, refined (registered 25 Nov 2026, before any outcome)
- **pose_jump** = max latent step > 20 x the case's median step **AND** max latent step > 0.10 x path
  (`max_step`, a new column of `distance_limit_cases.csv`). Exclusion still needs the eye check (no matching jump
  in the input frames). SZn8oHsbhPc stays excluded; the rest wait for Hans.
- **All 12 earlier candidates still match:** in each, one step carries 17-89% of the path. Contact sheets for all 12:
  `$E3M_RESULTS/p4/pose_jump_candidates/`.

  | uid | ratio | max_step / path | path |
  |---|---|---|---|
  | Entertainment_SfP7jCNvCXs_0000001_obj_0001 | 157.4 | 0.888 | 13.91 |
  | People_Blogs_EbVLtISoU7k_0000001_obj_0002 | 135.3 | 0.697 | 16.65 |
  | Autos_Vehicles_lNWTIBEbqlk_0000072_obj_0003 | 170.9 | 0.552 | 57.09 |
  | People_Blogs_SZn8oHsbhPc_0000143_obj_0010 (excluded) | 107.2 | 0.326 | 108.87 |
  | Autos_Vehicles_xXbw5zHG5K4_0000002_obj_0005 | 298.7 | 0.314 | 8.88 |
  | People_Blogs_tDkln9o7FNw_0000000_obj_0002 | 24.1 | 0.290 | 19.73 |
  | People_Blogs_QUIrwIh3UzQ_0000014_obj_0013 | 29.2 | 0.271 | 1.99 |
  | Travel_Events_maIVxjn8Hzs_0000397_obj_0005 | 59.4 | 0.265 | 17.35 |
  | People_Blogs_QUIrwIh3UzQ_0000012_obj_0001 | 41.1 | 0.257 | 3.81 |
  | People_Blogs_6QHspJjfR9U_0000022_obj_0010 | 38.1 | 0.235 | 3.27 |
  | Education_nAwosdGl_f0_0000001_obj_0003 | 21.6 | 0.174 | 4.27 |
  | Education_nAwosdGl_f0_0000000_obj_0004 | 33.3 | 0.172 | 3.08 |

## Object depth: all 81 frames as primary (25 Nov 2026)
`object_depth.py` primary = all 81 model frames minus border/tiny frames (guide 3a); variants `_incl_border`,
`_f0hidden` (frame 0 + hidden, the earlier primary) and `_f0hidden_incl_border`. Table:
`$E3M_RESULTS/p4/e3o_depth.csv`.

| | vwTFM (dam) | w4-_aKB8W7s | R_rM_y5P9KY |
|---|---|---|---|
| depth0 (all 81) | 281.6 | unconstrained (0 usable frames) | 28.2 |
| frames / max ray angle / cond_A / reproj | 81 / 1.53° / 2.1e4 / 0.55° | 0 | 74 / 33.8° / 27 / 5.98° |
| sens 5 / 10 px | 171.8 / 87.1 | - | 28.2 / 28.2 |
| depth0_incl_border | 281.6 | 5.61 (81 fr., 79.7°, cond 6.3, reproj 1.37°) | 29.6 (reproj 5.75°) |
| depth0_f0hidden | 301.9 | unconstrained | 30.2 (reproj 3.20°) |
| depth0_f0hidden_incl_border | 301.9 | 5.65 | 30.4 (reproj 2.43°) |

- All 81 frames add no ray spread for the dam (1.53° either way: the parallax comes in the hidden frames) and move
  its depth to 281.6, a factor 2.2 below plane-sweep ~620.
- **Candidate reliability rule** (reproj < 2.0°, cond_A < 1e6, in_front, angle >= 5 x noise, 10-px depth within
  1.5x): **no scene is reliable in the primary variant.** The dam fails stability (10-px depth 87 vs 282);
  R_rM_y5P9KY fails reprojection (5.98°); w4-_aKB8W7s has no usable frame. In `_incl_border`, only w4-_aKB8W7s
  passes. Every scene passes in_front, angle and cond_A wherever it is constrained, so cond < 1e6 does not bind
  here; reprojection and the 10-px stability test do. Cut-offs to be fixed before step 5.

## Reliability cut-offs (fixed 25 Nov 2026, before step 5 and before any outcome)
A depth is **reliable** if all hold: constrained (>= 2 frames and cond_A <= 1e12, the separate numerical guard);
`in_front`; `max_ray_angle_deg >= 5 x ray_noise_deg`; **`reproj_err_deg < 2.0`**; **`cond_A < 1e6`**; and the
**10-px perturbed depth within a factor 1.5** of depth0. Everything else is unconstrained/unreliable and gets no
depth. Primary = all 81 model frames minus border/tiny frames; `_incl_border` is the sensitivity variant.

**E3O result under these cut-offs:** no scene is reliable in the primary variant. The dam (vwTFM) triangulates to
281.6 against plane-sweep ~620 (2.2x low) and is unstable (10-px depth 87); R_rM_y5P9KY fails reprojection (5.98°);
w4-_aKB8W7s has no usable frame (reliable only in incl_border, 5.61). Which of w4-_aKB8W7s / R_rM_y5P9KY is E3O's
"tree" and which the "park" is unresolved. **E3O validation therefore likely fails (scale within 2x on at least
2 of 3 scenes cannot be shown), so part C is expected to be exploratory.**

## Plan (not run): s x Depth Pro check on the Phase 3 guide cases
- **Cases:** the 26 guides in `~/hans_e1_runpod/p3/data/ttm/` minus the 2 with `scale_at_edge`
  (Howto_Style_VcPdoDAJeiQ_0000027_obj_0001, People_Blogs_VuYAd-Y0XGM_0000002_obj_0003) = 24. All 26 have their
  prepared folders locally (`~/pb_prepared_spare/static/<uid>/`: `source.mp4` 81 frames at 1024x768, `case.json`
  intrinsics, `source_mask.npz`, `input_c2w.npy`).
- **Depth:** Depth Pro on input frame 0 through `depth_check.load_depth_pro(checkpoint, device="mps")`, rescaled to
  the case's fx (`depth * fx / f_est`), exactly as `warp_guide.build` did when it fitted s. Depth Pro's output is
  z-depth (`warp_guide.lift` multiplies inv(K) [u, v, 1] by it), so radial = z / cos(angle between the pixel ray
  and the optical axis) per pixel, then the median inside the object mask, times s -> pose units.
- **Mask:** input frame 0 and requested frame 0 share the camera centre (start shift 0, pure rotation), so the
  radial distance from C_0 is the same. Use the **input** frame-0 object mask (`source_mask.npz[0]`), which lies in
  the image Depth Pro sees; the reference mask is in the rotated view. (Using the reference mask would need warping
  it by H = K R K^-1 first.) TODO: confirm with Hans.
- **Compare** with `depth0` (primary all-81, and incl_border): Spearman over the 24 for ordering, and the ratio
  depth0 / (s x Depth Pro) for scale (median and spread). Cameras, masks and input frames only.
- **Caveats:** s was fitted on the pod with CUDA fp16 Depth Pro; the Mac runs fp32 on MPS or CPU, so depths may
  differ slightly from those s was fitted to. s has its own uncertainty (`scale_sharpness`, < 1.5 in 5 of 9 Phase 0
  cases). Six of the 24 are E3T pilot cases; fine here (cameras and masks only).
- **Needs:** `git clone https://github.com/apple/ml-depth-pro` at 9e65e4d + `pip install -e` (as on the pod), and
  the checkpoint `depth_pro.pt` (about 1.9 GB) from Apple's release URL or the Hugging Face repo `apple/DepthPro`.
  The weights are a download beyond pip: needs Hans's go-ahead. Runtime on this Mac (Apple M3, 18 GB): TODO: verify
  by timing one image; rough guess a few seconds per image on MPS, about a minute on CPU, so 24 images in minutes.

## s x Depth Pro check (run 25 Nov 2026; exploratory validation, cameras/masks/input frames only)
- Setup: `apple/ml-depth-pro` at 9e65e4d cloned to `$E3M_RESULTS/p4/tools/ml-depth-pro`, installed with
  `pip install --no-deps -e` (its `numpy<2` pin would have downgraded the repo's numpy 2.4.6) plus `timm` 1.0.31 and
  `pillow_heif`; checkpoint `depth_pro.pt` (1.90 GB, Apple CDN as on the pod). fp32 on MPS (the pod used CUDA fp16).
- Timing on the M3: model load 12-25 s; one image 11-17 s alone, 60-110 s while the cohort triangulation shared the
  CPU. 24 images in about 30 min.
- `p4/scripts/depth_pro_check.py` -> `$E3M_RESULTS/p4/depthpro_check.csv` (24 cases; the 2 edge fits skipped).

| subset of the 24 | n | Spearman(s x DP, depth0) | depth0 / (s x DP) within 2x | median ratio |
|---|---|---|---|---|
| triangulated (primary) | 22 | +0.53 | 14/22 | 1.18 |
| reliable (primary) | 12 | +0.46 | 9/12 | 1.00 |
| reliable, s fit sharpness >= 1.5 | 4 | +0.80 | 4/4 | 1.07 |
| reliable, 0.5 <= s <= 15 (post hoc) | 9 | +0.92 | 9/9 | 0.99 |
| triangulated (incl_border) | 24 | +0.58 | - | 1.18 |
| reliable (incl_border) | 10 | +0.46 | - | 1.09 |

- Among the 12 primary-reliable cases, 9 agree within 2x (ratios 0.67-1.47). The 3 that disagree have extreme
  depth scales with weak fits: cj9lsW8a3RA (s 0.30, ratio 10.4), hDjo5ReFUFs (s 0.41, ratio 25.0), 3OtPcrFM9AA
  (s 18.1, ratio 0.22). So where s is plausible the two methods agree well; the disagreements point at s, not
  clearly at the triangulation. The s-range filter is post hoc: a lead, not a rule.
- Where triangulation is unconstrained or unreliable (12 of 24), s x DP still gives a value (median 17.9, range
  1.1-271), but only as good as s: 16 of the 24 s fits have sharpness < 1.5.
- Not a substitute for E3O plane-sweep: s comes from the same input cameras.

## Step 3d-3e — coverage and gate inputs (25 Nov 2026, cameras and masks only)
`object_depth.py --cohort eligible.csv` on the 939 incl_border-eligible cases -> `p4/analysis/object_depth.csv`
(0 errors; no score columns; primary unconstrained 133 = no usable frame, all incl_border triangulated). Full
report: `$E3M_RESULTS/p4/coverage_report.txt`.

**Reliable-depth coverage**

| | primary (650 eligible) | incl_border (939 eligible) |
|---|---|---|
| overall | 397 (61.1%) | 465 (49.5%) |
| forward / backward | 240/386 (62%) / 157/264 (59%) | 265/550 (48%) / 200/389 (51%) |
| dominant: backward / forward / sideways / vertical | 56% / 61% / 64% / 1 of 2 | 53% / 48% / 50% / 1 of 4 |
| P tercile low / mid / high | 48% / 75% / 60% | 49% / 62% / 38% |
| path tercile low / mid / high | 63% / 61% / 59% | 50% / 50% / 49% |
| frame0_area tercile low / mid / high | 62% / 57% / 64% | 52% / 49% / 47% |
| binding conditions (pass rate) | reproj 71%, in_front 94%, 10-px 90% | reproj 57%, in_front 92%, 10-px 92% |

Coverage is flat in path and object size and lowest at low parallax (48%), as expected.

**Gate inputs per direction** (loss rates from `archive_check_summary.txt`, static, 1 - rcm_success:
**forward 0.369 (n 553), backward 0.181 (n 392)**; these are overall per-direction rates over all static cases,
not rates at the median path as the guide's note suggests):

| primary | n_eligible | n_reliable | coverage | videos | IQR log path | IQR log depth | exp. lost | exp. kept | depth < 15 | depth > 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | 386 | 240 | 0.62 | 140 | 0.67 | 1.55 | 88.6 | 151.4 | 101 | 82 |
| backward | 264 | 157 | 0.59 | 80 | 0.66 | 1.32 | **28.4** | 128.6 | 57 | 52 |

| incl_border | n_eligible | n_reliable | coverage | videos | IQR log path | IQR log depth | exp. lost | exp. kept | depth < 15 | depth > 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | 550 | 265 | 0.48 | 150 | 0.66 | 1.54 | 97.8 | 167.2 | 109 | 93 |
| backward | 389 | 200 | 0.51 | 97 | 0.68 | 1.35 | **36.2** | 163.8 | 83 | 58 |

**Reading against the 3e rule** (not yet the recorded verdict):
- Data conditions: **forward passes all four** (>= 50 expected lost and kept, >= 40 videos, both IQRs >= 0.5,
  coverage >= 25%); **backward fails condition 1** (28.4 expected lost < 50; 36.2 in incl_border).
- Depth term: forward has >= 50 reliable cases below 15 and above 30 (101 / 82), so its part C model would add a
  (log Z)^2 term; backward also has 57 / 52.
- Common condition: E3O ordering and scale. No E3O scene is reliable in the primary variant (see above), so this
  condition is not met. **Part C is therefore exploratory in both directions** unless the E3O validation is
  redone (Jiwon's tree/park depths and labels).

## Step 3e — gate VERDICT (recorded 25 Nov 2026, before step 5 and before any outcome)
**Part C is EXPLORATORY in both directions.**
- **Shared validation condition fails.** E3O: the dam is unreliable under the fixed rule (281.6 vs plane-sweep ~620,
  2.2x low, unstable under 10-px perturbation); the two tree scenes are unreliable (R_rM_y5P9KY, reprojection 5.98°)
  or unconstrained (w4-_aKB8W7s, no usable frame; reliable only in incl_border), and their tree/park labels are
  unresolved. The independent s x Depth Pro check on the 12 primary-reliable Phase 3 cases gives Spearman 0.46
  (< 0.8 required for ordering), 9/12 within 2x, median ratio 1.00.
- **Data conditions:** forward meets all four (expected lost 88.6 and kept 151.4 >= 50, 140 videos >= 40, IQR log
  path 0.67 and log depth 1.55 >= 0.5, coverage 62% >= 25%) and the (log Z)^2 rule (101 reliable cases < 15,
  82 > 30). Backward fails expected lost (28.4 < 50).
- The s-range filter (0.5 <= s <= 15, Spearman 0.92 on 9 cases) was chosen after seeing the data: exploratory only.
- Loss rates used: forward 0.369, backward 0.181 (`archive_check_summary.txt`, overall static rates, 1 - rcm_success).
- Part A is unaffected.

## Step 4 — bucket thresholds (25 Nov 2026, cameras only)
`p4/scripts/camera_distributions.py` (reads eligible.csv, distance_limit_cases.csv, object_depth.csv only) on the
primary eligible cohort (650 cases; 397 with reliable depth). Histograms: `p4/analysis/hist_<column>.png`.

| q | path | max_target_turn_deg | M_15_deg | P_deg | offcentre0_deg | depth0 (reliable) |
|---|---|---|---|---|---|---|
| 0% | 1.439 | 0.899 | 0.300 | 0.328 | 0.036 | 2.937 |
| 10% | 4.437 | 4.226 | 2.148 | 2.470 | 1.291 | 5.605 |
| 25% | 7.467 | 7.328 | 5.118 | 4.945 | 2.395 | 9.083 |
| 50% | 11.005 | 13.793 | 12.429 | 11.982 | 4.023 | 20.056 |
| 75% | 14.823 | 31.244 | 30.215 | 31.348 | 6.454 | 39.275 |
| 90% | 44.528 | 75.034 | 71.273 | 73.583 | 9.238 | 72.341 |
| 100% | 1605.304 | 179.642 | 167.802 | 153.111 | 25.328 | 216.034 |

- **has_long_displacement = path > 10: 57.2% of cases -> kept** (no switch).
- **has_drastic_rotation = max_target_turn_deg > 30: 26.3% -> kept** (no switch).
- Both thresholds are fixed as the guide's values; no quartile switch.
- Note: the path cut at 10 sits in the main peak of the path distribution (median 11.0; 154 of 650 cases have
  path 9-12), so bucket membership near the cut is sensitive to small differences in path.
- dir_primary: forward 386, backward 264. dir_dominant: sideways 272, forward 227, backward 149, vertical 2
  (forward net moves: 227 forward-dominant, 158 sideways, 1 vertical; backward: 149 / 114 / 1).

## Pose-jump rule, final (registered 25 Nov 2026, before any outcome): objective, no eye check
- **All 12 pose_jump cases** (max latent step > 20 x median step AND > 0.10 x path) are excluded from the primary
  cohort (reason "pose jump"; the eye-check step and the single listed "pose failure" are dropped). The same rule
  applies to the incl_border cohort. **Registered sensitivity:** results with them kept (`eligible_with_pose_jump`,
  the previous 650-case cohort).
- Reason order (first match wins): listed exclusions (possible memory failure, tracking failure, known broken
  scene) -> test-split video -> pose jump -> no usable P/M.

| excluded_reason | primary | incl_border |
|---|---|---|
| (eligible) | **643** | **928** |
| no usable P/M | 285 | 0 |
| pose jump | 12 | 12 |
| possible memory failure | 2 | 2 |
| tracking failure | 2 | 2 |
| known broken scene | 1 | 1 |

| cohort | cases | videos | forward | backward | pilot | path > 100 | parts A/B (not pilot) |
|---|---|---|---|---|---|---|---|
| primary | 643 | 260 | 382 | 261 | 18 | 6 | 625 (372 / 253) |
| incl_border | 928 | 319 | 545 | 383 | 21 | 7 | 907 (533 / 374) |
| with pose jumps | 650 | 262 | 386 | 264 | 18 | 6 | 632 (376 / 256) |

**Coverage and gate inputs, rerun** (`p4/scripts/coverage.py`, now a script; report in
`$E3M_RESULTS/p4/coverage_report.txt`): primary 394 / 643 reliable (61.3%).

| primary | n_eligible | n_reliable | coverage | videos | IQR log path | IQR log depth | exp. lost | exp. kept | Z < 15 | Z > 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| forward | 382 | 237 | 0.62 | 138 | 0.66 | 1.55 | 87.5 | 149.5 | 98 | 82 |
| backward | 261 | 157 | 0.60 | 80 | 0.66 | 1.32 | 28.4 | 128.6 | 57 | 52 |

incl_border: forward 262 / 545 reliable (exp. lost 96.7), backward 199 / 383 (exp. lost 36.0). The verdict stands:
part C exploratory in both directions (shared validation fails; backward also fails expected lost). Step 4 rerun
on 643: path > 10 57.4%, max_target_turn_deg > 30 26.6%, both kept.

## Step 5 amendment (25 Nov 2026)
Registered without prior review; Jiwon informed after registration (FYI). Any later change goes in the Phase 4
Amendments, per AGENTS.md rule 13.

## Phase 4 — Amendments (copied from PREREG.md)
- **25 Nov 2026, decided after the outcome values were opened; none affects part A.** Six implementation choices in
  `p4/scripts/analyse.py` that the registration did not fix:
  1. The geometric first-crossing check uses part B's M50 (per direction) as its threshold.
  2. Part B: a bootstrap resample whose slope is <= 0 or whose M50 falls outside the observed M(15) range counts as
     M50 = infinity (the analogue of part C's T50 = infinity rule).
  3. Quasi-separation (which triggers the registered ridge fallback) = non-convergence of the unpenalised fit, or a
     fitted |logit| > 30 for any case.
  4. T50 (and M50) are root-found for paths (angles) between 1e-3 and 1e5.
  5. Joint-support bounds (bin size, 10th-90th path percentiles) come from the original sample, not each resample.
  6. Part F's multivariable fit uses log path, forward (dir_primary), start_turn_deg and offcentre0_deg.
- **25 Nov 2026: G1 protocol (part G1, geometry on the E3O/E3P step-10 previews), decided before any E3O/E3P clip
  was tracked.**
  - **G1 primary (E3O):** for each scene and SIDEWAYS offset (side0p5, side1, side4), the measured shift is the mean
    angle between the tracked object-centroid ray in the offset clip and in the off0 clip of the same scene, over
    model frames 40-80 (after the 5-latent ramp). The statistic is the dam-to-near-tree ratio of measured shifts at
    side1 and at side4 (dam = Film_Animation_vwTFMeeFads_0000017_obj_0003; near tree =
    Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001). Rationale: all scenes got the same offset, so units, axes and sign
    cancel in the ratio. Correct geometry predicts ratio ~ Z_tree/Z_dam ~ 5.6/620 ~ 0.01; a fixed implied depth
    (~15, H1) predicts ratio ~ 1. Reading: ratio >= 0.3 supports H1; ratio <= 0.1 supports correct geometry;
    in between is inconclusive. The middle tree (Travel_Events_R_rM_y5P9KY_0000001_obj_0025, depth ~29) is
    reported alongside.
  - **G1 secondary (descriptive):** the fwd1 and fwd4 clips (their shift depends on the object's position in the
    frame); shift vs offset size within each scene.
  - **E3P (descriptive):** vwTFM's mean tracked-centroid angular error against the requested object ray over the
    hidden frames, x1.0 vs x0.1794, seeds 1 and 2.
  - **Tracking:** SAM2.1 hiera-small via tower.track, prompt = reference_mask frame 0 for E3O (generated from the
    reference view), source_mask frame 0 for E3P. Every track is eye-checked on a contact sheet; a track that
    locks onto the wrong object is marked track_failed, excluded and reported.
  - **Limits:** step-10 previews (position only, never presence or kept/lost); the camera_offset's units, axes and
    ramp are undocumented (config e3o_offset.yaml at e76439669471 is not available), so only scale-free comparisons
    across scenes are used; the near-tree depth (5.6) is from incl_border triangulation and the dam's ~620 from
    Jiwon's plane-sweep; three scenes only.
- **25 Nov 2026: G1 amendment (after tracking only E3O off0 vwTFM, before any offset clip or ratio).** Window =
  model frames 20-80 (ramp ends ~frame 17-20); a frame counts only if both masks (offset clip and off0) are
  non-empty and touch no image edge; a shift needs >= 3 counting frames, otherwise 'not computable' (and so is any
  ratio using it); the number of frames is reported with every shift. Reason: in off0 the generated dam drifts right
  and leaves the frame by frame 52 with zero offset, leaving the 40-80 window nearly empty. Observation recorded: with
  requested camera = input camera (E3O off0), the generated dam still drifts out of view while the reference keeps it
  in view (P7-like drift, preview, position only).

## Phase 4 — result (25 Nov 2026; copied from PREREG.md)
Run: `p4/scripts/analyse.py`, judge `Qwen/Qwen3.8-27B` (tier B), video-level bootstrap 2,000, seed 0; one score row
per (subset, uid, model, judge) asserted; every eligible case has a permanence score. Aggregates:
`p4/analysis/phase4_results.{md,json}`, `fig_rho_D_curve.png`.

**Part A (confirmatory): FAIL.** Rule: rho(M15, Y) < 0 AND G >= 0.05 AND the 2.5th percentile of the video
bootstrap of G > 0. Only the direction condition holds.

| analysis | n (videos) | rho(path, Y) | rho(M15, Y) | G | video 95% | case 95% | LOVO range | verdict |
|---|---|---|---|---|---|---|---|---|
| **primary** | 625 (256) | -0.506 | -0.471 | **-0.034** | [-0.129, +0.063] | [-0.107, +0.044] | [-0.056, -0.018] | **FAIL** |
| with E3T superset | 643 (260) | -0.503 | -0.481 | -0.022 | [-0.114, +0.071] | [-0.096, +0.052] | [-0.043, -0.006] | FAIL |
| incl_border | 907 (316) | -0.473 | -0.475 | +0.002 | [-0.091, +0.097] | [-0.073, +0.072] | [-0.011, +0.015] | FAIL |
| path <= 100 | 619 (253) | -0.492 | -0.459 | -0.033 | [-0.133, +0.064] | [-0.115, +0.051] | [-0.055, -0.016] | FAIL |
| pose jumps kept | 632 (258) | -0.510 | -0.474 | -0.036 | [-0.132, +0.063] | [-0.108, +0.042] | [-0.057, -0.020] | FAIL |

**Registered secondary outcome, hidden motion continuity, same rule: PASS both ways.** (i) no track = 0 (n 625):
rho(path) -0.360, rho(M15) -0.492, G **+0.132** [+0.034, +0.226]; (ii) no track excluded (n 522; 103 without a
track): rho(path) -0.043, rho(M15) -0.328, G **+0.285** [+0.194, +0.383].

**Part B (secondary).** Forward (120 lost / 252 kept): slope 1.30 [0.95, 1.76], **M50 = 48.1° [38.2, 63.8]**, limit.
Backward (45 / 208): M50 31.4°, **no limit claimed** (< 50 lost). Sensitivities: forward M50 45.8-49.7° in every
cohort; backward reaches 50 lost only in incl_border (66 lost: 65.9° [35.1, inf]). No invalid resamples.

**Part C (EXPLORATORY in both directions, per the gate).** Forward, primary (237 reliable cases, 70 / 167,
unpenalised fit, 0% invalid):

| Z | s(Z) [95%] | T50 [95%] | joint support (n, p10-p90 path) | status |
|---|---|---|---|---|
| 5 | 2.26 [1.21, 4.17] | 10.2 [7.5, inf] (10.6% of resamples infinite) | 55, 2.6-13.5 | limit |
| 15 | 2.88 [2.23, 4.35] | (21.9 outside 3.9-15.4) | 71 | extrapolation |
| 50 | 3.57 [2.66, 5.90] | 23.7 [19.4, 28.1] | 58, 7.9-49.3 | limit |
| 200 | 4.35 [2.49, 8.15] | (15.5) | 14 (< 20) | extrapolation |

Backward (157 reliable, 27 lost): no limit claimed at any Z (< 50 lost); at Z = 5, s = -0.31 [-4.49, +4.28]
(increasing loss not established); ridge fallback in 5.4% of resamples. Sensitivities: path <= 100 and pose jumps kept
within 0.1 of the primary; incl_border forward T50 12.7 (Z = 5) and 21.8 (Z = 50).
Unconstrained/unreliable-depth group vs reliable subset, loss rate: forward 0.386 vs 0.295, backward 0.192 vs 0.172
(the cases without a reliable depth are lost more often; this does not correct the bias).
Geometric first crossing (threshold = part B M50): forward no solution at Z = 5, 15, 50, T = 20.7 at Z = 200;
backward no solution at Z = 5, 15, T = 20.2 at Z = 50, 10.3 at Z = 200.

**Part D (exploratory).** Forward b4 = +0.59 [-0.24, +1.27]; loss lowest near Z = 46 at the median path (U-shape in
the point estimate, not established). Backward b4 = +0.08 [-2.69, +1.78].

**Part E (registered secondary, negative control).** On the 625 common cases: G_GEN3C = +0.089 [-0.004, +0.188];
G_RCM - G_GEN3C = **-0.123 [-0.244, -0.010]**, the opposite of the predicted direction. GEN3C's permanence barely
follows path (rho -0.019; rho(M15) -0.107).

**Part F (exploratory).** rho(M(D), Y): D = 5 -0.260, 10 -0.437, **15 -0.471**, 20 -0.447, 30 -0.409, 50 -0.322,
100 -0.212; P -0.266; path -0.506. Loss by dominant direction: forward 0.35 (n 220), sideways 0.24 (260), backward
0.18 (143). Visible permanence: rho(path) -0.296, rho(M15) -0.269. Multivariable logit (n 625): log path +2.69
[2.13, 3.50], forward +1.08 [0.66, 1.57], start turn -0.007 [-0.048, +0.029], off-centre at frame 0 +0.085 per degree
[+0.021, +0.166].

**Reading.** M(15), the misplacement an assumed depth of 15 predicts, explains where the object ends up in the hidden
frames (motion continuity, which scores position, passes clearly) but not whether the benchmark judges the object
present: hidden-frame permanence follows the camera path at least as well as M(15) in every cohort. Among the assumed
depths, D = 15 fits best, yet no D beats path. The GEN3C control does not come out in the predicted direction:
M(15) gains relatively more over path for GEN3C, whose permanence hardly depends on the camera at all. Part C gives
exploratory forward limits of about 10 pose units of travel for objects near Z = 5 and about 24 near Z = 50; backward
has too few losses for any limit. All numbers are tier B (one judge, one seed per case).

## Phase 4 — G1 result (25 Nov 2026; copied from PREREG.md)
Run: `p4/scripts/g1_track.py` (SAM2.1 hiera-small via `tower.track`, MPS; 22 clips: E3O 3 scenes x 6 conditions,
E3P vwTFM x1.0 / x0.1794 x seeds 1, 2), under the G1 protocol (a2d74d0) and its amendment (359c376). Aggregates:
`p4/analysis/g1_results.json`. Step-10 previews: position only.
**Eye check (Hans): no track failures.** Borderline, kept: dam side4 late frames (the mask bleeds into smeared
background by frame 80; those frames are not in any counted window), near tree side4 frame 32 (only the top of the
tree masked; counted in the exploratory variant) and near tree fwd4 frame 80 (mask bleeds into blur).

**G1 primary (registered): NOT COMPUTABLE.** Counting frames (frames 20-80, both masks non-empty and off every
edge), dam / near tree / mid tree: side1 3 / 0 / 0, side4 0 / 0 / 1. The near tree (a tall Christmas tree) touches
the top and bottom edges in every frame of all six of its clips, and the dam touches the edge from frame 12 at side4,
so both registered ratios (side1, side4) are not computable. Shifts that could be computed (>= 3 frames): dam side0p5
0.39° (3), dam side1 0.36° (3); every near- and mid-tree sideways shift is not computable.
**G1 secondary (descriptive):** dam fwd1 0.45° (3), mid tree fwd1 0.85° (3); fwd4 and every near-tree forward shift
not computable.
**E3P (descriptive), mean angular error of the tracked tower against the requested object ray over the hidden frames
60-80:** x1.0 not computable in both seeds (the tracked tower is gone after frame 36); x0.1794: 4.87° (seed 1, 6
frames), 6.43° (seed 2, 6 frames).

**EXPLORATORY, decided after the frame counts were seen: horizontal-only variant.** A frame counts if both masks are
non-empty and touch neither the left nor the right edge (top/bottom allowed); shift = mean |difference of horizontal
directions| in degrees; >= 3 frames; same window and ratios.

| sideways shift (deg, frames) | side0p5 | side1 | side4 |
|---|---|---|---|
| dam (vwTFM) | 0.46 (5) | 0.19 (5) | 14.66 (5) |
| near tree (w4-_aKB8W7s) | 0.69 (16) | 0.98 (16) | 7.79 (16) |
| mid tree (R_rM_y5P9KY) | 1.66 (9) | 2.44 (10) | 5.42 (9) |

Dam-to-near-tree ratio: side1 0.19 (inconclusive by the registered thresholds), side4 1.88 (>= 0.3, the H1 side);
dam-to-mid-tree 0.08 and 2.70. Forward: dam 0.13 / 2.86, near tree 0.58 / 1.61, mid tree 0.62 / 2.57 (fwd1 / fwd4).
Caveats: the dam's counted frames are 20-36 only (its off0 tower reaches the right edge after that), the trees' run
to 52-80, so the two sides of each ratio cover different frames; side0p5 and side1 shifts are below ~1° for the dam
and near tree, about the size of the frame-to-frame jitter (dam side0p5 > side1); one scene per depth, one seed.

**Reading.** The registered G1 test cannot be computed: the near tree is too tall for the edge rule, and the dam
leaves the frame. In the exploratory horizontal-only variant, a sideways offset of 4 moves the far dam (~620) by
more than the near tree (~5.6) and the mid tree (~29), the opposite of what correct geometry predicts (dam near 0),
in line with a fixed implied depth; at the smaller offsets every shift is below a few degrees and the ratios carry no
information. Combined with the off0 observation (the dam drifts out of view with no offset at all), the previews do
not place objects by their true depth. This is exploratory, from three scenes and step-10 previews.

## Open items (FYI to Jiwon, not blocking)
1. The exact E3T list (here: all 23 static request_46 cases, excluded as a superset).
2. Which yd5rm case E3T used (both are excluded).
3. The E3O tree and park plane-sweep depths, and which uid is which (w4-_aKB8W7s / R_rM_y5P9KY).
4. FYI for the owner of `vmem/data/`: the "translations ~1e-4" notes in `archive.py:15` and `prepare.py:40` are
   stale (step 1).

## Phase 5 screen result
- Colab L4, 12 cases x 4 arms x seed 0 = 48 step-10 previews (`hans_e1_ttm_p5`); tower.py rule present_hidden >= 0.5
  and iou_hidden >= 0.15; x1.0 at 4/12 in place.
- scale_15_over_Z 5/12, +0.061, 1.33x, 1 lost: not carried. ttm_masked 5/12, +0.137, 1.88x, 0 lost: not carried.
  ttm_masked_scale 8/12, +0.208, 1.92x, 0 lost: CARRIED to confirmation (Phase 6).
- Eye check (48 sheets): mwKhOKCFnDA, 3Ah4URMXhes, s14H0wow6WU, 2CSiJw4a0-Y on target (s14H0wow6WU slips at f80);
  false track RNCziV-EDH4 f16-48; possible regression WdsXZqv1Rrg (tent left of target, carried arm). -z6sQledZC0,
  EHAor8lbnuc, RNCziV-EDH4, oDbMaqPZBi4 fail in every arm: the frame dissolves into noise by f48-80, not tracking.
- Screen only: step-10 previews show position, not appearance or permanence. Full text: PREREG.md, Phase 5 result.

## Phase 6 confirmation result (27 Nov 2026)
- RunPod A100 80GB PCIe, 20 static cases x `ttm_masked_scale` / `x1.0` x seed 0 = 40 clips, all in one session
  (`r2jiwwly9vksp7-20261127T130857Z-aaa314`); checks, scoring (tier A, bf16 judge) and read-out on that pod; no clip regenerated.
- Primary: mean +0.074, 95% bootstrap [-0.075, +0.226], 12 up / 7 down / 1 tied, one-sided Wilcoxon p = 0.1868 ->
  **not confirmed**. Guardrails: motion visible +0.126 ok, permanence visible -0.055 FAIL, appearance visible -0.027 ok.
- Exploratory: shrunk factor (11) +0.185 vs enlarged (9) -0.060; camera failures 10 -> 7, kept 7 -> 11.
- Cost ~9.9 h, ~$19.9 at $2.00/h. `pack` did not run; slim results tar made by hand, kept in `~/e3m_results/p6/pod`
  (not committed). Full text: PREREG.md, Phase 6 result.
