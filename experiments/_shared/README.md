# experiments/_shared/

Helpers imported by two or more experiment folders. They live here once, instead of in one experiment's `scripts/`
with the other folders reaching into it. Each file is unchanged from its source except for path shims (see
`docs/reproducibility.md`). The tests beside them move to `tests/experiments/` with the other script tests.

| Helper | What it does | Author · source | Used by |
|---|---|---|---|
| `archive_scores.py` | joins Guangzhao's `per_case_scores.csv` (never committed) onto the archive tables at run time | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 01 (`select_cases`, `start_check`), 08 (`depth_check`), 06 (Fig. 6 input, T29) |
| `select_cases.py` | the case draw: pool filters, one case per video, seed 5787 | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 01, 07 (`build_e2c_table`, `e2c_read`) |
| `camera_units.py` | the camera-unit scale s = 2.0 / 11.146 = 0.1794 and scaled case tables | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07, 08 (Phases 5–6) |
| `tower.py` | the tower check: SAM 2 track of the object, the movement the camera does not explain, per-clip summary | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (Steps 4/5/5b, E2, E2C), 08 (P3 reader, P4 G1, Phases 5–6) |
| `build_e2c_table.py` | builds a ReCamMaster case table from a selection, prepared cases and captions | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (E2C), 08 (`p3_prepare`, Phase 6) |
| `e2_diag.py` | camera and placement calls, visible-frame drift, the comparison picture | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (E2, E2C), 08 (Phase 5–6 runners and notebooks) |
| `step4.py` | the Step 4 runner's clip layout and summary; also loaded by `e2_diag` | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (Steps 4/5/5b), and through `e2_diag` 08 |
| `e2_read.py` | the registered E2 rule on tower-check results; also loaded by `e2_diag` | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (E2), and through `e2_diag` 08 |
| `prepare_spare.py` | prepares spare cases' media for generation | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (Step 5/5b, E2C), 08 (`p6_media`) |
| `side_by_side.py` | side-by-side videos of input and outputs | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 07 (`e2_diag`, step notebooks), 08 (`warp_guide`, Phase 6 smoke) |
| `depth_check.py` | the depth check: path / depth vs path as a predictor (§7.2) | Hans · `notebooks/hans_e1/` @ `6d4fb77` | 08, 01 (`start_check`) |
| `e3o_measure.py` | E3O measurement; also `model_K`, the intrinsics after the model's crop | Jiwon · `experiments/jiwon/2026-11-19_offset-cameras/` @ `b9c46bb` | 05, 07 (E3I readouts), 11 (`e3w_warp`), `track_output_object` |
| `track_output_object.py` | SAM 2 track of the object in any output clip | Jiwon · `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/` @ `b9c46bb` | 03, 04 (E3S, E3B), 02 (E3R), 07 (`e3i_results`), 09 (`e3p_results`) |
| `report_figures.py` | the report-figure style and frame readers; draws Figs. 1–3 of Jiwon's figure set | Jiwon · `experiments/jiwon/2026-11-16_report-figures/` @ `b9c46bb` | 02, 04 (`boost_figure`) |
| `_paths.py` | the one-line shim to `experiments/vmem_paths.py`, as in every Jiwon folder | Jiwon · @ `b9c46bb` | the three Jiwon helpers above |

`scripts/camera_follow_check.py` (repository `scripts/`, from `main`) is shared as well. It stays in `scripts/`
because it is part of the library's tools.
