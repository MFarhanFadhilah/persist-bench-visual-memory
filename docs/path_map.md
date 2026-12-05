# Path map: where each file came from

Dated logs, pre-registrations, runbooks, notebooks and `docs/e3m_notes.md` keep the paths they were written with
(`notebooks/hans_e1/…`, `experiments/jiwon/…`, `experiments/shifeng/…`, `scripts/e3m/…`). Use this table to find
the same file on this branch. Each row gives the source branch and commit; check out that commit to see the file as it was.

**How it was made.** The files were copied onto this branch with `git checkout <sha> -- <path>`, so git records
them as additions, not renames, and `git log -M` alone cannot link them to their source. For each file that this
branch added, its first blob was matched to a path at the source commit. Renames and deletions on this branch
were then followed to `HEAD` with `git log --name-status -M`. Every path in the *On this branch* column exists at
`HEAD`. *Same content* means the file is byte-identical to its source. *Path fixes since* means only its paths
were edited (see the commits that touch it). *Edited on copy* means it was redacted when copied
([`redactions.md`](redactions.md)). A source file not listed here was not brought onto this branch and stays
on its source branch.

## Hans — `origin/hans_e2` @ `6d4fb77` (152 files)

| Source path | On this branch | |
|---|---|---|
| `notebooks/hans_e1/PREREG.md` | `prereg/hans_e1_PREREG.md` | same content |
| `notebooks/hans_e1/archive_camera_paths.csv` | `experiments/06_path_length_archive/scripts/archive_camera_paths.csv` | same content |
| `notebooks/hans_e1/archive_check_summary.txt` | `experiments/06_path_length_archive/scripts/archive_check_summary.txt` | same content |
| `notebooks/hans_e1/archive_scores.py` | `experiments/_shared/archive_scores.py` | same content |
| `notebooks/hans_e1/build_e2c_table.py` | `experiments/_shared/build_e2c_table.py` | path fixes since |
| `notebooks/hans_e1/camera_paths.csv` | `experiments/07_translation_downscaling/scripts/camera_paths.csv` | same content |
| `notebooks/hans_e1/camera_units.py` | `experiments/_shared/camera_units.py` | path fixes since |
| `notebooks/hans_e1/depth_check.ipynb` | `experiments/08_scaling_ablations/notebooks/depth_check.ipynb` | same content |
| `notebooks/hans_e1/depth_check.py` | `experiments/_shared/depth_check.py` | path fixes since |
| `notebooks/hans_e1/e2_cap.yaml` | `configs/e2_cap.yaml` | path fixes since |
| `notebooks/hans_e1/e2_colab.ipynb` | `experiments/07_translation_downscaling/notebooks/e2_colab.ipynb` | same content |
| `notebooks/hans_e1/e2_diag.py` | `experiments/_shared/e2_diag.py` | path fixes since |
| `notebooks/hans_e1/e2_fixed.yaml` | `configs/e2_fixed.yaml` | path fixes since |
| `notebooks/hans_e1/e2_read.py` | `experiments/_shared/e2_read.py` | path fixes since |
| `notebooks/hans_e1/e2_x1.yaml` | `configs/e2_x1.yaml` | path fixes since |
| `notebooks/hans_e1/e2c_captions.csv` | `experiments/07_translation_downscaling/scripts/e2c_captions.csv` | same content |
| `notebooks/hans_e1/e2c_cases.csv` | `experiments/07_translation_downscaling/scripts/e2c_cases.csv` | same content |
| `notebooks/hans_e1/e2c_colab.ipynb` | `experiments/07_translation_downscaling/notebooks/e2c_colab.ipynb` | same content |
| `notebooks/hans_e1/e2c_fixed.yaml` | `configs/e2c_fixed.yaml` | path fixes since |
| `notebooks/hans_e1/e2c_fwd.yaml` | `configs/e2c_fwd.yaml` | path fixes since |
| `notebooks/hans_e1/e2c_read.py` | `experiments/07_translation_downscaling/scripts/e2c_read.py` | path fixes since |
| `notebooks/hans_e1/e2c_selection.csv` | `experiments/07_translation_downscaling/scripts/e2c_selection.csv` | edited on copy (redacted) |
| `notebooks/hans_e1/e2c_x1.yaml` | `configs/e2c_x1.yaml` | path fixes since |
| `notebooks/hans_e1/extract_first_frames.py` | `experiments/01_case_selection/scripts/extract_first_frames.py` | path fixes since |
| `notebooks/hans_e1/hans_e1_camera_paths.py` | `experiments/06_path_length_archive/scripts/hans_e1_camera_paths.py` | path fixes since |
| `notebooks/hans_e1/p3_prepare.py` | `experiments/08_scaling_ablations/scripts/p3_prepare.py` | path fixes since |
| `notebooks/hans_e1/p3_read.py` | `experiments/08_scaling_ablations/scripts/p3_read.py` | path fixes since |
| `notebooks/hans_e1/p3_replacements.csv` | `experiments/08_scaling_ablations/scripts/p3_replacements.csv` | same content |
| `notebooks/hans_e1/p3_selection.csv` | `experiments/08_scaling_ablations/scripts/p3_selection.csv` | same content |
| `notebooks/hans_e1/p4/analysis/distance_limit_cases.csv` | `experiments/08_scaling_ablations/scripts/p4/analysis/distance_limit_cases.csv` | same content |
| `notebooks/hans_e1/p4/analysis/eligible.csv` | `experiments/08_scaling_ablations/scripts/p4/analysis/eligible.csv` | same content |
| `notebooks/hans_e1/p4/analysis/fig_rho_D_curve.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/fig_rho_D_curve.png` | same content |
| `notebooks/hans_e1/p4/analysis/g1_results.json` | `experiments/08_scaling_ablations/scripts/p4/analysis/g1_results.json` | same content |
| `notebooks/hans_e1/p4/analysis/hist_M_15_deg.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/hist_M_15_deg.png` | same content |
| `notebooks/hans_e1/p4/analysis/hist_P_deg.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/hist_P_deg.png` | same content |
| `notebooks/hans_e1/p4/analysis/hist_depth0_reliable.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/hist_depth0_reliable.png` | same content |
| `notebooks/hans_e1/p4/analysis/hist_max_target_turn_deg.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/hist_max_target_turn_deg.png` | same content |
| `notebooks/hans_e1/p4/analysis/hist_offcentre0_deg.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/hist_offcentre0_deg.png` | same content |
| `notebooks/hans_e1/p4/analysis/hist_path.png` | `experiments/08_scaling_ablations/scripts/p4/analysis/hist_path.png` | same content |
| `notebooks/hans_e1/p4/analysis/object_depth.csv` | `experiments/08_scaling_ablations/scripts/p4/analysis/object_depth.csv` | same content |
| `notebooks/hans_e1/p4/analysis/phase4_results.json` | `experiments/08_scaling_ablations/scripts/p4/analysis/phase4_results.json` | same content |
| `notebooks/hans_e1/p4/analysis/phase4_results.md` | `experiments/08_scaling_ablations/scripts/p4/analysis/phase4_results.md` | same content |
| `notebooks/hans_e1/p4/log.md` | `experiments/08_scaling_ablations/scripts/p4/log.md` | same content |
| `notebooks/hans_e1/p4/scripts/analyse.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/analyse.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/camera_distributions.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/camera_distributions.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/case_geometry.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/case_geometry.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/check_units.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/check_units.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/coverage.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/coverage.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/depth_pro_check.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/depth_pro_check.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/eligible.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/eligible.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/g1_track.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/g1_track.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/input_depth_all.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/input_depth_all.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/object_depth.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/object_depth.py` | path fixes since |
| `notebooks/hans_e1/p4/scripts/path_outliers.py` | `experiments/08_scaling_ablations/scripts/p4/scripts/path_outliers.py` | path fixes since |
| `notebooks/hans_e1/p5/p5_cases.csv` | `experiments/08_scaling_ablations/scripts/p5/p5_cases.csv` | same content |
| `notebooks/hans_e1/p5/p5_cases_scaled.csv` | `experiments/08_scaling_ablations/scripts/p5/p5_cases_scaled.csv` | same content |
| `notebooks/hans_e1/p5/p5_colab.ipynb` | `experiments/08_scaling_ablations/notebooks/p5_colab.ipynb` | same content |
| `notebooks/hans_e1/p5/p5_prepare.py` | `experiments/08_scaling_ablations/scripts/p5/p5_prepare.py` | path fixes since |
| `notebooks/hans_e1/p5/p5_read.py` | `experiments/08_scaling_ablations/scripts/p5/p5_read.py` | path fixes since |
| `notebooks/hans_e1/p5/p5_scale.yaml` | `configs/p5_scale.yaml` | path fixes since |
| `notebooks/hans_e1/p5/p5_selection.csv` | `experiments/08_scaling_ablations/scripts/p5/p5_selection.csv` | same content |
| `notebooks/hans_e1/p5/p5_ttm_masked.yaml` | `configs/p5_ttm_masked.yaml` | path fixes since |
| `notebooks/hans_e1/p5/p5_ttm_masked_scale.yaml` | `configs/p5_ttm_masked_scale.yaml` | path fixes since |
| `notebooks/hans_e1/p5/p5_vm.md` | `experiments/08_scaling_ablations/scripts/p5/p5_vm.md` | same content |
| `notebooks/hans_e1/p5/p5_vm.sh` | `experiments/08_scaling_ablations/scripts/p5/p5_vm.sh` | path fixes since |
| `notebooks/hans_e1/p5/p5_x1.yaml` | `configs/p5_x1.yaml` | path fixes since |
| `notebooks/hans_e1/p5/test_p5_prepare.py` | `tests/experiments/test_08_p5_prepare.py` | path fixes since |
| `notebooks/hans_e1/p5/test_p5_read.py` | `tests/experiments/test_08_p5_read.py` | path fixes since |
| `notebooks/hans_e1/p6/PREREG_p6_draft.md` | (removed on this branch) | removed |
| `notebooks/hans_e1/p6/build_guide_mps.py` | `experiments/08_scaling_ablations/scripts/p6/build_guide_mps.py` | path fixes since |
| `notebooks/hans_e1/p6/build_guides.sh` | `experiments/08_scaling_ablations/scripts/p6/build_guides.sh` | path fixes since |
| `notebooks/hans_e1/p6/check_guides.py` | `experiments/08_scaling_ablations/scripts/p6/check_guides.py` | path fixes since |
| `notebooks/hans_e1/p6/draw_p6.py` | `experiments/08_scaling_ablations/scripts/p6/draw_p6.py` | same content |
| `notebooks/hans_e1/p6/explore/README.md` | `experiments/08_scaling_ablations/scripts/p6/explore/README.md` | same content |
| `notebooks/hans_e1/p6/explore/explore_p6.py` | `experiments/08_scaling_ablations/scripts/p6/explore/explore_p6.py` | path fixes since |
| `notebooks/hans_e1/p6/extract_used_uids.py` | `experiments/08_scaling_ablations/scripts/p6/extract_used_uids.py` | same content |
| `notebooks/hans_e1/p6/make_bundle.sh` | `experiments/08_scaling_ablations/scripts/p6/make_bundle.sh` | path fixes since |
| `notebooks/hans_e1/p6/p6_captions.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_captions.csv` | same content |
| `notebooks/hans_e1/p6/p6_captions_draft.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_captions_draft.csv` | same content |
| `notebooks/hans_e1/p6/p6_cases.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_cases.csv` | same content |
| `notebooks/hans_e1/p6/p6_cases_scaled.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_cases_scaled.csv` | same content |
| `notebooks/hans_e1/p6/p6_colab.ipynb` | `experiments/08_scaling_ablations/notebooks/p6_colab.ipynb` | same content |
| `notebooks/hans_e1/p6/p6_draw_log.txt` | `experiments/08_scaling_ablations/scripts/p6/p6_draw_log.txt` | same content |
| `notebooks/hans_e1/p6/p6_media.py` | `experiments/08_scaling_ablations/scripts/p6/p6_media.py` | path fixes since |
| `notebooks/hans_e1/p6/p6_prepare.py` | `experiments/08_scaling_ablations/scripts/p6/p6_prepare.py` | path fixes since |
| `notebooks/hans_e1/p6/p6_read.py` | `experiments/08_scaling_ablations/scripts/p6/p6_read.py` | path fixes since |
| `notebooks/hans_e1/p6/p6_replacements.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_replacements.csv` | same content |
| `notebooks/hans_e1/p6/p6_runpod.md` | `experiments/08_scaling_ablations/scripts/p6/p6_runpod.md` | same content |
| `notebooks/hans_e1/p6/p6_runpod.sh` | `experiments/08_scaling_ablations/scripts/p6/p6_runpod.sh` | path fixes since |
| `notebooks/hans_e1/p6/p6_selection.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_selection.csv` | same content |
| `notebooks/hans_e1/p6/p6_slots.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_slots.csv` | same content |
| `notebooks/hans_e1/p6/p6_smoke_cases_scaled.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_smoke_cases_scaled.csv` | same content |
| `notebooks/hans_e1/p6/p6_smoke_colab.ipynb` | `experiments/08_scaling_ablations/notebooks/p6_smoke_colab.ipynb` | same content |
| `notebooks/hans_e1/p6/p6_smoke_dataset.py` | `experiments/08_scaling_ablations/scripts/p6/p6_smoke_dataset.py` | path fixes since |
| `notebooks/hans_e1/p6/p6_smoke_full.yaml` | `configs/p6_smoke_full.yaml` | path fixes since |
| `notebooks/hans_e1/p6/p6_spares.csv` | `experiments/08_scaling_ablations/scripts/p6/p6_spares.csv` | same content |
| `notebooks/hans_e1/p6/p6_ttm_masked_scale.yaml` | `configs/p6_ttm_masked_scale.yaml` | path fixes since |
| `notebooks/hans_e1/p6/p6_x1.yaml` | `configs/p6_x1.yaml` | path fixes since |
| `notebooks/hans_e1/p6/test_p6_draw.py` | `tests/experiments/test_08_p6_draw.py` | path fixes since |
| `notebooks/hans_e1/p6/test_p6_prepare.py` | `tests/experiments/test_08_p6_prepare.py` | path fixes since |
| `notebooks/hans_e1/p6/test_p6_read.py` | `tests/experiments/test_08_p6_read.py` | path fixes since |
| `notebooks/hans_e1/p6/used_uids/e2c_selection.txt` | `experiments/08_scaling_ablations/scripts/p6/used_uids/e2c_selection.txt` | same content |
| `notebooks/hans_e1/p6/used_uids/short_path_failures.txt` | `experiments/08_scaling_ablations/scripts/p6/used_uids/short_path_failures.txt` | same content |
| `notebooks/hans_e1/p6/used_uids/step5b_screen.txt` | `experiments/08_scaling_ablations/scripts/p6/used_uids/step5b_screen.txt` | same content |
| `notebooks/hans_e1/prepare_spare.py` | `experiments/_shared/prepare_spare.py` | path fixes since |
| `notebooks/hans_e1/runpod_common.sh` | `experiments/08_scaling_ablations/scripts/runpod_common.sh` | same content |
| `notebooks/hans_e1/seeds.yaml` | `configs/seeds.yaml` | path fixes since |
| `notebooks/hans_e1/seeds_units.yaml` | `configs/seeds_units.yaml` | path fixes since |
| `notebooks/hans_e1/select_cases.py` | `experiments/_shared/select_cases.py` | path fixes since |
| `notebooks/hans_e1/short_path_failures.csv` | `experiments/06_path_length_archive/scripts/short_path_failures.csv` | edited on copy (redacted) |
| `notebooks/hans_e1/side_by_side.py` | `experiments/_shared/side_by_side.py` | same content |
| `notebooks/hans_e1/start_check.py` | `experiments/01_case_selection/scripts/start_check.py` | path fixes since |
| `notebooks/hans_e1/start_check_result.txt` | `experiments/01_case_selection/scripts/start_check_result.txt` | same content |
| `notebooks/hans_e1/start_fix.py` | `experiments/01_case_selection/scripts/start_fix.py` | path fixes since |
| `notebooks/hans_e1/start_offsets.csv` | `experiments/01_case_selection/scripts/start_offsets.csv` | same content |
| `notebooks/hans_e1/step4.py` | `experiments/_shared/step4.py` | same content |
| `notebooks/hans_e1/step4.yaml` | `configs/step4.yaml` | path fixes since |
| `notebooks/hans_e1/step4_6qyut.ipynb` | `experiments/07_translation_downscaling/notebooks/step4_6qyut.ipynb` | same content |
| `notebooks/hans_e1/step5.yaml` | `configs/step5.yaml` | path fixes since |
| `notebooks/hans_e1/step5_caption.txt` | `experiments/07_translation_downscaling/scripts/step5_caption.txt` | same content |
| `notebooks/hans_e1/step5_cases.csv` | `experiments/07_translation_downscaling/scripts/step5_cases.csv` | same content |
| `notebooks/hans_e1/step5_results/step5b_screen.csv` | `experiments/07_translation_downscaling/scripts/step5_results/step5b_screen.csv` | same content |
| `notebooks/hans_e1/step5_vmhpq.ipynb` | `experiments/07_translation_downscaling/notebooks/step5_vmhpq.ipynb` | same content |
| `notebooks/hans_e1/step5b.yaml` | `configs/step5b.yaml` | path fixes since |
| `notebooks/hans_e1/step5b_caption.txt` | `experiments/07_translation_downscaling/scripts/step5b_caption.txt` | same content |
| `notebooks/hans_e1/step5b_cases.csv` | `experiments/07_translation_downscaling/scripts/step5b_cases.csv` | same content |
| `notebooks/hans_e1/step5b_nuiue.ipynb` | `experiments/07_translation_downscaling/notebooks/step5b_nuiue.ipynb` | same content |
| `notebooks/hans_e1/test_archive_scores.py` | `tests/experiments/test_shared_archive_scores.py` | path fixes since |
| `notebooks/hans_e1/test_build_e2c_table.py` | `tests/experiments/test_shared_build_e2c_table.py` | path fixes since |
| `notebooks/hans_e1/test_camera_units.py` | `tests/experiments/test_shared_camera_units.py` | path fixes since |
| `notebooks/hans_e1/test_depth_check.py` | `tests/experiments/test_shared_depth_check.py` | path fixes since |
| `notebooks/hans_e1/test_e2_diag.py` | `tests/experiments/test_shared_e2_diag.py` | path fixes since |
| `notebooks/hans_e1/test_e2_read.py` | `tests/experiments/test_shared_e2_read.py` | path fixes since |
| `notebooks/hans_e1/test_e2c_read.py` | `tests/experiments/test_07_e2c_read.py` | path fixes since |
| `notebooks/hans_e1/test_p3_prepare.py` | `tests/experiments/test_08_p3_prepare.py` | path fixes since |
| `notebooks/hans_e1/test_p3_read.py` | `tests/experiments/test_08_p3_read.py` | path fixes since |
| `notebooks/hans_e1/test_p4_analyse.py` | `tests/experiments/test_08_p4_analyse.py` | path fixes since |
| `notebooks/hans_e1/test_p4_distance_limit.py` | `tests/experiments/test_08_p4_distance_limit.py` | path fixes since |
| `notebooks/hans_e1/test_p4_eligible.py` | `tests/experiments/test_08_p4_eligible.py` | path fixes since |
| `notebooks/hans_e1/test_p4_g1.py` | `tests/experiments/test_08_p4_g1.py` | path fixes since |
| `notebooks/hans_e1/test_p4_object_depth.py` | `tests/experiments/test_08_p4_object_depth.py` | path fixes since |
| `notebooks/hans_e1/test_select_cases.py` | `tests/experiments/test_shared_select_cases.py` | path fixes since |
| `notebooks/hans_e1/test_start_check.py` | `tests/experiments/test_01_start_check.py` | path fixes since |
| `notebooks/hans_e1/test_start_fix.py` | `tests/experiments/test_01_start_fix.py` | path fixes since |
| `notebooks/hans_e1/test_step4.py` | `tests/experiments/test_shared_step4.py` | path fixes since |
| `notebooks/hans_e1/test_tower.py` | `tests/experiments/test_shared_tower.py` | path fixes since |
| `notebooks/hans_e1/test_ttm_loader.py` | `tests/experiments/test_08_ttm_loader.py` | path fixes since |
| `notebooks/hans_e1/test_warp_guide.py` | `tests/experiments/test_08_warp_guide.py` | path fixes since |
| `notebooks/hans_e1/tower.py` | `experiments/_shared/tower.py` | path fixes since |
| `notebooks/hans_e1/ttm_loader.py` | `experiments/08_scaling_ablations/scripts/ttm_loader.py` | same content |
| `notebooks/hans_e1/units.yaml` | `configs/units.yaml` | path fixes since |
| `notebooks/hans_e1/warp_guide.py` | `experiments/08_scaling_ablations/scripts/warp_guide.py` | path fixes since |

## Jiwon — `origin/model/e3m-attention-maps` @ `b9c46bb` (72 files)

| Source path | On this branch | |
|---|---|---|
| `experiments/jiwon/2026-10-28_e3m-attention-maps/log.md` | `experiments/02_attention_tracking/logs/2026-10-28_e3m-attention-maps.md` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/breakdown.py` | `experiments/02_attention_tracking/scripts/breakdown.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/build_data.py` | `experiments/02_attention_tracking/scripts/build_data.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/build_explorer.py` | `experiments/02_attention_tracking/scripts/build_explorer.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/build_findings.py` | `experiments/02_attention_tracking/scripts/build_findings.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/build_site.py` | `experiments/02_attention_tracking/scripts/build_site.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/frame_matrix.py` | `experiments/02_attention_tracking/scripts/frame_matrix.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/looking_back.py` | `experiments/02_attention_tracking/scripts/looking_back.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/render.py` | `experiments/02_attention_tracking/scripts/render.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/verify_e3m.py` | `experiments/02_attention_tracking/scripts/verify_e3m.py` | same content |
| `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/verify_pass2.py` | `experiments/02_attention_tracking/scripts/verify_pass2.py` | same content |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/log.md` | `experiments/03_block18_knockout/logs/2026-10-29_e3k-cut-e3s-screen.md` | same content |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/e3k.py` | `experiments/03_block18_knockout/scripts/e3k.py` | same content |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/early_blocks.py` | `experiments/03_block18_knockout/scripts/early_blocks.py` | same content |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/flow.py` | `experiments/03_block18_knockout/scripts/flow.py` | same content |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/flow_paths.py` | `experiments/03_block18_knockout/scripts/flow_paths.py` | same content |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/track_clip.py` | `experiments/03_block18_knockout/scripts/track_clip.py` | path fixes since |
| `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/track_output_object.py` | `experiments/_shared/track_output_object.py` | path fixes since |
| `experiments/jiwon/2026-11-04_key-view/log.md` | `experiments/02_attention_tracking/logs/2026-11-04_key-view.md` | same content |
| `experiments/jiwon/2026-11-04_key-view/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-04_key-view/scripts/key_view.py` | `experiments/02_attention_tracking/scripts/key_view.py` | same content |
| `experiments/jiwon/2026-11-05_e3b-boost/log.md` | `experiments/04_lost_object_displaced/logs/2026-11-05_e3b-boost.md` | same content |
| `experiments/jiwon/2026-11-05_e3b-boost/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-05_e3b-boost/scripts/e3b_plan.py` | `experiments/04_lost_object_displaced/scripts/e3b_plan.py` | same content |
| `experiments/jiwon/2026-11-05_e3b-boost/scripts/e3b_results.py` | `experiments/04_lost_object_displaced/scripts/e3b_results.py` | same content |
| `experiments/jiwon/2026-11-05_e3b-boost/scripts/e3b_strip.py` | `experiments/04_lost_object_displaced/scripts/e3b_strip.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/log.md` | `experiments/02_attention_tracking/logs/2026-11-05_e3r-per-token.md` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/build_e3r.py` | `experiments/02_attention_tracking/scripts/build_e3r.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/build_ledger.py` | `experiments/02_attention_tracking/scripts/build_ledger.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/build_ledger_viz.py` | `experiments/02_attention_tracking/scripts/build_ledger_viz.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3m_scenarios_q.py` | `experiments/02_attention_tracking/scripts/e3m_scenarios_q.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3r_compare.py` | `experiments/02_attention_tracking/scripts/e3r_compare.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3r_depth.py` | `experiments/02_attention_tracking/scripts/e3r_depth.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3r_flow.py` | `experiments/02_attention_tracking/scripts/e3r_flow.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3r_frames.py` | `experiments/02_attention_tracking/scripts/e3r_frames.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3r_hops.py` | `experiments/02_attention_tracking/scripts/e3r_hops.py` | same content |
| `experiments/jiwon/2026-11-05_e3r-per-token/scripts/e3r_scenarios.py` | `experiments/02_attention_tracking/scripts/e3r_scenarios.py` | same content |
| `experiments/jiwon/2026-11-16_camera-prefix-patch/log.md` | `experiments/09_blockwise_camera/logs/2026-11-16_camera-prefix-patch.md` | same content |
| `experiments/jiwon/2026-11-16_camera-prefix-patch/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-16_camera-prefix-patch/scripts/e3p_results.py` | `experiments/09_blockwise_camera/scripts/e3p_results.py` | path fixes since |
| `experiments/jiwon/2026-11-16_e3s2-comedy-screen/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-16_ground-truth-l18-replace/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-16_report-figures/figures/numbers.json` | `experiments/02_attention_tracking/results/numbers.json` | same content |
| `experiments/jiwon/2026-11-16_report-figures/figures/numbers_fig5.json` | `experiments/02_attention_tracking/results/numbers_fig5.json` | same content |
| `experiments/jiwon/2026-11-16_report-figures/figures/numbers_fig6.json` | `experiments/02_attention_tracking/results/numbers_fig6.json` | same content |
| `experiments/jiwon/2026-11-16_report-figures/log.md` | `experiments/02_attention_tracking/logs/2026-11-16_report-figures.md` | same content |
| `experiments/jiwon/2026-11-16_report-figures/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-16_report-figures/scripts/boost_figure.py` | `experiments/04_lost_object_displaced/scripts/boost_figure.py` | same content |
| `experiments/jiwon/2026-11-16_report-figures/scripts/hop_figure.py` | `experiments/02_attention_tracking/scripts/hop_figure.py` | same content |
| `experiments/jiwon/2026-11-16_report-figures/scripts/report_figures.py` | `experiments/_shared/report_figures.py` | path fixes since |
| `experiments/jiwon/2026-11-16_stable-flow-dropout/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-19_offset-cameras/log.md` | `experiments/05_depth_test/logs/2026-11-19_offset-cameras.md` | same content |
| `experiments/jiwon/2026-11-19_offset-cameras/scripts/e3o_measure.py` | `experiments/_shared/e3o_measure.py` | path fixes since |
| `experiments/jiwon/2026-11-19_offset-cameras/scripts/e3o_prepare.py` | `experiments/05_depth_test/scripts/e3o_prepare.py` | path fixes since |
| `experiments/jiwon/2026-11-19_offset-cameras/scripts/e3o_truth.py` | `experiments/05_depth_test/scripts/e3o_truth.py` | path fixes since |
| `experiments/jiwon/2026-11-26_injected-reprojection/log.md` | `experiments/07_translation_downscaling/logs/2026-11-26_injected-reprojection.md` | same content |
| `experiments/jiwon/2026-11-26_injected-reprojection/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_control_sheet.py` | `experiments/07_translation_downscaling/scripts/e3i_control_sheet.py` | path fixes since |
| `experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_results.py` | `experiments/07_translation_downscaling/scripts/e3i_results.py` | path fixes since |
| `experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_rotonly_geometry.py` | `experiments/07_translation_downscaling/scripts/e3i_rotonly_geometry.py` | path fixes since |
| `experiments/jiwon/2026-11-28_translation-warp/log.md` | `experiments/11_geometry_translation/logs/2026-11-28_translation-warp.md` | same content |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_carried.py` | `experiments/11_geometry_translation/scripts/e3w_carried.py` | same content |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_depth.py` | `experiments/11_geometry_translation/scripts/e3w_depth.py` | same content |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_highrise.py` | `experiments/11_geometry_translation/scripts/e3w_highrise.py` | same content |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_reassess.py` | `experiments/11_geometry_translation/scripts/e3w_reassess.py` | same content |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_turn.py` | `experiments/11_geometry_translation/scripts/e3w_turn.py` | same content |
| `experiments/jiwon/2026-11-28_translation-warp/scripts/e3w_warp.py` | `experiments/11_geometry_translation/scripts/e3w_warp.py` | path fixes since |
| `notebooks/e3m_colab.ipynb` | `experiments/02_attention_tracking/notebooks/e3m_colab.ipynb` | same content |

## Shifeng — `origin/model/e3p-h2-h3` @ `9320664` (7 files)

| Source path | On this branch | |
|---|---|---|
| `experiments/shifeng/2026-11-29_e3p-h2-h3/log.md` | `experiments/09_blockwise_camera/logs/2026-11-29_e3p-h2-h3.md` | same content |
| `experiments/shifeng/2026-11-29_e3p-h2-h3/scripts/_paths.py` | `experiments/02_attention_tracking/scripts/_paths.py` | path fixes since |
| `experiments/shifeng/2026-11-29_e3p-h2-h3/scripts/e3p_figures.py` | `experiments/09_blockwise_camera/scripts/e3p_figures.py` | same content |
| `experiments/shifeng/2026-11-29_e3p-h2-h3/scripts/frame_strips.py` | `experiments/09_blockwise_camera/scripts/frame_strips.py` | same content |
| `experiments/shifeng/2026-11-29_e3p-h2-h3/vm/dryrun_e3ph3.sh` | `experiments/09_blockwise_camera/scripts/vm/dryrun_e3ph3.sh` | same content |
| `experiments/shifeng/2026-11-29_e3p-h2-h3/vm/e3ph3_vm.yaml` | `experiments/09_blockwise_camera/scripts/vm/e3ph3_vm.yaml` | same content |
| `experiments/shifeng/2026-11-29_e3p-h2-h3/vm/launch_e3ph3.sh` | `experiments/09_blockwise_camera/scripts/vm/launch_e3ph3.sh` | same content |

## Shifeng — `origin/docs/object-direction` @ `441e3bd` (7 files)

| Source path | On this branch | |
|---|---|---|
| `docs/object_direction/figs/fig1_object_direction_by_block.png` | `experiments/10_residual_stream/object_direction/results/figs/fig1_object_direction_by_block.png` | same content |
| `docs/object_direction/figs/fig2_participation_ratio.png` | `experiments/10_residual_stream/object_direction/results/figs/fig2_participation_ratio.png` | same content |
| `docs/object_direction/figs/fig3_denoising.png` | `experiments/10_residual_stream/object_direction/results/figs/fig3_denoising.png` | same content |
| `docs/object_direction/milestone_d_e.md` | `experiments/10_residual_stream/object_direction/logs/milestone_d_e.md` | same content |
| `docs/object_direction/object_direction_summary.json` | `experiments/10_residual_stream/object_direction/results/object_direction_summary.json` | same content |
| `tests/test_object_direction.py` | `tests/test_object_direction.py` | same content (moved back from `experiments/10_residual_stream/object_direction/scripts/` with T47) |
| `vmem/analysis/object_direction.py` | `vmem/analysis/object_direction.py` | same content (moved back with T47; `Clip.load`'s `grid` merged with E3R's `key_maps` lookup) |

## Shifeng — `origin/docs/circuits-demo-e3m` @ `c1412c4` (21 files)

| Source path | On this branch | |
|---|---|---|
| `experiments/shifeng/2026-11-05_circuits-demo/README.md` | `experiments/10_residual_stream/head_circuits/logs/2026-11-05_circuits-demo.md` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/ruff.toml` | `experiments/10_residual_stream/head_circuits/ruff.toml` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/circuits.py` | `experiments/10_residual_stream/head_circuits/scripts/circuits.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/clip.py` | `experiments/10_residual_stream/head_circuits/scripts/clip.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/common.py` | `experiments/10_residual_stream/head_circuits/scripts/common.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/decode.py` | `experiments/10_residual_stream/head_circuits/scripts/decode.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/defuse.py` | `experiments/10_residual_stream/head_circuits/scripts/defuse.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/export.py` | `experiments/10_residual_stream/head_circuits/scripts/export.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/export2.py` | `experiments/10_residual_stream/head_circuits/scripts/export2.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/export3.py` | `experiments/10_residual_stream/head_circuits/scripts/export3.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/export_wts.py` | `experiments/10_residual_stream/head_circuits/scripts/export_wts.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/gate_heads.py` | `experiments/10_residual_stream/head_circuits/scripts/gate_heads.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/geom.py` | `experiments/10_residual_stream/head_circuits/scripts/geom.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/headwrite.py` | `experiments/10_residual_stream/head_circuits/scripts/headwrite.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/nmf_q.py` | `experiments/10_residual_stream/head_circuits/scripts/nmf_q.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/ov_test.py` | `experiments/10_residual_stream/head_circuits/scripts/ov_test.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/qk_test.py` | `experiments/10_residual_stream/head_circuits/scripts/qk_test.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/qk_test2.py` | `experiments/10_residual_stream/head_circuits/scripts/qk_test2.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/report_figures.py` | `experiments/10_residual_stream/head_circuits/scripts/report_figures.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/variables.py` | `experiments/10_residual_stream/head_circuits/scripts/variables.py` | same content |
| `experiments/shifeng/2026-11-05_circuits-demo/scripts/wts.py` | `experiments/10_residual_stream/head_circuits/scripts/wts.py` | same content |

## Shifeng — `origin/model/e3d-direction-steer` @ `cd5e640` (3 files)

| Source path | On this branch | |
|---|---|---|
| `configs/e3u_direction.yaml` | `experiments/10_residual_stream/e3u_direction_removal/configs/e3u_direction.yaml` | path fixes since |
| `configs/e3u_windows.yaml` | `experiments/10_residual_stream/e3u_direction_removal/configs/e3u_windows.yaml` | path fixes since |
| `tests/test_steering.py` | `experiments/10_residual_stream/e3u_direction_removal/scripts/test_steering.py` | same content |

## Paths on `main @ 492d68f` that are not on this branch

The library on this branch (`vmem/`, `tests/`, `configs/`, `scripts/`, `data/`) comes from `b9c46bb`, which
branches from `main`. The files below are on `main` but not here, under any path:

| Path on `main` | Where it is now |
|---|---|
| `scripts/e3m/*.py` | `b9c46bb` moved them to `experiments/jiwon/2026-10-28_e3m-attention-maps/scripts/`, and they are now in `experiments/02_attention_tracking/scripts/` (`track_output_object.py` is in `experiments/_shared/`), as of `b9c46bb` (see the table above) |
| `scripts/e3m/*.html` (page templates) | left out of this branch (the results site); on `main` |
| `notebooks/e3m_colab.ipynb` | `experiments/02_attention_tracking/notebooks/e3m_colab.ipynb`, as of `b9c46bb` |
| `prereg/E0.md`, `E0S.md`, `E0T.md`, `E1.md`, `E3F.md` | on `main` only; their configs stay in `configs/` for the library tests ([`configs/README.md`](../configs/README.md)) |
| `configs/e3f_check.yaml`, `configs/e3f_steer.yaml`, `notebooks/e3f_colab.ipynb` | E3F, on `main` only |
| `configs/e2_windows.yaml` | on `main` only (E2 timestep windows, never run) |
| `configs/persist-bench-visual-memory.code-workspace` | an editor file; on `main` only |
| `AGENTS.md`, `CLAUDE.md` | agent instructions; on `main` only |
