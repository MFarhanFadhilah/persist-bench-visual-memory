# E3S2 - is the Comedy flamingo case a true "lost" clip? (memory thread)

- **Owner:** Jiwon · **Started:** 2026-11-16 · **Status:** skipped 2026-11-17 00:39 UTC: the case's media is not on the VM (not under `~/data/dynamic/`); needs `pb_prepared.zip` (team Drive) or a rebuild, both a download (ask)
- **Question:** with our caption and seeds, does ReCamMaster follow the requested camera on
  `Comedy_8lCTOnkF5jQ_0000003_obj_0000` and still lose the flamingo in the hidden frames?
- **Pre-registration:** `prereg/E3M.md`, amendment 7 (calls per seed: kept / lost / camera failure; decision over 3
  seeds).
- **Why this case:** the only clean, in-range archive failure among our prepared Dev cases (path 2.29 over the 21
  latent poses; ReCamMaster invisible 0, visible 1.0; GEN3C invisible 0.93). The E3M lost case is a camera failure at
  x1.0 (translation scale), so it cannot answer the memory question.
- **Run:** E3S2, `configs/e3s2_screen.yaml` with `--set cases.table=~/e3s2_cases.csv` (built with
  `scripts/case_table_with_captions.py` from main's `data/cases/captions.csv`: caption_final = caption_raw, 135 words,
  sha256 a08b26d02606), seeds 0-2, 50 steps, CFG 5, camera x1.0, no hooks. GCP L4 `vmem-e3m`, after E3D in the same
  session. Dry run: 3 clips, 102 min, ~$1.4.
- **Checks at readout:** the media used for tracking is the VM's (copied to the bucket by the launcher); the camera's
  final yaw from `scripts/camera_follow_check.py` (main) where its error allows; frames by eye for the flamingo's
  identity.
- **Results:** pending. **Files:** `scripts/e3s2_results.py`.
