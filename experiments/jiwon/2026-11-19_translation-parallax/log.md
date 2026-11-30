# E3T - translation parallax and ReCamMaster's object permanence (pilot)

- **Owner:** Jiwon · **Started:** 2026-11-19 · **Status:** pilot read 19 Nov; full-archive confirmation pending (needs Hans's archive)
- **Question:** does the mismatch between the parallax ReCamMaster renders (as if the object sat at a fixed, close
  depth) and the true parallax (measured from the reference footage) predict its hidden-object permanence better than
  the camera path alone? Follows Hans's depth check (path / scene depth: not better).
- **Pre-registration:** `prereg/E3T.md`.
- **Data:** the 22 static request_46 cases in Hans's `archive_camera_paths.csv` (masks and cameras extracted to
  `~/e3m_v2/e3t_pilot`; scores from Hans's table via `git show origin/hans-model-experiments:...`). No GPU.
- **Results (19 Nov):** registered primary (misplacement at depth 5) fails (-0.13 vs path -0.36); true parallax alone
  weaker than path, GEN3C flat, as predicted. Exploratory: misplacement at depth 10-30 gives -0.57 to -0.65, stable
  when any one case is left out; interval on the gain includes 0. Details in `prereg/E3T.md` (Result).
- **Files:** `scripts/e3t_parallax.py` (`geometry` for one case, `run` for the correlations).
