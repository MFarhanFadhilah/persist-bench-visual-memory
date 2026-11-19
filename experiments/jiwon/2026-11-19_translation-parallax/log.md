# E3T - translation parallax and ReCamMaster's object permanence (pilot)

- **Owner:** Jiwon · **Started:** 2026-11-19 · **Status:** registered; pilot on 22 static cases
- **Question:** does the mismatch between the parallax ReCamMaster renders (as if the object sat at a fixed, close
  depth) and the true parallax (measured from the reference footage) predict its hidden-object permanence better than
  the camera path alone? Follows Hans's depth check (path / scene depth: not better).
- **Pre-registration:** `prereg/E3T.md`.
- **Data:** the 22 static request_46 cases in Hans's `archive_camera_paths.csv` (masks and cameras extracted to
  `~/e3m_v2/e3t_pilot`; scores from Hans's table via `git show origin/hans-model-experiments:...`). No GPU.
- **Results:** pending.
- **Files:** `scripts/e3t_parallax.py` (`geometry` for one case, `run` for the correlations).
