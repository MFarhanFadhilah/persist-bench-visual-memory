# E3P - camera-prefix patch: which blocks turn the camera into the layout?

- **Owner:** Jiwon · **Started:** 2026-11-16 · **Status:** launching (camera thread)
- **Question:** in a minimal pair where only the camera's translation scale differs (former lost case, seed 1: x1.0
  loses the tower, x0.1794 keeps it in place; Hans's E2), how many of the first blocks must see the x0.1794 camera for
  the tower to land in place? A patch (give blocks 0..b the good run's camera), not an ablation (E3D).
- **Pre-registration:** `prereg/E3P.md` (committed before the first clip).
- **Run (planned):** `configs/e3p_camera_patch.yaml` (seed 1: `baseline`, `units`, `pre_b00-02` ... `pre_b00-29`,
  `suf_b09-29`, `suf_b15-29`) then `configs/e3p_ends_s2.yaml` (seed 2: `baseline`, `units`), both with
  `--set cases.table=~/e3r_cases.csv`; every clip stopped after step 10. Dry run: 14 clips, 126 min, ~$1.8. GCP L4.
- **Code state:** new mode `swap_camera` (`vmem/models/ablation.py`, `hooks.py`, `recammaster.case_camera`), tests in
  `tests/test_swap_camera.py` and `tests/test_ablation.py`; main merged in for `sampling.camera_translation_scale`.
- **Checks at readout:** gate 1 (the pair holds on this machine); gate 2 (`pre_b00-29` == `units`, same file).
- **Results:** pending. **Findings:** none yet.
- **Files:** `scripts/e3p_results.py` (tracks each preview, the registered calls and gates, b*).
- **Follow-ups:** if b* is found, patch only the attention routing (the `units` run's queries and keys with this run's
  values) at the blocks around b*.
