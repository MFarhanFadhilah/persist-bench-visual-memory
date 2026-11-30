# E3P - camera-prefix patch: which blocks turn the camera into the layout?

- **Owner:** Jiwon · **Started:** 2026-11-16 · **Status:** sweep read 18 Nov; amendment 2 (window) read 19 Nov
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
- **Results (18 Nov):** gates pass (the pair holds at seeds 1 and 2; `pre_b00-29` == `units`). b* = 11 (0-11 in place but faint, 0.41 of the footprint's size; 0-14 on like `units`); `suf_b09-29` in place, `suf_b15-29` not. No flags; the eye check of the four not-in-place swap clips excluded none. Reading: the camera becomes the layout in blocks 9-14; blocks 0-8 are neither enough nor needed. Page: https://claude.ai/artifact/34ri9iFvai559pL3gSUDjh (`scripts/build_e3p_page.py`).
- **Amendment 2 (19 Nov):** the x0.1794 camera in blocks 9-14 only, each half, and everywhere except 9-14 (`configs/e3p_window.yaml`, seeds 1-2, 8 previews). Result: blocks 9-14 are needed at both seeds (`ex_b09-14` not in place at either) and enough on their own at seed 1 only (`win_b09-14` in place at seed 1, not at seed 2); neither half is enough alone. The seed-1 window clip shows colour blotches at the tower in frames 64-80 (eye).
- **Files:** `scripts/e3p_results.py` (tracks each preview, the registered calls and gates, b*).
- **Follow-ups:** if b* is found, patch only the attention routing (the `units` run's queries and keys with this run's
  values) at the blocks around b*.
