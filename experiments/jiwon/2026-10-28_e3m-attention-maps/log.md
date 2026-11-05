# E3M - where ReCamMaster's attention keeps the object (region level)

- **Owner:** Jiwon · **Started:** 2026-10-28 · **Status:** closed (superseded in detail by E3R, 2026-11-05)
- **Question:** which DiT block's self-attention carries the input object into the generated frames where the input
  no longer shows it, and does the kept case differ from the lost case?
- **Pre-registration:** `prereg/E3M.md` (amendments 1-3).
- **Run:** E3M, `configs/e3_maps.yaml`, cases kept `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` and lost
  `Film_Animation_vwTFMeeFads_0000017_obj_0003`, seed 0, 50 steps, CFG 5, conditional pass logged. GCP L4
  (`vmem-e3m`), 76 and 93 min, peak 17.1 GB. Region-to-region masses for every head at 27 steps, head-averaged maps
  of the 63 generated-side regions at 11 steps, single-head maps of the hidden-frame object regions at 6 steps,
  hidden-state means, Tweedie estimates. Outputs: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3M/`,
  locally `$E3M_RESULTS/outputs/E3M/baseline/<uid>_s0/`.
- **Code state:** vmem `8863939`, ReCamMaster `fcf98bc`.
- **Checks:** regions rebuilt from the masks equal the run's; rows sum to 1 (<= 4e-6); the three saved arrays agree
  (2e-5, 1.4e-5); R and P recomputed by separate code; one bug found by review (value-weighted rollout) and fixed.
- **Results:** the kept case's hidden-frame object reads the input object across input frames at blocks 15-25,
  most at block 18 (R = 7-11x its background), and follows it as it moves; the lost case does not. The contrast is
  present at step 0. The lost case is a camera-following failure: its output draws the tower in the wrong place
  (finding 17, measured in the next folder), so its region numbers after frame ~2 describe regions without the tower.
- **Findings:** 1-16 in `docs/e3m_notes.md` (and the model facts, corrections and caveats sections).
- **Files:** `scripts/` - `build_data.py`, `build_explorer.py`, `build_findings.py`, `build_site.py` and their
  templates (the results site), `breakdown.py`, `frame_matrix.py`, `looking_back.py`, `render.py`, `verify_e3m.py`,
  `verify_pass2.py`; see `../README.md` for one line each. Page: the E3M artifact (claude.ai/artifact/2rF3Csb1sgFKfi8hb4MyH4).
- **Follow-ups:** a causal test of block 18 (E3K); a genuine memory-failure case (E3S); the reverse direction per
  token (E3R).
