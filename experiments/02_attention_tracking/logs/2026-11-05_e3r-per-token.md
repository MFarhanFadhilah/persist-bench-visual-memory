# E3R - where the input object's information goes, token by token

- **Owner:** Jiwon · **Started:** 2026-11-05 · **Status:** run closed; analysis ongoing
- **Question:** for every token of both videos, how much of its attention lands on the input object (one hop), and
  how much of the input object's information reaches it in exactly k = 1..30 hops - on the kept and lost cases and
  the two E3S candidates.
- **Pre-registration:** `prereg/E3M.md` amendment 6.
- **Run:** E3R, `configs/e3r_key_maps.yaml` (`--set cases.table=~/e3r_cases.csv`, the team's captions), four
  cases, seed 0, 50 steps, CFG 5, conditional pass; per-token key maps (22 key sets) and hop maps (35 columns) at
  11 steps, every block. GCP L4, 47.1 min per clip, 04:59-08:09 UTC, ~$2.8. Outputs
  `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3R/`, locally `$E3M_RESULTS/outputs/E3R/baseline/<uid>_s0/`
  (2.5 GB per clip).
- **Code state:** vmem `2da7d69` (hooks `cdb276c`, `2da7d69`), ReCamMaster `fcf98bc`.
- **Checks:** every video byte-identical to its E3M / E3S clip; key maps averaged over E3M's sampled tokens
  reproduce E3M's region masses (max relative error 1.4e-4, correlation 1.000000); hop-1 after block 0 equals the
  block-0 key map; NaN layout as designed (finding 27).
- **Results:** the same blocks (18 > 22 > 24 > 15 > 23 > 13 > 10) send the input object's information to wherever the
  output *draws* the object, in every case; lost reads 3-5x less and its hidden frames have no object to receive it
  (finding 28). The three failures are one symptom (the object drawn away from the requested spot from the first
  frames) in two settings (finding 29). Scenario mapping in both attention directions (30-31): at block 18 the
  failure is a wrong target at normal strength; at the early blocks a weaker, time-smeared anchoring. The
  camera-dependent placement emerges in the attention between blocks 6 and 15 (32, revised with IoU); blocks 1-5
  localise the object at the requested spot in lost too, lost loses it at 6-7 (33).
- **Findings:** 24-33 in `docs/e3m_notes.md`.
- **Files:** `scripts/` - `e3r_flow.py`, `e3r_frames.py`, `e3r_compare.py`, `e3r_scenarios.py`,
  `e3m_scenarios_q.py`, `e3r_depth.py`, `e3r_hops.py` (analyses -> `analysis/e3r_*.json`, `e3m_scenarios_q.json`);
  `build_e3r.py` + `e3r_template.html` (the E3R page, claude.ai/artifact/VrKk1N62QATm4wGLW88GV5);
  `build_ledger.py`, `build_ledger_viz.py` + `ledger_template.html` (the block ledger with its Hops, Visualizer and
  Test 1 / Test 2 tabs, claude.ai/artifact/3KaPdkKAi5xoFSrbU9Uurv).
- **Follow-ups:** a step-0 probe series (camera swap / zero camera, one forward pass each); E3Q (position-defined
  cut over blocks 3-10); E3B (below).
