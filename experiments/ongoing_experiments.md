# Ongoing experiments (LIVE)

What is running now, what is being asked now, what not to re-run. Every GPU launch adds a row; every completion
removes it and the result goes to the dated folder that owns it.

## In flight

| launched (UTC) | run | owner | question | pre-registered reading |
|---|---|---|---|---|
| 2026-11-16 (launching) | E3P `baseline`, `units`, `pre_b00-02` ... `pre_b00-29`, `suf_b09-29`, `suf_b15-29` (`configs/e3p_camera_patch.yaml`, lost case, seed 1, step-10 previews) + seed 2's `baseline` / `units` (`configs/e3p_ends_s2.yaml`) | Jiwon | camera thread: in the x1.0 / x0.1794 pair, how many of the first blocks must encode the x0.1794 camera for the tower to land in place? (a patch, not a removal) | gate 1: the pair holds (baseline not in place, units in place); gate 2: pre_b00-29 == units (same file); b* = smallest prefix in place: <= 8 early, 11-17 middle, 23-29 late (prereg/E3P.md) |

## Prepared, awaiting go

| run | owner | question | pre-registered reading |
|---|---|---|---|
| E3S2 Comedy screen (`configs/e3s2_screen.yaml`, seeds 0-2, full clips) - skipped on 16 Nov: the case's media is not on the VM (the team's `pb_prepared.zip` on Drive likely has it; downloading needs a go) | Jiwon | memory thread: is `Comedy_8lCTOnkF5jQ_0000003_obj_0000` a true "lost" clip? | >= 2 of 3 seeds lost -> the memory-thread case (prereg/E3M.md amendment 7) |
| E3G `gt_b18`, `gt_b15_22` (`configs/e3g_ground_truth_l18.yaml`, ORACLE) - held until E3S2 confirms a lost case, then run on it | Jiwon | given the right place at the retrieval blocks, is the object drawn there? | places it if IoU with the requested spot over latent 4-14 >= 0.25 and >= 3 of 6 hidden frames at IoU >= 0.15 (prereg/E3G.md) |

## Active questions

- How do blocks 1-5 compute the output placement from the camera trajectory (docs/e3m_notes.md, TODO section)?
- Is the lost case's failure one problem (placement) or two (weak first read + wrong relocation)? E3B says the
  early reads are not the lever for placement (findings 35-36); the camera-path probes (step 0) are next.

## Recently closed - do not re-run

- E3D (16 Nov 23:03 - 17 Nov 00:39 UTC, 11 step-10 previews, `outputs/E3D/`): ran; readout pending (`experiments/jiwon/2026-11-16_stable-flow-dropout/`).
- E3B test 1 (`boost_b1_t3.5`): no effect on the track; H1 falsified (finding 35).
- E3B test 2 (`localize_b23_t7`): placement unchanged, the tower persists 3 more hidden frames; rule not met
  (finding 36). Do not re-run without the random-key control.
- E3K: cutting block 18 (or 15-25) redraws the object, does not remove it (finding 20).
- E3S: both candidates are placement failures, not memory failures (finding 28 addendum).
