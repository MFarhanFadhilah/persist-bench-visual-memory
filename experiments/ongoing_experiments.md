# Ongoing experiments (LIVE)

What is running now, what is being asked now, what not to re-run. Every GPU launch adds a row; every completion
removes it and the result goes to the dated folder that owns it.

## In flight

| launched (UTC) | run | owner | question | pre-registered reading |
|---|---|---|---|---|
| 2026-11-30 08:10 | E3J, the model turns, we translate (`configs/e3j_slide_inject.yaml`, vmem ae50f30, seed 0, 12 clips stopped after step 25, attention maps at step 10) on vmem-e3m; stopped at 11:55 by the VM's 6 h limit, 10 of 12 clips in the bucket; the second session (prereg amendment 4) never started: no L4 until 13:10, then the education billing account closed (~13:15), so the VM and the bucket are unreachable; round 1's 6 clips are local | Jiwon | camera thread: if we slide the rotation-only clip's object to where the requested camera stands and hold it for steps 0-9, does it end in its place, and does the camera after the release matter? | reading 1: in place by Hans's rule in the hidden frames; reading 2: nearer the paste than the camera-only clip; reading 3: PSNR on the known pixels; plus the following ratio at step 10 against E3M (prereg/E3J.md + amendments 1-3) |
| 2026-11-19 (launching) | E3P amendment 2: `win_b09-14`, `win_b09-11`, `win_b12-14`, `ex_b09-14` (`configs/e3p_window.yaml`, lost case, seeds 1 and 2, step-10 previews) | Jiwon | camera thread: are blocks 9-14 enough on their own, and needed, for the x0.1794 camera to keep the tower in place? | per seed: win in place and ex not -> 9-14 enough and needed; both in place -> enough, not needed; neither -> works only with 0-8 (prereg/E3P.md amendment 2) |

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

- E3I amendment 10 / E3W amendment 3, the high-rise (28 Nov 22:41 - 23:33 UTC, vmem 4133fcc, seed 0): `rotonly` step-10 preview (10.0 min) and `inject10_rotonly_full` 50 steps (38.2 min), both exited 0; `outputs/E3I/{rotonly,inject10_rotonly_full}/Travel_Events_yd5rmt7dn0s_0000035_obj_0001_s0/` in the bucket and `~/e3m_results`. Read 29 Nov: the camera alone puts the high-rise in place at step 10 (IoU 0.47); the 50-step injection is in place by the rule (0.22) but not by eye; E3W amendment 3 is "not testing" (no input-only depth at any scale). prereg/E3I.md and prereg/E3W.md, results.

- E3P sweep (17 Nov, 14 previews): gates pass; b* = 11, `suf_b09-29` in place, `suf_b15-29` not: the camera becomes the layout in blocks 9-14, not 0-8 (prereg/E3P.md, result).
- E3D (16 Nov 23:03 - 17 Nov 00:39 UTC, 11 step-10 previews, `outputs/E3D/`): ran; readout pending (`experiments/jiwon/2026-11-16_stable-flow-dropout/`).
- E3B test 1 (`boost_b1_t3.5`): no effect on the track; H1 falsified (finding 35).
- E3B test 2 (`localize_b23_t7`): placement unchanged, the tower persists 3 more hidden frames; rule not met
  (finding 36). Do not re-run without the random-key control.
- E3K: cutting block 18 (or 15-25) redraws the object, does not remove it (finding 20).
- E3S: both candidates are placement failures, not memory failures (finding 28 addendum).
