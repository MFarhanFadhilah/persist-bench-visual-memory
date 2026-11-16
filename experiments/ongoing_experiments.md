# Ongoing experiments (LIVE)

What is running now, what is being asked now, what not to re-run. Every GPU launch adds a row; every completion
removes it and the result goes to the dated folder that owns it.

## In flight

| launched (UTC) | run | owner | question | pre-registered reading |
|---|---|---|---|---|
| 2026-11-16 (launching) | E3D `baseline` + `drop_b00-02` ... `drop_b27-29` (`configs/e3d_stable_flow_dropout.yaml`, lost case, x1.0, step-10 previews) | Jiwon | camera thread: which block groups make the lost case's (camera-driven) placement? | a group fixes it if first_off >= 10 or never and IoU(4-14) >= 0.2; moves it earlier if first_off <= 2; image broken if PSNR(0-3) < 15 dB (prereg/E3D.md) |
| 2026-11-16 (launching, after E3D) | E3S2 Comedy screen (`configs/e3s2_screen.yaml`, seeds 0-2, full clips) | Jiwon | memory thread: is `Comedy_8lCTOnkF5jQ_0000003_obj_0000` a true "lost" clip (camera follows, object gone)? | >= 2 of 3 seeds lost -> the memory-thread case; >= 2 kept -> does not reproduce, next VmhpQ; >= 2 camera failures -> camera-thread case (prereg/E3M.md amendment 7) |

## Prepared, awaiting go

| run | owner | question | pre-registered reading |
|---|---|---|---|
| E3G `gt_b18`, `gt_b15_22` (`configs/e3g_ground_truth_l18.yaml`, ORACLE) - held until E3S2 confirms a lost case, then run on it | Jiwon | given the right place at the retrieval blocks, is the object drawn there? | places it if IoU with the requested spot over latent 4-14 >= 0.25 and >= 3 of 6 hidden frames at IoU >= 0.15 (prereg/E3G.md) |

## Active questions

- How do blocks 1-5 compute the output placement from the camera trajectory (docs/e3m_notes.md, TODO section)?
- Is the lost case's failure one problem (placement) or two (weak first read + wrong relocation)? E3B says the
  early reads are not the lever for placement (findings 35-36); the camera-path probes (step 0) are next.

## Recently closed - do not re-run

- E3B test 1 (`boost_b1_t3.5`): no effect on the track; H1 falsified (finding 35).
- E3B test 2 (`localize_b23_t7`): placement unchanged, the tower persists 3 more hidden frames; rule not met
  (finding 36). Do not re-run without the random-key control.
- E3K: cutting block 18 (or 15-25) redraws the object, does not remove it (finding 20).
- E3S: both candidates are placement failures, not memory failures (finding 28 addendum).
