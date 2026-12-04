# E3P amendment 3 — H2 and H3 together (Shifeng, with Hans; Claude assisting)

- **Question.** Blocks 9-14 are needed at both seeds but enough only at seed 1 (amendment 2). What completes them at
  seed 2: the early blocks 0-8 (H2), or block 18 / blocks 15-20 (H3, Hans)?
- **Pre-registration.** `prereg/E3P.md`, amendment 3 (7bc56cb, committed before any clip); result recorded in the same
  file (fd5dcc0), which also resolves amendment 2's "TODO: verify".
- **Run.** `configs/e3p_h3.yaml` (seeds 1 and 2: `ex_b15-20`, `ex_b18`, `win_b09-20`, `win_b09-14_b18`) and
  `configs/e3p_h3_s2.yaml` (seed 2: `pre_b00-14`), case `Film_Animation_vwTFMeeFads_0000017_obj_0003`,
  `cases.table=~/e3r_cases.csv`, `swap_camera` x0.1794, every step and both CFG passes, step-10 previews (`stop_after
  10`), CFG 5. GCP VM `vmem-e3m` (one L4), run as `jiwon` with Jiwon's permission from the worktree `~/vmem-e3ph3`
  (detached at 7bc56cb), launched by `vm/launch_e3ph3.sh` with the paths in `vm/e3ph3_vm.yaml` (dry run first:
  `vm/dryrun_e3ph3.sh`). 30 Nov 00:16-01:40 UTC, 9 previews at ~8.9 min each, both configs exited 0, VM powered off.
  Outputs: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3P/<condition>/<case>_s<seed>/`.
- **Code state.** vmem 7bc56cb, clean; ReCamMaster fcf98bc. `vmem/` unchanged since d61aebb, so the pair's ends and
  the amendment-2 clips are reused.
- **Checks.** 30 downloaded files verified against the bucket's crc32c. The readout first reproduced amendment 2 from
  the bucket's clips (every in-place call, b* = 11, both window readings; seed 1 `win_b09-14` iou_hidden 0.41).
  No clip flagged image-broken; the eye check (amendment 1) of the four new clips not in place found a coherent scene in
  each (`win_b09-20` s2 blurrier than the baseline in frames 48-80, not collapsed).
- **Results** (iou_hidden; in place = present_hidden >= 0.5 and iou_hidden >= 0.15; no PersistBench tier):

  | condition | seed 1 | seed 2 |
  |---|---|---|
  | `ex_b15-20` | in, 0.76 | out, 0.02 (present 1.00, size 1.44x) |
  | `ex_b18` | in, 0.41 | in, 0.25 |
  | `win_b09-20` | in, 0.36 | out, 0.00 (as the baseline) |
  | `win_b09-14_b18` | in, 0.46 | out, 0.00 (as `win_b09-14`) |
  | `pre_b00-14` | in, 0.30 (sweep) | out, 0.01 (present 1.00, size 1.37x) |

- **Reading.** Block 18 alone is not needed at either seed (H3's block-18 claim not supported for placement).
  Blocks 15-20: split (not needed at seed 1, needed at seed 2), so no claim. At seed 2 neither 0-14 nor 9-20 is enough;
  only all 30 blocks place the tower. Against the written expectation, `ex_b15-20` and `pre_b00-14` at seed 2 came out
  not in place.
- **Observed, not registered.** At seed 2, without blocks 0-8 on x0.1794 the tower leaves at latent 6 as in the
  baseline; with 0-8 on x0.1794 but a later stretch on x1.0 (`pre_b00-14`, `ex_b15-20`, also amendment 2's
  `ex_b09-14`) it stays in the hidden frames but too large and off its place. One case, one seed: a lead.
- **Files.**
  - `scripts/frame_strips.py` - one frame strip per clip (frames 0/32/48/64/80, footprint outlined, track tinted);
    writes `$E3M_RESULTS/figures/e3p_frames/`.
  - `scripts/e3p_figures.py` - `e3p_block_map.png` (every condition, which blocks are swapped, the call per seed) and
    `e3p_seed2_failures.png`.
  - The readout itself is Jiwon's `experiments/jiwon/2026-11-16_camera-prefix-patch/scripts/e3p_results.py`, extended
    for amendment 3 in 7bc56cb (SAM2.1 hiera-small on CPU).
  - `vm/` - the launcher, its dry run and the VM config as they ran (they name `/home/jiwon` paths on purpose: a
    record, not a reusable script).
- **Follow-ups.** A third seed that forms a pair would settle 15-20. Block 18's heads stay a candidate for keeping the
  tower through the hidden frames, which step-10 previews cannot show.
