# E3J — the model turns, we translate, inside the sampler (29 Nov 2026)

- **Owner:** Jiwon · **Started:** 2026-11-29 · **Status:** registered (amendment 1: stop after step 25; amendments 2-3: attention maps at step 10); targets built; ran 2026-11-30 08:10-11:55 UTC, stopped by the VM's 6 h limit with 10 of 12 clips in the bucket; the second session never started (no L4 11:57-13:10, then the GCP education billing account closed about 13:15)
- **Question.** ReCamMaster's rotation-only camera removes the camera's translation and never applies it. If we
  apply it ourselves, by sliding the rotation-only clip's object to where the requested camera stands and holding it
  in the latents for steps 0-9, does the object end up in its place, and does the camera after the release matter?
- **Pre-registration:** `prereg/E3J.md` + amendments 1 (every clip stops after step 25; one session) 2 and 3 (attention maps at step 10
  only, for the following ratio).
- **Run (planned).** Experiment `E3J`, `configs/e3j_slide_inject.yaml`, seed 0, CFG 5, every clip stopped after step
  25 (26 of 50 steps; the video is the step-25 estimate), on vmem-e3m (L4), one session.
  - Cases: the white building (`People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`), the dam tower
    (`Film_Animation_vwTFMeeFads_0000017_obj_0003`), the high-rise (`Travel_Events_yd5rmt7dn0s_0000035_obj_0001`)
    and the tree (`Science_Technology_NCV9Zaha1uY_0000035_obj_0016`).
  - Conditions: `slide10_rotonly`, `slide10_then_x1`, `slide10_then_x018`. 12 clips in two rounds of 6, each followed by an
    upload; about 4.3 h with the attention logging.
  - First try, 29 Nov 03:25-04:27 UTC: no L4 capacity in us-central1-a; stopped before the VM started, to add the
    attention logging (amendment 2). Second try, 04:33-04:48 UTC: no capacity; stopped to log step 10 only
    (amendment 3).
  - Third try: the VM started at 05:55 UTC, but copying the targets hung (this laptop slept) until 07:57, and port
    22's bot traffic throttled ssh after that. Retrying the start command over a flaky ssh started five launchers
    at 08:04; all were killed by 08:08 before any clip finished (nothing reached `outputs/`, the manifest or the
    bucket; one partial staging folder deleted). One guarded launcher (`start_e3j_once.sh`: starts only if no
    launcher or run is alive) started at 08:10:34. The VM's 6 h limit stops it at 11:55 UTC, about 3h45 later: the
    last clip or so may need a second, short session (finished clips stay on the disk; the run resumes).
  - First clip (`slide10_rotonly`, white building) done at 08:33 in 20.9 min (37.8 s per step): its record passes
    the registered checks (injection steps 0-9, gap 0, target hashes, 26 steps, stop after 25, rotation-only, maps at
    step 10 for blocks 0-29, vmem ae50f30); maps 248 MB. At 20.9 min a clip, round 2 reaches about its 4th clip by
    the 11:55 stop: `slide10_then_x018` on the high-rise and the tree are the likely remainder. `upload_before_stop.sh`
    on the VM copies `~/persist` to the bucket at 11:51.
  - Early look (descriptive, reading 5): its following ratio at step 10 is block 18 23.1, median of blocks 15-25
    13.6, background 0.47 / 0.82 (E3M's baseline on the same case: 10.0, 6.52, background 0.28 / 0.44). Partly mechanical: the hidden
    frames held the pasted object in that region until step 9.
  - Second session (amendment 4): `~/e3m_results/launch/e3j/resume_e3j.sh` waits for the 11:55 stop, starts the VM
    again only if it is stopped (retrying on L4 stockouts), and starts one launcher through `start_e3j_once.sh`
    (which keeps the first session's log as `logs/launch_e3j_all_<time>.log`); the run skips the clips already done.
  - What happened (30 Nov): the VM stopped at 11:55 with 10 of 12 clips (`meta.json`) in the bucket at 11:57. The resume script found no L4 capacity in us-central1-a from 11:57 to 13:10 (16 tries). By 13:15 the project's billing account ("Billing Account for Education") was closed: the VM can't be started and the bucket returns 403. Only round 1's 6 clips are local (`~/e3m_results/outputs/E3J`). The 4 round-2 clips (probably `slide10_then_x1` on the high-rise and the tree, `slide10_then_x018` on the building and the tower; not checked) and the 2 that never ran are not readable until billing is back.
  - Launch: `~/e3m_results/launch/e3j/start_and_launch_e3j.sh` (starts the VM only if it is stopped, copies the code
    bundle and the targets, checks their hashes on the VM, runs, uploads, powers off).
- **Checks before the launch.**
  - `e3j_target.py` reproduces every case's `e3i_mask.npz` exactly; a second build gives the same target hashes.
  - The slide's rotation part is the identity to 2e-16; the dense tracks agree with the registered ones (IoU
    0.88-0.99).
  - `tests/test_inject.py::test_inject_with_the_camera_swapped_for_the_same_steps` (CPU): the injection and a
    step-windowed camera swap work together and both come off. `make lint test` passes.
  - Dry run: 12 clips, 243 min, $3.45 (plus two model loads), 3.2 GiB of logs.
  - The readout's following ratio reproduces E3M's published numbers from E3M's logs (white building, step 10: block
    18 10.0, median of blocks 15-25 6.52, background 0.44).
  - `tests/test_hooks.py`: group logs at the step a run stops after are complete.
- **The targets** (`analysis/e3j_target.json`, `figures/e3j_target_<case>.jpg`):

  | Case | Depth (rule) | Shift | The paste's IoU with the requested object (analysis only) | Unslid |
  |---|---|---|---|---|
  | white building | 41.3 (tracked, 136) | 36-40 px left | 0.516 | 0.325 |
  | dam tower | 293-294 (tracked, 51) | 25-30 px right | 0.680 | 0.862 |
  | high-rise | 196-197 (weak, 3 tracks) | 100-127 px left | 0.000 | 0.475 |
  | tree | – | nothing pasted | – | – |

  - Only the building's paste is nearer its place. The tower's and the high-rise's rotation-only clips already carry
    the move, so their pastes are at a worse place: those two can show control, not a gain.
  - The tree has no camera-only clip, so there is nothing to slide; its target is E3I's files.
- **Results:** pending (all 12 clips). Round 1 read on 30 Nov (`e3j_results.py`, 6 clips, all valid), provisional:
  - white building: `slide10_rotonly` hidden IoU 0.329 (camera-only step 25: +0.005), `slide10_then_x1` 0.350
    (+0.026); both in place by Hans's rule, both "no gain" by the registered classes. The building snapped back to
    the rotation-only clip's place (overlap with its footprint 0.97 / 0.85, with the paste 0.54 / 0.56).
  - dam tower (control): 0.799 / 0.759 (-0.068 / -0.108); kept nearer where injected (paste 0.84 / 0.86,
    rotation-only footprint 0.75 / 0.72): the slide moved it, to the worse place it was pasted at.
  - high-rise (control, `slide10_rotonly` only): 0.236, in place by the rule (step-10 camera-only preview 0.475, a
    different step); not at the paste (0.16).
  - tree: absent (IoU 0), as without the slide.
  - reading 3: known-pixel PSNR +2.4 to +5.7 dB over the camera-only clips.
  - step 9: `slide10_then_x1` differs from `slide10_rotonly` by 23.6 % (building) and 7.7 % (tower), over the
    registered 1 %: the switch clips are read as "x0.001 camera", not rotation-only. Why x0.001 is that far from 0
    is not verified (TODO: verify).
  - following ratio at step 10 (object block 18 / median 15-25): building 23.1 / 13.6 and 20.6 / 11.1 (E3M 10.0 /
    6.5); tower 13.4 / 7.7 and 12.1 / 5.7 (E3M's lost baseline 0.41 / 0.74); high-rise 3.3 / 2.5; tree 0.57 / 0.56.
- **Files.**
  - `scripts/e3j_target.py`: builds each case's target (E3I's target plus the slid object in the hidden frames).
  - `scripts/e3j_results.py`: the registered readout (validity, IoU in the hidden frames, where the object is
    against the paste, PSNR on the known pixels); writes `analysis/e3j_results.json` and `figures/e3j_strip_<case>.jpg`.
