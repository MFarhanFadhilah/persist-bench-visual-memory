# E3J — the model turns, we translate, inside the sampler (29 Nov 2026)

- **Owner:** Jiwon · **Started:** 2026-11-29 · **Status:** registered (amendment 1: stop after step 25; amendments 2-3: attention maps at step 10); targets built; launching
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
- **Results:** pending.
- **Files.**
  - `scripts/e3j_target.py`: builds each case's target (E3I's target plus the slid object in the hidden frames).
  - `scripts/e3j_results.py`: the registered readout (validity, IoU in the hidden frames, where the object is
    against the paste, PSNR on the known pixels); writes `analysis/e3j_results.json` and `figures/e3j_strip_<case>.jpg`.
