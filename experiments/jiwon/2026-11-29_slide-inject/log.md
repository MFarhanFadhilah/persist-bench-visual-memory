# E3J — the model turns, we translate, inside the sampler (29 Nov 2026)

- **Owner:** Jiwon · **Started:** 2026-11-29 · **Status:** registered; targets built; ready to launch (two sessions)
- **Question.** ReCamMaster's rotation-only camera removes the camera's translation and never applies it. If we
  apply it ourselves, by sliding the rotation-only clip's object to where the requested camera stands and holding it
  in the latents for steps 0-9, does the object end up in its place, and does the camera after the release matter?
- **Pre-registration:** `prereg/E3J.md` (no amendments yet).
- **Run (planned).** Experiment `E3J`, seed 0, 50 steps, CFG 5, on vmem-e3m (L4).
  - Session A, `configs/e3j_slide_inject.yaml`: the white building (`People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`)
    and the high-rise (`Travel_Events_yd5rmt7dn0s_0000035_obj_0001`).
  - Session B, `configs/e3j_slide_inject_b.yaml`: the dam tower (`Film_Animation_vwTFMeeFads_0000017_obj_0003`)
    and the tree (`Science_Technology_NCV9Zaha1uY_0000035_obj_0016`).
  - Conditions: `slide10_rotonly`, `slide10_then_x1`, `slide10_then_x018`. 6 clips per session, about 3.9 h each.
  - Launch: `~/e3m_results/launch/e3j/start_and_launch_e3j.sh a|b` (starts the VM only if it is stopped, copies
    the code bundle and the targets, checks their hashes on the VM, runs, uploads, powers off).
- **Checks before the launch.**
  - `e3j_target.py` reproduces every case's `e3i_mask.npz` exactly; a second build gives the same target hashes.
  - The slide's rotation part is the identity to 2e-16; the dense tracks agree with the registered ones (IoU
    0.88-0.99).
  - `tests/test_inject.py::test_inject_with_the_camera_swapped_for_the_same_steps` (CPU): the injection and a
    step-windowed camera swap work together and both come off. `make lint test` passes.
  - Dry runs: 6 clips, 204 min and $2.89 per session (plus the model load).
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
