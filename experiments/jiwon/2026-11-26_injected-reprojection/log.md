# E3I - inject the reprojected input into the first denoising steps, then let ReCamMaster run free

- **Owner:** Jiwon · **Started:** 2026-11-26 · **Status:** registered (dataset version); reviewed; launching
- **Question:** with the correct layout held for steps 0-9 (the input reprojected to the requested camera with
  depth), does ReCamMaster keep it after release, fill what the moved camera newly sees, and does it matter whether
  its camera input agrees with the injected layout?
- **Pre-registration:** `prereg/E3I.md`. **Config:** `configs/e3i_inject.yaml` (6 full clips, ~4 h, ~$3.50).
- **Scripts:** `scripts/e3i_targets.py` (targets into each case's media folder), `scripts/e3i_results.py` (readout).
- **Code:** `vmem/data/reproject.py`, `hooks.inject` (`vmem/models/hooks.py` + seams), `inject_target`
  (`vmem/models/recammaster.py`); tests `tests/test_reproject.py`, `tests/test_inject.py`.

## 26 Nov, design (from the camera-geometry discussion)

- **Why.** Pixel motion is depth-free only when the camera's centre stays put; ReCamMaster handles rotation but
  misjudges translation. Do the translation with geometry, and leave to the model what geometry cannot see.
- **c2c vs c2w-then-w2c.** They are the same transform for one source frame (tested equal); composing one matrix per
  frame keeps the numbers small. The real choice is single-frame (time-aligned, chosen) vs fusing all frames in a
  world point cloud (fills more, but smears moving things; later).
- **Targets:** near 68 % known (frames 20-80), far 100 %. Known latent cells: 67 % / 99 %. Eye check of
  `figures/e3i_targets.jpg`: the near scene shifts left with the newly seen right side unknown; the far target is
  the input moved about 1 px.
- **Review (independent agent, before the run):** no blocking bug. Fixed:
  - the warp's occlusion order (several starting depths, the nearest surface kept, a test with a sharp post);
  - the hook now records `into_model_max_gap` and the target hashes; the pre-flight checks the mask's shape;
  - `e3o_truth.py` paths from the environment (rule 7); depth decompressed once.
  - Noted in the prereg: the injection is faint (sigma 0.952 at release); the budget includes the decodes (~$3.70).
- **Targets rebuilt** with the fixed warp: unchanged in substance (near 68 % known, far 100 %).
- **Amendment 1 (Jiwon, before any clip):** `inject10_inputcam` -> `inject10_rotonly` (`sampling.camera_rotation_only`:
  rotations kept, every translation 0). The input's own camera still carries its whole path, the translation the
  model misreads.

## 26 Nov, redesign before any clip (Jiwon): the dataset's camera pairs

- The requested camera is now the dataset's (the reference view's camera), on PersistBench's kept and lost Dev pair
  (`dev.csv`, seed 0 as E3M; prompts checked equal to E3M's runs).
- The two views share their centre every frame (gap 0), so the reprojection is an exact rotation (`K R K^-1`), with
  no depth. Targets: kept 85 -> 14 % known over the clip, lost 96 -> 14 %. The object is fully known at frame 0 and
  unknown from about frame 60 (the hidden frames). Eye check: the target matches the reference footage where known.
- Truth = the reference footage. Primary = the object in place in the hidden frames (Hans's rule); secondary = PSNR
  vs reference on known pixels, injected minus free.
- Old E3O-based targets (`e3i_side1_*`) deleted from the media folders.
- **Amendment 5 (Jiwon, before any clip):** step-10 previews (stop after step 10; step 9 decoded too). Question: does
  the model take up the faint injected layout at all? ~1 h, ~$0.90. Amendment 6 clarifies the method is general
  (rotation and translation); this run exercises only the rotation case.
