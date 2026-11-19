# E3O — offset cameras: does ReCamMaster estimate scene depth, and where?

Written 19 Nov 2026, before the first clip. Commit before the first clip; changes afterwards go under *Amendments*.

- **Owner:** Jiwon (camera inputs are Hans's area, H1: he is told). **Config:** `configs/e3o_offset.yaml`.
  **Cases:** `data/cases/e3o_offset.csv` (written by `experiments/jiwon/2026-11-19_offset-cameras/scripts/e3o_prepare.py`).
  **New code:** `sampling.camera_offset` (`vmem/data/cameras.py`), `hooks.correspondence` and `hooks.token_states`
  (`vmem/models/correspondence.py`), with tests (`tests/test_cameras.py`, `tests/test_correspondence.py`: the
  correspondence matches a brute-force softmax on ReCamMaster's own SelfAttention; logging leaves the clip unchanged).
- **Why.** The former lost case fails because ReCamMaster renders the camera's travel far too strongly for a far
  scene (E3P, E0-C 15 Nov). The E3T pilot suggests it renders as if objects sat 10-30 units away whatever the scene.
  Does it estimate depth at all, relative (near vs far within a scene) or absolute (each scene's own scale)? And where
  in the network is depth represented, and where used?

## Design

- **Scenes** (static, Guangzhao's second archive), chosen by the depth of their tracked object, triangulated from its
  reference-mask track and the known cameras, on geometry alone (no clip): near
  `Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001` (a decorated Christmas tree, ~5.6), middle
  `Travel_Events_R_rM_y5P9KY_0000001_obj_0025` (a park with oaks, ~30), far `Film_Animation_vwTFMeeFads_0000017_obj_0003`
  (the dam tower, ~280). Prompts: vwTFM's reviewed `caption_final`; the two others drafted from the footage with
  `data/cases/caption_instruction.txt` and approved by Jiwon (19 Nov).
- **Input video = each case's reference footage** (the view that keeps the objects in sight: no memory involved);
  requested camera = that footage's own camera plus a shift; with no shift the right output is the input itself.
- **Conditions per scene** (`sampling.camera_offset`, pose units = what ReCamMaster reads as metres, in the
  footage's first-pose axes, ramped in linearly over latent poses 0-5): `off0` (none), `side0p5`, `side1`, `side4`
  (x = 0.5, 1, 4: to the right), `fwd1`, `fwd4` (z = 1, 4: forward). 18 clips, seed 0, CFG 5, every clip stopped
  after step 10 (video = the step-10 clean-video estimate; layout is settled by then: E3M check). Measured at video
  frames 20, 24, 28, 32 (latent 5-8, after the ramp).
- **Logged (observation only):** `hooks.correspondence` at steps 0 and 10, every block, generated tokens of latent
  frames 5-8, cond pass: per head, the attention mass on the input tokens of the same latent frame and the
  attention-weighted mean position (column, row) among them (`off0`, `side1`, `side4`). `hooks.token_states`: the
  input video's per-token residual stream after every block, latent frames 5-8, step 10, cond pass (`off0`).

## True depth (no learned model)

Plane-sweep stereo on the input footage with its known cameras (`e3o_measure.py`, `plane_sweep`): frame k against
k +- 12, 160 inverse depths, zero-mean NCC over 9 x 9 pixels; valid where textured and matched (ZNCC >= 0.6). In pose
units, the same units as the shifts. Checked before registering against an independent structure-from-motion
triangulation (KLT tracks): stereo / SfM inverse depth 0.98 (middle), 0.95 (far), rank correlation 0.66 in both; valid
pixels 38 / 38 / 54 %; depth 10th-90th percentile 2.5-13 (near), 11-77 (middle), 270-4,700 (far). A token's depth:
the median valid inverse depth of its 16 x 16 pixels (needs >= 30 % valid pixels).

## Measurements and readings

**0. Identity.** `off0` against the input: PSNR over video frames 0-32 and the median displacement of SIFT matches.
Descriptive (does ReCamMaster reproduce its input when the camera numbers agree with it?).

**1. In the output (primary for "does it estimate depth").** SIFT matches (ratio 0.75, mutual) between `off0` and
each shifted clip at frames 20-32; a match's true inverse depth from the stereo map of the input at the same pixel
(through an `off0` <-> input SIFT match when the identity check's median displacement exceeds 4 px). Implied inverse
depth of a match: the inverse depth whose exactly projected displacement, under the known camera shift, best fits the
measured one (1-D least squares over [0, 2]).
- **Absolute (each scene's scale):** per scene, the median implied depth at `side1` (all three scenes stay in frame
  under any reading). Far / near ratio of the medians: **fixed scale** if < 3 (one assumed distance for every scene;
  the true ratio is ~50), **depth-aware** if > 15, partial in between.
- **Relative (within a scene):** per scene, Spearman correlation of implied and true inverse depth over the matches at
  `side1`. **Used** if >= 0.5 in at least 2 of 3 scenes; **flat** if <= 0.2 in at least 2 of 3.
- Secondary: the same at `side0p5`, `side4`; forward shifts read through each match's radial displacement; whether the
  implied depth is stable across shift sizes (a fixed renderer gives the same implied depth at 0.5, 1 and 4).
- **Expectation (stated, not a rule):** relative depth used, absolute scale fixed at roughly 10-30 units (E3T).

**2. Inside: where depth is used (correspondence).** Per block (step 10 primary, step 0 secondary), per head and
head-averaged: each generated token's shift in attention-weighted position between `off0` and `side1` (and `side4`), in
tokens, against the shift its true depth predicts (the camera shift's projected displacement at that token's stereo
depth, / 16 px), over tokens with valid depth and mass >= 0.05 on the same moment's input frame. Fit shift = a + b x
predicted: b is the depth-dependent part, a the uniform part. Reported: a and b per block; the first block where b
reaches half its largest value ("use onset"). Expectation: the onset lies in blocks 9-14 (where E3P found the camera
turning into layout). Descriptive.

**3. Inside: where depth is represented (probes).** Per block, ridge regression from the input tokens' states (`off0`)
to their log stereo depth, per scene, cross-validated by leaving one of the four frames out; score R^2. Baseline: the
same regression from the token's position alone (one-hot row and column), since depth correlates with height in the
frame. **Represented from block b**: the first block where R^2 exceeds the position baseline by >= 0.1 (mean over
scenes). Descriptive.

**How the readings combine.** No depth in the output and none in the probes: no depth estimation. Relative used,
absolute fixed: depth from image cues, one assumed overall scale (would explain vwTFM). Implied depth tracks true
depth across scenes: real depth estimation (vwTFM's failure would need another cause). Probes find depth but the
correspondence shift stays uniform: depth known but not used for the camera.

- **Not a memory measurement.** Camera thread.
- **Seen before this registration.** The scenes' frames (for captions); the SfM and stereo depths above; the cameras the
  config builds (the shifts and the ramp). No E3O clip.
- **Not verified before the run.** The two logs on the GPU (they use `key_attention`, which ran at full size in E3R,
  and a forward hook); `camera_offset` on the GPU (its camera was checked on CPU).
- **Budget.** 18 step-10 previews (`--dry-run`: 161 min) plus logging on 9 of them, ~3 h, ~$2.5; cap $3.00.
- **Stop conditions.** A clip fails twice; the logs exceed the VM's disk.

## Amendments
