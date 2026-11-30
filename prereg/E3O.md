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

### Implementation details, fixed before any clip exists (19 Nov 2026, 03:40 EST; no E3O clip had started)

Points the registration left open, decided while writing `e3o_measure.py run` and checked only on fakes:

- **Implied inverse depth:** grid search over 0 and 3,000 geometric steps from 1e-5 to 2. Positions in front of the
  shifted camera only. A scene's median implied depth = 1 / the median implied inverse depth.
- **True inverse depth** of a stereo pixel at the search's 0: floored at one search step (rho_max / 159).
- **Correspondence:**
  - The predicted shift of the token at q is -u(q) / 16, where u(q) is the displacement the camera shift gives a point at
    q's true depth. A generated token looks back to where its point sits in the input, so b = 1 for a depth-correct
    renderer.
  - Tokens are kept only if the predicted source lies inside the frame.
  - The fit is pooled over the three scenes, with one intercept a (a 2-vector: x, y) and one b. Per-scene b is
    reported.
  - Head average = the position under the head-averaged attention (mass-weighted over heads), with the head-averaged
    mass >= 0.05 in both clips.
- **Probes:**
  - Standardised features. The ridge penalty (15 values, 0.1 to 1e6) is chosen by closed-form leave-one-out inside
    the training frames.
  - R^2 is over the pooled out-of-fold predictions.
  - The target is log depth = -log inverse depth.
- **Checked on fakes before any clip** (`log.md`):
  - A renderer that draws every point at depth 15 reads "fixed scale" (far/near 1.0) and "flat" (Spearman
    -0.07 to +0.01).
  - A depth-correct renderer reads "depth-aware" (127) and "used" (0.24 / 0.64 / 0.96).
  - A planted use onset (block 12) and probe onset (block 10) are recovered exactly.

### Amendment 2 (19 Nov 2026, 11:11 EST): after the output measurement, before any correspondence or probe result was read

- **Seen:** the identity check fails.

  | Scene | No-shift clip vs input, frames 0-32 | Median SIFT displacement | SIFT matches to the input |
  |---|---|---|---|
  | near | 14 dB | 115 px | 366 |
  | middle | 20 dB | 43 px | 12 |
  | far | 13 dB | 171 px | 14 |

  Matches that reach a true depth through the input: 87 / 3 / 7 at side1. The near scene's median implied inverse depth
  is 0, so the registered far/near ratio is degenerate (0.0), and the relative reading rests on one scene.
- **Measurement 1 as registered: inconclusive.**
- **Correspondence, amended (primary from here; the registered version reported beside it):**
  - A no-shift generated token looks at input content 3-11 tokens away from its own position. So the depth that
    predicts its shift is the true depth of the input token it attends to in the no-shift clip: its attention-weighted
    position at the same block, step and head (head average: the head-averaged position), rounded to a token.
  - The source-in-frame check starts from that position.
  - Decided before any correspondence result was read.
- **Probes unchanged:** they read the input's own tokens against the input's own depth.
- **Exploratory** (decided after seeing measurement 1): the implied depth over all no-shift <-> shifted SIFT matches,
  which needs no true depth. It answers the absolute question only, and is labelled exploratory wherever reported.

### Result (19 Nov 2026; `$E3M_RESULTS/analysis/e3o/{e3o_results.json, e3o_amended.json}`)

18/18 clips; each clip's record carries its registered shift.

- **0. Identity: fails.** No-shift clip vs input (PSNR, frames 0-32, and median SIFT displacement):

  | Scene | PSNR | Displacement |
  |---|---|---|
  | near | 14 dB | 115 px |
  | middle | 20 dB | 43 px |
  | far | 13 dB | 171 px |

  ReCamMaster misrenders each footage's own camera path.
- **1. Output, as registered: inconclusive.** Matches reaching a true depth: 87 / 3 / 7 at side1.
  - Registered outputs: absolute "fixed scale" from a degenerate ratio of 0.0 (near median implied inverse depth 0);
    relative "flat" on one scene. Neither is a reading.
  - Exploratory (all no-shift <-> shifted matches; implied depth, median):
    - near side0p5 / side1: infinite; 79-81 % of matches at inverse depth 0. Moved 6-10 px, not the way any depth
      would; geometry 97 / 194 px.
    - middle side1: 43 (true median 22; 13 matches).
    - far side0p5 / side1: 498 / 407 (true 620).
    - far side4: 16 (199 px measured vs 6 px geometry).
    - The response grows much faster than the shift (far: 3, 5, 199 px at 0.5, 1, 4).
- **2. Correspondence (amended, primary):**
  - Pooled b: <= 0.18 in every block with >= 100 tokens, both shifts, both steps. The use-onset rule returns 29 / 16
    from noise, so there is no use onset.
  - The registered (own-position) version also gives b near 0 or negative.
  - Per scene, median attention move vs geometry (step 10):

    | Scene | side1 | side4 |
    |---|---|---|
    | near | 0 to 0.25 tokens (geometry 10) | 4-8 (29) |
    | middle | 1.2-1.6 (2.6), per-scene b 0.2-0.45 from block 13 | 3.6-4.8 (11) |
    | far | 0.2-0.4 (0.1-0.2) | 7-11 (0.5) |

  - At side4 all three scenes move by a similar 4-11 tokens: one assumed depth of about 20-55 units.
  - Same-moment attention exists only from block 6 on (blocks 0-5: no token reaches 5 % mass).
- **3. Probes: depth is not represented beyond position in any block.** Best mean gain over position +0.03 (registered
  threshold +0.10). Position-only R^2: near 0.07, middle 0.34, far 0.58.
- **Combined (registered table):** no depth in the output (exploratory) and none in the probes, so no depth
  estimation. Small shifts are mostly ignored; large ones move every scene by a similar amount. This is consistent with
  E3T's assumed depth of 10-30 and with vwTFM failing at its 23-unit path.
