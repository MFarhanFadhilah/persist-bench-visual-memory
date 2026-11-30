# E3T — translation parallax and ReCamMaster's object permanence (archive analysis, pilot)

Written 19 Nov 2026, before any correlation on these cases was computed. Commit before running `run`; changes
afterwards go under *Amendments*.

- **Owner:** Jiwon. **Type:** analysis of existing scores, CPU only, no clips. Camera thread (Hans owns camera inputs,
  H1); this extends his depth check (`hans-model-experiments`, `notebooks/hans_e1/PREREG.md`, 16 Nov).
- **Script:** `experiments/jiwon/2026-11-19_translation-parallax/scripts/e3t_parallax.py` (`run`).
- **Why.** The former lost case fails because ReCamMaster renders the camera's travel far too strongly for that
  scene (E3P, E0-C amendment 2026-11-15). Hypothesis H: ReCamMaster has no sense of scene depth and renders
  translation as if the object were at a fixed, close depth (its training subjects sit 3-10 m away). Then what predicts
  a failure is neither the camera path alone nor the true parallax alone, but the mismatch between the parallax it
  renders and the true one. Hans's depth check found path / scene depth (the true parallax) no better than path
  (Spearman with rcm_inv -0.484 vs -0.449 on 1,903 cases; worse within subsets), which H expects; the mismatch has not
  been tested.
- **Cases.** The 22 static cases of Guangzhao's second archive (`request_46_persistbench_data.zip`, PersistBench's
  layout) that are in Hans's `archive_camera_paths.csv`, which joins Guangzhao's per-case scores (`rcm_inv`,
  `rcm_vis`, `gen3c_inv`, `gen3c_vis`). Static only: a moving object adds its own motion to the parallax. Only masks
  and cameras are read (extracted to `~/e3m_v2/e3t_pilot`).
- **Measures, per case** (PersistBench's 81 sampled frames; the reference = requested view; details in the script):
  - `path`: the requested camera's path over the 21 latent poses (Hans's baseline predictor).
  - True parallax `P`: the mean over the hidden frames (input mask empty) of the angle between the object's world ray
    in that frame and in frame 0, from the reference mask's centroid and the known camera rotation. Measured from the
    real footage: no depth model, no assumption on the pose units.
  - Misplacement `M(D)`: the mean over the hidden frames of the angle between where the object would be if a renderer
    put it at depth D along its frame-0 ray and moved the camera by the given translation, and where it truly is.
    `M(infinity) = P` (a renderer that ignores translation). D in {1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100} pose units.
- **Primary predictor.** `M(5)`: rendering as if the object were 5 units away, the middle of ReCamMaster's training
  range if the poses are roughly metric (Hans, 16 Nov: ViPE metric; E0-C: not metres; the grid covers both).
- **Primary outcome.** Spearman correlation with `rcm_inv` (ReCamMaster's hidden-frame permanence). Gain =
  |rho(M(5))| - |rho(path)|, paired bootstrap 95% interval (2,000 resamples of cases, seed 0).
- **Predictions (H).** (a) gain > 0: the mismatch predicts better than the path. (b) |rho(P)| < |rho(path)|: the true
  parallax alone predicts worse. (c) For `gen3c_inv`, |rho| of path and of M(5) are each smaller than for `rcm_inv`.
  (d, descriptive) the D with the strongest |rho| with `rcm_inv` lies in 2-15.
- **Decision rule (a pilot of 22 cases: intervals will be wide).** Worth the full archive (about 945 static cases,
  with Hans's archive access): gain >= 0.10 and (b) holds. Not supported at pilot scale: gain <= 0. In between:
  inconclusive; the full archive decides. Language: "suggests", never "significant".
- **Reported, not deciding.** The same for `rcm_vis`, `gen3c_vis`; every D on the grid; means over all frames
  instead of hidden frames.
- **Seen before this registration.** vwTFM's geometry (path 23.25; P = 0.88 deg; M(5) = 114 deg, M(10) = 88,
  M(100) = 6), as a check of the script; that about half of these cases have `rcm_inv` < 0.5; Hans's full-archive
  correlations above. No correlation on these 22 cases.
- **Limits.** n = 22, selected cases (our Dev/Test and human-check requests), not a random sample. A mask's centroid
  is not a fixed 3D point. Guangzhao's scores come from his runs (settings and seeds not ours). Static only.
- **Data.** Guangzhao's per-case scores stay local (`$E3M_RESULTS/analysis/e3t_parallax.json`), not in git or on a
  shared page; only aggregate correlations are reported.

## Amendments

### Result (19 Nov 2026; `analysis/e3t_parallax.json`, local)

n = 22 static cases, none excluded. Spearman with `rcm_inv` (95% bootstrap interval): path -0.36 [-0.71, +0.08]; true
parallax -0.29 [-0.67, +0.13]; misplacement at D = 5 (primary) -0.13 [-0.65, +0.19]. Primary gain -0.235 [-0.42,
+0.28]: **(a) fails; by the registered rule, not supported at pilot scale.** (b) holds (true parallax weaker than path).
(c) holds (`gen3c_inv`: -0.10 to +0.22 for every predictor). (d) the strongest depth is 15, at the edge of 2-15.
Reported, not deciding: misplacement at D = 10 / 15 / 20 / 30 gives -0.57 / -0.65 / -0.56 / -0.60, every one stronger
than path; exploratory gains over path +0.20 to +0.29 with intervals that include 0 ([-0.05, +0.71] at D = 15);
leaving any one case out keeps D = 15 between -0.64 and -0.79 (path: -0.28 to -0.47). `rcm_vis` is predicted by
nothing (all near 0). Reading: the mismatch form survives, with an assumed depth of roughly 10-30 rather than 5; a
confirmatory test on the full archive needs D fixed in advance (15) and Hans's archive access.
