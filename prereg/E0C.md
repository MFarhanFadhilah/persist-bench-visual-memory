# E0-C — camera translation scale check — pre-registration

Commit this file, with the factor filled in, before the first E0-C clip. Changes after that go
under *Amendments*, dated, with the reason.

- **Owner:** Hans (H1: camera inputs)
- **Config:** none. `configs/e0c_camera_scale.yaml` was drafted (factor 0.1794) and removed before any
  clip, never committed: the check closed at outcome 2 on the existing E3M clips (see *Amendments*,
  2026-11-03).
- **Cases:** the two E3M cases, `data/cases/dev.csv`: `Film_Animation_vwTFMeeFads_0000017_obj_0003`
  (static; "lost" in E3M) and `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (static; "kept" in E3M).
- **Seed:** 0. Settings as E0 (`prereg/E0.md`): 50 steps, CFG 5.0, 832×480, 81 frames, the
  Gemini caption as prompt, poses relative to the input camera's first pose.
- **What changes:** only `sampling.camera_translation_scale`, 1.0 → **0.1794**, one factor for both cases:
  `python -m vmem.data.cameras --media ~/pb_prepared --scale-report` gives a median target path of
  11.146 over the 21 latent poses (34 cases, range 2.295–221.076), and 2.0 / 11.146 = 0.1794 brings
  the median case to 2.0 m. Rotations unchanged.
  The factor-1.0 clips are E3M's baseline clips (same settings and seed); only 2 clips are new.
- **Why (measured, 29 Oct–3 Nov):** the cases' camera paths over the 21 latent poses are 23.25
  and 12.49 units, against 1–2 m for ReCamMaster's presets and 0.75–10 m in its training data
  (its README: cameras 3–10 m from the subject, moving ¼–1 of that distance). PersistBench's
  poses pass through its data generation unchanged from 360-video reconstructions, so their unit
  is not metres by construction. Axis convention is not in question: ReCamMaster's relative poses
  are OpenCV camera axes (x right, y down, z forward), checked on its presets, and so are
  PersistBench's.
- **Hypothesis:** with translations scaled to a preset-like size, the generated camera of the
  lost case follows the target camera instead of copying the input camera's turn, and the kept
  case still follows it. It comes out false if the lost case still copies the input turn.
- **Primary outcome:** for each case and each factor (1.0 from E3M, the filled factor from E0-C),
  which camera the generated clip's final yaw is closer to, measured from the pixels by
  `scripts/camera_follow_check.py`: the target's or the input's. Valid only where the estimator's own
  error on that case's reference and source videos (also reported by the script) is small
  against the target–input gap.
- **Decision rule (fixed now):**
  1. Scale **is** the problem if, at factor 1.0, the lost case is closer to the input camera, and,
     at the filled factor, it is closer to the target camera while the kept case stays closer to
     the target. Then later experiments use the filled factor (an amendment to `prereg/E0.md`
     before E0 runs), and the E3M lost case is not read as memory loss.
  2. Scale is **not** the problem if the lost case is closer to the target at factor 1.0
     (the camera already follows; then the object really vanished: the $0.45 rerun is not needed
     for the camera question), or if it stays closer to the input at both factors (a camera
     failure that scale does not fix: report the case as a camera-following failure, keep the
     factor at 1.0, and exclude it from memory claims).
  3. If the kept case stops following at the filled factor, the factor is rejected (1.0 stays).
- **Test:** descriptive (n = 2 cases); "suggests", never "significant". Every figure states
  n = 1 clip per case and factor, static subset, seed 0.
- **Not a memory measurement:** no permanence scores are compared here; the judge is not needed.
- **Budget:** about $0.47 (2 × 12.3 min + 7 min model load at $0.89/h); `compute.max_usd` $0.60.
- **Stop conditions:** as in `prereg/E0.md`.
- **Not verified:** `TODO: verify` that ReCamMaster has no internal translation normalisation
  beyond the ÷100 in its scripts (read at fcf98bc: none found in `inference_recammaster.py` or
  `train_recammaster.py`).

## Amendments

### 2026-11-03: closed at outcome 2 without new clips (Hans)

Measured on the existing E3M baseline clips (factor 1.0) with scripts/camera_follow_check.py; estimator
error at most 5.3 deg against a 50-56 deg target-input gap. Lost case
(Film_Animation_vwTFMeeFads_0000017_obj_0003): generated final yaw -13.4 deg, target -3.5, input -54.4:
closer to the target; a ~10 deg drift that starts before the input turns. Kept case
(People_Blogs_4AEMa_Zt4_4_0000007_obj_0000): -2.6 vs target -5.4, input -61.8: follows. Outcome 2: the
camera follows at factor 1.0, so scale is not what lost the object; no E0-C clips generated and the
config was removed. n = 1 clip per case, static subset, seed 0: suggests, not proves. The drift cannot
push the tower out of view: in the hidden frames 60-80 its reference mask spans -6.0 to +10.6 deg
(832x480 crop, half field of view 29.6 deg), and shifting it by the measured per-frame drift (7.4-9.9 deg
to the left) puts its right edge at 20.5 deg at most (pure-rotation approximation). Not covered: cases
with much longer paths (up to 221 units over 21 latent poses; scale report 3 Nov), which stay at factor
1.0 until evidence says otherwise.

### 2026-11-15: outcome 2 withdrawn for vwTFM; translation, not rotation (Hans)

The 3 Nov check (scripts/camera_follow_check.py) measured the camera's ROTATION only, and the edge check
assumed a pure turn, so neither could see the translation overshoot. Later evidence:
- hans_e1 pilot (notebooks/hans_e1): in the unscaled clip the tower drifts right and grows 2.3x; with
  translations scaled by 0.1794 the tower is kept in 2 of 3 seeds.
- Archive check (notebooks/hans_e1/archive_camera_paths.csv, 1,903 cases, Test videos excluded,
  exploratory): ReCamMaster's invisible permanence falls with camera path length over the 21 latent poses
  (Spearman -0.45; static success 90 % in the shortest quartile vs 31 % in the longest), while GEN3C's does
  not (+0.01).
So for Film_Animation_vwTFMeeFads_0000017_obj_0003 the reading is now outcome 1-like: the loss is mostly a
camera-size effect, not memory. The yaw measurements above remain correct as rotation measurements.
n = 1 case, 3 seeds: suggests, not proves. Later experiments still run at factor 1.0 unless their own
prereg says otherwise; path length should be reported (and matched) when comparing kept and lost cases.
