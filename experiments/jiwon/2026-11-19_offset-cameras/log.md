# E3O - offset cameras: does ReCamMaster estimate scene depth, and where?

- **Owner:** Jiwon · **Started:** 2026-11-19 · **Status:** done 19 Nov; results in prereg/E3O.md (Result)
- **Question:** shift the requested camera by known amounts in three scenes of very different depth (near ~5, middle
  ~25, far ~250 pose units); does ReCamMaster move near points more than far ones (relative depth), does each scene get
  its own scale (absolute depth), and in which blocks is depth represented and used?
- **Pre-registration:** `prereg/E3O.md`. **Config:** `configs/e3o_offset.yaml` (18 step-10 previews, ~3 h, ~$2.5).
- **Data:** `data/cases/e3o_offset.csv`; media made with `scripts/e3o_prepare.py` (team `prepare_case`) from the
  request_46 archive; the input video is each case's reference footage.
- **Depth:** plane-sweep stereo with the known cameras (`scripts/e3o_measure.py`), checked against SfM.
- **Results:** pending.

## 19 Nov, launch and the measurement, before any clip

- **03:25 EST:** launched (`launch_e3o.sh` via the start loop; Jiwon's go). L4 stockouts in us-central1-a; the start loop
  retries every 5 min.
- **03:51 EST:** the VM started; the pre-flight refused before any GPU work: vwTFM's `reference.mp4` was not on the
  VM (E3P used its `source.mp4` only). The VM powered off after ~1 min. Fix: send its `reference.mp4` and
  `reference_mask.npz`, extracting without overwriting; the start script now checks all 9 inputs and that vwTFM's
  `target_c2w.npy` on the VM is byte-identical to the local copy the depth maps used. Relaunched ~03:58 EST.
- **Dense true depth** (`e3o_measure.py stereo`, cached in `$E3M_RESULTS/analysis/e3o/stereo_<scene>.npz`):

  | Scene | Valid pixels | Depth, 10th / 50th / 90th pct |
  |---|---|---|
  | near | 36% | 2.5 / 4.5 / 13.8 |
  | middle | 38% | 10.6 / 22.3 / 76.5 |
  | far | 54% | 255 / 622 / 2,331 |

- **`run` written** (prereg measurements 0-3). Choices the prereg left open are in its amendment of 19 Nov, 03:40.
- **Synthetic checks:**
  - Implied depth is recovered to within 0.2-0.7 % (displacement > 5 px; sideways and forward shifts; rotated camera).
  - fit_ab recovers a and b.
  - The ridge probe finds a planted signal and gives ~0 on noise.
- **Fake results tree** (`off0` = the input; logs with planted answers): use onset 12 and probe onset 10, both
  recovered; the intercept (0.3) recovered.
- **Power check:** the shifted clips are the input re-rendered by a known renderer at frames 20-32.

  | Fake renderer | Absolute | Relative (Spearman: near / middle / far) |
  |---|---|---|
  | Every point at depth 15 (per-frame plane homography) | "fixed scale" (far/near implied 1.0; true 154) | "flat" (-0.03 / -0.07 / +0.01) |
  | Depth-correct (dense remap with the stereo depth) | "depth-aware" (127) | "used" (0.24 / 0.64 / 0.96) |

  Caveats:
  - In the far scene the SIFT matches sit at a median true depth of ~720. A correct renderer moves them only
    ~1 px at side1 (0.5 at side0p5, 4 at side4), against ~49 px at depth 15. So real clips' generation noise will
    weigh on the far scene's within-scene ranking, not on the absolute reading.
  - With the crude dense remap, the near scene keeps few matches at large shifts (34 at side1, 13 at side4).
- **Position baseline:** image position alone predicts log depth well in two scenes (R^2: near 0.07, middle 0.34, far
  0.58). This is why the probe is scored against it.

## 19 Nov, first clip (off0 near, 08:57-09:10 UTC): the logs on the GPU

- **Run:** 11.4 min per logged step-10 clip (E3P unlogged: 8.7). `logs.npz` 606 MB, with the right shapes, no NaN,
  positions in range and finite states. The two new hooks work at full size.
- **Seen (no-shift clip only, no outcome):** generated tokens put little attention on the same moment of the input.
  - The mean mass per block is 0.001-0.11; uniform would be 0.024.
  - Share of tokens passing the registered >= 0.05 filter, head-averaged, step 10:
    - ~0 in blocks 0-5, 8, 9, 12, 14, 17, 27, 28;
    - 0.16-0.84 in blocks 6, 10, 11, 13, 15, 16, 18, 22-26.
  - The best single head passes 30-86 % in most blocks from 6 on.
- **Consequence:** the head-averaged fit is empty or thin in those blocks, so the use onset can only fall where a
  same-moment correspondence exists. Per-head results now carry each head's token count (`per_head_n`) beside its b.
  The registered rule is unchanged.

## 19 Nov, results (run 08:56-12:01 UTC; analysis 11:05-11:30 EST)

- **Clips:** 18/18 downloaded (2.0 GB, `$E3M_RESULTS/outputs/E3O`); the records match the registered shifts.
- **Identity fails; the output measurement as registered is inconclusive:** too few matches reach a true depth.
  Amendment 2 (11:11 EST, before any attention or probe result was read) moved the correspondence prediction to the
  attended token. It also added an exploratory all-match implied depth.
- **Results:** in `prereg/E3O.md`, *Result*. In short: no depth in the output, the attention or the states. Small shifts
  are mostly ignored; at 4 units every scene moves by a similar amount (one assumed depth of about 20-55 units).
- **Page:** E3O tab of https://claude.ai/artifact/34ri9iFvai559pL3gSUDjh (version 4, built by
  `../2026-11-16_camera-prefix-patch/scripts/build_e3p_page.py`; E3T tab beside it, aggregates only).
