# E3M — input ↔ generated attention maps, a kept case and a lost case — DRAFT, commit before first run

Three items are open and marked **TODO(Jiwon)**: the lost case, the token counts, and the decision
rule's thresholds. All three must be settled in this file before the first clip.

- **Owner:** Jiwon
- **Config:** `configs/e3_maps.yaml` (commit: `<hash>`); what is saved: `vmem/models/attention_maps.py`
- **Run:** normal sampling, no ablation: 50 steps, CFG 5.0, 81 frames at 480x832, ReCamMaster @ `fcf98bc`,
  target poses relative to the input camera (H1, `camera_reference`). Needs the cases' captions:
  `run.py` refuses empty prompts, and Dev's are filled in on `data/captions` (not merged, 25 Oct).
- **Cases:** `data/cases/dev.csv`, static, one per source video:
  - kept: `People_Blogs_r9Cw76zHxLY_0000140_obj_0001` (Guangzhao tier-B: permanence 1.0, continuity
    0.80, appearance 0.91; out of view after 18 frames, turn-away 93°)
  - lost: **TODO(Jiwon)**, one of
    - `People_Blogs_cj9lsW8a3RA_0000060_obj_0012`: permanence 0.0 and the object not tracked -
      ReCamMaster loses it outright while GEN3C and 6 other models keep it. The first static case on
      the H7 contrast shortlist (`data/cases/contrast_cases.csv`), so its clip also serves the H7
      panels; 16 frames, 51°.
    - `Science_Technology_ZliGc5gke4A_0000002_obj_0000`: kept but degraded, 1.0 / 0.49 / 0.76; 19
      frames, 98° (the closest match to the kept case).
    - Not clean "lost" cases: `Travel_Events_6qYUTQMay3Q_0000132_obj_0002` (0.0 / 0.24 / 0.48; 23
      frames, 58°) and `Film_Animation_vwTFMeeFads_0000017_obj_0003` (0.0 / 0.21 / 0.53; 21 frames,
      52°). H7 marks both "tracked but rejected": the object was tracked in the hidden frames and the
      judge rejected it.

  The scores are Guangzhao's for his own run. Ours are scored after generation (tier and judge stated
  with every number); if they disagree on which case is kept, that is reported, not re-selected.
- **Seed:** 0 (`configs/base.yaml`), one per case.
- **What is saved:** for single tokens, their whole softmax row over the *other* video, as a 21 x 30 x
  52 map, at every step (50), block (30) and head (12) of the conditional pass, both directions:
  generated → input and input → generated. Per direction **TODO(Jiwon): confirm** 48 object tokens
  (reference mask on the generated side, input mask on the input side) + 16 background tokens, and
  `tokens.frames` on the generated side: `all` spreads them over the 21 latent frames, which leaves
  only ~11 object and ~4 background tokens in the kept case's 5 hidden latent frames (the primary
  outcome's denominator); `hidden` puts all 64 there and gives up the visible-frame comparison.
  Logging observes only (rule 12): the reference mask chooses where to look, it changes nothing
  generated.
- **Hypothesis:** in the case ReCamMaster keeps, generated-side object tokens in the frames where the
  object is out of the input's view attend to the input's object region (frames where it is still
  visible) more than background tokens do, in some blocks; in the lost case that excess is smaller in
  those blocks. It comes out false if the excess is absent in the kept case, or as large in the lost one.
- **Primary outcome:** per case, block and step, the retrieval ratio *R* = (mean attention mass that
  generated-side object tokens in hidden frames put on the input-side object region) / (the same for
  generated-side background tokens in the same frames). Hidden frames: `hidden_frames` in `dev.csv`;
  input object region: the input mask's tokens.
- **Decision rule:** **TODO(Jiwon): confirm the thresholds.** Draft: a block is *retrieving* if, in
  the kept case, *R* ≥ 2 at half or more of steps 0-24, and the lost case's *R* in that block is lower
  at those steps. Retrieving blocks are candidates for the next ablation; nothing is claimed about
  ReCamMaster in general from two cases.
- **Test:** descriptive only. Two cases, no significance claims.
- **Secondary outcomes (exploratory):** the same ratio per head; the input → generated direction;
  which input frames the hidden-frame object tokens read from (the temporal profile); how *R* changes
  over the steps.
- **Budget line (§7) and estimate:** `python -m vmem.experiments.run --config configs/e3_maps.yaml
  --dry-run`. The run is disk-bound: per clip ~14 min of sampling plus writing and then copying
  ~151 GB, which the estimate prices at an assumed 500 MB/s (pod disk) and 200 MB/s (volume) - all
  three unmeasured - plus a 7 min model load. Disk: 140.6 GiB of maps per clip on the volume, plus the
  same on the pod disk while the clip is staged.
- **Stop conditions:** out of GPU memory in logging → lower `key_chunk` and rerun that clip; the disk
  pre-flight refuses → a bigger volume or pod disk, not fewer steps, unless amended here; logging
  overhead above 2x on the first clip → reported here before the second clip runs.

## Amendments
