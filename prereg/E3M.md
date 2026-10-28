# E3M — attention between and within the input and the generated video, a kept case and a lost case

Settled and committed 27 Oct, before the first clip: what is saved (groups replace single tokens), the
near ring, per-head hidden-frame maps, the conditional pass only, and the decision rule.

- **Owner:** Jiwon
- **Config:** `configs/e3_maps.yaml`, committed with this file (each clip's `meta.json` records the exact
  repo commit); what is saved: `vmem/models/attention_groups.py`
- **Run:** normal sampling, no ablation: 50 steps, CFG 5.0, 81 frames at 480x832, ReCamMaster @ `fcf98bc`,
  target poses relative to the input camera (H1, `camera_reference`). One NVIDIA L4, on the GCP VM
  `vmem-e3m` (stops itself when the run ends; outputs copied to `gs://persistbench-e3m-outputs`) or Colab
  (`notebooks/e3m_colab.ipynb`); every clip from `vmem.experiments.run`.
- **Prompts:** the team's Gemini captions (H2): `caption_raw` from `data/cases/captions.csv` at
  `ca63fa0` (`data/captions`, 24 Oct; `gemini-3.6-flash`, temperature 0, input video only), through
  `scripts/case_table_with_captions.py`. Used before H2's review is complete: Hans found no factual
  errors in either, Jiwon's and Shifeng's checks were pending (26 Oct). Each clip's `meta.json` records its
  prompt. Guangzhao's run used his own VLM captioner, which is not public, so prompts differ from his.
- **Cases:** `data/cases/dev.csv`, static, one per source video:
  - kept: `People_Blogs_r9Cw76zHxLY_0000140_obj_0001` (Guangzhao tier-B: permanence 1.0, continuity
    0.80, appearance 0.91; out of view after 18 frames, turn-away 93°; hidden latent frames 16-20)
  - lost: `Travel_Events_6qYUTQMay3Q_0000132_obj_0002` (permanence 0.0, continuity 0.24, appearance
    0.48; 23 frames, 58°; hidden latent frames 15-20). A *degraded* failure near a 0.3 score rather than a
    total loss: H7 marks it "tracked but rejected" - the object was still tracked in the hidden frames and
    the judge rejected it. Alternatives were `People_Blogs_cj9lsW8a3RA_0000060_obj_0012` (total loss) and
    `Science_Technology_ZliGc5gke4A_0000002_obj_0000` (kept but degraded, 1.0 / 0.49 / 0.76).

  The scores are Guangzhao's for his own run. Ours are scored after generation (tier and judge stated
  with every number); if they disagree on which case is kept, that is reported, not re-selected.
- **Seed:** 0 (`configs/base.yaml`), one per case.
- **What is saved** (conditional pass only; why below). Groups: per latent frame of each video, the
  object (reference mask on the generated side, input mask on the input side), a *near* ring (the mask
  grown by 2 tokens, minus the mask) and the background - 126 groups. Logging observes only (rule 12).
  - **A, masses** - every step (50), block (30) and head (12): for every query group (up to 256 sampled
    tokens each) the attention summed over every key group (all tokens), 126 x 126; and the same weighted
    by each key's value write norm `||projector . o_h . v_j||` (attention that moves information).
  - **B1, maps** - steps 0, 5, ..., 45, 49: each generated group's head-averaged attention over every
    token of both videos (21 x 30 x 52 per video).
  - **B2, head maps** - steps 0, 10, 20, 30, 40, 49: per head, generated -> input, for the generated
    object in the hidden frames.
  - **C, states** - steps 0, 5, ..., 45, 49: per group, the mean of each block's output (residual stream)
    and of what its self-attention branch wrote (`gate * projector(attention)`).
  - **Outputs** - `video.mp4`; the Tweedie clean-video estimate at all 50 steps (latents), decoded at
    10, 25, 40.

  Unconditional pass not logged: both passes see the same input video and camera, only the text differs,
  so the memory mechanism should be visible in the conditional pass; what this misses is how much of the
  final prediction comes from CFG's amplified difference between the passes.
- **Hypothesis:** in the case ReCamMaster keeps, the generated object in the frames where it is out of the
  input's view attends to the input's object (in frames where the input still shows it) more than the
  generated background does, in some blocks; in the lost case that excess is smaller in those blocks. It
  comes out false if the excess is absent in the kept case, or as large in the lost one.
- **Primary outcome:** per case, block and step, the retrieval ratio *R* = A's head-averaged mass from the
  generated object groups of the hidden frames to the input object groups of the visible frames, divided
  by the same mass from the generated background groups of the hidden frames.
- **Decision rule:** a block is *retrieving* if, in the kept case, *R* ≥ 2 at 3 or more of steps 0, 5, 10,
  15, 20, and the lost case's *R* in that block is lower at those steps. Retrieving blocks are candidates
  for the next ablation and for single-token maps; nothing is claimed about ReCamMaster in general from two
  cases.
- **Test:** descriptive only. Two cases, no significance claims.
- **Secondary outcomes (exploratory):** *R* per head and with value-weighted masses; within-video paths
  (generated visible object -> generated hidden object, input -> input) and two-hop paths through A;
  localization in the lost case from B1 (object vs near vs background); per-head spatial patterns (B2);
  how close generated-object states come to input-object states across depth (C); the step at which the
  object appears or fades in the hidden frames (Tweedie). The lost case's visible frames are its own
  control: differences that also hold between its visible and hidden frames are about the failure, not
  the scene.
- **Budget line (§7) and estimate:** Colab compute units or the GCP education credits; `--dry-run` prices it
  at the 4090's measured 12.3 min/clip with ~2x for the group pass (estimated from its memory traffic) and assumed disk rates, none
  measured on an L4. Disk: ~6.2 GB (kept) and ~6.4 GB (lost) per clip, plus one clip staged on the
  machine's disk.
- **Stop conditions:** out of GPU memory → lower `query_chunk`, then `max_queries_per_group`, and rerun
  that clip; the group pass more than doubling a clip's time → steps of A reduced and amended here before
  the second clip; the disk pre-flight refuses → more space, not fewer steps, unless amended here.

## Amendments
