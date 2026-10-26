# E3M — input ↔ generated attention maps, a kept case and a lost case — DRAFT, commit before first run

Two items are open and marked **TODO(Jiwon)**: the token counts and the decision rule's thresholds.
Both must be settled in this file before the first clip.

- **Owner:** Jiwon
- **Config:** `configs/e3_maps.yaml` (commit: `<hash>`); what is saved: `vmem/models/attention_maps.py`
- **Run:** normal sampling, no ablation: 50 steps, CFG 5.0, 81 frames at 480x832, ReCamMaster @ `fcf98bc`,
  target poses relative to the input camera (H1, `camera_reference`). On Google Colab, one NVIDIA L4,
  through `notebooks/e3m_colab.ipynb` (every clip still from `vmem.experiments.run`; the notebook
  only sets paths and the case table).
- **Prompts:** the team's Gemini captions (H2): `caption_raw` from `data/cases/captions.csv` at
  `ca63fa0` (`data/captions`, 24 Oct; `gemini-3.6-flash`, temperature 0, input video only). They are
  used before H2's review is complete: Hans found no factual errors in either, Jiwon's and Shifeng's
  checks were pending (26 Oct). The prompt each clip used is in its `meta.json`. Guangzhao's run used
  his own VLM captioner, which is not public, so prompts differ from his.
- **Cases:** `data/cases/dev.csv`, static, one per source video:
  - kept: `People_Blogs_r9Cw76zHxLY_0000140_obj_0001` (Guangzhao tier-B: permanence 1.0, continuity
    0.80, appearance 0.91; out of view after 18 frames, turn-away 93°)
  - lost: `Travel_Events_6qYUTQMay3Q_0000132_obj_0002` (permanence 0.0, continuity 0.24, appearance
    0.48; out of view after 23 frames, turn-away 58°). Chosen 26 Oct as a *degraded* failure, close to
    a 0.3 score rather than a total loss: H7 marks it "tracked but rejected" - the object was still
    tracked in the hidden frames and the judge rejected it. The alternatives were
    `People_Blogs_cj9lsW8a3RA_0000060_obj_0012` (a total loss: permanence 0.0, not tracked) and
    `Science_Technology_ZliGc5gke4A_0000002_obj_0000` (kept but degraded, 1.0 / 0.49 / 0.76).

  The scores are Guangzhao's for his own run. Ours are scored after generation (tier and judge stated
  with every number); if they disagree on which case is kept, that is reported, not re-selected.
- **Seed:** 0 (`configs/base.yaml`), one per case.
- **What is saved:** for single tokens, their whole softmax row over the *other* video, as a 21 x 30 x
  52 map, at steps 0, 5, ..., 45 and 49 (11 of 50), every block (30) and head (12) of the conditional
  pass, both directions:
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
- **Budget line (§7) and estimate:** Colab compute units, not dollars; `--dry-run` prices it at the
  4090's measured 12.3 min/clip, which the L4 will not match (unmeasured). Disk: ~33 GB of maps per
  clip (31 GiB), ~66 GB for both on Google Drive, plus one clip staged on the Colab VM's disk.
- **Stop conditions:** out of GPU memory → lower `key_chunk`, then the token counts, and rerun that
  clip (the L4 has ~1 GiB less than the 4090 our runs used); the disk pre-flight refuses → more Drive
  or VM space, not fewer steps, unless amended here; logging overhead above 2x on the first clip →
  reported here before the second clip runs.

## Amendments
