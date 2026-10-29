# E3K — cutting the kept case's lookup of the input object

Committed 29 Oct 2026, before the first clip.

- **Owner:** Jiwon
- **Config:** `configs/e3k_knockout.yaml`; intervention: `mask_object_attention` in `vmem/models/ablation.py`
  (exact: the dropped keys get a -inf logit before the softmax; tests in `tests/test_ablation.py`,
  `tests/test_knockout_tokens.py`).
- **Why:** in E3M (`docs/e3m_notes.md`) the kept case's generated object, in the frames where the input no longer
  shows it, attended to the input's object in earlier frames and followed it as it moved, in blocks 15-25 and most at
  block 18 (corroborated by MVTrack4Gen, arXiv 2606.26087, which finds ReCamMaster's cross-view correspondence peaking
  around layer 18). Attention is not causation; this tests whether the output needs it.
- **Run:** ReCamMaster @ `fcf98bc`, 50 steps, CFG 5, seed 0, target poses relative to the input camera (H1), prompt
  `caption_raw` at `ca63fa0` - all as in E3M. One NVIDIA L4 on the GCP VM `vmem-e3m`, which stops itself. No logging.
- **Case:** kept `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (hidden frames 64-80, latent 16-20).
- **Intervention:** for every generated-video token in the hidden latent frames, the input video's object tokens are
  removed from the keys of self-attention, at every step, in both CFG passes, in the chosen blocks. Queries come from
  `hidden_frames` (input-view visibility), keys from the input mask: input view only (AGENTS.md rule 12).
- **Conditions:** `baseline` (no ablation; also the noise floor against E3M's kept clip), `cut_b18` (block 18),
  `cut_b15_25` (blocks 15-25), `random_b15_25` (blocks 15-25, the same number of input tokens per frame drawn away
  from the object, seed 0).
- **Hypothesis:** cutting blocks 15-25 removes or visibly degrades the object in the hidden frames while the visible
  frames stay as they were, and the random control does not; block 18 alone has a smaller effect.
- **Primary outcome:** object presence in the hidden latent frames 16-20: the area of the object tracked through the
  output by SAM2 (SAM2.1 hiera small, prompted with the input mask at frame 0, which the output copies; one video
  frame per latent frame; `~/e3m_results/scripts/track_output_object.py`), summed over the hidden frames, as a
  fraction of the baseline's.
- **Decision rule:** a cut *removes the object* if its hidden-frame tracked area is at most 50% of the baseline's,
  its visible-frame area (latent frames 0-13) is within 25% of the baseline's, and the random control's hidden-frame
  area is at least 80% of the baseline's. Every condition's frames are also inspected; a tracked blob that is visibly
  not the object counts as removed, and that judgement is reported with the frames.
- **Secondary:** PSNR/SSIM against the baseline over the hidden frames, inside the baseline's tracked object and over
  the whole frame (`vmem.analysis.run_diff`); the same for the visible frames, which should barely move; PersistBench
  scores once the metric stack is set up.
- **Test:** descriptive. One case, one seed.
- **Budget:** 4 clips at ~35 min on the L4, about 2.4 h, about $2.
- **Stop conditions:** if the baseline differs visibly from E3M's kept clip, report it and compare conditions only
  within this run. Out of memory: none expected (one extra kernel call over 7,800 queries per cut block).

## Amendments
