> **Redacted copy.** Source: `prereg/E3M.md` @ `b9c46bb` (`origin/model/e3m-attention-maps`), Jiwon's version,
> of which `main`'s is a strict subset. Guangzhao He's per-case PersistBench scores on the source's lines
> 19-22, 81-83 and 121 are replaced with "[redacted: per-case PersistBench score, pending permission (T44)]" (TODO T44);
> everything else is verbatim, and line N of the source is line N+5 here.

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
  - kept: `People_Blogs_r9Cw76zHxLY_0000140_obj_0001` (Guangzhao tier-B: [redacted: per-case PersistBench score, pending permission (T44)];
    out of view after 18 frames, turn-away 93°; hidden latent frames 16-20)
  - lost: `Travel_Events_6qYUTQMay3Q_0000132_obj_0002` ([redacted: per-case PersistBench score, pending permission (T44)];
    23 frames, 58°; hidden latent frames 15-20). A *degraded* failure [redacted: per-case PersistBench score, pending permission (T44)] rather than a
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

1. **28 Oct, before the first clip: the cases.** The registered pair's media are only on the team's Runpod
   volume, which this machine cannot reach. Replaced by the static Dev pair that Guangzhao's second archive
   (`request_46`, PersistBench's own layout, original PNG frames) holds, both with `caption_raw` at `ca63fa0`:
   - kept: `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (Dev positive; tier-B in the hidden frames:
     [redacted: per-case PersistBench score, pending permission (T44)]; turn-away 63°; hidden frames 64-80, latent 16-20)
   - lost: `Film_Animation_vwTFMeeFads_0000017_obj_0003` (Dev negative, E0; [redacted: per-case PersistBench score, pending permission (T44)];
     52°; hidden frames 60-80, latent 15-20). Its object is larger: 24,515 sampled
     queries against the kept case's 17,177.

   Media: `python -m vmem.data.prepare --layout dataset --uids ...` (view_0 = input, center = reference,
   as checked for H8). Hidden frames, out-of-view windows and turn angles come out identical to the
   committed tables (`dev.csv`, `matching_variables.csv`). Everything else above is unchanged.
2. **28 Oct, before the first clip: steps of A, by the stop condition.** A 6-step check on the VM's L4
   (ReCamMaster's example video, no masks, so 10,752 queries): 38.5 s per step without the group pass,
   92 s with masses, maps and states; peak 17.1 GB. With this pair's queries the group pass would more
   than double a clip, so A (masses) is kept at every step 0-20, where the decision rule looks, and every
   5th after: 0-20, 25, 30, 35, 40, 45, 49 (27 steps). B1, B2, C and the outputs are unchanged.
   Estimate: ~2.8 h on the L4 for both clips (`compute:` in the config); disk ~5.2 GB (kept) and ~5.3 GB
   (lost) per clip.
3. **28 Oct, after both clips ran, before any analysis of the lost case: a position-matched control.**
   In the kept case at step 0, while its generated video is still pure noise, *R* is already ≥ 2 in 28 of
   30 blocks (seen while checking the run). In both cases the generated object in the hidden frames sits at
   the token positions where the input showed the object (79% of its tokens in the kept case, 98% in the
   lost), and RoPE favours keys at the same position, so *R* can come from position alone. *R* is still
   reported exactly as registered. Added:
   - **Position-matched ratio *P*** (from B1, so at steps 0, 5, 10, 15, 20, ...): for the generated
     object groups of the hidden frames, take every input token at a position the generated object covers,
     at a (h, w) where the input object is present in some input frames and absent in others. *P* = the
     mean attention per token on those tokens in frames where the input object is there, divided by the
     same in frames where it is not. Same positions, object versus no object. *P* > 1 means attention
     follows the object, not just the position. The object frames are earlier, so further in time from the
     hidden frames, which if anything works against *P* > 1.
   - **Decision rule, tightened:** a block is *retrieving* if, at 3 or more of steps 0, 5, 10, 15, 20, the
     kept case has *R* ≥ 2 **and** *P* > 1, and the lost case's *R* in that block is lower at those steps.
   - Disclosure: before this amendment, the kept case's step-0 *R* by block and both output videos
     (qualitatively: kept holds, lost smears in the hidden frames) had been seen. No attention or state
     from the lost case had been looked at.
4. **28 Oct, correction to amendment 3's disclosure.** The kept case's step-0 *R* is ≥ 2 in **29** of 30 blocks
   (only block 0, 1.59, is below), not 28: a miscount when amendment 3 was written. Nothing else changes.
5. **29 Oct: the lost case is a camera-following failure; screening a replacement.** Tracking the object through the
   outputs (SAM2) showed the lost output draws the tower sharply but turns away from the requested camera from its
   first frames, so the tower leaves its view before the hidden frames (`docs/e3m_notes.md`, findings 17-18). Its
   results describe that failure, not a memory failure. A replacement is screened among captioned Dev failure cases
   whose media we have: `Entertainment_Ll9U_MyJ-fw_0000007_obj_0002` and `Howto_Style_YMZwrwxbEsA_0000002_obj_0001`
   (dynamic subset; Guangzhao's [redacted: per-case PersistBench score, pending permission (T44)]), generated without logging
   (`configs/e3s_screen.yaml`). **Rule:** keep a candidate if (a) its output follows the requested camera - the
   tracked object overlaps the requested position with IoU >= 0.3 on average over the latent frames where the input
   shows it - and (b) the object is absent or clearly changed in the hidden frames (tracked area at most 50% of its
   visible-frame average, or a visible identity change, shown with the frames). If both qualify, keep the one whose
   camera setup is closer to the kept case's. If neither does, report it and look for media of the other Dev
   failure cases. The kept candidate is then logged as in E3M under a further amendment.

6. **4 Nov: the attention from the input object's side, per token, one hop and several (E3R,
   `configs/e3r_key_maps.yaml`).** E3M kept the reverse direction - how much of each token's attention lands on the
   input's object - only per region (masses), so where the input object's information goes cannot be seen token by
   token, and it cannot be followed beyond one block. A logging-only rerun saves, for every token of both videos, in
   the conditional pass, at E3M's map steps (0, 5, ..., 45, 49) and every block:
   - **key maps (one hop)** (`hooks.attention_groups.key_maps`): the head-averaged attention on the input's object, in
     all input frames together and in each input frame;
   - **hop maps (several hops)** (`hop_maps`): a marker on the input's object carried through the 30 blocks in order -
     how much reached each token in exactly k hops (k = 1-30; one hop is one block's attention, what a token received
     stays with it between hops; averaged over every choice of the k blocks), and the two-hop amount split by the
     region the first hop landed in (generated object in visible / hidden frames, the rest of the generated video,
     the input object, the rest of the input). Weighted by C(n, k) / 2^n these sum to the attention rollout with
     residual weight 0.5 that the region-level flow analysis used.
   Cases: E3M's two (kept 4AEMa, lost vwTFMeeFads) and both E3S candidates (Ll9U, YMZwrwxbEsA), whatever amendment
   5's screen decides, so the four can be compared. Same seed, prompts, cameras and media as their E3M / E3S clips.
   - **Checks before any analysis:** each video is byte-identical to its E3M / E3S clip (the E3K baseline showed
     generation is deterministic with and without hooks); a clip that differs is reported and not analysed. For kept
     and lost, the key maps averaged over E3M's sampled tokens of each region reproduce E3M's region masses.
   - **Descriptive, no decision rule.** Reported per case, block and step: where the input object's information lands
     after one hop and after k hops (the share in the generated video, its object regions and the hidden frames'
     object), and which first-hop region carries the two-hop amount. Nothing here changes amendment 3's rule or its
     result. A search for individual paths, and cutting them, would be a separate pre-registered experiment.
   - Disclosure: the region-level versions of these views (masses, rollout, the two-step route; kept and lost) had
     been looked at (notes, findings 8, 21, 23). Nothing from the E3S candidates' attention has been looked at; none
     was saved. Revised 4 Nov, before the first clip, to add the hop maps.

7. **16 Nov 2026, before any E3S2 clip: screening a true "lost" clip (E3S2, `configs/e3s2_screen.yaml`).**
   *Why.* The E3M lost case is a camera failure at x1.0, mostly a translation-scale effect (`prereg/E0C.md`, amendment
   2026-11-15; `docs/e3m_notes.md`, Corrections log 16 Nov). Amendment 5's two candidates were camera failures too
   (findings 28-29), and Hans's in-range static candidates did not reproduce as memory losses (hans_e1 steps 4-5b). A
   memory question needs a clip where the camera follows the request and the object still goes.
   *Candidate.* Among Guangzhao's 1,903 scored archive cases (`notebooks/hans_e1/archive_camera_paths.csv` on
   `hans-model-experiments`), the clean in-range failures - ReCamMaster invisible permanence 0 and visible >= 0.95,
   GEN3C invisible >= 0.9, requested-camera path <= 6 over the 21 latent poses (ReCamMaster's presets move 0-2.1 m) -
   are 3 static and 18 dynamic. `Comedy_8lCTOnkF5jQ_0000003_obj_0000` is the only one among our prepared Dev cases:
   dynamic (flamingos on a beach), path 2.29, mostly sideways, a Dev negative, caption reviewed by Hans (raw = final;
   `prompt_source` caption_final, 135 words, sha256 a08b26d02606).
   *Run.* Plain generation (no hooks), seeds 0, 1, 2, 50 steps, CFG 5, camera translation x1.0, poses relative to the
   input camera's first pose (as E3M); VM `vmem-e3m`. Full clips, because whether the object is still there in the
   hidden frames cannot be read from an early preview (16 Nov: the lost case's step-10 / step-25 previews show the
   tower in 5 / 3 of 6 hidden frames, the finished clip in 2). About 1.8 h, $1.5; cap $2.
   *Per seed* (amendment 5's rule, made explicit). (a) **Camera follows**: the tracked object (SAM2.1 small, prompted
   with the input mask at frame 0) overlaps the requested footprint with IoU >= 0.3 on average over latent frames 1-7
   (the input shows the object in video frames 0-29, official labels), and the generated final yaw is closer to the
   requested camera than to the input camera (`scripts/camera_follow_check.py` on `main`, read only where its own error
   is small next to the target-input gap; otherwise by eye). (b) **Object lost**: over the hidden latent frames 16-20
   the tracked area is at most 50% of its mean over latent frames 1-7, or the object is visibly a different one
   (including a swap to another flamingo), shown with the frames. **Calls**: lost = (a) and (b); kept = (a) and not
   (b); camera failure = not (a). The eye check overrules the automatic one; eye calls are not blind and say so.
   *Decision.* At least 2 of 3 seeds lost: Comedy becomes the case for the memory question - logged as in E3R and used
   for E3G and a full-clip E3D, each under its own pre-registration or amendment. At least 2 kept: the archive failure
   does not reproduce with our caption and seeds; report it; the next candidate is VmhpQ (its media must first be
   prepared from the raw archive). At least 2 camera failures: a camera-failure case; report it. Any other split:
   report as mixed; a single lost seed is used only with that seed named.
   *Caveat.* Several similar flamingos walk along the shore: the tracker or the model may swap birds. A tracked region
   that is a different flamingo is an identity change, judged by eye with the frames.
   *Not verified.* `TODO: verify` that the VM's data root holds this case's media; the launcher skips this run (and
   not E3D) if its dry run fails.
