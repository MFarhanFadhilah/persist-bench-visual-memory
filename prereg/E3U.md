# E3U — muting the object direction in the residual stream

DRAFT, 19 Nov 2026. Commit before the first clip; the items under *Open before the first clip* must be settled
first, and any change after the first clip goes in *Amendments*.

- **Owner:** Shifeng (Jiwon, who owns ablation and evaluation, informed 19 Nov)
- **Config:** stage 1 `configs/e3u_direction.yaml`, stage 2 `configs/e3u_windows.yaml`; mode `steer_direction`
  in `vmem/models/steering.py` (tests: `tests/test_steering.py`, and the real-block test in `tests/test_hooks.py`).
- **Why:** `vmem.analysis.object_direction` (`docs/object_direction/`) found that the kept case's hidden frames
  still carry the input object's direction, `u = mean(input object) - mean(input background)`, through blocks
  8-23 (strength 0.22-0.48 at step 10, peak 0.48 at block 17), well above a random direction (within ±0.09).
  Carrying is not using. E3U removes `u` from the hidden frames and asks whether the object goes with it. The
  near-ring direction peaks with the object (0.41 at block 17), so part of `u` may be generic
  object-versus-background structure; the near-ring control is there for that.
- **Case:** kept `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (hidden latent frames 16-20) only.
- **Run:** ReCamMaster @ `fcf98bc`, 50 steps, CFG 5, seed 0, target poses relative to the input camera (H1), the
  same prompt as E3M: `data/cases/dev.csv`'s prompt, checked identical to the one in E3M's kept-clip `meta.json`
  (and to `caption_raw` and `caption_final`), so no `cases.table` override. One NVIDIA L4 on the GCP VM
  `vmem-e3m` (project `persistbench-inference-time`, `us-central1-a`), which stops itself. No attention logging.
  Outputs to `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3U/`.
- **Name:** first drafted as "E3D"; renamed E3U (after `u`) because E3D is the Stable Flow dropout experiment on
  `model/e3m-attention-maps`, whose clips are already in the bucket under `outputs/E3D/`.

## The intervention

At the output of each chosen block, at every step and in both CFG passes, for every generated-video token `x`
of the hidden latent frames:

    d  = u / |u|,  recomputed at this call from the input video's own tokens
    s  = (x - mean(input background)) . d
    x <- x - s d                 (gain 0: the token looks like background along d)

Only the component along `d`, measured from the background, changes; everything orthogonal to `d`, the input
tokens and the visible frames are untouched.
**Input view only (AGENTS.md rule 12):** the edited tokens come from the input-view `hidden_frames`; `u`, the
near ring and the background come from input tokens and the input mask. No reference-view information is used.

## Stage 1 — blocks 12-23 together (`configs/e3u_direction.yaml`)

| condition | what |
|---|---|
| `baseline` | no steering |
| `mute_b12_23` | `object` direction, gain 0 — the primary test |
| `mute_random_b12_23` | control: a fixed random unit direction per block (seed 0), gain 0 |
| `mute_near_b12_23` | control: near ring (mask grown by 2 tokens, minus the mask) minus background, gain 0 |

- **Hypothesis:** muting `u` in blocks 12-23 removes or visibly degrades the object in the hidden frames while
  the visible frames stay as they were; the same mute along the random and near-ring directions does not.
- **Primary outcome:** object presence in the hidden latent frames, as in E3K: the area of the object tracked
  through the output by SAM2 (SAM2.1 hiera small, prompted with the input mask at frame 0; one video frame per
  latent frame; `scripts/e3m/track_output_object.py kept --clip <clip folder> --name <condition>`), summed over
  the hidden frames, as a fraction of this run's baseline.
- **Decision rule:** `mute_b12_23` *removes the object* if its hidden-frame tracked area is at most 50% of the
  baseline's, its visible-frame area (latent frames 0-13) is within 25% of the baseline's, and both
  `mute_random_b12_23` and `mute_near_b12_23` keep at least 80% of the baseline's hidden-frame area. If the
  near-ring control also falls below 50%, the result is reported as "object-versus-background structure is
  needed", not as "the object direction is needed". Every condition's frames are inspected; a tracked blob that
  is visibly not the object counts as removed, and that judgement is reported with the frames.
- **Manipulation check:** every steered call is logged in `logs.npz` (`steer_log`: step, block, branch, mean `s`
  of the hidden tokens before and after, the input object's mean `s`, `|u|`). It shows that the edit happened
  and how much `s` each block puts back after the previous block's mute (`s_before` of the next block). This
  replaces the four attention-logged clips of the 11 Nov plan.
- **Secondary:** PSNR/SSIM against the baseline over the hidden frames, inside the baseline's tracked object
  and over the whole frame (`vmem.analysis.run_diff`); the same for the visible frames, which should barely
  move; PersistBench scores once the metric stack is set up (tier recorded with any number).

## Stage 2 — which window (`configs/e3u_windows.yaml`)

Run only if stage 1's `mute_b12_23` removes the object by the decision rule. Same case; baseline is stage 1's.
Conditions: `mute_b12_15`, `mute_b16_19`, `mute_b20_23`, each with its `mute_random_*` control on the same
blocks.

- **Decision rule:** a window is *sufficient* if its mute meets the stage-1 rule (hidden area at most 50%,
  visible within 25%) and its random control keeps at least 80%. Reading:
  - exactly one window sufficient: the memory the direction carries is concentrated there;
  - none sufficient: the direction is needed but spread over the blocks, possibly with redundancy (a later block
    reads it back from the input); the leave-one-window-out variant (mute 12-23 except one window) is the
    follow-up that tells these apart, and is deferred;
  - a random control below 80%: that window is sensitive to any rank-1 edit, and its result is not attributed
    to the object direction.

## Common

- **Test:** descriptive. One case, one seed.
- **Budget:** stage 1, 4 clips, about 2.3 h, about $1.90; stage 2, 6 clips, 3.4 h, about $2.90 (`--dry-run`,
  E3M's L4 timing; the steering overhead is not measured yet).
- **Stop conditions:** if the baseline differs visibly from E3M's kept clip, report it and compare conditions
  only within this run. If `steer_log` shows `|u| = 0` or no steered calls for a condition, stop: the token sets
  are wrong.

## Deferred (not run; to be pre-registered here before any clip)

- **Excite:** gain 2 on `object`, with the amplification clamped to the 1st-99th percentile of the input tokens'
  `s` (a gain compounds across blocks), plus an unclamped diagnostic. Implemented and tested (`clamp`).
- **Former lost case** `Film_Animation_vwTFMeeFads_0000017_obj_0003` (a camera-following failure per E3F), with
  `add` (inject one input-object contrast into the hidden frames), or an E3S true memory failure instead.
- **Leave-one-window-out** for stage 2.

## Open before the first clip

- Access: [redacted: email address (T53)] can read the bucket and see `vmem-e3m`, but cannot start, stop or SSH into it, or
  write to the bucket (tested 19 Nov). The run needs either those rights (`compute.instances.start/stop`, SSH
  via OS Login or instance metadata, and `storage.objects.create` on the bucket) or the project's owner to run it.

## Amendments

1. **19 Nov, before the first clip: access and launcher.** Jiwon granted [redacted: email address (T53)] start/stop,
   SSH and bucket write (the item under *Open before the first clip* is settled). The working setup (repo,
   ReCamMaster, weights, Python packages) is in `/home/jiwon` and is not readable by other users, so, as
   Jiwon asked, the run was made as that user from its own worktree `~/vmem-e3u` (detached at `b2979e3`;
   Jiwon's `~/vmem` checkout untouched), launched by `~/launch_e3u.sh`, adapted from `~/launch_e3p.sh`
   (dry run, run, copy `~/persist` to the bucket, power off; idle watchdog 15 min). Paths were passed as
   `--set` (they are not part of the config hash). Config, case, prompt and seed are unchanged. The VM
   started only after about 2.5 h of `ZONE_RESOURCE_POOL_EXHAUSTED` retries in `us-central1-a`.
2. **19 Nov, after stage 1 ran: result.** Session `20261119-192800_vmem-e3m`, 4/4 clips done (about 34 min
   each), config hash `110a937561e6`, repo `b2979e3`, ReCamMaster `fcf98bc`, scorer tier none. Clips:
   `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3U/<condition>/People_Blogs_4AEMa_Zt4_4_0000007_obj_0000_s0/`.
   - **Manipulation check: passed.** Every steered condition has 1,200 calls (50 steps x 12 blocks x 2
     branches) on 7,800 tokens (latent frames 16-20, whole frames); `|u|` 4.1-7.0 (object), 2.8-5.8 (near),
     1 (random); `s` after the edit is 0 in every call.
   - **Frames (inspected, every condition).** `mute_b12_23`: every hidden frame is a flat blue field; no
     scene and no object. `mute_near_b12_23`: every hidden frame is a flat orange, grainy field.
     `mute_random_b12_23`: like the baseline, the object is there. The breakdown is not confined to the
     edited frames: in `mute_b12_23` latent frame 15 is already half-washed, and in `mute_near_b12_23`
     latent frame 15 is mostly orange.
   - **PSNR against the baseline** (one video frame per latent frame, whole frame; secondary):

     | latent frame | 0 | 4 | 8 | 12 | 13 | 15 | 16-20 (hidden) |
     |---|---|---|---|---|---|---|---|
     | `mute_b12_23` | 35.0 | 20.2 | 19.4 | 17.0 | 16.9 | 14.9 | 11.5-12.0 |
     | `mute_random_b12_23` | 35.9 | 31.2 | 24.5 | 28.4 | 29.0 | 29.2 | 27.9-28.7 |
     | `mute_near_b12_23` | 35.3 | 24.8 | 18.0 | 15.8 | 15.6 | 9.8 | 7.2-7.6 |

   - **Write-back.** `s_before` at each muted block, as a share of the input object's contrast (`s_object`),
     averaged over steps and branches, object direction: block 12 (the stream before any edit) -0.85, 13-16
     within ±0.14, 17 +0.43, 18 -0.48, 21 +1.06, 22 -0.80, 23 +0.56. Random direction: within ±0.5 of a
     unit direction at every block. Before the edit the hidden frames sit, on average over all their tokens,
     below the background along `d`, so the mute moves whole frames, not just object tokens; blocks 17-23
     write the direction back in large, alternating amounts.
   - **Primary outcome: not computed.** SAM2 was not run: it is not installed where the clips were analysed,
     and the input mask is on the VM. In both the object and the near-ring mute no hidden frame shows a scene
     to track, so by the rule's own clause (a blob that is visibly not the object counts as removed) both
     have no object in the hidden frames; the random control visibly keeps it.
   - **Decision.** `mute_b12_23` does **not** meet the rule: `mute_near_b12_23` also falls below 50%, so by
     the registered wording the result is "object-versus-background structure is needed", not "the object
     direction is needed". The frames support a weaker reading still: muting either direction over whole
     hidden frames destroys the whole scene, not the object, so this run cannot say whether the object's
     memory is in `u`. The random control rules out "any rank-1 edit in these blocks breaks the frames".
     **Stage 2 is not run** (its condition is not met).
   - **Not yet checked:** the stop condition "baseline differs visibly from E3M's kept clip" (the baseline
     looks like the kept case, but has not been compared with E3M's clip numerically), and the visible-frame
     tracked area.

## Follow-up (proposed 29 Nov, not registered; needs its own pre-registration before any clip)

Stage 1 changed whole frames because `d` carries a large frame-wide component in the hidden frames (the
mean `s` of all hidden tokens is of the order of the object's own contrast), while the object is small (the
building is about 5% of the input's first frame, roughly 80 of 1,560 tokens). The next run should make the
edit specific before asking the question again, using input-view information only (rule 12; where the object
sits in the generated view comes from the reference view and cannot be used):

- **No GPU first:** from E3M's logged group states, measure `s` of the hidden frames' non-object groups
  along `u` by block and step. If it is close to the object groups', `u` is mostly a frame-wide direction in
  the hidden frames, and a token-restricted edit is the right next step.
- **Selective mute:** edit only hidden-frame tokens whose `s` is above the input background's 95th
  percentile of `s` (an input-defined threshold, no location), blocks 12-23, gain 0; with the same rule for
  the random and near-ring controls.
- **Common-mode removed:** mute along `d` made orthogonal to the hidden frames' own mean offset
  `mean(edit) - mean(background)`, so a frame-wide shift is left alone.
- **Dose:** gain 0.5, or one 4-block window, to find an edit that leaves the visible frames within the
  stage-1 limit before testing the object.

The outcome stays the SAM2 tracked area, with the visible-frame limit checked first.
