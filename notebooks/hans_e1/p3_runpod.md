# hans_e1 Time-to-Move Phase 3 on RunPod

The registered confirmation (PREREG.md, "Time-to-Move Phase 3", and its Amendments):
- 24 static cases × 2 arms (`x1.0`, `ttm_3_7`) × seeds {0, 1} = 96 finished 50-step clips;
- scored with PersistBench's own metrics, judge `qwen3vl-8b-local` (**tier A**: never compared with tier B or
  the paper);
- read with `p3_read.py`.

Everything runs through `notebooks/hans_e1/p3_runpod.sh <step>`. Each step is a bash function, so any one of them
can be rerun on its own. Assumptions not yet checked on a pod are marked `TODO: verify` in the script.

## Files

| file | what |
|---|---|
| `p3_runpod.sh` | the steps below |
| `runpod_common.sh` | the machinery shared with the smoke test, sourced by both scripts: env setup, weight downloads, `to_volume`, tolerant untar, vLLM, watchdog config. It is the smoke test's own code, moved, not rewritten. |
| `p3_prepare.py` | the case table, the Time-to-Move registry and the rule (b) gate (tested: `test_p3_prepare.py`) |
| `p3_x1.yaml`, `p3_t37.yaml` | the two arms: experiment `hans_e1_ttm_p3`, seeds [0, 1], no early stop, tweak 3 / strong 7, A100 compute block |
| `p3_read.py` | the registered read-out (tested: `test_p3_read.py`) |
| `p3_selection.csv`, `p3_replacements.csv`, `p3_captions.csv` | the committed cases, replacements and spare prompts |

## Pod and volume

The same pod type as the smoke test (`smoke_runpod.md`): A100 80GB, Secure Cloud, network volume at `/workspace`.

- Code, envs and scratch go on the container disk (`/root`).
- Weights stay in `/workspace/models`, already there from the smoke test. Reruns skip them.
- Everything Phase 3 keeps lives under **`/workspace/p3`**:

| path | what |
|---|---|
| `data/static/<uid>/` | prepared media, from the bundle |
| `data/ttm/<uid>/` | guides |
| `pb_p3_dataset_v2/` | scoring dataset, from the rule (b) bundle (the first bundle's `pb_p3_dataset/` is no longer used) |
| `p3_cases.csv`, `ttm_registry_p3.json` | the case table and the guide registry |
| `p3_guides_gate.txt` | the rule (b) gate's output |
| `outputs/hans_e1_ttm_p3/<arm>/<uid>_s<seed>/` | the clips |
| `logs/manifest/` | the run manifest |
| `checks/` | tower.py's checks |
| `metrics/<run>/` | the four scoring runs |
| `p3_verdict.txt` | the verdict |

Pod environment variables, never written to a file:
- `GITHUB_TOKEN`: read access to the repo.
- `VMEM_PERSON`: your name, for the manifest.
- `RUNPOD_POD_ID`: set by RunPod; the watchdog builds `runpodctl stop pod $RUNPOD_POD_ID` from it.

The container disk does not survive a stop. So Session B starts with `setup` again: it reinstalls the envs, and the
weights on the volume are skipped. The case table and the registry are on the volume, so Session B does not need
Session A's container disk.

## Bundle

`~/hans_p3.tar` is built on the Mac with `COPYFILE_DISABLE=1`: 2.8 GB. Send it with
`runpodctl send ~/hans_p3.tar`, then run `runpodctl receive <code>` in `/root`. It unpacks to `/workspace/p3`:

| path in the tar | what | source |
|---|---|---|
| `pb_p3_dataset/` (2.1 GB) | scoring dataset for the 24 cases: `data.db` (24 rows), `sources.csv`, `static/<uid>/` | `vmem.data.scoring_dataset.build_cases` + `write_index` into a new folder |
| `data/static/<uid>/` (677 MB) | prepared media for the 24 cases | dev from `~/pb_prepared`, spares from `~/pb_prepared_spare` (`prepare_spare.py`) |

How the scoring dataset was built:
- `check()` found the 24 cases with 0 problems. The release `data.db` was unchanged (same checksum before and after).
- 6 cases are original PNGs from Guangzhao's second archive; 18 were converted from the first archive's mp4s.
  `sources.csv` says which. The converted cases' reference frames are lightly compressed: this can shift appearance
  scores slightly, but not permanence.
- The 6 copied cases bring their own `visibility_dict.npy`. Each is identical to our label folders.

## Rule (b) round (24 Nov 2026)

Session A's gate named two cases, both with a depth-scale fit at the edge (20.0):
- `Howto_Style_VcPdoDAJeiQ_0000027_obj_0001` (lost #10) → lost #16 `People_Blogs_hDjo5ReFUFs_0000019_obj_0013`;
- `People_Blogs_VuYAd-Y0XGM_0000002_obj_0003` (lost #15) → lost #17 `Travel_Events_o4XJwS1FEjY_0000044_obj_0000`.

They are recorded in `p3_replacements.csv`. Lost #18, `People_Blogs_qdKXHb3qx6Y_0000019_obj_0005`, is prepared as a
standby: its caption is in `p3_captions_standby.csv`, and it is not one of the 24.

`~/hans_p3_v2.tar` (2.3 GB) holds `pb_p3_dataset_v2/` (all 24 cases, `check()` 0 problems; the release `data.db`
was unchanged) and `data/static/` for #16, #17 and #18 only. The other 22 cases' media are already on the volume.
To continue Session A:

```bash
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh setup                       # pulls the new case list
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh unpack /root/hans_p3_v2.tar # checks all 24 are complete
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh table                       # rebuild: the old table lists the replaced cases
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh guides                      # builds only #16 and #17, then the gate
```

`guides` skips a case whose guide is finished, meaning all four of `warp.json`, `warp.mp4`, `warp_mask.npz` and
`warp_object.npz` are present. `guides` and `generate` refuse a table on the volume that is not the current 24
cases. The replaced cases' guides stay in `data/ttm/` and are not used.

## Order

```bash
# Session A (~1.5 h): environment, bundle, table, guides, rule (b) gate
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh setup            # as the smoke test, plus Depth Pro and SAM2 small
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh unpack /root/hans_p3.tar     # first bundle; then hans_p3_v2.tar
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh table
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh guides           # exits non-zero if rule (b) names a case
#   -> stop the pod

# Session B (~1 day): one command in tmux
tmux new -s p3
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh setup
bash /root/vmem/notebooks/hans_e1/p3_runpod.sh all              # generate -> checks -> score -> read, then the pod stops
```

`setup` needs the repo first: `git clone -b hans-model-experiments https://github.com/<repo>.git /root/vmem` on a
new pod. `setup` pulls on every rerun after that.

## What each step checks

- **setup**
  - Runs the smoke test's `setup_base`: repo, `scripts/pod_setup.sh`, the eval env, the vLLM env, and the weights
    (Wan2.1, ReCamMaster, Qwen3-VL-8B, SAM2.1 large; DINOv3 by hand).
  - Clones Depth Pro at `9e65e4d`, the commit Phase 0 and the depth check used, and installs it into the eval env
    with `timm pillow_heif imageio imageio-ffmpeg scipy` (ttm_phase0.ipynb cells 4-5).
  - Downloads Depth Pro's weights to `/workspace/models/depth_pro/depth_pro.pt`. The address is read from Depth
    Pro's own `get_pretrained_models.sh`.
  - Downloads SAM2.1 hiera **small**, tower.py's tracker as in Phase 2, to `/workspace/models/sam2/`. The address
    comes from the pinned SAM2's `download_ckpts.sh`.
  - `warp_guide.py` and `tower.py` run in the eval env, which has vmem, torch and SAM2 (TODO: verify their imports
    there).
- **unpack**
  - Extracts the tar onto the volume. It ignores exactly the volume's chmod/chown/utime refusals and the macOS
    xattr-header warnings.
  - Then requires, for each of the 24 cases from `p3_read.cases()`: `source.mp4`, `case.json` and the dataset's
    `.complete`, plus `pb_p3_dataset/data.db`.
  - I checked the tar's file list on the Mac: nothing it requires is missing.
- **table**
  - Builds the 24-case table with `p3_prepare.py`:
    - dev rows: `dev.csv`'s own rows with prompts from `data/cases/captions.csv`, through
      `scripts/case_table_with_captions.py` (as ttm_p2.ipynb cell 6);
    - spare rows: `build_e2c_table.build` on the prepared media and `p3_captions.csv`, with `hidden_frames` from
      each `case.json`.
  - Refuses anything but 24 rows with 24 different, non-empty prompts.
  - Checked on the Mac: 24 rows, 24 prompts, the 5 dev prompts from `caption_final`. Both configs dry-run 48 clips
    each against that table.
- **guides**
  - For each case, runs `warp_guide.py build` (Depth Pro on input frames, input cameras; Phase 0's code) on the
    container disk, then copies the guide to `data/ttm/<uid>/`. Existing guides are skipped.
  - Then the **rule (b) gate**: it lists `depth_scale`, `scale_sharpness` and `scale_at_edge` per case, and exits
    non-zero naming every case at the edge of its range or without a guide.
  - Such a case is replaced by the next alternate of its stratum, before any clip:
    1. record it in `p3_replacements.csv`;
    2. prepare the alternate and draft its caption;
    3. rebuild the scoring dataset and the bundle.
  - Session A ends here.
- **generate**
  - Reruns the gate: no clip without a passing gate.
  - Builds the registry the way ttm_p2.ipynb cell 6 does (sha256 of the stripped prompt → guide). It refuses a
    case without a guide, since that clip would run silently as plain ReCamMaster.
  - Dry-runs both configs, then runs `p3_x1.yaml` and `p3_t37.yaml` with `--yes`.
  - `run.py` skips finished clips, so a rerun resumes.
  - Ends by requiring all 96 `video.mp4` files.
- **checks**
  - Runs `tower.py` on all 96 clips with SAM2.1 small and each case's hidden frames from the table, writing
    `p3_<arm>_<uid>_s<seed>.json` (the names `p3_read.py` reads).
  - Each check is copied to `checks/` and skipped on a rerun.
  - The reference mask is used only to evaluate, never to generate (AGENTS.md rule 12).
- **score**
  - Copies the 96 clip folders to `/root/p3_score/outputs/...`. The aggregate stage's `save_results`
    ([pipeline.py:208](../../vmem/metrics/pipeline.py#L208)) chmods and fails on the volume, so scoring runs on the
    container disk, as in the smoke test.
  - Registers the dataset, starts vLLM, then runs `vmem.metrics.pipeline` for the four runs (x1.0 / ttm_3_7 × s0 /
    s1), each with a dry run first.
  - Copies each `metrics/<run>/` to `/workspace/p3/metrics/` and checks that `results.json` arrived. Finished runs
    are skipped.
- **read**
  - Runs `p3_read.py --metrics /workspace/p3/metrics --checks /workspace/p3/checks`, writing
    `/workspace/p3/p3_verdict.txt`: the registered verdict, then the secondary tables.
  - It refuses a run whose scorer tier is not A, and it names missing clips.
- **all**
  - Starts the watchdog in the background (`--idle-minutes 20`, log `/root/stage/watchdog.log`), then runs
    generate → checks → score → read.
  - If any step fails, the chain stops. The GPU goes idle and the watchdog stops the pod 20 minutes later.
  - The watchdog refuses to stop while a scored run exists only on the container disk.
  - It holds no busy marker, on purpose: a hang leaves the GPU idle and also stops the pod. Every CPU-only stretch
    (a ~5 min model load, the copies, vLLM start-up, at most 15 min) must stay under 20 min (TODO: verify vLLM's
    start-up time on the pod).
  - `touch /root/stage/watchdog.pause` keeps an idle pod alive while you read the results.
- **Watchdog pause:** setup, unpack, table and guides touch that pause file while they run and remove it on exit,
  so a running watchdog never stops the pod during Session A.

## Expected cost

About 24-27 h of A100 time, roughly $48-54 at the $2.00/h the configs budget (TODO: verify the Secure Cloud price).
That is above the registration's $40-48: there, checks and scoring were not costed per clip.

| part | time | basis |
|---|---|---|
| setup | ~0.5 h per session, twice | the smoke test |
| guides | ~0.5-0.8 h | 24 cases at ~1-2 min each (Phase 0, on an L4) |
| generation | ~18.9 h | 48 clips × 11.2 min (x1.0) + 48 × 12.1 min (ttm_3_7), plus two ~5 min model loads (the smoke test's manifest minutes) |
| checks | ~1-2 h | 96 tower.py runs; time per clip on the A100 unknown (TODO: verify) |
| scoring | ~2-4 h | 4 runs of 24 clips; the smoke test measured ~7 min per 2-clip run including model loads (TODO: verify how it scales) |

The volume holds about 0.4 GB of clips, the 2.8 GB bundle and the checks, on top of the ~45 GB of weights.

## Tier

Every number this produces is **tier A** (an 8B substitute judge). It must never be compared with tier B or with
the paper's numbers (`docs/evaluation.md`, "Scorer tiers").
