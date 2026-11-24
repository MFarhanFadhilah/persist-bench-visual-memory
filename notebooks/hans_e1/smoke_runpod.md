# hans_e1 scorer smoke test on RunPod (Time-to-Move)

Exploratory plumbing check, not an experiment: nothing here is a result, and nothing needs a PREREG
section. It answers four questions before Phase 3 is priced:

1. How long does one finished 50-step clip take on an A100, plain and with Time-to-Move (3, 7)?
2. Does the runner skip a clip that is already done?
3. Does PersistBench's own scoring run end to end on our clips with the tier A judge (Qwen3-VL-8B on
   vLLM), and how long does it take per clip?
4. Does the idle watchdog really stop the pod?

Everything runs through `notebooks/hans_e1/smoke_runpod.sh <step>`. Each step is a bash function, so
any one of them can be rerun on its own. Assumptions not yet checked on a pod are marked
`TODO: verify` in the script.

Since Phase 3, the machinery this test shares with `p3_runpod.sh` lives in `runpod_common.sh`, which
both scripts source: env setup, weight downloads, `to_volume`, the tolerant untar, vLLM and the
watchdog config. The code was moved unchanged, and the steps below behave as they did on 23 Nov.

## Pod

- A100 80GB, Secure Cloud, network volume mounted at `/workspace`.
- Code, Python envs and scratch go on the container disk (`/root`). Weights, the bundle and results
  go on the volume. This is the rule `scripts/pod_setup.sh` follows, because the volume cannot
  chmod.
- The volume rejects every chmod, even `cp --no-preserve=mode,ownership`. `cp` then exits 1 and
  GNU tar reports "Cannot change mode", although the data is written. So the script's copies onto
  the volume work like this:
  - `to_volume`, and `unpack`'s extract, ignore exactly those permission errors and fail on any
    other error;
  - `to_volume` then checks that the copy has the same files with the same byte sizes before it
    removes the source;
  - for `unpack`, the list of required files is the real test.
- Pod environment variables, never written to a file:
  - `GITHUB_TOKEN`: read access to the repo. The script hands it to git per command, through a
    credential helper, so nothing is stored. It does not use `scripts/bootstrap.sh`, because that
    script writes the token to `/root/.git-credentials`.
  - `VMEM_PERSON`: your name, which goes into the manifest.
- `VMEM_STOP_COMMAND` no longer needs setting in the RunPod UI. The watchdog step builds
  `runpodctl stop pod $RUNPOD_POD_ID` in the pod from `RUNPOD_POD_ID`, which RunPod sets, unless
  one is already set.

## What the bundle holds

`~/hans_smoke.tar` is built on the Mac. Send it with `runpodctl send ~/hans_smoke.tar`, then run
`runpodctl receive <code>` in `/root` on the pod. It unpacks to `/workspace/smoke`:

| path in the tar | what | source |
|---|---|---|
| `pb_smoke_dataset/` | 2-case scoring dataset: 6qYUT (Dev) and el2VkHe (spare); `check()` reported 0 problems | `vmem.data.scoring_dataset.build_cases` + `write_index` |
| `data/static/<el2VkHe>/` | the prepared case, for generation | `~/pb_prepared_spare` (the same as the E2C upload) |
| `data/ttm/<el2VkHe>/` | Phase 0 guide (`warp.mp4`, `warp_mask.npz`, `warp.json`) | Drive `vmem_e3m/data/ttm/<uid>/` |
| `outputs/hans_e1_ttm_p2/{x1.0_full,ttm_3_7_full}/<uid>_s0/` | the 4 finished Phase 2 clips with `meta.json` | Drive `vmem_e3m/outputs/hans_e1_ttm_p2/` |

The Drive parts are now in the tar. The tar is 213 MB and holds all 11 required files: the guide's
`warp.mp4`, `warp_mask.npz` and `warp.json`, plus `video.mp4` and `meta.json` for x1.0_full and
ttm_3_7_full on el2VkHe and 6qYUT.

- The clips' records say `condition` x1.0_full and ttm_3_7_full, 50 steps, no early stop, about
  33 min each on the L4.
- The step-10 `ttm_3_7` previews are not in the tar.
- The guide folder also holds `sheet.png` and `warp_object.npz`, and each clip folder holds
  `logs.npz`. They were kept as downloaded.
- The two appends left the folder entries `outputs/` and `outputs/hans_e1_ttm_p2/` in the tar
  twice. No file is duplicated.

To rebuild the tar, unzip the Drive folders into this layout and append them from that folder:

```bash
cd <staging folder>   # holds data/ttm/<uid>/ and outputs/hans_e1_ttm_p2/...
COPYFILE_DISABLE=1 tar -rf ~/hans_smoke.tar data/ttm outputs
```

`unpack` refuses to finish if any of these files is missing.

## Order

```bash
cd /root && git clone ... || true          # setup clones the repo itself; the script is in it
bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh setup      # ~30-45 min: envs + ~45 GB of weights
#   then: wget -O /workspace/models/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth "<signed link>"
bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh unpack /root/hans_smoke.tar
bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh gen_timing # 2 clips + a rerun that must skip
bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh score      # only after gen_timing; vLLM + 2 scoring runs
bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh report     # writes /workspace/smoke/report.txt
bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh watchdog   # LAST: it stops the pod
```

The first run needs the script before the repo exists. Get it with
`git clone -b hans-model-experiments https://github.com/<repo>.git /root/vmem`, or paste it in.
After that, `setup` pulls on every rerun.

`report` runs before `watchdog`, the reverse of the brief's order: once the watchdog works, the pod
is stopped and nothing more can run.

## What each step checks

- **setup**
  - Generation env: the repo's `scripts/pod_setup.sh` (ReCamMaster at the pinned `fcf98bc`,
    packages, weights link).
  - Eval env: Python 3.11 (`/root/venv-eval`) with:
    - `extern/PersistBench[eval]`;
    - SAM2 from `extern/sam2` at `2b90b9f`, the commit PersistBench's `docs/checkpoints.md` pins;
    - the DINOv3 requirements;
    - vmem, because `vmem.metrics.pipeline` imports `persistbench`, so it runs in this env and is
      also `paths.eval_python`.
  - vLLM in its own env (`/root/venv-vllm`).
  - Weights in `/workspace/models`: Wan2.1, ReCamMaster `step20000.ckpt`, SAM2.1 Hiera Large and
    Qwen3-VL-8B-Instruct. DINOv3 is only checked for, since you fetch it yourself.
    - `pod_setup.sh` downloads no weights; it only links `/workspace/models` into ReCamMaster.
      Nothing else in the repo downloads from Hugging Face onto the volume.
    - So each download goes to `/root/hf_tmp` on the container disk first, because
      huggingface_hub locks files and the volume has no POSIX locks.
    - The finished folder is then moved onto the volume and marked `.complete`, so a rerun skips
      it.
    - The container disk needs room for the largest model, about 17 GB for Qwen3-VL-8B
      (TODO: verify).
  - Logs `du -sh` of each.
- **unpack**: extracts the tar and lists anything missing.
- **gen_timing**
  - Builds the Time-to-Move registry the way `ttm_p2.ipynb` cell 6 does. The key is the sha256 of
    el2VkHe's Phase 2 prompt from `e2c_cases.csv`. A clip whose prompt has no entry runs silently
    as plain ReCamMaster, which is why the key is computed, not assumed.
  - Runs `ttm_p2_full_x1.yaml` and `ttm_p2_full_t37.yaml` with `cases.uids=[el2VkHe]` and
    `experiment=hans_e1_smoke`, so Phase 2's outputs are never touched.
  - Reruns once and expects "Nothing to do.". `run.py` returns before loading the model when the
    manifest says done.
  - Compares the A100 clips with the bundled L4 Phase 2 clips using `scripts/compare_videos.py`.
- **score**
  - Requires the two smoke clips to exist.
  - Starts vLLM serving exactly `Qwen/Qwen3-VL-8B-Instruct`, with `--gpu-memory-utilization 0.35`
    and `--max-model-len 16384`, and waits for `/v1/models`.
  - Registers `/workspace/smoke/pb_smoke_dataset`.
  - Runs one `vmem.metrics.pipeline` per condition (x1.0_full and ttm_3_7_full, seed 0,
    `--judge qwen3vl-8b-local`), dry run first. These score the bundled Phase 2 clips: experiment
    `hans_e1_ttm_p2`, 2 cases each.
  - `metrics_root` is on the container disk. `data.db` is read from a pod-disk copy
    (`paths.cases_db`), as `docs/evaluation.md` advises.
  - Scoring writes to the container disk, not the volume. The aggregate stage's `save_results`
    copies results with `shutil.copytree` ([pipeline.py:208](../../vmem/metrics/pipeline.py#L208)),
    which chmods and would fail on the volume. So:
    - `paths.persist_root` is `/root/smoke_score` for scoring;
    - the 4 bundled Phase 2 clip folders, with their `meta.json`, are first copied there in the
      same `outputs/hans_e1_ttm_p2/...` layout, since the replay model reads clips from
      `persist_root`;
    - after each run, the script copies `/root/smoke_score/metrics/<run>/` to
      `/workspace/smoke/metrics/<run>/` with `to_volume` and checks that `results.json` arrived.
  - `report` and the watchdog read `/workspace/smoke/metrics`. The watchdog's config keeps
    `persist_root=/workspace/smoke`, so it counts a run as saved once its `results.json` is there.
- **report**
  - Per-clip generation minutes from the manifest, which excludes the model load.
  - Per-process and per-scoring-run wall times from `timings.csv`.
  - `load_run()` rows for both conditions with their `scorer_tier` (A expected).
- **watchdog**
  - Writes a small config on the container disk so the watchdog sees this test's
    `persist_root=/workspace/smoke`. It refuses to stop while a scored run exists only on the pod
    disk, and it takes no `--set`.
  - Then runs `python -m vmem.cloud.watchdog --idle-minutes 2 --interval 15`.
  - It needs `RUNPOD_POD_ID` and a `runpodctl` authorised to stop the pod (TODO: verify RunPod
    injects an API key into the pod). It builds `VMEM_STOP_COMMAND` from `RUNPOD_POD_ID` if that
    isn't set. `vmem.cloud.autostop` splits the command with `shlex` and runs it without a shell.

## Expected cost

About 3-5 h of A100 time, roughly $6-10 (TODO: verify the Secure Cloud price; the script budgets
$2.00/h):

- setup: ~0.5-0.75 h;
- 2 finished clips: at most 34 min each, the L4 figure, so less on an A100, plus a ~7 min model
  load per process;
- scoring: 2 runs of 2 clips, time unknown, which is what this test measures;
- the watchdog: a few minutes.

The weights on the volume (~45 GB) are billed as storage until deleted.

## Tier

Every number this produces is **tier A** (an 8B substitute judge). It must never be compared with
tier B or with the paper's numbers (`docs/evaluation.md`, "Scorer tiers").

## Result (23 Nov 2026)

One run on an A100 80GB PCIe. Exploratory plumbing check, tier A. The scores are not recorded here;
they stay on the volume under `/workspace/smoke/metrics/`.

| question | answer |
|---|---|
| 1. time per finished 50-step clip (manifest, excludes the model load) | x1.0_full 11.16 min; ttm_3_7_full 12.09 min |
| model load per process | 4.94 min |
| process wall time | 950 s (x1.0_full); 1032 s (ttm_3_7_full) |
| 2. rerun of a finished clip | skipped ("Nothing to do.") |
| A100 clip vs the bundled L4 Phase 2 clip, PSNR | x1.0_full 29.0 dB; ttm_3_7_full 35.5 dB |
| ttm_3_7_full vs x1.0_full on the A100, PSNR | 9.7 dB |
| 3. scoring, per 2-clip run, including model loads | 431 s (x1.0_full); 423 s (ttm_3_7_full); judge `qwen3vl-8b-local`, tier A |
| 4. idle watchdog | stopped the pod |

- The A100 clips are not bit-identical to the L4 ones, so a condition must be generated on one GPU
  type before its clips are compared.
- The Time-to-Move clip differs from the plain clip far more (9.7 dB) than either differs across GPUs.

Problems hit on the pod, each fixed in this script:

- uv's cache and Python installs defaulted onto the volume: the `UV_*` and `XDG_CACHE_HOME` exports
  keep them on the container disk.
- The volume refuses chmod and utime: `to_volume` ignores those errors and checks file sizes;
  `unpack` extracts with `-m` and ignores the chmod, utime and macOS xattr-header warnings.
- The container disk filled up with leftover downloads in `/root/hf_tmp` from the failed copies:
  the leftovers were removed, and `to_volume` now deletes each download once its copy onto the
  volume has been checked.
- `save_results` fails on the volume ([pipeline.py:208](../../vmem/metrics/pipeline.py#L208)):
  scoring runs on the container disk and the results are copied to the volume afterwards. To report
  to the `vmem/metrics` owner (see the `score` step above).
