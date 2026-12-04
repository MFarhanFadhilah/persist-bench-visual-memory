# hans_e1 Phase 6 on RunPod: runbook

The registered confirmation (PREREG.md, "Phase 6: depth-matched camera scale + masked-start guidance, confirmation on
PersistBench", with its Amendments; the one of 27 Nov 2026 moves it from the Colab L4 to one RunPod A100 80GB):

- 20 static cases x 2 arms (`ttm_masked_scale`, `x1.0`) x seed 0 = 40 finished 50-step clips;
- scored with PersistBench's own metrics, judge `qwen3vl-8b-local` served in bf16 as in Phase 3 (**tier A**: compare
  only these two arms, never with Phase 3, tier B or the paper);
- read with `p6_read.py`.

Everything runs through `notebooks/hans_e1/p6/p6_runpod.sh <step>`. It sources `../runpod_common.sh` (Phase 3's
machinery, unchanged). Each step can be rerun on its own, and finished work is skipped. Anything not yet checked
on a pod is marked `TODO: verify` in the script.

**Scores.** The scorer writes to log files, not the screen. The only step that prints numbers from it is `read`
(`p6_read.py`, the registered read-out). Nothing from the pod is committed.

## What you need

- On the Mac, both tars, built by `make_bundle.sh` after all 20 guides passed rule (b). The pod checks these sha256s:

  | file | size | sha256 |
  |---|---|---|
  | `~/hans_p6.tar` | 1.0 GB | `f6bde7017e0c2e39709b12aedf2ed3e7cb1492800f84a1024f9c6e3ced88e469` |
  | `~/hans_p6_dataset.tar` | 1.6 GB | `f0e956ebb74e6d554e7d191e4fd61b9364f6f24b32b352431f513094ab6e012e` |

- `runpodctl` on the Mac (as for Phase 3).
- Your GitHub token, with read access to the repo, ready to paste.
- The DINOv3 signed link, only if the volume does not have `/workspace/models/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`
  yet. The Phase 3 volume has it.

## 1. Start the pod (RunPod web UI)

- **GPU:** A100 80GB, **PCIe** (the smoke test's and Phase 3's type), 1 GPU, Secure Cloud.
  - All 40 clips must come from one GPU type. The script records the type of the pod that makes the first clip
    and refuses a pod of another type later (A100 SXM and PCIe name themselves differently).
  - If you take SXM for the first pod, keep SXM for any restart.
- **Template:** the same PyTorch template as the Phase 3 pod.
- **Container disk:** 120 GB.
- **Network volume:** at least 100 GB, mounted at `/workspace`.
  - Attach the Phase 3 volume if it is large enough: its ~45 GB of weights and the DINOv3 checkpoint are reused,
    and `setup` skips them.
  - Otherwise create a new one in a data centre that has A100s.
- **Environment variables:** none. RunPod sets `RUNPOD_POD_ID`. Do not put the token in the template.

## 2. Open a terminal and start tmux

In the pod's web terminal (or SSH):

```bash
command -v tmux || (apt-get update -qq && apt-get install -y -qq tmux)
tmux new -s p6
```

Everything below runs inside tmux, so a dropped connection stops nothing. To come back: `tmux attach -t p6`. To open
a second window: Ctrl-b c; switch windows with Ctrl-b n.

## 3. Token, name, repo

```bash
read -rs GITHUB_TOKEN && export GITHUB_TOKEN
export VMEM_PERSON=Hans
git -c credential.helper= -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' \
  clone -q -b hans-model-experiments https://github.com/MFarhanFadhilah/persist-bench-visual-memory.git /root/vmem
git -C /root/vmem log -1 --oneline
```

- `read -rs` shows nothing while you paste. Paste the token and press Enter.
- The token lives only in this shell's environment. git gets it per command from the credential helper, so it is
  never written to disk or echoed, and it does not appear in the clone's remote URL.

## 4. Setup (~20 min on the Phase 3 volume, ~45 min on a new one)

```bash
bash /root/vmem/notebooks/hans_e1/p6/p6_runpod.sh setup
```

- Refuses anything but an A100 with 80 GB.
- Runs Phase 3's `setup_base`:
  - pulls the repo and its submodules (PersistBench, SAM2, DINOv3);
  - runs `scripts/pod_setup.sh` (ReCamMaster at the repo's pin, its packages);
  - builds the eval env (PersistBench[eval], SAM2 at the pin, DINOv3's requirements, DINOv2 through torch.hub,
    vmem);
  - builds the vLLM env;
  - downloads the weights from Hugging Face onto the volume: Wan2.1-T2V-1.3B, ReCamMaster `step20000.ckpt`,
    Qwen3-VL-8B-Instruct, SAM2.1 large.
- Adds what tower.py and the mask sheets need to the eval env, and SAM2.1 small.
- DINOv3: if the checkpoint is not on the volume, setup asks for the signed link.
  - Paste it and press Enter; nothing is shown.
  - The link goes to `wget` on stdin, so it is not on any command line, and it is not saved.
- Ends with a `[cost]` line.

## 5. The two tars, Mac to pod

On the **Mac**, in a terminal:

```bash
runpodctl send ~/hans_p6.tar
```

It prints a one-time code. In the **pod**, in a second tmux window (Ctrl-b c):

```bash
cd /root && runpodctl receive <the code the Mac printed>
```

Then the same for the dataset:

```bash
runpodctl send ~/hans_p6_dataset.tar                       # on the Mac
cd /root && runpodctl receive <the code the Mac printed>   # on the pod
```

The Mac must stay awake until each transfer finishes (`caffeinate -i runpodctl send ...` keeps it awake).

## 6. Unpack and prepare (~5 min)

```bash
bash /root/vmem/notebooks/hans_e1/p6/p6_runpod.sh unpack
bash /root/vmem/notebooks/hans_e1/p6/p6_runpod.sh prepare
```

**unpack:**
- Checks both sha256s against the table above, so a truncated transfer is refused.
- Extracts both tars to `/workspace/p6`. It tolerates exactly the volume's chmod/utime refusals and the macOS header
  warnings, as Phase 3 did.
- Then requires, for each of the 20 cases in use (`p6_slots.csv`), everything `p6_colab.ipynb` required:
  - `source.mp4`, `case.json`, `reference_mask.npz`;
  - the guide's `warp.mp4`, `warp_mask.npz`, `warp.json`;
  - the scaled `target_c2w.npy`;
  - the scoring case's `.complete`, and `data.db`.

**prepare:**
- Rebuilds `p6_cases.csv` and `p6_cases_scaled.csv` from the volume's media (`p6_prepare.py table`, `scaled`,
  `check`) and requires `git status` to show **no change** to the committed tables.
- Builds the guide registry (`p6_prepare.py registry`, refused unless every guide passes rule (b)) and requires it
  to cover exactly the 20 cases.
- Dry-runs both arms over the 20 cases: 20 clips each, with the plan and cost.

## 7. Run everything (~10-11 h): one command

```bash
bash /root/vmem/notebooks/hans_e1/p6/p6_runpod.sh all
```

It starts the idle watchdog (it stops the pod after 30 minutes of an idle GPU), then:

1. **generate 1 2 3.** Per block, in this order, all in this pod session:
   - 9a: `ttm_masked_scale` on the block's first case alone;
   - 9b: tower.py on that clip. It prints `iou_visible`, `iou_hidden`, `present_hidden` and writes the mask sheet
     to `/workspace/p6/checks/sheets/`. This is a look, not a gate: generation goes on;
   - 9c: `ttm_masked_scale` on the rest of the block;
   - 9d: `x1.0` on the block;
   - then the pairing table (both arms' session ids per case) and a `[cost]` line.
2. **checks:** tower.py and a mask sheet for all 40 clips.
3. **score:** for each arm, PersistBench's pipeline: dataset register, the clips copied to the container disk,
   vLLM as in Phase 3, stage, evaluate, aggregate. The log goes to `/workspace/p6/run_logs/score_<arm>.log`, and
   the results are copied to `/workspace/p6/metrics/<run>/`.
4. **read:** `p6_read.py`, which prints the registered verdict:
   - the same-session sensitivity analysis;
   - the GPU types;
   - the secondary splits.
   It also saves `/workspace/p6/p6_verdict.txt`.
5. **pack:** one results tar, `/root/hans_p6_results.tar`, with a copy at `/workspace/p6/hans_p6_results.tar`.

The whole output is also in `/root/stage/p6_all.log`.

**Progress, any time**, from a second tmux window:

```bash
bash /root/vmem/notebooks/hans_e1/p6/p6_runpod.sh progress
```

It shows clips done per block and arm, checks and scored runs, the clip being made, and the time and $ so far.

## 8. Results to the Mac, then stop the pod

When `all` ends it prints `Phase 6 done` and these two commands. In the pod:

```bash
cd /root && runpodctl send hans_p6_results.tar
```

On the **Mac**:

```bash
mkdir -p ~/e3m_results/p6/pod && cd ~/e3m_results/p6/pod && runpodctl receive <the code the pod printed>
```

**Then stop the pod**, in the RunPod UI, or in the pod with `runpodctl stop pod $RUNPOD_POD_ID`.
- The watchdog stops it by itself 30 idle minutes after `all` ends.
- To read for longer first: `touch /root/stage/watchdog.pause`.
- If the pod stops before you send the tar, the copy on the volume stays. Start any pod on the volume, then
  `runpodctl send /workspace/p6/hans_p6_results.tar`.
- Delete the volume later only if no other phase needs its weights. It is billed as storage.

`~/e3m_results/p6/pod` is outside the repo. The tar holds scores (`metrics/`, `p6_verdict.txt`): **never commit
them.**

## If something stops

- **A step fails.** `all` stops, and the watchdog stops the pod 30 idle minutes later.
  - Read the message, which names the step and the log.
  - Fix it, then rerun `all`: finished clips, checks and scored runs are skipped.
- **The pod stops mid-run.** The container disk is erased, while `/workspace/p6` keeps the clips, checks, registry
  and logs. Start a pod of the **same GPU type** on the same volume, then:
  1. repeat steps 2-4 (tmux, token, clone, setup);
  2. run `all`.
  - Skip steps 5-6: the data, tables and registry are on the volume, and `generate` checks the tables against the
    commit itself.
  - The new container gets a new session id. Any case whose two clips now come from different sessions is listed
    in the pairing table, and `p6_read.py` repeats the primary analysis without those cases (the registered
    sensitivity analysis).
- **One step on its own:**
  - `generate 2 3` runs only blocks 2 and 3;
  - the other steps: `checks`, `score`, `read`, `pack`.

## Session id

- RunPod keeps `RUNPOD_POD_ID` across a stop and restart, although the container, and possibly the host, are new.
- So the script exports `RUNPOD_POD_ID=<RunPod's id>-<UTC time of this container's setup>-<random 6-hex tag>` to
  the generation processes only. `run.py` records it as `pod_id`; the code is unchanged.
- The tag is kept in `/root/.p6_session_id`, so it is new after every stop.
- The watchdog's stop command uses RunPod's own id.
- Each `generate` call adds a row to `/workspace/p6/p6_sessions.csv`: session id, RunPod id, block, time, person
  and GPU.

## Cost guard

- Every stage prints a `[cost]` line and logs it in `/workspace/p6/p6_cost.csv`. Each line gives:
  - this pod run's uptime and $;
  - the total over all pod runs logged.
- The rate is $2.00/h. To use the price RunPod shows, `export P6_USD_PER_HOUR=<that price>` before running.

| part | time | basis |
|---|---|---|
| setup | ~0.3-0.75 h | Phase 3 (weights on the volume: shorter) |
| tars, unpack, prepare | ~0.2 h | 2.7 GB over runpodctl |
| generation | ~7.8 h | the dry runs: 20 x 12.1 min (`ttm_masked_scale`, as Phase 3's `ttm_3_7`) + 20 x 11.2 min (`x1.0`) |
| model loads | ~0.75 h | 9 loads (3 per block) x 4.94 min |
| checks | ~0.5-1 h | 40 tower.py runs (TODO: verify the time per clip on the A100) |
| scoring | ~1-2 h | 2 runs of 20 clips; the smoke test took ~7 min per 2-clip run including loads (TODO: verify how it scales) |
| **total** | **~10.5-12.5 h** | **~$21-25 at $2.00/h** |

That is a little above the amendment's "about $20". The registered rule does not change with it.

## Paths

| path | what |
|---|---|
| `/workspace/p6/data/{static,ttm,p6_scaled}/<uid>/` | media, Mac-built guides, scaled cameras (from `hans_p6.tar`) |
| `/workspace/p6/pb_p6_dataset/` | the 20-case scoring dataset (from `hans_p6_dataset.tar`) |
| `/workspace/p6/ttm_registry_p6.json` | the guide registry, built on the pod |
| `/workspace/p6/outputs/hans_e1_ttm_p6/<arm>/<uid>_s0/` | the clips (`video.mp4`, `meta.json`) |
| `/workspace/p6/logs/manifest/` | the run manifest |
| `/workspace/p6/checks/` | tower.py checks and `sheets/` |
| `/workspace/p6/metrics/<run>/` | PersistBench results for each arm |
| `/workspace/p6/run_logs/` | scorer and vLLM logs, the chain's log |
| `/workspace/p6/p6_verdict.txt` | the registered read-out |
| `/workspace/p6/p6_sessions.csv`, `p6_cost.csv`, `p6_gpu.txt` | sessions, cost lines, the GPU type |
| `/root/stage`, `/root/p6_score` | container-disk scratch and the scoring root |

## Not verified without a pod

- The whole chain on a pod. Only `bash -n`, shellcheck, the helper functions (on a fake volume), and the
  generation and scoring dry runs were run, on the Mac.
- The Mac-built guides loading through `ttm_loader` on CUDA. That is what 9a checks first.
- That `p6_prepare.py table` and `scaled` on the pod's pandas write byte-identical tables. If they do not,
  `prepare` stops and shows the diff.
- tower.py and `e2_diag.sheet` in the eval env. Phase 3 ran tower.py there; the sheet is new on a pod.
- `ttm_masked_scale` taking ~12 min per clip, as `ttm_3_7` did.
- Scoring time for 20-clip runs.
- runpodctl in the pod being authorised to stop it. The smoke test's watchdog did stop its pod.
