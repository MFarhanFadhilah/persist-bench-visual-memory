# Phase 5 on the GCP VM `vmem-e3m` (runbook)

Registered: `notebooks/hans_e1/PREREG.md`, "Phase 5: depth-matched camera scale + masked-start guidance (screen)".
Script: `notebooks/hans_e1/p5/p5_vm.sh`. 12 cases x 4 arms = 48 step-10 previews, seed 0, then tower.py checks and
the registered read-out (`p5_read.py`). No scoring with PersistBench in this phase.

## Before you start (arrange with Jiwon and Shifeng)
- Add a row to `experiments/ongoing_experiments.md` (on its branch) so nobody else starts the VM for something else.
- **Login.** TODO: verify. Only Shifeng's SSH key is known to be on the VM. `gcloud compute ssh vmem-e3m
  --zone=us-central1-a` may add your own key to the instance metadata; agree with the team before doing that.
- **Never delete the VM**: its disk holds the team's media and weights.
- `gcloud compute instances start|stop vmem-e3m --zone=us-central1-a`. The VM is said to auto-stop after 6 h
  (TODO: verify how and when). Each session below is ~4 h, so start it within 90 min of boot (`p5_vm.sh` refuses
  later; `MAX_UPTIME_MIN` overrides).

## What the VM is assumed to have (TODO: verify all, with `p5_vm.sh check`)
From the E3O/E3P clips' `meta.json` (`config.paths`, recorded on this VM):

| what | default in p5_vm.sh | variable |
|---|---|---|
| Wan2.1-T2V-1.3B | `/home/jiwon/models/Wan-AI/Wan2.1-T2V-1.3B` | `MODELS` |
| ReCamMaster checkpoint | `/home/jiwon/models/ReCamMaster/checkpoints/step20000.ckpt` | `MODELS` |
| ReCamMaster code | `/home/jiwon/ReCamMaster` | `RCM` |
| Python env for `vmem.experiments.run` | `python3` on PATH (unknown; Jiwon's env, see `env/pip_freeze_*` in the bucket) | `PY` |
| GPU | NVIDIA L4, 23 GB (`g2-standard-8`, us-central1-a) | - |

Everything Phase 5 writes goes to `WORK` (default `$HOME/hans_p5`): the repo clone, `data/` from the bundle, the
clips (`persist/`), the tower.py checks and the verdict. Nothing under `/home/jiwon` is written.

## Steps
1. **Copy the bundle** from the Mac: `gcloud compute scp ~/hans_p5.tar vmem-e3m:~/ --zone=us-central1-a` (or via
   the bucket). It holds `data/static/<uid>/` (prepared media), `data/ttm/<uid>/` (the existing Phase 3 guides) and
   `data/p5_scaled/<uid>/target_c2w.npy` (the scaled cameras) for the 12 cases.
2. `bash p5_vm.sh check` - GPU, weights, ReCamMaster code, the Python env (read-only). Fix MISSING items or set
   `MODELS` / `RCM` / `PY`.
3. `bash p5_vm.sh setup` - clones this repo (branch `hans-model-experiments`) into `$WORK/vmem`; a `GITHUB_TOKEN`
   from the environment is used for that one command only and never stored. Creates `$WORK/check_venv` (system
   site packages of `PY`, plus SAM2 @ 2b90b9f without the CUDA extension) and downloads `sam2.1_hiera_small.pt`
   from Meta's public URL. Run the script from the clone from here on (`$WORK/vmem/notebooks/hans_e1/p5/p5_vm.sh`).
4. `bash p5_vm.sh unpack [~/hans_p5.tar]` - unpacks into `$WORK` and checks every case's media, guide and scaled
   camera.
5. **Session 1** (tmux; ~4 h): `bash p5_vm.sh session1` - `tables` (re-checks the committed tables against this
   machine's data: 12 rows, 12 prompts, factors = registration, scaled cameras = scale_translations; builds the
   guide registry), then `x1.0` and `scale_15_over_Z`, 12 previews each (dry run first; ~108 min + 7 min load per
   arm). Stop the VM.
6. **Session 2** (a new start; ~4 h): `bash p5_vm.sh session2` - `ttm_masked` and `ttm_masked_scale` (same
   registry, `masked_start: true`).
7. `bash p5_vm.sh checks` - tower.py (SAM2.1 small, CUDA) on every clip, against the true requested view; skips
   clips already checked. ~1 min per clip on the GPU (TODO: verify).
8. `bash p5_vm.sh read` - the registered rule -> `$WORK/p5_verdict.txt` (+ `.csv`).
9. `bash p5_vm.sh upload` - clips, checks and verdict to `gs://persistbench-e3m-outputs/vmem-e3m/hans_p5`
   (TODO: verify the VM's service account may write there; otherwise copy them to the Mac with
   `gcloud compute scp --recurse`). Then stop the VM and record the spend.

Every generation step is resumable: `vmem.experiments.run` skips clips its manifest already has, so a session cut
off by the auto-stop continues where it stopped when re-run (a clip in progress is lost).

## Arms (configs in this folder)
| arm | config | case table | loader |
|---|---|---|---|
| `x1.0` | `p5_x1.yaml` | `p5_cases.csv` | plain |
| `scale_15_over_Z` | `p5_scale.yaml` | `p5_cases_scaled.csv` | plain |
| `ttm_masked` | `p5_ttm_masked.yaml` | `p5_cases.csv` | `ttm_loader`, tweak 3 / strong 7, `masked_start: true` |
| `ttm_masked_scale` | `p5_ttm_masked_scale.yaml` | `p5_cases_scaled.csv` | same; the guides are drawn at the TRUE cameras |

The tables are committed and score-free (no `pool` column); `p5_prepare.py` rebuilds and checks them.
