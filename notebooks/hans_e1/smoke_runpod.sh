#!/usr/bin/env bash
# hans_e1 RunPod scorer smoke test (Time-to-Move). Run by hand in a pod terminal, one step at a time:
#
#     bash /root/vmem/notebooks/hans_e1/smoke_runpod.sh <step>
#     steps: setup | unpack [tar] | gen_timing | score | report | watchdog
#
# Order, cost and what each step proves: notebooks/hans_e1/smoke_runpod.md. Pod: A100 80GB, Secure
# Cloud, network volume at /workspace, container disk for code, envs and scratch (scripts/pod_setup.sh).
#
# Secrets come only from the environment and are never written to a file:
#   GITHUB_TOKEN        read access to the repo (used by a one-command credential helper)
#   (VMEM_STOP_COMMAND is optional: the watchdog step builds 'runpodctl stop pod $RUNPOD_POD_ID')
# Every assumption not yet checked on a pod is marked TODO: verify.
set -euo pipefail

VMEM_REPO=${VMEM_REPO:-MFarhanFadhilah/persist-bench-visual-memory}
BRANCH=${VMEM_BRANCH:-hans-model-experiments}
REPO=/root/vmem                       # code on the container disk (pod_setup.sh's rule)
RCM=/root/ReCamMaster                 # cloned at the pinned commit by pod_setup.sh
VOL=/workspace
MODELS=$VOL/models                    # configs/base.yaml paths.models_root
SMOKE=$VOL/smoke                      # the unpacked bundle + everything this test keeps
STAGE=/root/stage                     # container-disk scratch (base.yaml paths.stage_root)
SCORE_ROOT=/root/smoke_score          # container-disk persist_root for scoring (see score())
EVAL_VENV=/root/venv-eval             # PersistBench's eval env (Python 3.11)
VLLM_VENV=/root/venv-vllm             # the judge server, kept apart from both torch stacks
EXP=hans_e1_smoke                     # new experiment name: nothing under hans_e1_ttm_p2 is touched
EL2=Science_Technology_el2VkHe_wEI_0000014_obj_0005
SIXQ=Travel_Events_6qYUTQMay3Q_0000132_obj_0002
JUDGE_MODEL=Qwen/Qwen3-VL-8B-Instruct
VLM_PORT=8000
SAM2_CKPT=$MODELS/sam2/sam2.1_hiera_large.pt
DINOV3_CKPT=$MODELS/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth   # filename as in PersistBench's checkpoints.md
TIMINGS=$SMOKE/timings.csv
export PIP_CACHE_DIR=/root/.cache/pip HF_HOME=/root/.cache/huggingface TORCH_HOME=/root/.cache/torch
# uv's cache and its downloaded Pythons otherwise default to /workspace/.cache/uv on this image, and the
# volume rejects chmod ("failed to set permissions ... Operation not permitted"): keep them on /root.
export UV_CACHE_DIR=/root/.cache/uv UV_PYTHON_INSTALL_DIR=/root/.local/share/uv/python XDG_CACHE_HOME=/root/.cache

log() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
timing() { mkdir -p "$SMOKE"; [ -f "$TIMINGS" ] || echo "step,item,seconds" > "$TIMINGS"; echo "$1,$2,$3" >> "$TIMINGS"; }

# git with the token supplied at call time by a credential helper; nothing is stored.
git_auth() {
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    git -c credential.helper= \
        -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' "$@"
  else
    git "$@"
  fi
}

# The RunPod volume rejects every chmod, even with --no-preserve: cp then exits 1 although the data
# is copied. So the permission errors are ignored, any other error fails, and the copy is verified
# by file list and byte sizes before the source is removed.
to_volume() {   # <src file or dir> <dest> [keep]: copy, ignore the volume's chmod refusals, verify
  local src=$1 dest=$2 keep=${3:-} err=/root/stage/to_volume.err
  mkdir -p /root/stage "$(dirname "$dest")"; rm -rf "$dest"
  cp -r --no-preserve=mode,ownership "$src" "$dest" 2>"$err" || true
  # Any line that is not a permission refusal is a real error. Filtered to a file and tested with
  # -s: `grep -v | grep -q` can SIGPIPE under pipefail, and `grep -qv` differs between greps.
  grep -v 'setting permissions' "$err" > "$err.other" || true
  if [ -s "$err.other" ]; then cat "$err"; die "copy to $dest failed"; fi
  # verify: same files, same byte sizes
  if [ -d "$src" ]; then
    [ "$(cd "$src" && find . -type f -printf '%P %s\n' | sort)" = "$(cd "$dest" && find . -type f -printf '%P %s\n' | sort)" ] \
      || die "copy to $dest incomplete"
  else
    [ "$(stat -c %s "$src")" = "$(stat -c %s "$dest")" ] || die "copy to $dest incomplete"
  fi
  [ "$keep" = keep ] || rm -rf "$src"
}

# hf_to_volume snapshot|file <repo> <dest on the volume> [file]: download into $HF_TMP on the
# container disk, then move the finished folder onto the volume. A .complete marker makes reruns skip.
HF_TMP=/root/hf_tmp
hf_to_volume() {
  local kind=$1 repo=$2 dest=$3 file=${4:-}
  if [ -e "$dest/.complete" ]; then echo "have $dest"; return; fi
  local tmp
  tmp="$HF_TMP/$(basename "$dest")"
  rm -rf "$tmp"; mkdir -p "$tmp"
  KIND="$kind" REPO_ID="$repo" DEST="$tmp" FILE="$file" python - <<'EOF'
import os
from huggingface_hub import hf_hub_download, snapshot_download
kind, repo, dest, name = (os.environ[k] for k in ("KIND", "REPO_ID", "DEST", "FILE"))
if kind == "file":
    hf_hub_download(repo, name, local_dir=dest)
else:
    snapshot_download(repo, local_dir=dest, ignore_patterns=["assets/*", "examples/*"])
EOF
  rm -rf "$tmp/.cache"                  # huggingface_hub's lock and metadata files stay off the volume
  to_volume "$tmp" "$dest"              # not mv: the volume rejects the permission changes mv makes
  touch "$dest/.complete"
}

gen_paths() {   # the --set paths shared by generation runs (same keys as ttm_p2.ipynb cell 6)
  echo "paths.recammaster_repo=$RCM paths.models_root=$MODELS paths.data_root=$SMOKE/data" \
       "paths.persist_root=$SMOKE paths.stage_root=$STAGE paths.metrics_root=$STAGE/persistbench"
}

# ------------------------------------------------------------------------------------------- 1
setup() {
  [ -d "$VOL" ] || die "$VOL not mounted"
  log "repo $VMEM_REPO @ $BRANCH -> $REPO"
  if [ -d "$REPO/.git" ]; then
    git_auth -C "$REPO" pull -q --ff-only
  else
    git_auth clone -q -b "$BRANCH" "https://github.com/$VMEM_REPO.git" "$REPO"
  fi
  git -C "$REPO" submodule update --init extern/PersistBench extern/sam2 extern/dinov3

  log "generation env: the repo's own pod_setup.sh (ReCamMaster @ pinned commit, packages, weights link)"
  bash "$REPO/scripts/pod_setup.sh"

  log "eval env (Python 3.11): PersistBench[eval] + SAM2 + DINOv3 requirements + vmem, at the submodule pins"
  # TODO: verify that uv can fetch a Python 3.11 on this image (it downloads one if none is installed).
  python -m pip install -q uv
  [ -x "$EVAL_VENV/bin/python" ] || uv venv -q -p 3.11 "$EVAL_VENV"
  local EP="$EVAL_VENV/bin/python"
  uv pip install -q -p "$EP" -e "$REPO/extern/PersistBench[eval]"
  # SAM2 at extern/sam2 = 2b90b9f, the commit checkpoints.md pins. TODO: verify the CUDA extension
  # is not needed for evaluation (SAM2_BUILD_CUDA=0, as the Colab notebooks install it).
  SAM2_BUILD_CUDA=0 uv pip install -q -p "$EP" --no-build-isolation "$REPO/extern/sam2"
  uv pip install -q -p "$EP" -r "$REPO/extern/dinov3/requirements.txt"
  uv pip install -q -p "$EP" pandas pyyaml scikit-image
  uv pip install -q -p "$EP" --no-deps -e "$REPO"      # vmem.metrics.pipeline imports persistbench: run it here
  "$EP" -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg')"   # DINOv2, first use

  log "vLLM env"
  [ -x "$VLLM_VENV/bin/python" ] || uv venv -q -p 3.11 "$VLLM_VENV"
  # TODO: verify the vLLM release that serves Qwen3-VL (>= 0.11 assumed) on this image's CUDA driver.
  uv pip install -q -p "$VLLM_VENV/bin/python" "vllm>=0.11.0"

  log "weights -> $MODELS (downloaded on the container disk, then moved: the volume has no POSIX locks)"
  # pod_setup.sh downloads no weights (it only links $VOL/models into ReCamMaster), and nothing in the
  # repo downloads from Hugging Face onto the volume; huggingface_hub locks files while it downloads.
  mkdir -p "$MODELS/sam2" "$MODELS/dinov3"
  python -m pip install -q huggingface_hub
  # Same sources and folders as ttm_p2.ipynb cell 5 and configs/base.yaml model.wan_dir / model.ckpt.
  hf_to_volume snapshot Wan-AI/Wan2.1-T2V-1.3B "$MODELS/Wan-AI/Wan2.1-T2V-1.3B"
  hf_to_volume file KwaiVGI/ReCamMaster-Wan2.1 "$MODELS/ReCamMaster/checkpoints" step20000.ckpt
  hf_to_volume snapshot "$JUDGE_MODEL" "$MODELS/$JUDGE_MODEL"
  if [ ! -s "$SAM2_CKPT" ]; then
    mkdir -p "$HF_TMP"
    wget -q -O "$HF_TMP/sam2.1_hiera_large.pt" \
      https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
    to_volume "$HF_TMP/sam2.1_hiera_large.pt" "$SAM2_CKPT"
  fi
  if [ -s "$DINOV3_CKPT" ]; then echo "DINOv3 checkpoint present"; else
    echo "MISSING: $DINOV3_CKPT. wget it yourself with your signed link (ViT-L/16 LVD-1689M), then rerun setup."
  fi
  du -sh "$MODELS/Wan-AI/Wan2.1-T2V-1.3B" "$MODELS/ReCamMaster/checkpoints" "$MODELS/Qwen/Qwen3-VL-8B-Instruct" \
         "$SAM2_CKPT" "$DINOV3_CKPT" 2>&1 || true
  df -h /root "$VOL" | sed 's/^/  /'
}

# ------------------------------------------------------------------------------------------- 2
unpack() {
  local tar=${1:-/root/hans_smoke.tar}     # runpodctl receive puts it in the current directory
  [ -f "$tar" ] || die "no bundle at $tar (runpodctl receive <code> in /root, or pass the path)"
  mkdir -p "$SMOKE"
  # The volume rejects every chmod/chown/utime, so GNU tar reports "Cannot change mode" / "Cannot utime"
  # and exits non-zero although the files are written; -m (--touch) stops it restoring mtimes at all.
  # A tar built on macOS also carries LIBARCHIVE.xattr headers, which GNU tar warns it ignores.
  # Ignore exactly those lines; the MISSING check below is the real test.
  local untar_err=/root/stage/untar.err
  mkdir -p /root/stage
  tar -xmf "$tar" -C "$SMOKE" --no-same-owner --no-same-permissions 2>"$untar_err" || true
  grep -vE 'Cannot change mode|Cannot change ownership|Cannot utime: Operation not permitted|Ignoring unknown extended header keyword|Exiting with failure status' \
    "$untar_err" > "$untar_err.other" || true
  if [ -s "$untar_err.other" ]; then cat "$untar_err"; die "extracting $tar failed"; fi
  local need=(
    "$SMOKE/pb_smoke_dataset/data.db"
    "$SMOKE/data/static/$EL2/source.mp4"
    "$SMOKE/data/ttm/$EL2/warp.mp4" "$SMOKE/data/ttm/$EL2/warp_mask.npz" "$SMOKE/data/ttm/$EL2/warp.json"
  )
  for cond in x1.0_full ttm_3_7_full; do
    for u in "$EL2" "$SIXQ"; do
      need+=("$SMOKE/outputs/hans_e1_ttm_p2/$cond/${u}_s0/video.mp4" "$SMOKE/outputs/hans_e1_ttm_p2/$cond/${u}_s0/meta.json")
    done
  done
  local missing=0
  for f in "${need[@]}"; do [ -s "$f" ] || { echo "MISSING $f"; missing=1; }; done
  du -sh "$SMOKE"/* 2>/dev/null
  [ "$missing" = 0 ] || die "the bundle is incomplete (see MISSING above)"
  echo "bundle complete"
}

# ------------------------------------------------------------------------------------------- 3
gen_timing() {
  cd "$REPO"
  [ -s "$SMOKE/data/ttm/$EL2/warp.mp4" ] || die "run unpack first"
  local reg="$STAGE/ttm_registry_smoke.json"
  mkdir -p "$STAGE"
  # The registry as ttm_p2.ipynb cell 6 builds it: sha256 of the stripped prompt -> this case's guide.
  # Its prompt is the Phase 2 one (e2c_cases.csv). ttm_loader runs a clip with no registry entry as
  # PLAIN ReCamMaster, so the key is checked here rather than trusted.
  python - "$EL2" "$SMOKE/data/ttm" "$reg" <<'EOF'
import json, sys
import pandas as pd
from notebooks.hans_e1.ttm_loader import prompt_key
uid, guides, out = sys.argv[1:]
t = pd.read_csv("notebooks/hans_e1/e2c_cases.csv", dtype=str, keep_default_na=False)
prompt = t.loc[t.uid == uid, "prompt"].item()
entry = {"uid": uid, "video": f"{guides}/{uid}/warp.mp4", "mask": f"{guides}/{uid}/warp_mask.npz"}
json.dump({prompt_key(prompt): entry}, open(out, "w"), indent=1)
print("registry:", out, "| key", prompt_key(prompt)[:12])
EOF
  # TODO: verify the A100 Secure Cloud price; only the budget check uses it.
  local common
  common="$(gen_paths) cases.table=notebooks/hans_e1/e2c_cases.csv cases.uids=[$EL2] experiment=$EXP \
compute.gpu=A100-80GB compute.gpu_usd_per_hour=2.0 compute.max_usd=5"
  local x1=notebooks/hans_e1/ttm_p2_full_x1.yaml t37=notebooks/hans_e1/ttm_p2_full_t37.yaml
  # shellcheck disable=SC2086
  python -m vmem.experiments.run --config "$x1" --dry-run --set $common
  # shellcheck disable=SC2086
  python -m vmem.experiments.run --config "$t37" --dry-run --set $common model.ttm.registry="$reg"

  # Wall time per process includes the model load (~7 min, base.yaml compute.load_minutes); the
  # manifest's per-clip minutes (read by `report`) exclude it.
  local t0
  # shellcheck disable=SC2086
  t0=$SECONDS; python -m vmem.experiments.run --config "$x1" --yes --set $common
  timing gen_process x1.0_full $((SECONDS - t0))
  # shellcheck disable=SC2086
  t0=$SECONDS; python -m vmem.experiments.run --config "$t37" --yes --set $common model.ttm.registry="$reg"
  timing gen_process ttm_3_7_full $((SECONDS - t0))

  log "rerun: run.py prints 'Nothing to do.' and returns before loading the model (run.py, if not todo)"
  # shellcheck disable=SC2086
  t0=$SECONDS; python -m vmem.experiments.run --config "$t37" --yes --set $common model.ttm.registry="$reg" \
    2>&1 | tee "$STAGE/rerun.log"
  timing gen_rerun ttm_3_7_full $((SECONDS - t0))
  if grep -q "Nothing to do." "$STAGE/rerun.log"; then echo "skip OK"; else echo "SKIP NOT CONFIRMED: read $STAGE/rerun.log"; fi

  log "same seed, same inputs as Phase 2: the A100 clips should match the L4 ones closely"
  # TODO: verify how close counts as the same across GPUs (bf16 kernels differ between L4 and A100);
  # what matters is that ttm_3_7_full is much closer to its Phase 2 clip than to x1.0_full.
  local p2=$SMOKE/outputs/hans_e1_ttm_p2 me=$SMOKE/outputs/$EXP
  python scripts/compare_videos.py "$me/x1.0_full/${EL2}_s0/video.mp4" "$p2/x1.0_full/${EL2}_s0/video.mp4"
  python scripts/compare_videos.py "$me/ttm_3_7_full/${EL2}_s0/video.mp4" "$p2/ttm_3_7_full/${EL2}_s0/video.mp4"
  python scripts/compare_videos.py "$me/ttm_3_7_full/${EL2}_s0/video.mp4" "$me/x1.0_full/${EL2}_s0/video.mp4"
}

# ------------------------------------------------------------------------------------------- 4
score_set() {   # --set for scoring the bundled Phase 2 clips (experiment hans_e1_ttm_p2, from the config)
  # persist_root on the container disk: save_results' shutil.copytree (vmem/metrics/pipeline.py:208)
  # chmods and fails on the volume, so results land in $SCORE_ROOT/metrics and score() copies them over.
  echo "paths.persist_root=$SCORE_ROOT paths.stage_root=$STAGE paths.metrics_root=$STAGE/persistbench" \
       "paths.dataset_root=$SMOKE/pb_smoke_dataset paths.cases_db=$STAGE/smoke_data.db" \
       "paths.eval_python=$EVAL_VENV/bin/python paths.sam2_checkpoint=$SAM2_CKPT" \
       "paths.dinov3_repo=extern/dinov3 paths.dinov3_checkpoint=$DINOV3_CKPT"
}

vllm_up() {
  if curl -sf "http://127.0.0.1:$VLM_PORT/v1/models" >/dev/null; then echo "vLLM already up"; return; fi
  # Served under exactly the judge profile's model id (configs/judges/qwen3vl-8b-local.yaml).
  # TODO: verify 16384 tokens is enough for PersistBench's judge prompts with frames.
  nohup "$VLLM_VENV/bin/vllm" serve "$MODELS/$JUDGE_MODEL" --served-model-name "$JUDGE_MODEL" \
    --gpu-memory-utilization 0.35 --max-model-len 16384 --port "$VLM_PORT" > "$STAGE/vllm.log" 2>&1 &
  echo $! > "$STAGE/vllm.pid"
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:$VLM_PORT/v1/models" | grep -q "\"$JUDGE_MODEL\""; then echo "vLLM serving $JUDGE_MODEL"; return; fi
    sleep 10
  done
  tail -30 "$STAGE/vllm.log"; die "vLLM did not come up in 15 min"
}

vllm_down() { [ -f "$STAGE/vllm.pid" ] && kill "$(cat "$STAGE/vllm.pid")" 2>/dev/null || true; rm -f "$STAGE/vllm.pid"; }

score() {
  cd "$REPO"
  for c in x1.0_full ttm_3_7_full; do   # only after generation: the smoke clips must be finished
    [ -s "$SMOKE/outputs/$EXP/$c/${EL2}_s0/video.mp4" ] || die "generation not finished ($c); run gen_timing first"
  done
  [ -s "$DINOV3_CKPT" ] || die "DINOv3 checkpoint missing: $DINOV3_CKPT"
  local EP="$EVAL_VENV/bin/python"
  # docs/evaluation.md: the volume has no POSIX locks, so data.db is read from a pod-disk copy.
  # TODO: verify whether the volume copy works too (then paths.cases_db can stay null).
  mkdir -p "$STAGE" "$SMOKE/metrics"; cp "$SMOKE/pb_smoke_dataset/data.db" "$STAGE/smoke_data.db"
  "$EVAL_VENV/bin/persistbench" dataset register "$SMOKE/pb_smoke_dataset"
  # The replay model reads clips from <persist_root>/outputs/..., so the 4 bundled Phase 2 clip folders
  # (with meta.json) are copied to the same layout under $SCORE_ROOT. Plain cp: this is the container disk.
  local c u src dst
  for c in x1.0_full ttm_3_7_full; do
    for u in "$EL2" "$SIXQ"; do
      src=$SMOKE/outputs/hans_e1_ttm_p2/$c/${u}_s0 dst=$SCORE_ROOT/outputs/hans_e1_ttm_p2/$c/${u}_s0
      [ -s "$src/video.mp4" ] && [ -s "$src/meta.json" ] || die "bundled clip missing: $src (run unpack)"
      rm -rf "$dst"; mkdir -p "$(dirname "$dst")"; cp -r "$src" "$dst"
    done
  done
  vllm_up
  trap vllm_down EXIT
  local cfgs=(notebooks/hans_e1/ttm_p2_full_x1.yaml notebooks/hans_e1/ttm_p2_full_t37.yaml)
  local conds=(x1.0_full ttm_3_7_full) i t0 run
  for i in 0 1; do
    # shellcheck disable=SC2046
    "$EP" -m vmem.metrics.pipeline --config "${cfgs[$i]}" --condition "${conds[$i]}" --seed 0 \
      --judge qwen3vl-8b-local --vlm-url "http://127.0.0.1:$VLM_PORT/v1" --dry-run --set $(score_set)
  done
  for i in 0 1; do
    t0=$SECONDS
    # shellcheck disable=SC2046
    "$EP" -m vmem.metrics.pipeline --config "${cfgs[$i]}" --condition "${conds[$i]}" --seed 0 \
      --judge qwen3vl-8b-local --vlm-url "http://127.0.0.1:$VLM_PORT/v1" --set $(score_set)
    timing score "${conds[$i]}" $((SECONDS - t0))
    run=$("$EP" -c "from vmem.metrics.pipeline import run_name; print(run_name('hans_e1_ttm_p2', '${conds[$i]}', 0))")
    # The aggregate stage wrote <SCORE_ROOT>/metrics/<run> on the container disk; copy it to the volume.
    # keep: the container-disk copy stays. The watchdog counts a run as saved once
    # $SMOKE/metrics/<run>/results.json exists (vmem.cloud.autostop.unsaved_results).
    [ -s "$SCORE_ROOT/metrics/$run/results.json" ] || die "no results at $SCORE_ROOT/metrics/$run"
    to_volume "$SCORE_ROOT/metrics/$run" "$SMOKE/metrics/$run" keep
    [ -s "$SMOKE/metrics/$run/results.json" ] || die "results.json did not reach $SMOKE/metrics/$run"
    ls "$SMOKE/metrics/$run"
  done
}

# ------------------------------------------------------------------------------------------- 6
report() {
  cd "$REPO"
  local EP="$EVAL_VENV/bin/python"
  SMOKE="$SMOKE" EXP="$EXP" "$EP" - <<'EOF' | tee "$SMOKE/report.txt"
import glob, json, os
import pandas as pd
from vmem.metrics.pipeline import run_name
from vmem.metrics.results import load_run
smoke, exp = os.environ["SMOKE"], os.environ["EXP"]
recs = [json.load(open(p)) for p in glob.glob(f"{smoke}/logs/manifest/*.json")]
gen = pd.DataFrame([r for r in recs if r.get("experiment") == exp])
print("Generation (manifest minutes per clip, model load excluded):")
print(gen[[c for c in ("condition", "case_uid", "uid", "seed", "status", "minutes", "gpu_type") if c in gen]].to_string(index=False)
      if len(gen) else "  no manifest records")
t = pd.read_csv(f"{smoke}/timings.csv")
print("\nWall time per process / scoring run (seconds):"); print(t.to_string(index=False))
for cond in ("x1.0_full", "ttm_3_7_full"):
    d = f"{smoke}/metrics/{run_name('hans_e1_ttm_p2', cond, 0)}"
    rows = load_run(d)
    print(f"\n{cond}: {d}")
    print(rows.to_string(index=False))
    tiers = set(rows["scorer_tier"].dropna()) if len(rows) else set()
    print("scorer_tier:", tiers or "MISSING", "(tier A expected; never compare with tier B)")
EOF
}

# ------------------------------------------------------------------------------------------- 5
watchdog() {
  # The stop command is built here from RUNPOD_POD_ID (set by RunPod) unless one is already set.
  # vmem.cloud.autostop splits it with shlex and runs it without a shell.
  # TODO: verify runpodctl inside the pod is authorised (RunPod injects RUNPOD_API_KEY; otherwise
  # export one: 'runpodctl config --apiKey' would write it to a file, so prefer the env var).
  : "${VMEM_STOP_COMMAND:=runpodctl stop pod ${RUNPOD_POD_ID:?RUNPOD_POD_ID not set}}"; export VMEM_STOP_COMMAND
  command -v runpodctl >/dev/null || die "runpodctl not on PATH"
  vllm_down
  # The watchdog refuses to stop while a scored run exists only on the pod disk, and it compares
  # paths.metrics_root with paths.persist_root/metrics: point it at this test's layout. It takes no
  # --set, so a small config on the container disk carries the paths.
  mkdir -p "$STAGE"
  cat > "$STAGE/smoke_watchdog.yaml" <<EOF
inherit: $REPO/configs/base.yaml
paths:
  persist_root: $SMOKE
  stage_root: $STAGE
  metrics_root: $STAGE/persistbench
EOF
  echo "The pod should stop about 2 min after the GPU goes idle. Ctrl-C to abort."
  cd "$REPO" && python -m vmem.cloud.watchdog --config "$STAGE/smoke_watchdog.yaml" --idle-minutes 2 --interval 15
}

step=${1:-}
case "$step" in
  setup|gen_timing|score|report|watchdog) "$step" ;;
  unpack) shift; unpack "$@" ;;
  *) die "usage: $0 setup | unpack [tar] | gen_timing | score | report | watchdog" ;;
esac
