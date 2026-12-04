# shellcheck shell=bash
# hans_e1 RunPod machinery shared by smoke_runpod.sh and p3_runpod.sh. Sourced, never run.
#
# Pod: A100 80GB, Secure Cloud, network volume at /workspace, container disk for code, envs and scratch
# (scripts/pod_setup.sh). The volume rejects every chmod/chown/utime, so copies onto it go through to_volume.
# Secrets come only from the environment and are never written to a file:
#   GITHUB_TOKEN        read access to the repo (used by a one-command credential helper)
#   VMEM_STOP_COMMAND   optional: watchdog steps build 'runpodctl stop pod $RUNPOD_POD_ID'
# Every assumption not yet checked on a pod is marked TODO: verify.

VMEM_REPO=${VMEM_REPO:-MFarhanFadhilah/persist-bench-visual-memory}
BRANCH=${VMEM_BRANCH:-hans-model-experiments}
REPO=/root/vmem                       # code on the container disk (pod_setup.sh's rule)
RCM=/root/ReCamMaster                 # cloned at the pinned commit by pod_setup.sh
VOL=/workspace
MODELS=$VOL/models                    # configs/base.yaml paths.models_root
STAGE=/root/stage                     # container-disk scratch (base.yaml paths.stage_root)
EVAL_VENV=/root/venv-eval             # PersistBench's eval env (Python 3.11)
VLLM_VENV=/root/venv-vllm             # the judge server, kept apart from both torch stacks
JUDGE_MODEL=Qwen/Qwen3-VL-8B-Instruct
VLM_PORT=8000
SAM2_CKPT=$MODELS/sam2/sam2.1_hiera_large.pt     # PersistBench's evaluator
DINOV3_CKPT=$MODELS/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth   # filename as in PersistBench's checkpoints.md
HF_TMP=/root/hf_tmp
export PIP_CACHE_DIR=/root/.cache/pip HF_HOME=/root/.cache/huggingface TORCH_HOME=/root/.cache/torch
# uv's cache and its downloaded Pythons otherwise default to /workspace/.cache/uv on this image, and the
# volume rejects chmod ("failed to set permissions ... Operation not permitted"): keep them on /root.
export UV_CACHE_DIR=/root/.cache/uv UV_PYTHON_INSTALL_DIR=/root/.local/share/uv/python XDG_CACHE_HOME=/root/.cache

log() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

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

url_to_volume() {   # <url> <dest file on the volume>: wget on the container disk, then to_volume
  local url=$1 dest=$2
  if [ -s "$dest" ]; then echo "have $dest"; return; fi
  mkdir -p "$HF_TMP"
  wget -q -O "$HF_TMP/$(basename "$dest")" "$url"
  to_volume "$HF_TMP/$(basename "$dest")" "$dest"
}

# untar_tolerant <tar> <dest>: extract onto the volume. The volume rejects every chmod/chown/utime, so
# GNU tar reports "Cannot change mode" / "Cannot utime" and exits non-zero although the files are
# written; -m (--touch) stops it restoring mtimes at all. A tar built on macOS also carries
# LIBARCHIVE.xattr headers, which GNU tar warns it ignores. Exactly those lines are ignored; the
# caller's list of required files is the real test.
untar_tolerant() {
  local tar=$1 dest=$2 untar_err=/root/stage/untar.err
  mkdir -p /root/stage "$dest"
  tar -xmf "$tar" -C "$dest" --no-same-owner --no-same-permissions 2>"$untar_err" || true
  grep -vE 'Cannot change mode|Cannot change ownership|Cannot utime: Operation not permitted|Ignoring unknown extended header keyword|Exiting with failure status' \
    "$untar_err" > "$untar_err.other" || true
  if [ -s "$untar_err.other" ]; then cat "$untar_err"; die "extracting $tar failed"; fi
}

# ------------------------------------------------------------------------------------- setup
setup_base() {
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
  url_to_volume https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt "$SAM2_CKPT"
  if [ -s "$DINOV3_CKPT" ]; then echo "DINOv3 checkpoint present"; else
    echo "MISSING: $DINOV3_CKPT. wget it yourself with your signed link (ViT-L/16 LVD-1689M), then rerun setup."
  fi
  du -sh "$MODELS/Wan-AI/Wan2.1-T2V-1.3B" "$MODELS/ReCamMaster/checkpoints" "$MODELS/Qwen/Qwen3-VL-8B-Instruct" \
         "$SAM2_CKPT" "$DINOV3_CKPT" 2>&1 || true
  df -h /root "$VOL" | sed 's/^/  /'
}

# ------------------------------------------------------------------------------------- judge
vllm_up() {
  if curl -sf "http://127.0.0.1:$VLM_PORT/v1/models" >/dev/null; then echo "vLLM already up"; return; fi
  # Served under exactly the judge profile's model id (configs/judges/qwen3vl-8b-local.yaml).
  # TODO: verify 16384 tokens is enough for PersistBench's judge prompts with frames.
  mkdir -p "$STAGE"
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

# -------------------------------------------------------------------------------- watchdog
# The stop command is built from RUNPOD_POD_ID (set by RunPod) unless one is already set.
# vmem.cloud.autostop splits it with shlex and runs it without a shell.
# TODO: verify runpodctl inside the pod is authorised (RunPod injects RUNPOD_API_KEY; otherwise
# export one: 'runpodctl config --apiKey' would write it to a file, so prefer the env var).
stop_command() {
  : "${VMEM_STOP_COMMAND:=runpodctl stop pod ${RUNPOD_POD_ID:?RUNPOD_POD_ID not set}}"; export VMEM_STOP_COMMAND
  command -v runpodctl >/dev/null || die "runpodctl not on PATH"
}

# watchdog_config <persist_root> <out yaml>: the watchdog refuses to stop while a scored run exists only
# on the pod disk, and it compares paths.metrics_root with paths.persist_root/metrics. It takes no
# --set, so a small config on the container disk carries the paths.
watchdog_config() {
  mkdir -p "$(dirname "$2")"
  cat > "$2" <<EOF
inherit: $REPO/configs/base.yaml
paths:
  persist_root: $1
  stage_root: $STAGE
  metrics_root: $STAGE/persistbench
EOF
}
