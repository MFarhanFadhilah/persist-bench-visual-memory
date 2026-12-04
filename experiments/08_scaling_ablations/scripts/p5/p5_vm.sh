#!/usr/bin/env bash
# hans_e1 Phase 5 on the team's GCP VM vmem-e3m (NVIDIA L4). Registered: PREREG.md "Phase 5: depth-matched camera
# scale + masked-start guidance (screen)". One step at a time, in tmux:
#
#     bash experiments/08_scaling_ablations/scripts/p5/p5_vm.sh <step>
#     first time:  check | setup | unpack [tar] | tables
#     session 1:   session1     (x1.0 + scale_15_over_Z, 24 step-10 previews, ~4 h)
#     session 2:   session2     (ttm_masked + ttm_masked_scale, 24 previews, ~4 h)  -- a NEW VM start
#     then:        checks | read | upload
#
# Order, timing and what each step checks: p5_vm.md. Every path is a variable below and can be overridden from the
# environment. Secrets only from the environment (GITHUB_TOKEN for a private clone); nothing secret is written to
# disk. No RunPod logic. Everything about the VM that this file assumes is marked TODO: verify.
set -euo pipefail

# ------------------------------------------------------------------------------------------- paths
WORK=${WORK:-$HOME/hans_p5}                          # everything this phase writes
REPO=${REPO:-$WORK/vmem}                             # this repo, branch BRANCH (cloned by setup)
BRANCH=${BRANCH:-hans-model-experiments}
REPO_URL=${REPO_URL:-https://github.com/MFarhanFadhilah/persist-bench-visual-memory.git}   # this repo's origin
MODELS=${MODELS:-/home/jiwon/models}                 # Wan-AI/Wan2.1-T2V-1.3B, ReCamMaster/checkpoints/step20000.ckpt
RCM=${RCM:-/home/jiwon/ReCamMaster}                  # ReCamMaster code (paths.recammaster_repo)
PY=${PY:-python3}                                    # the env that runs vmem.experiments.run. TODO: verify which
                                                     # env Jiwon's E3O/E3P runs used (env/pip_freeze_* in the bucket)
CHECK_VENV=${CHECK_VENV:-$WORK/check_venv}           # tower.py + SAM2 (created by setup on top of PY's packages)
DATA=$WORK/data                                      # paths.data_root: static/, ttm/, p5_scaled/ (from the bundle)
PERSIST=$WORK/persist                                # paths.persist_root: outputs/hans_e1_ttm_p5/<arm>/<uid>_s0/
STAGE=$WORK/stage
CHECKS=$WORK/checks                                  # tower.py: p5_<arm>_<uid>_s0.{json,csv} + _masks.npz
REGISTRY=$WORK/ttm_registry_p5.json
SAM2_SMALL=${SAM2_SMALL:-$WORK/models/sam2.1_hiera_small.pt}
SAM2_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
SAM2_COMMIT=2b90b9f                                  # the extern/sam2 pin
BUCKET=${BUCKET:-gs://persistbench-e3m-outputs/vmem-e3m/hans_p5}   # TODO: verify write access from the VM
MAX_UPTIME_MIN=${MAX_UPTIME_MIN:-90}                 # refuse a ~4 h session later than this after boot (6 h auto-stop)
EXP=hans_e1_ttm_p5
P5=experiments/08_scaling_ablations/scripts/p5
ARMS=(x1.0 scale_15_over_Z ttm_masked ttm_masked_scale)
declare -A CFG=([x1.0]=configs/p5_x1.yaml [scale_15_over_Z]=configs/p5_scale.yaml
                [ttm_masked]=configs/p5_ttm_masked.yaml [ttm_masked_scale]=configs/p5_ttm_masked_scale.yaml)
declare -A TAB=([x1.0]=$P5/p5_cases.csv [scale_15_over_Z]=$P5/p5_cases_scaled.csv
                [ttm_masked]=$P5/p5_cases.csv [ttm_masked_scale]=$P5/p5_cases_scaled.csv)

log() { printf '\n[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

uids() { (cd "$REPO" && "$PY" -c "import pandas as pd; print('\n'.join(pd.read_csv('$P5/p5_selection.csv').uid))"); }
clip() { echo "$PERSIST/outputs/$EXP/$1/${2}_s0"; }   # <arm> <uid>

gen_set() {   # --set for generation (the keys Phase 2/3 passed)
  echo "paths.recammaster_repo=$RCM paths.models_root=$MODELS paths.data_root=$DATA" \
       "paths.persist_root=$PERSIST paths.stage_root=$STAGE paths.metrics_root=$STAGE/persistbench"
}

uptime_guard() {
  local up
  up=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
  echo "VM up $up min (auto-stop assumed at 6 h; TODO: verify)"
  [ "$up" -le "$MAX_UPTIME_MIN" ] || die "up $up min > $MAX_UPTIME_MIN: a ~4 h session would hit the auto-stop." \
    " Restart the VM, or set MAX_UPTIME_MIN if the auto-stop is known to be later."
}

# ------------------------------------------------------------------------------------------- check
check() {   # read-only: GPU, weights, ReCamMaster code, the Python env
  log "GPU"; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || die "no GPU"
  log "weights and code (TODO: verify these locations; from the E3O/E3P clips' meta.json config.paths)"
  local f ok=1
  for f in "$MODELS/Wan-AI/Wan2.1-T2V-1.3B" "$MODELS/ReCamMaster/checkpoints/step20000.ckpt" "$RCM"; do
    if [ -e "$f" ]; then echo "ok   $f"; else echo "MISSING $f"; ok=0; fi
  done
  log "Python env $PY"
  "$PY" -c "import torch, sys; print(sys.executable, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  "$PY" -c "import pandas, yaml, imageio; print('pandas/yaml/imageio ok')" || ok=0
  df -h "$HOME" | tail -1
  [ "$ok" = 1 ] || die "fix the MISSING items (or set MODELS / RCM / PY) before setup"
}

# ------------------------------------------------------------------------------------------- setup
setup() {
  mkdir -p "$WORK" "$STAGE" "$(dirname "$SAM2_SMALL")"
  if [ ! -d "$REPO/.git" ]; then
    log "clone $BRANCH (a token, if needed, is passed for this command only and not stored)"
    if [ -n "${GITHUB_TOKEN:-}" ]; then
      git -c http.extraHeader="Authorization: Basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)" \
        clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
    else
      git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
    fi
  fi
  git -C "$REPO" fetch -q origin "$BRANCH" && git -C "$REPO" checkout -q "$BRANCH" && \
    git -C "$REPO" merge -q --ff-only "origin/$BRANCH" || echo "WARNING: could not update $REPO (offline?)"
  echo "repo at $(git -C "$REPO" rev-parse --short HEAD)"
  log "tower.py env: $CHECK_VENV (system site packages from $PY + SAM2 @ $SAM2_COMMIT, no CUDA extension)"
  [ -x "$CHECK_VENV/bin/python" ] || "$PY" -m venv --system-site-packages "$CHECK_VENV"
  "$CHECK_VENV/bin/python" -c "import sam2" 2>/dev/null || \
    SAM2_BUILD_CUDA=0 "$CHECK_VENV/bin/pip" install -q "git+https://github.com/facebookresearch/sam2@$SAM2_COMMIT"
  [ -s "$SAM2_SMALL" ] || curl -sSL -o "$SAM2_SMALL" "$SAM2_URL"
  ls -la "$SAM2_SMALL"
  (cd "$REPO" && "$CHECK_VENV/bin/python" -c "import sam2, vmem.data.inputs; print('tower.py env ok')")
}

# ------------------------------------------------------------------------------------------ unpack
unpack() {
  local tar=${1:-$HOME/hans_p5.tar}
  [ -f "$tar" ] || die "no bundle at $tar (copy it to the VM first; see p5_vm.md)"
  mkdir -p "$WORK"
  tar -xf "$tar" -C "$WORK"
  local u missing=0 n=0
  while read -r u; do
    n=$((n + 1))
    for f in "$DATA/static/$u/source.mp4" "$DATA/static/$u/case.json" "$DATA/ttm/$u/warp.mp4" \
             "$DATA/ttm/$u/warp_mask.npz" "$DATA/p5_scaled/$u/target_c2w.npy"; do
      [ -s "$f" ] || { echo "MISSING $f"; missing=1; }
    done
  done < <(uids)
  [ "$n" = 12 ] || die "p5_selection.csv gave $n cases, expected 12"
  [ "$missing" = 0 ] || die "the bundle is incomplete"
  du -sh "$DATA"; echo "complete: 12 cases' media, Phase 3 guides and scaled cameras"
}

# ------------------------------------------------------------------------------------------ tables
tables() {   # the committed tables against this machine's data; then the guide registry
  cd "$REPO"
  "$PY" $P5/p5_prepare.py check --data-root "$DATA"
  "$PY" $P5/p5_prepare.py registry --data-root "$DATA" --out "$REGISTRY"
}

# ---------------------------------------------------------------------------------------- generate
generate() {   # <arm> ...: 12 previews per arm; run.py skips clips its manifest has, so a rerun resumes
  cd "$REPO"
  mkdir -p "$STAGE"
  [ -s "$REGISTRY" ] || die "no registry: run tables"
  local a extra common
  for a in "$@"; do
    extra=""
    [[ $a == ttm_* ]] && extra="model.ttm.registry=$REGISTRY"
    common="$(gen_set) cases.table=${TAB[$a]} $extra"
    log "$a"
    # shellcheck disable=SC2086
    "$PY" -m vmem.experiments.run --config "${CFG[$a]}" --dry-run --set $common
    # shellcheck disable=SC2086
    "$PY" -m vmem.experiments.run --config "${CFG[$a]}" --yes --set $common
    local u n=0
    while read -r u; do [ -s "$(clip "$a" "$u")/video.mp4" ] && n=$((n + 1)) || echo "MISSING clip $a $u"; done < <(uids)
    echo "$a: $n of 12 clips"
  done
}

session1() { uptime_guard; tables; generate x1.0 scale_15_over_Z; echo "session 1 done: stop the VM (or let it auto-stop)."; }
session2() { uptime_guard; tables; generate ttm_masked ttm_masked_scale; echo "session 2 done."; }

# ------------------------------------------------------------------------------------------ checks
checks() {   # tower.py on all 48 clips: placement against the TRUE requested view (reference_mask)
  cd "$REPO"
  [ -s "$SAM2_SMALL" ] || die "no SAM2 small checkpoint: run setup"
  mkdir -p "$CHECKS"
  declare -A HID
  local u h a name v
  while IFS=, read -r u h; do HID[$u]=$h; done < <("$PY" -c "
import pandas as pd
t = pd.read_csv('$P5/p5_cases.csv', dtype=str, keep_default_na=False)
print('\n'.join(f'{r.uid},{r.hidden_frames}' for r in t.itertuples()))")
  for a in "${ARMS[@]}"; do while read -r u; do
    name="p5_${a}_${u}_s0"; v="$(clip "$a" "$u")/video.mp4"
    [ -s "$CHECKS/$name.json" ] && continue
    [ -s "$v" ] || { echo "no clip yet: $v"; continue; }
    echo "## $name"
    "$CHECK_VENV/bin/python" experiments/_shared/tower.py --case-dir "$DATA/static/$u" --video "$v" \
      --hidden "${HID[$u]}" --checkpoint "$SAM2_SMALL" --out "$CHECKS/$name" --device cuda
  done < <(uids); done
  ls "$CHECKS"/*.json 2>/dev/null | wc -l | xargs echo "check JSONs:"
}

read_out() {
  cd "$REPO"
  "$PY" $P5/p5_read.py --checks "$CHECKS" --out "$WORK/p5_verdict.txt"
}

upload() {   # clips, checks and the verdict to the team bucket (TODO: verify the VM's service account may write)
  command -v gcloud >/dev/null || die "gcloud not on PATH"
  gcloud storage rsync -r "$PERSIST/outputs/$EXP" "$BUCKET/outputs/$EXP"
  gcloud storage rsync -r "$CHECKS" "$BUCKET/checks"
  [ -s "$WORK/p5_verdict.txt" ] && gcloud storage cp "$WORK/p5_verdict.txt" "$WORK/p5_verdict.csv" "$BUCKET/"
  echo "uploaded to $BUCKET"
}

step=${1:-}
case "$step" in
  check|setup|tables|session1|session2|checks|upload) "$step" ;;
  unpack) shift; unpack "$@" ;;
  generate) shift; generate "$@" ;;
  read) read_out ;;
  *) die "usage: $0 check | setup | unpack [tar] | tables | session1 | session2 | generate <arm>... | checks | read | upload" ;;
esac
