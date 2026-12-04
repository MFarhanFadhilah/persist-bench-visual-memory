#!/usr/bin/env bash
# hans_e1 Phase 6 on RunPod (registered: PREREG.md "Phase 6: depth-matched camera scale + masked-start guidance,
# confirmation on PersistBench", with its Amendments; the 27 Nov 2026 one moves it to one RunPod A100 80GB). One step
# at a time, inside tmux:
#
#     bash /root/vmem/experiments/08_scaling_ablations/scripts/p6/p6_runpod.sh <step>
#     setup | unpack [tar] [dataset tar] | prepare | all          (all = generate 1 2 3 -> checks -> score -> read -> pack)
#     single steps: generate [block ...] | checks | score | read | pack | watchdog_start
#     any time, from a second tmux window: progress | cost
#
# Runbook (order, what each step checks, cost): experiments/08_scaling_ablations/scripts/p6/p6_runpod.md. Shared machinery (setup_base,
# to_volume, untar_tolerant, vLLM as in Phase 3, watchdog config): ../runpod_common.sh, sourced unchanged.
# Everything Phase 6 keeps lives under /workspace/p6 on the volume; code, envs and scratch on the container disk.
# Secrets only from the environment (GITHUB_TOKEN, read with `read -rs`) or typed at a hidden prompt (the DINOv3
# signed link); never echoed, never written to a file. Scores are never printed: the scorer's output goes to log
# files, and only p6_read.py (the registered read-out) prints numbers from it. Unverified: TODO: verify.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=experiments/08_scaling_ablations/scripts/runpod_common.sh
source "$HERE/../runpod_common.sh"   # REPO, VOL, MODELS, STAGE, EVAL_VENV, to_volume, untar_tolerant, vllm_up, ...
P6=$VOL/p6                            # persist_root: outputs/, logs/manifest/, metrics/, checks/, ...
DATA=$P6/data                         # paths.data_root: static/<uid>/, ttm/<uid>/ (Mac-built guides), p6_scaled/<uid>/
DATASET=$P6/pb_p6_dataset             # the 20-case scoring dataset (make_bundle.sh, built on the Mac)
REGISTRY=$P6/ttm_registry_p6.json     # sha256(prompt) -> guide, built on the pod by p6_prepare.py registry
CHECKS=$P6/checks                     # tower.py: p6_<arm>_<uid>_s0.{json,csv,log} + _masks.npz; sheets/<name>.png
LOGS=$P6/run_logs                     # the scorer's stage logs, the vLLM log, the chain's log
SESSIONS=$P6/p6_sessions.csv          # one row per generate call: session id, RunPod id, block, time, GPU
COSTLOG=$P6/p6_cost.csv               # one row per stage: session id, stage, time, pod uptime
SCORE_ROOT=/root/p6_score             # container-disk persist_root for scoring (pipeline.py:208 chmods)
RESULTS_TAR=hans_p6_results.tar       # built in /root, copied to $P6; runpodctl send it from /root
EXP=hans_e1_ttm_p6
ARMS=(ttm_masked_scale x1.0)          # the order they run in within a block (amendment of 26 Nov 2026)
P6REL=experiments/08_scaling_ablations/scripts/p6            # relative to $REPO
SAM2_SMALL=$MODELS/sam2/sam2.1_hiera_small.pt   # tower.py's tracker, as Phases 2, 3, 5
EP=$EVAL_VENV/bin/python
USD_PER_HOUR=${P6_USD_PER_HOUR:-2.0}  # what the cost lines use; export P6_USD_PER_HOUR=<RunPod's price> to match
WATCHDOG_IDLE_MIN=30
# The bundle as make_bundle.sh wrote it on the Mac (27 Nov 2026); a rebuilt bundle: export the new sums.
TAR_SHA=${P6_TAR_SHA:-f6bde7017e0c2e39709b12aedf2ed3e7cb1492800f84a1024f9c6e3ced88e469}
DATASET_TAR_SHA=${P6_DATASET_TAR_SHA:-f0e956ebb74e6d554e7d191e4fd61b9364f6f24b32b352431f513094ab6e012e}

cfg() { case $1 in x1.0) echo "configs/p6_x1.yaml" ;; ttm_masked_scale) echo "configs/p6_ttm_masked_scale.yaml" ;; esac; }
table() { case $1 in x1.0) echo "$REPO/$P6REL/p6_cases.csv" ;; ttm_masked_scale) echo "$REPO/$P6REL/p6_cases_scaled.csv" ;; esac; }
clip() { echo "$P6/outputs/$EXP/$1/${2}_s0"; }            # <arm> <uid>: run.py's clip folder

# ------------------------------------------------------------------------------------- session id and cost
# A stopped and restarted pod keeps RUNPOD_POD_ID, but its container is new (the container disk is erased), so the
# session id is RunPod's id + the time this container first asked for it + a random tag, kept on the container disk.
# Exported as RUNPOD_POD_ID to the generation processes only (run.py records it as pod_id); the watchdog's stop
# command keeps RunPod's own id (PREREG amendment of 27 Nov 2026).
session_id() {
  local f=/root/.p6_session_id
  if [ ! -s "$f" ]; then
    printf '%s-%s-%s\n' "${RUNPOD_POD_ID:?RUNPOD_POD_ID not set: is this a RunPod pod?}" "$(date -u +%Y%m%dT%H%M%SZ)" \
      "$(head -c 3 /dev/urandom | od -An -tx1 | tr -d ' \n')" > "$f"
  fi
  cat "$f"
}

uptime_s() { ps -o etimes= -p 1 | tr -d ' '; }             # seconds since this container started (= billed time)

cost() {   # <stage>: elapsed and estimated $ for this pod run and for all pod runs logged so far
  local up sid
  up=$(uptime_s); sid=$(session_id)
  mkdir -p "$P6"
  [ -s "$COSTLOG" ] || echo "session_id,stage,utc,uptime_s" > "$COSTLOG"
  echo "$sid,$1,$(date -u +%Y-%m-%dT%H:%M:%SZ),$up" >> "$COSTLOG"
  awk -F, -v sid="$sid" -v r="$USD_PER_HOUR" -v st="$1" 'NR > 1 { if ($4 > m[$1]) m[$1] = $4 }
    END { for (s in m) t += m[s]; h = m[sid] / 3600
          printf "[cost] %s: this pod run %dh%02dm ~$%.2f; all pod runs ~%.1f h ~$%.2f (at $%s/h)\n",
                 st, int(h), int((h - int(h)) * 60), h * r, t / 3600, t / 3600 * r, r }' "$COSTLOG"
}

# One GPU type for all 40 clips (amendment of 27 Nov 2026). The type of the first pod that generates is kept in
# $P6/p6_gpu.txt; once any clip exists, a pod with another type (e.g. A100 SXM vs PCIe, which name themselves
# differently) is refused. Before the first clip the file is simply rewritten.
gpu_lock() {
  local gpu f=$P6/p6_gpu.txt
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  mkdir -p "$P6"
  if [ -s "$f" ] && [ "$(cat "$f")" != "$gpu" ] \
     && [ -n "$(find "$P6/outputs/$EXP" -name video.mp4 2>/dev/null | head -1)" ]; then
    die "this pod has '$gpu' but the clips so far were made on '$(cat "$f")': Phase 6 is registered on one GPU type; start a pod with '$(cat "$f")'"
  fi
  echo "$gpu" > "$f"
  echo "GPU type for Phase 6: $gpu"
}

# The watchdog (if one is running) must not stop the pod during the hand-run steps.
pause_watchdog() { mkdir -p "$STAGE"; touch "$STAGE/watchdog.pause"; trap 'rm -f "$STAGE/watchdog.pause"' EXIT; }

# ------------------------------------------------------------------------------------- the cases
uids() {   # [block]: the 20 cases in use in slot order (p6_slots.csv), or one block's
  (cd "$REPO" && python - "${1:-0}" <<'EOF'
import sys
import pandas as pd
t = pd.read_csv("experiments/08_scaling_ablations/scripts/p6/p6_slots.csv")
t = t[t["slot"] <= 20].sort_values("slot")
b = int(sys.argv[1])
print("\n".join(t.loc[t["block"] == b, "uid"] if b else t["uid"]))
EOF
  )
}

json_list() { python -c 'import json, sys; print(json.dumps(sys.argv[1:]).replace(" ", ""))' "$@"; }

hidden() {   # <uid>: its hidden frames, from the committed table (as the notebook's load_cases)
  (cd "$REPO" && python -c "
import pandas as pd, sys
t = pd.read_csv('$P6REL/p6_cases.csv', dtype=str, keep_default_na=False)
print(t.loc[t.uid == sys.argv[1], 'hidden_frames'].item())" "$1")
}

# ------------------------------------------------------------------------------------------- setup
setup() {
  pause_watchdog
  [ -n "${GITHUB_TOKEN:-}" ] || die "GITHUB_TOKEN not set: read -rs GITHUB_TOKEN && export GITHUB_TOKEN"
  [ -n "${VMEM_PERSON:-}" ] || die "VMEM_PERSON not set: export VMEM_PERSON=<your name> (goes into the manifest)"
  log "GPU: the registration allows one type only, an A100 80GB"
  local gpu mib
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  echo "$gpu, $mib MiB"
  case "$gpu" in *A100*) ;; *) die "this pod has $gpu: Phase 6 is registered on an A100 80GB only" ;; esac
  [ "$mib" -ge 79000 ] || die "$mib MiB: an A100 80GB is needed (the 40 GB A100 is a different type)"
  gpu_lock
  echo "session id: $(session_id)"
  cost setup_start
  setup_base                           # repo pull, pod_setup.sh (ReCamMaster @ pin), eval env, vLLM env, weights
  log "tower.py and the mask sheets in the eval env (imageio, scipy, PIL; as Phase 3's setup)"
  uv pip install -q -p "$EP" imageio imageio-ffmpeg scipy pillow
  log "SAM2.1 hiera small for tower.py (address from the pinned SAM2's own download script, as Phase 3)"
  local base
  base=$(python -c "
import sys
print(next(l.split('=', 1)[1].strip().strip('\\\"') for l in open(sys.argv[1]) if l.startswith('SAM2p1_BASE_URL=')))
" "$REPO/extern/sam2/checkpoints/download_ckpts.sh")
  [ -n "$base" ] || die "SAM2p1_BASE_URL not found in extern/sam2/checkpoints/download_ckpts.sh"
  url_to_volume "$base/sam2.1_hiera_small.pt" "$SAM2_SMALL"
  dinov3
  (cd "$REPO" && "$EP" -c "import sam2, scipy, imageio, PIL, persistbench, vmem.data.inputs; print('eval env ok')")
  ls -la "$SAM2_SMALL" "$SAM2_CKPT" "$DINOV3_CKPT"
  df -h /root "$VOL" | sed 's/^/  /'
  cost setup_done
}

dinov3() {   # PersistBench's DINOv3 checkpoint: on the volume already (Phase 3), or from a signed link typed here
  if [ -s "$DINOV3_CKPT" ]; then echo "have $DINOV3_CKPT"; return; fi
  echo "No DINOv3 checkpoint at $DINOV3_CKPT."
  echo "Paste the signed download link for ViT-L/16 LVD-1689M ($(basename "$DINOV3_CKPT")) and press Enter."
  echo "(Hidden: nothing is shown or saved.)"
  local DINOV3_URL tmp
  tmp="$HF_TMP/$(basename "$DINOV3_CKPT")"
  read -rs DINOV3_URL; echo
  [ -n "$DINOV3_URL" ] || die "no link given"
  mkdir -p "$HF_TMP" "$(dirname "$DINOV3_CKPT")"
  # The link goes to wget on stdin, not on its command line (so it is not in `ps`).
  printf '%s\n' "$DINOV3_URL" | wget -q -i - -O "$tmp" \
    || { rm -f "$tmp"; die "DINOv3 download failed: the signed link may have expired; request a new one, rerun setup"; }
  unset DINOV3_URL
  [ "$(stat -c %s "$tmp")" -gt 1000000000 ] || { rm -f "$tmp"; die "the DINOv3 file is too small for ViT-L/16"; }
  to_volume "$tmp" "$DINOV3_CKPT"
}

# ------------------------------------------------------------------------------------------ unpack
unpack() {   # [bundle tar] [dataset tar]: runpodctl receive puts them in the current directory (/root)
  pause_watchdog
  local tar=${1:-/root/hans_p6.tar} dtar=${2:-/root/hans_p6_dataset.tar} u f missing=0 n=0
  [ -f "$tar" ] || die "no $tar (cd /root && runpodctl receive <code>)"
  [ -f "$dtar" ] || die "no $dtar (cd /root && runpodctl receive <code>)"
  [ -d "$REPO/.git" ] || die "run setup first (unpack checks against the committed slots)"
  log "sha256 against the Mac's (make_bundle.sh, 27 Nov 2026)"
  [ "$(sha256sum "$tar" | cut -d' ' -f1)" = "$TAR_SHA" ] || die "$tar: sha256 differs from the Mac's (resend it)"
  [ "$(sha256sum "$dtar" | cut -d' ' -f1)" = "$DATASET_TAR_SHA" ] || die "$dtar: sha256 differs from the Mac's (resend it)"
  echo "both tars match"
  untar_tolerant "$tar" "$P6"          # -> $P6/data/{static,ttm,p6_scaled}/<uid>/
  untar_tolerant "$dtar" "$P6"         # -> $P6/pb_p6_dataset/
  [ -s "$DATASET/data.db" ] || { echo "MISSING $DATASET/data.db"; missing=1; }
  # The files p6_colab.ipynb cell 6 required, plus each scoring case's .complete
  while read -r u; do
    n=$((n + 1))
    for f in "static/$u/source.mp4" "static/$u/case.json" "static/$u/reference_mask.npz" "ttm/$u/warp.mp4" \
             "ttm/$u/warp_mask.npz" "ttm/$u/warp.json" "p6_scaled/$u/target_c2w.npy"; do
      [ -s "$DATA/$f" ] || { echo "MISSING $DATA/$f"; missing=1; }
    done
    [ -e "$DATASET/static/$u/.complete" ] || { echo "MISSING $DATASET/static/$u/.complete"; missing=1; }
  done < <(uids)
  [ "$n" = 20 ] || die "p6_slots.csv gave $n cases in use, expected 20"
  du -sh "$DATA/static" "$DATA/ttm" "$DATA/p6_scaled" "$DATASET"
  [ "$missing" = 0 ] || die "the bundle is incomplete (see MISSING above)"
  echo "complete: 20 cases' media, guides, scaled cameras and scoring cases"
}

# ----------------------------------------------------------------------------------------- prepare
prepare() {   # the tables rebuilt from the volume's media and compared with the committed ones; then the registry
  pause_watchdog
  cd "$REPO"
  mkdir -p "$STAGE"
  local s
  for s in table scaled check; do python "$P6REL/p6_prepare.py" "$s" --data-root "$DATA"; done
  git status --porcelain "$P6REL" | grep -v '^??' > "$STAGE/p6_diff.txt" || true   # untracked files do not count
  if [ -s "$STAGE/p6_diff.txt" ]; then
    cat "$STAGE/p6_diff.txt"; git diff --stat "$P6REL"
    die "the rebuilt Phase 6 tables differ from the committed ones (git checkout $P6REL to restore; tell Hans)"
  fi
  echo "rebuilt p6_cases.csv and p6_cases_scaled.csv equal the committed ones"
  # Refused unless every guide passes rule (b); a clip with no registry entry would run as plain ReCamMaster.
  python "$P6REL/p6_prepare.py" registry --data-root "$DATA" --out "$STAGE/ttm_registry_p6.json"
  python - "$STAGE/ttm_registry_p6.json" <<'EOF'
import json, sys
import pandas as pd
reg = json.load(open(sys.argv[1]))
t = pd.read_csv("experiments/08_scaling_ablations/scripts/p6/p6_slots.csv")
use = set(t.loc[t["slot"] <= 20, "uid"])
got = {v["uid"] for v in reg.values()}
assert got == use and len(reg) == 20, f"registry: {len(reg)} entries; missing {use - got}, extra {got - use}"
print(f"registry covers exactly the 20 cases in use")
EOF
  to_volume "$STAGE/ttm_registry_p6.json" "$REGISTRY" keep
  local a
  for a in "${ARMS[@]}"; do
    gen "$a" --dry-run "$(uids | tr '\n' ' ')"
  done
}

# -------------------------------------------------------------------------------------------- generate
gen() {   # <arm> --yes|--dry-run "<uid> <uid> ...": one vmem.experiments.run process (one model load)
  local arm=$1 mode=$2 list
  # shellcheck disable=SC2086
  list=$(json_list $3)
  local args=(--config "$(cfg "$arm")" "$mode" --set paths.recammaster_repo="$RCM" paths.models_root="$MODELS"
              paths.data_root="$DATA" paths.persist_root="$P6" paths.stage_root="$STAGE"
              paths.metrics_root="$STAGE/persistbench" cases.table="$(table "$arm")" "cases.uids=$list")
  [ "$arm" = ttm_masked_scale ] && args+=(model.ttm.registry="$REGISTRY")
  (cd "$REPO" && RUNPOD_POD_ID="$(session_id)" python -m vmem.experiments.run "${args[@]}")
}

tower_one() {   # <arm> <uid> [show]: tower.py + mask sheet for one clip -> $CHECKS (skipped when present)
  local arm=$1 u=$2 name="p6_$1_$2_s0" v f
  v="$(clip "$arm" "$u")/video.mp4"
  [ -s "$v" ] || die "no clip $v"
  mkdir -p "$STAGE/checks" "$CHECKS/sheets"
  if [ ! -s "$CHECKS/$name.json" ]; then
    if (cd "$REPO" && "$EP" experiments/_shared/tower.py --case-dir "$DATA/static/$u" --video "$v" --hidden "$(hidden "$u")" \
          --checkpoint "$SAM2_SMALL" --out "$STAGE/checks/$name" > "$STAGE/checks/$name.log" 2>&1); then :; else
      to_volume "$STAGE/checks/$name.log" "$CHECKS/$name.log" keep
      echo "tower.py failed on $arm/$u (log $CHECKS/$name.log)"; return 1
    fi
    for f in "$name.json" "$name.csv" "${name}_masks.npz" "$name.log"; do
      [ -e "$STAGE/checks/$f" ] && to_volume "$STAGE/checks/$f" "$CHECKS/$f" keep
    done
  fi
  if [ ! -s "$CHECKS/sheets/$name.png" ]; then   # frames 0, 16, 32, 48, 64, 80 with the tracked mask (e2_diag.sheet)
    (cd "$REPO" && "$EP" - "$DATA/static/$u" "$v" "$CHECKS/${name}_masks.npz" "$(hidden "$u")" "$STAGE/checks/$name.png" <<'EOF'
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("e2_diag", "experiments/_shared/e2_diag.py")
e2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e2)
case, video, masks, hid, out = sys.argv[1:]
e2.sheet(Path(case), Path(video), Path(masks), e2.tower.parse_hidden(hid), Path(out))
EOF
    ) && to_volume "$STAGE/checks/$name.png" "$CHECKS/sheets/$name.png" keep
  fi
  if [ "${3:-}" = show ]; then
    "$EP" -c "
import json, sys
s = json.load(open(sys.argv[1]))
print(f\"tower.py {sys.argv[2]}: iou_visible {s.get('iou_visible')}, iou_hidden {s.get('iou_hidden')}, \"
      f\"present_hidden {s.get('present_hidden')}\")" "$CHECKS/$name.json" "$name"
    echo "mask sheet: $CHECKS/sheets/$name.png (in the results tar; a look, not a gate: generation goes on)"
  fi
}

pairing() {   # <uid> ...: each case's two session ids (pod_id in meta.json)
  python - "$P6/outputs/$EXP" "$@" <<'EOF'
import json, sys
from pathlib import Path
root, uids = Path(sys.argv[1]), sys.argv[2:]
def pod(arm, u):
    f = root / arm / f"{u}_s0" / "meta.json"
    return json.load(open(f))["record"].get("pod_id") if f.exists() else None
cross = []
for u in uids:
    a, b = pod("ttm_masked_scale", u), pod("x1.0", u)
    same = a is not None and a == b
    cross += [] if same else [u]
    print(f"  {u:52s} {'same session' if same else 'DIFFERENT: ' + str(a) + ' | ' + str(b)}")
print(f"  pairs from different sessions: {cross or 'none'} (p6_read.py repeats the primary without them)")
EOF
}

generate() {   # [block ...]: default 1 2 3. Per block: ttm_masked_scale first clip, tower look, the rest, then x1.0
  cd "$REPO"
  [ -s "$REGISTRY" ] || die "no $REGISTRY: run prepare"
  git status --porcelain "$P6REL" | grep -v '^??' > "$STAGE/p6_diff.txt" || true
  [ -s "$STAGE/p6_diff.txt" ] && { cat "$STAGE/p6_diff.txt"; die "the Phase 6 files differ from the commit: run prepare"; }
  : "${VMEM_PERSON:?VMEM_PERSON not set: export VMEM_PERSON=<your name>}"
  gpu_lock
  local blocks=("$@") sid b u a first bu missing gpu
  [ "${#blocks[@]}" -gt 0 ] || blocks=(1 2 3)
  sid=$(session_id)
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  [ -s "$SESSIONS" ] || echo "session_id,runpod_pod_id,block,started_utc,person,gpu" > "$SESSIONS"
  for b in "${blocks[@]}"; do
      bu=$(uids "$b" | tr '\n' ' ')
      [ -n "$bu" ] || die "block $b has no cases"
      first=${bu%% *}
      log "block $b ($(echo "$bu" | wc -w | tr -d ' ') cases), session $sid"
      echo "$sid,$RUNPOD_POD_ID,$b,$(date -u +%Y-%m-%dT%H:%M:%SZ),$VMEM_PERSON,$gpu" >> "$SESSIONS"
      cost "block${b}_start"
      log "block $b, 9a: ttm_masked_scale on the first case only ($first; ~12 min + ~5 min load)"
      gen ttm_masked_scale --yes "$first"
      [ -s "$(clip ttm_masked_scale "$first")/video.mp4" ] \
        || die "the first guided clip ($first) did not finish: read the log above (guide registry / ttm_loader on CUDA)"
      log "block $b, 9b: tower.py on that clip and its mask sheet (a look, not a gate)"
      tower_one ttm_masked_scale "$first" show || echo "(tower.py failed: generation goes on; the clip is on the volume)"
      log "block $b, 9c: ttm_masked_scale, the rest of the block (finished clips are skipped)"
      gen ttm_masked_scale --yes "$bu"
      log "block $b, 9d: x1.0 for the block, same session"
      gen x1.0 --yes "$bu"
      missing=""
      for u in $bu; do for a in "${ARMS[@]}"; do
        [ -s "$(clip "$a" "$u")/video.mp4" ] || missing="$missing $a/$u"
      done; done
      [ -z "$missing" ] || die "block $b: clips not finished:$missing (rerun: finished clips are skipped)"
      # shellcheck disable=SC2086
      pairing $bu
      cost "block${b}_done"
  done
}

# ------------------------------------------------------------------------------------------ checks
checks() {   # tower.py + mask sheet on all 40 clips (the guided arm's first clips per block are already done)
  cd "$REPO"
  [ -s "$SAM2_SMALL" ] || die "no SAM2 small checkpoint: run setup"
  local a u fails=""
  while read -r u; do for a in "${ARMS[@]}"; do
    tower_one "$a" "$u" || fails="$fails $a/$u"
  done; done < <(uids)
  [ -z "$fails" ] || die "tower.py failed on:$fails (logs in $CHECKS)"
  "$EP" experiments/_shared/tower.py --summarize "$CHECKS" | tail -3
  echo "40 clips checked: $CHECKS (sheets in $CHECKS/sheets)"
  cost checks_done
}

# ------------------------------------------------------------------------------------------- score
score() {   # PersistBench's own pipeline, tier A judge served as Phase 3 (bf16); output to log files, not the screen
  cd "$REPO"
  [ -s "$DINOV3_CKPT" ] || die "DINOv3 checkpoint missing: run setup"
  mkdir -p "$STAGE" "$P6/metrics" "$LOGS"
  # docs/evaluation.md: the volume has no POSIX locks, so data.db is read from a pod-disk copy.
  cp "$DATASET/data.db" "$STAGE/p6_data.db"
  "$EVAL_VENV/bin/persistbench" dataset register "$DATASET" > "$STAGE/register.log" 2>&1 \
    || { tail -20 "$STAGE/register.log"; die "persistbench dataset register failed"; }
  local a u src dst run t0 rc
  for a in "${ARMS[@]}"; do while read -r u; do   # the replay model reads <persist_root>/outputs/...: container disk
    src=$(clip "$a" "$u"); dst=$SCORE_ROOT/outputs/$EXP/$a/${u}_s0
    [ -s "$src/video.mp4" ] && [ -s "$src/meta.json" ] || die "clip missing: $src (run generate)"
    [ -s "$dst/video.mp4" ] || { rm -rf "$dst"; mkdir -p "$(dirname "$dst")"; cp -r "$src" "$dst"; }
  done < <(uids); done
  vllm_up                              # runpod_common.sh: bf16, --gpu-memory-utilization 0.35, --max-model-len 16384
  trap 'vllm_down; cp -f "$STAGE/vllm.log" "$LOGS/vllm.log" 2>/dev/null || true' EXIT
  for a in "${ARMS[@]}"; do
    run=$("$EP" -c "from vmem.metrics.pipeline import run_name; print(run_name('$EXP', '$a', 0))")
    if [ -s "$P6/metrics/$run/results.json" ]; then echo "have $run"; continue; fi
    local sset=(paths.persist_root="$SCORE_ROOT" paths.stage_root="$STAGE" paths.metrics_root="$STAGE/persistbench"
                paths.dataset_root="$DATASET" paths.cases_db="$STAGE/p6_data.db" paths.eval_python="$EP"
                paths.sam2_checkpoint="$SAM2_CKPT" paths.dinov3_repo=extern/dinov3
                paths.dinov3_checkpoint="$DINOV3_CKPT" cases.table="$(table "$a")")
    [ "$a" = ttm_masked_scale ] && sset+=(model.ttm.registry="$REGISTRY")
    local pipe=("$EP" -m vmem.metrics.pipeline --config "$(cfg "$a")" --condition "$a" --seed 0
                --judge qwen3vl-8b-local --vlm-url "http://127.0.0.1:$VLM_PORT/v1")
    "${pipe[@]}" --dry-run --set "${sset[@]}"          # the plan: no scores yet
    log "scoring $a ($run): log $LOGS/score_$a.log (not printed: it may hold scores)"
    t0=$SECONDS
    rc=0; "${pipe[@]}" --set "${sset[@]}" > "$STAGE/score_$a.log" 2>&1 || rc=$?
    to_volume "$STAGE/score_$a.log" "$LOGS/score_$a.log" keep
    echo "$a: exit $rc, $(( (SECONDS - t0) / 60 )) min"
    [ "$rc" = 0 ] || { grep -iE 'error|traceback|exception' "$STAGE/score_$a.log" | tail -15; die "scoring $a failed"; }
    [ -s "$SCORE_ROOT/metrics/$run/results.json" ] || die "no results at $SCORE_ROOT/metrics/$run"
    to_volume "$SCORE_ROOT/metrics/$run" "$P6/metrics/$run" keep
    [ -s "$P6/metrics/$run/results.json" ] || die "results.json did not reach $P6/metrics/$run"
    cost "score_${a}_done"
  done
  vllm_down
}

# -------------------------------------------------------------------------------------------- read
read_out() {   # the registered read-out: the only place a score is printed
  cd "$REPO"
  "$EP" "$P6REL/p6_read.py" --metrics "$P6/metrics" --outputs "$P6/outputs" --checks "$CHECKS" \
    --out "$STAGE/p6_verdict.txt"
  to_volume "$STAGE/p6_verdict.txt" "$P6/p6_verdict.txt" keep
}

# -------------------------------------------------------------------------------------------- pack
pack() {   # one tar for the Mac: clips, manifest, checks + sheets, metrics, verdict, logs, sessions, cost, registry
  cd "$P6"
  local parts=("outputs/$EXP" logs checks metrics run_logs p6_verdict.txt p6_sessions.csv p6_cost.csv p6_gpu.txt
               ttm_registry_p6.json) have=() p
  for p in "${parts[@]}"; do [ -e "$p" ] && have+=("$p"); done
  tar -cf "/root/$RESULTS_TAR" "${have[@]}"
  to_volume "/root/$RESULTS_TAR" "$P6/$RESULTS_TAR" keep
  echo "results tar: /root/$RESULTS_TAR ($(du -h "/root/$RESULTS_TAR" | cut -f1); a copy in $P6/)"
  echo "send it:  cd /root && runpodctl send $RESULTS_TAR"
  echo "on the Mac:  mkdir -p ~/e3m_results/p6/pod && cd ~/e3m_results/p6/pod && runpodctl receive <the code send printed>"
}

# ---------------------------------------------------------------------------------------- progress
progress() {   # one screen: clips done per block and arm, the clip being made, cost so far
  local b a u n
  for b in 1 2 3; do
    printf 'block %s:' "$b"
    for a in "${ARMS[@]}"; do
      n=0; for u in $(uids "$b"); do [ -s "$(clip "$a" "$u")/video.mp4" ] && n=$((n + 1)); done
      printf '  %s %s/%s' "$a" "$n" "$(uids "$b" | wc -l | tr -d ' ')"
    done
    echo
  done
  printf 'checks %s/40 | scored runs %s/2\n' \
    "$(find "$CHECKS" -maxdepth 1 -name 'p6_*_s0.json' 2>/dev/null | wc -l | tr -d ' ')" \
    "$(find "$P6/metrics" -mindepth 2 -maxdepth 2 -name results.json 2>/dev/null | wc -l | tr -d ' ')"
  [ -f "$STAGE/p6_all.log" ] && { grep -E '^\[[0-9]+/[0-9]+\]|^== ' "$STAGE/p6_all.log" | tail -1; }
  cost progress
}

# ---------------------------------------------------------------------------------------- watchdog
watchdog_start() {   # as Phase 3: stops the pod when the GPU has been idle for $WATCHDOG_IDLE_MIN minutes
  stop_command                         # runpodctl stop pod <RunPod's own id> (runpod_common.sh)
  rm -f "$STAGE/watchdog.pause"
  if [ -f "$STAGE/watchdog.pid" ] && kill -0 "$(cat "$STAGE/watchdog.pid")" 2>/dev/null; then
    echo "watchdog already running (pid $(cat "$STAGE/watchdog.pid"))"; return
  fi
  watchdog_config "$P6" "$STAGE/p6_watchdog.yaml"   # refuses to stop while a scored run is only on the container disk
  (cd "$REPO" && nohup python -m vmem.cloud.watchdog --config "$STAGE/p6_watchdog.yaml" \
     --idle-minutes "$WATCHDOG_IDLE_MIN" --interval 60 > "$STAGE/watchdog.log" 2>&1 & echo $! > "$STAGE/watchdog.pid")
  echo "watchdog started (pid $(cat "$STAGE/watchdog.pid"), idle limit $WATCHDOG_IDLE_MIN min, log $STAGE/watchdog.log)"
}

all() {
  mkdir -p "$STAGE"
  exec > >(tee -a "$STAGE/p6_all.log") 2>&1
  [ -s "$REGISTRY" ] || die "run setup, unpack and prepare first"
  watchdog_start
  cost all_start
  generate 1 2 3
  checks
  score
  read_out
  mkdir -p "$LOGS"; cp -f "$STAGE/p6_all.log" "$STAGE/p6_all.copy.log"; to_volume "$STAGE/p6_all.copy.log" "$LOGS/p6_all.log"
  pack
  cost all_done
  echo
  echo "Phase 6 done: the verdict is above and in $P6/p6_verdict.txt."
  echo "NOW: send the results tar (the two lines above), then STOP THE POD (RunPod UI, or: runpodctl stop pod $RUNPOD_POD_ID)."
  echo "The watchdog stops it by itself after $WATCHDOG_IDLE_MIN idle minutes; touch $STAGE/watchdog.pause to keep it up."
  echo "The tar stays on the volume ($P6/$RESULTS_TAR) if the pod stops first."
}

step=${1:-}
case "$step" in
  setup|prepare|checks|score|pack|progress|watchdog_start|all) "$step" ;;
  cost) cost now ;;
  read) read_out ;;
  unpack) shift; unpack "$@" ;;
  generate) shift; generate "$@" ;;
  *) die "usage: $0 setup | unpack [tar] [dataset tar] | prepare | all | generate [block ...] | checks | score | read | pack | progress | cost | watchdog_start" ;;
esac
