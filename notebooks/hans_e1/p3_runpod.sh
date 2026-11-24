#!/usr/bin/env bash
# hans_e1 Time-to-Move Phase 3 on RunPod (registered: PREREG.md "Time-to-Move Phase 3"). One step at a time:
#
#     bash /root/vmem/notebooks/hans_e1/p3_runpod.sh <step>
#     Session A: setup | unpack [tar] | table | guides            (guides ends with the rule (b) gate)
#     Session B: setup | all     (all = generate -> checks -> score -> read, with the idle watchdog; run in tmux)
#     single steps: generate | checks | score | read | watchdog_start
#
# Order, cost and what each step checks: notebooks/hans_e1/p3_runpod.md. Shared machinery (setup, to_volume,
# vLLM, watchdog config): runpod_common.sh, the same code the smoke test ran. Everything this phase keeps lives
# under /workspace/p3 on the volume; code, envs and scratch on the container disk.
# Secrets only from the environment (GITHUB_TOKEN; VMEM_PERSON for the manifest). Unverified: TODO: verify.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=notebooks/hans_e1/runpod_common.sh
source "$HERE/runpod_common.sh"
P3=$VOL/p3                            # bundle, guides, clips, checks, metrics, verdict
DATA=$P3/data                         # paths.data_root: static/<uid>/ (prepared media) and ttm/<uid>/ (guides)
GUIDES=$DATA/ttm
DATASET=$P3/pb_p3_dataset_v2          # the scoring dataset (vmem.data.scoring_dataset, built on the Mac): v2 holds
                                      # the 24 cases after the rule (b) replacements (p3_replacements.csv)
TABLE=$P3/p3_cases.csv                # on the volume: Session B may be a new pod
REGISTRY=$P3/ttm_registry_p3.json
CHECKS=$P3/checks                     # tower.py: p3_<arm>_<uid>_s<seed>.{json,csv} + _masks.npz
SCORE_ROOT=/root/p3_score             # container-disk persist_root for scoring (pipeline.py:208 chmods)
EXP=hans_e1_ttm_p3
ARMS=(x1.0 ttm_3_7)
SEEDS=(0 1)
declare -A CFG=([x1.0]=notebooks/hans_e1/p3_x1.yaml [ttm_3_7]=notebooks/hans_e1/p3_t37.yaml)
DEPTH_PRO=/root/ml-depth-pro
DEPTH_PRO_COMMIT=9e65e4d              # as ttm_phase0.ipynb and the depth check
DEPTH_PRO_CKPT=$MODELS/depth_pro/depth_pro.pt
SAM2_SMALL=$MODELS/sam2/sam2.1_hiera_small.pt   # tower.py's tracker, as Phase 2 (ttm_p2.ipynb cell 8)
EP=$EVAL_VENV/bin/python
WATCHDOG_IDLE_MIN=20

gen_paths() {   # the --set paths for generation (same keys as ttm_p2.ipynb cell 6 / smoke_runpod.sh)
  echo "paths.recammaster_repo=$RCM paths.models_root=$MODELS paths.data_root=$DATA" \
       "paths.persist_root=$P3 paths.stage_root=$STAGE paths.metrics_root=$STAGE/persistbench"
}

score_set() {   # --set for scoring: persist_root on the container disk, results copied to $P3/metrics
  echo "paths.persist_root=$SCORE_ROOT paths.stage_root=$STAGE paths.metrics_root=$STAGE/persistbench" \
       "paths.dataset_root=$DATASET paths.cases_db=$STAGE/p3_data.db" \
       "paths.eval_python=$EP paths.sam2_checkpoint=$SAM2_CKPT" \
       "paths.dinov3_repo=extern/dinov3 paths.dinov3_checkpoint=$DINOV3_CKPT"
}

uids() { (cd "$REPO" && python -c "
import importlib.util as u
s = u.spec_from_file_location('p3_read', 'notebooks/hans_e1/p3_read.py'); m = u.module_from_spec(s)
s.loader.exec_module(m); print('\n'.join(m.cases()['uid']))"); }

clip() { echo "$P3/outputs/$EXP/$1/${2}_s$3"; }        # <arm> <uid> <seed>: run.py's clip folder

# A finished guide has all four files warp_guide.py build writes (a copy cut short has only some of them).
guide_done() { local f; for f in warp.json warp.mp4 warp_mask.npz warp_object.npz; do
  [ -s "$GUIDES/$1/$f" ] || return 1; done; }

# The table on the volume must list exactly the current cases: after a replacement, an old table would
# generate the replaced cases (their old guides are still on the volume). Rerun `table` if this fails.
table_current() {
  [ -s "$TABLE" ] || die "no $TABLE: run table"
  diff <(python -c "import pandas as pd; print('\n'.join(sorted(pd.read_csv('$TABLE', dtype=str).uid)))") \
       <(uids | sort) > "$STAGE/table_diff.txt" \
    || { cat "$STAGE/table_diff.txt"; die "$TABLE is not the current 24 cases (p3_read.cases()): run table"; }
}

# The watchdog (if one is running) must not stop the pod during the hand-run steps of Session A.
pause_watchdog() { mkdir -p "$STAGE"; touch "$STAGE/watchdog.pause"; trap 'rm -f "$STAGE/watchdog.pause"' EXIT; }

# ------------------------------------------------------------------------------------------- setup
setup() {
  pause_watchdog
  setup_base
  log "Depth Pro @ $DEPTH_PRO_COMMIT and warp_guide.py's packages, in the eval env (ttm_phase0.ipynb cells 4-5)"
  [ -d "$DEPTH_PRO/.git" ] || git clone -q https://github.com/apple/ml-depth-pro.git "$DEPTH_PRO"
  git -C "$DEPTH_PRO" checkout -q "$DEPTH_PRO_COMMIT"
  # TODO: verify Depth Pro runs on the eval env's torch (Phase 0 ran it on Colab's).
  uv pip install -q -p "$EP" timm pillow_heif imageio imageio-ffmpeg scipy
  uv pip install -q -p "$EP" --no-deps -e "$DEPTH_PRO"
  local url
  url=$(tr ' ' '\n' < "$DEPTH_PRO/get_pretrained_models.sh" | grep -m1 '^https://.*depth_pro\.pt$')
  mkdir -p "$(dirname "$DEPTH_PRO_CKPT")"
  url_to_volume "$url" "$DEPTH_PRO_CKPT"
  log "SAM2.1 hiera small for tower.py (address from the pinned SAM2's own download script, as Phase 2)"
  local base
  base=$(python -c "
import sys
print(next(l.split('=', 1)[1].strip().strip('\\\"') for l in open(sys.argv[1]) if l.startswith('SAM2p1_BASE_URL=')))
" "$REPO/extern/sam2/checkpoints/download_ckpts.sh")   # the parse ttm_p2.ipynb cell 8 uses
  [ -n "$base" ] || die "SAM2p1_BASE_URL not found in extern/sam2/checkpoints/download_ckpts.sh"
  url_to_volume "$base/sam2.1_hiera_small.pt" "$SAM2_SMALL"
  # tower.py imports vmem.data.* and sam2 and runs in the eval env. TODO: verify its imports resolve there.
  (cd "$REPO" && "$EP" -c "import depth_pro, sam2, scipy, imageio; print('eval env: Depth Pro, SAM2, scipy ok')")
  ls -la "$DEPTH_PRO_CKPT" "$SAM2_SMALL"
}

# ------------------------------------------------------------------------------------------ unpack
unpack() {
  pause_watchdog
  # Default: the rule (b) bundle, pb_p3_dataset_v2/ plus data/static/ for the new cases only (lost #16, #17 and
  # the standby #18); the other 22 cases' media are already on the volume from hans_p3.tar. Any bundle is
  # accepted: what counts is that all 24 current cases are complete afterwards.
  local tar=${1:-/root/hans_p3_v2.tar}    # runpodctl receive puts it in the current directory
  [ -f "$tar" ] || die "no bundle at $tar (runpodctl receive <code> in /root, or pass the path)"
  [ -d "$REPO/.git" ] || die "run setup first (unpack checks against the committed case list)"
  untar_tolerant "$tar" "$P3"
  echo "from this bundle: $(tar -tf "$tar" | awk -F/ '$1=="data" && $2=="static" && $3!="" {print $3}' | sort -u | tr '\n' ' ')"
  local missing=0 n=0 u
  [ -s "$DATASET/data.db" ] || { echo "MISSING $DATASET/data.db"; missing=1; }
  while read -r u; do
    n=$((n + 1))
    for f in "$DATA/static/$u/source.mp4" "$DATA/static/$u/case.json" "$DATASET/static/$u/.complete"; do
      [ -e "$f" ] || { echo "MISSING $f"; missing=1; }
    done
  done < <(uids)
  [ "$n" = 24 ] || die "p3_read.cases() gave $n cases, expected 24"
  du -sh "$DATA/static" "$DATASET"
  [ "$missing" = 0 ] || die "the bundle is incomplete (see MISSING above)"
  echo "complete: 24 cases' prepared media, $DATASET/data.db and each case's .complete"
}

# ------------------------------------------------------------------------------------------- table
table() {
  pause_watchdog
  cd "$REPO"
  # dev rows from dev.csv + data/cases/captions.csv, spare rows from the prepared media + p3_captions.csv;
  # refuses anything but 24 rows with 24 different prompts (p3_prepare.py).
  python notebooks/hans_e1/p3_prepare.py table --data-root "$DATA" --out "$STAGE/p3_cases.csv"
  to_volume "$STAGE/p3_cases.csv" "$TABLE" keep
}

# ------------------------------------------------------------------------------------------ guides
guides() {
  pause_watchdog
  cd "$REPO"
  mkdir -p "$STAGE"
  table_current
  [ -s "$DEPTH_PRO_CKPT" ] || die "no Depth Pro checkpoint: run setup"
  local u t0
  while read -r u; do
    if guide_done "$u"; then echo "have guide $u"; continue; fi   # finished guides are never rebuilt
    log "guide $u (Depth Pro + warp, ~1-2 min)"
    t0=$SECONDS
    rm -rf "$STAGE/ttm/$u"
    # Built on the container disk, then copied: the same files Phase 0 wrote (warp.mp4, warp_mask.npz, warp.json).
    "$EP" notebooks/hans_e1/warp_guide.py build --case-dir "$DATA/static/$u" --out "$STAGE/ttm/$u" \
      --checkpoint "$DEPTH_PRO_CKPT"
    to_volume "$STAGE/ttm/$u" "$GUIDES/$u"
    echo "$u: $((SECONDS - t0)) s"
  done < <(uids)
  log "rule (b) gate: a depth-scale fit at the edge of its range is replaced before any clip"
  python notebooks/hans_e1/p3_prepare.py gate --guides "$GUIDES" | tee "$P3/p3_guides_gate.txt" \
    || die "rule (b): replace the cases named above (p3_replacements.csv, re-bundle) before generating"
  echo "Session A done: stop the pod."
}

# ---------------------------------------------------------------------------------------- generate
generate() {
  cd "$REPO"
  mkdir -p "$STAGE"
  table_current
  python notebooks/hans_e1/p3_prepare.py gate --guides "$GUIDES" > "$STAGE/gate.txt" \
    || { cat "$STAGE/gate.txt"; die "rule (b) gate fails: no clip may be generated"; }
  # The registry as ttm_p2.ipynb cell 6 builds it: sha256 of the stripped prompt -> this case's guide. A clip
  # with no entry would run silently as plain ReCamMaster, so p3_prepare.py refuses a missing guide.
  python notebooks/hans_e1/p3_prepare.py registry --table "$TABLE" --guides "$GUIDES" --out "$STAGE/registry.json"
  to_volume "$STAGE/registry.json" "$REGISTRY" keep
  local common
  common="$(gen_paths) cases.table=$TABLE"
  # shellcheck disable=SC2086
  python -m vmem.experiments.run --config "${CFG[x1.0]}" --dry-run --set $common
  # shellcheck disable=SC2086
  python -m vmem.experiments.run --config "${CFG[ttm_3_7]}" --dry-run --set $common model.ttm.registry="$REGISTRY"
  # 48 clips per arm, ~9-10 h each; run.py skips clips the manifest says are done, so a rerun resumes.
  # shellcheck disable=SC2086
  python -m vmem.experiments.run --config "${CFG[x1.0]}" --yes --set $common
  # shellcheck disable=SC2086
  python -m vmem.experiments.run --config "${CFG[ttm_3_7]}" --yes --set $common model.ttm.registry="$REGISTRY"
  local a u s n=0
  for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do while read -r u; do
    [ -s "$(clip "$a" "$u" "$s")/video.mp4" ] && n=$((n + 1)) || echo "MISSING clip $a $u s$s"
  done < <(uids); done; done
  [ "$n" = 96 ] || die "$n of 96 clips"
  echo "generation complete: 96 clips"
}

# ------------------------------------------------------------------------------------------ checks
checks() {
  cd "$REPO"
  [ -s "$SAM2_SMALL" ] || die "no SAM2 small checkpoint: run setup"
  mkdir -p "$STAGE/checks"
  local a u s h name v
  # hidden frames per case from the table, as Phase 2 passed them (c.hidden_frames)
  declare -A HID
  while IFS=, read -r u h; do HID[$u]=$h; done < <(python -c "
import pandas as pd
t = pd.read_csv('$TABLE', dtype=str, keep_default_na=False)
print('\n'.join(f'{r.uid},{r.hidden_frames}' for r in t.itertuples()))")
  for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do while read -r u; do
    name="p3_${a}_${u}_s${s}"; v="$(clip "$a" "$u" "$s")/video.mp4"
    if [ -s "$CHECKS/$name.json" ]; then continue; fi
    [ -s "$v" ] || die "no clip $v"
    echo "## $name"
    "$EP" notebooks/hans_e1/tower.py --case-dir "$DATA/static/$u" --video "$v" --hidden "${HID[$u]}" \
      --checkpoint "$SAM2_SMALL" --out "$STAGE/checks/$name"
    for f in "$STAGE/checks/$name".json "$STAGE/checks/$name".csv "$STAGE/checks/${name}_masks.npz"; do
      [ -e "$f" ] && to_volume "$f" "$CHECKS/$(basename "$f")"
    done
  done < <(uids); done; done
  "$EP" notebooks/hans_e1/tower.py --summarize "$CHECKS" | tail -5
}

# ------------------------------------------------------------------------------------------- score
score() {
  cd "$REPO"
  [ -s "$DINOV3_CKPT" ] || die "DINOv3 checkpoint missing: $DINOV3_CKPT"
  mkdir -p "$STAGE" "$P3/metrics"
  # docs/evaluation.md: the volume has no POSIX locks, so data.db is read from a pod-disk copy.
  cp "$DATASET/data.db" "$STAGE/p3_data.db"
  "$EVAL_VENV/bin/persistbench" dataset register "$DATASET"
  # The replay model reads clips from <persist_root>/outputs/...: copy the 96 clip folders (with meta.json)
  # to the same layout on the container disk. Plain cp: this is the container disk.
  local a u s src dst
  for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do while read -r u; do
    src=$(clip "$a" "$u" "$s"); dst=$SCORE_ROOT/outputs/$EXP/$a/${u}_s$s
    [ -s "$src/video.mp4" ] && [ -s "$src/meta.json" ] || die "clip missing: $src (run generate)"
    [ -s "$dst/video.mp4" ] || { rm -rf "$dst"; mkdir -p "$(dirname "$dst")"; cp -r "$src" "$dst"; }
  done < <(uids); done; done
  vllm_up
  trap vllm_down EXIT
  local run
  for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
    run=$("$EP" -c "from vmem.metrics.pipeline import run_name; print(run_name('$EXP', '$a', $s))")
    if [ -s "$P3/metrics/$run/results.json" ]; then echo "have $run"; continue; fi
    # shellcheck disable=SC2046
    "$EP" -m vmem.metrics.pipeline --config "${CFG[$a]}" --condition "$a" --seed "$s" \
      --judge qwen3vl-8b-local --vlm-url "http://127.0.0.1:$VLM_PORT/v1" --dry-run --set $(score_set)
    # shellcheck disable=SC2046
    "$EP" -m vmem.metrics.pipeline --config "${CFG[$a]}" --condition "$a" --seed "$s" \
      --judge qwen3vl-8b-local --vlm-url "http://127.0.0.1:$VLM_PORT/v1" --set $(score_set)
    # keep: the container-disk copy stays. The watchdog counts a run as saved once
    # $P3/metrics/<run>/results.json exists (vmem.cloud.autostop.unsaved_results).
    [ -s "$SCORE_ROOT/metrics/$run/results.json" ] || die "no results at $SCORE_ROOT/metrics/$run"
    to_volume "$SCORE_ROOT/metrics/$run" "$P3/metrics/$run" keep
    [ -s "$P3/metrics/$run/results.json" ] || die "results.json did not reach $P3/metrics/$run"
  done; done
  vllm_down
}

# -------------------------------------------------------------------------------------------- read
read_out() {
  cd "$REPO"
  # The registered rule (p3_read.py), on the volume's copies. Tier A: never compared with tier B.
  "$EP" notebooks/hans_e1/p3_read.py --metrics "$P3/metrics" --checks "$CHECKS" --out "$STAGE/p3_verdict.txt"
  to_volume "$STAGE/p3_verdict.txt" "$P3/p3_verdict.txt" keep
}

# ---------------------------------------------------------------------------------------- watchdog
watchdog_start() {   # in the background; a crashed or finished chain leaves the GPU idle, and the pod stops
  stop_command
  rm -f "$STAGE/watchdog.pause"
  if [ -f "$STAGE/watchdog.pid" ] && kill -0 "$(cat "$STAGE/watchdog.pid")" 2>/dev/null; then
    echo "watchdog already running (pid $(cat "$STAGE/watchdog.pid"))"; return
  fi
  # persist_root=$P3: it refuses to stop while a scored run exists only on the container disk.
  watchdog_config "$P3" "$STAGE/p3_watchdog.yaml"
  # No busy marker on purpose: a hang (GPU idle) must stop the pod too. Every CPU-only stretch of the
  # chain (model load ~5 min, copies, dataset register) is far below the idle limit. TODO: verify.
  (cd "$REPO" && nohup python -m vmem.cloud.watchdog --config "$STAGE/p3_watchdog.yaml" \
     --idle-minutes "$WATCHDOG_IDLE_MIN" --interval 60 > "$STAGE/watchdog.log" 2>&1 & echo $! > "$STAGE/watchdog.pid")
  echo "watchdog started (pid $(cat "$STAGE/watchdog.pid"), idle limit $WATCHDOG_IDLE_MIN min, log $STAGE/watchdog.log)"
}

all() {
  watchdog_start
  local t0=$SECONDS
  generate
  checks
  score
  read_out
  echo "Phase 3 chain done in $(( (SECONDS - t0) / 60 )) min: $P3/p3_verdict.txt. The watchdog stops the pod" \
       "after $WATCHDOG_IDLE_MIN idle minutes (touch $STAGE/watchdog.pause to keep it)."
}

step=${1:-}
case "$step" in
  setup|table|guides|generate|checks|score|watchdog_start|all) "$step" ;;
  read) read_out ;;
  unpack) shift; unpack "$@" ;;
  *) die "usage: $0 setup | unpack [tar] | table | guides | generate | checks | score | read | all | watchdog_start" ;;
esac
