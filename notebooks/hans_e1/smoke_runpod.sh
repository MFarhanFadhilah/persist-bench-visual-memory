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

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=notebooks/hans_e1/runpod_common.sh
source "$HERE/runpod_common.sh"           # REPO, VOL, MODELS, STAGE, envs, to_volume, hf_to_volume, vLLM, ...
SMOKE=$VOL/smoke                      # the unpacked bundle + everything this test keeps
SCORE_ROOT=/root/smoke_score          # container-disk persist_root for scoring (see score())
EXP=hans_e1_smoke                     # new experiment name: nothing under hans_e1_ttm_p2 is touched
EL2=Science_Technology_el2VkHe_wEI_0000014_obj_0005
SIXQ=Travel_Events_6qYUTQMay3Q_0000132_obj_0002
TIMINGS=$SMOKE/timings.csv
timing() { mkdir -p "$SMOKE"; [ -f "$TIMINGS" ] || echo "step,item,seconds" > "$TIMINGS"; echo "$1,$2,$3" >> "$TIMINGS"; }

gen_paths() {   # the --set paths shared by generation runs (same keys as ttm_p2.ipynb cell 6)
  echo "paths.recammaster_repo=$RCM paths.models_root=$MODELS paths.data_root=$SMOKE/data" \
       "paths.persist_root=$SMOKE paths.stage_root=$STAGE paths.metrics_root=$STAGE/persistbench"
}

# ------------------------------------------------------------------------------------------- 1
setup() { setup_base; }

# ------------------------------------------------------------------------------------------- 2
unpack() {
  local tar=${1:-/root/hans_smoke.tar}     # runpodctl receive puts it in the current directory
  [ -f "$tar" ] || die "no bundle at $tar (runpodctl receive <code> in /root, or pass the path)"
  untar_tolerant "$tar" "$SMOKE"          # tolerates the volume's chmod/utime refusals (runpod_common.sh)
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
  stop_command                            # VMEM_STOP_COMMAND from RUNPOD_POD_ID (runpod_common.sh)
  vllm_down
  watchdog_config "$SMOKE" "$STAGE/smoke_watchdog.yaml"
  echo "The pod should stop about 2 min after the GPU goes idle. Ctrl-C to abort."
  cd "$REPO" && python -m vmem.cloud.watchdog --config "$STAGE/smoke_watchdog.yaml" --idle-minutes 2 --interval 15
}

step=${1:-}
case "$step" in
  setup|gen_timing|score|report|watchdog) "$step" ;;
  unpack) shift; unpack "$@" ;;
  *) die "usage: $0 setup | unpack [tar] | gen_timing | score | report | watchdog" ;;
esac
