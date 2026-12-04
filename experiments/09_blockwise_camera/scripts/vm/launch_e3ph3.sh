#!/usr/bin/env bash
# E3P amendment 3 (H2 + H3: what blocks 9-14 need besides themselves) on vmem-e3m, from the worktree ~/vmem-e3ph3
# (branch model/e3p-h2-h3, 7bc56cb); copy ~/persist to the bucket; stop the VM. Adapted from launch_e3u.sh and
# launch_e3pw.sh (Shifeng, 29 Nov 2026).
#
#   nohup setsid bash ~/launch_e3ph3.sh > ~/launch_e3ph3.log 2>&1 < /dev/null &
#
# The VM stops however this ends: here at the end; the idle watchdog (15 min idle GPU) if this script is killed;
# GCP's max-run-duration (6 h) if everything else hangs.
set -uo pipefail
H=$HOME
VMEM=$H/vmem-e3ph3
CFG=$H/e3ph3_vm.yaml
BUCKET=gs://persistbench-e3m-outputs/vmem-e3m
export PATH=$H/.local/bin:$PATH
export VMEM_PERSON=Shifeng
export VMEM_STOP_COMMAND="sudo poweroff"
BASE=(paths.recammaster_repo=$H/ReCamMaster paths.models_root=$H/models paths.data_root=$H/data
      paths.persist_root=$H/persist paths.stage_root=$H/stage paths.metrics_root=$H/stage/persistbench)

stop_now() {
  echo "== $(date -u +%FT%TZ) stopping the VM: $1"
  sync
  sudo poweroff
}

run() {   # $1 config, $2 case table
  python3 -m vmem.experiments.run --config "$1" --dry-run --set "${BASE[@]}" cases.table="$2" \
    && python3 -m vmem.experiments.run --config "$1" --yes --set "${BASE[@]}" cases.table="$2"
  echo "== $(date -u +%FT%TZ) $1 exited $?"
}

upload() {
  cp "$H/launch_e3ph3.log" "$H/persist/logs/" 2>/dev/null
  if gcloud storage rsync --recursive "$H/persist" "$BUCKET"; then
    echo "== $(date -u +%FT%TZ) copied ~/persist to $BUCKET"
  else
    echo "== bucket copy failed; outputs stay on the VM disk under ~/persist"
  fi
}

cd "$VMEM" || stop_now "no $VMEM"
mkdir -p "$H/persist/logs"
echo "== $(date -u +%FT%TZ) E3P amendment 3 on vmem-e3m, vmem $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "== GPU busy, not starting"; nvidia-smi; exit 1
fi
python3 -m vmem.cloud.autostop check || stop_now "auto-stop check failed"
python3 -m vmem.cloud.autostop hold --config "$CFG" --pid $$ --label launch_e3ph3.sh
if ! pgrep -f '^[^ ]*python[^ ]* -m vmem[.]cloud[.]watchdog' >/dev/null; then
  nohup setsid python3 -m vmem.cloud.watchdog --config "$CFG" --idle-minutes 15 \
    >> "$H/persist/logs/watchdog.log" 2>&1 < /dev/null &
  echo "== idle watchdog started (15 min)"
fi

run configs/e3p_h3.yaml "$H/e3r_cases.csv"
run configs/e3p_h3_s2.yaml "$H/e3r_cases.csv"
upload
stop_now "E3P amendment 3 done"
