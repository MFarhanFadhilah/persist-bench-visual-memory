#!/usr/bin/env bash
# The whole ablation sweep in one command, on a pod that `bash /workspace/setup.sh` has prepared.
#
#   bash scripts/first_ablation.sh                      # plan only: cost + disk, no GPU touched
#   bash scripts/first_ablation.sh --go                 # generate, then rank the blocks
#   bash scripts/first_ablation.sh --go --auto-stop     # ... and stop the pod when it ends
#
# It is resumable: re-run the same command and finished clips are skipped (the manifest on the
# volume says which are done), so a stopped pod costs at most the clip in progress.
#
# What it does, in order:
#   1. pre-flight   - cost against compute.max_usd, disk against both filesystems, inputs present
#   2. generate     - baseline + one condition per ablated block, through vmem.experiments.run
#   3. rank         - PSNR/SSIM against the baseline over each case's own memory segment
#                     (Stable Flow's criterion; whether a block carries *memory* needs the scores,
#                     which is a separate step: python -m vmem.metrics.pipeline)
#   4. session      - spend record, merge logs, push, remind you to stop the pod
#
# --auto-stop stops the pod VMEM_IDLE_MINUTES (default 10) after this script ends, however it ends:
# finished, failed, or killed with its terminal. Without VMEM_STOP_COMMAND it refuses to start.
#
# Nothing here needs the metric stack, a judge or the PersistBench dataset. Scoring comes after.
set -euo pipefail

CONFIG=${VMEM_CONFIG:-configs/e1_blocks.yaml}
IDLE_MINUTES=${VMEM_IDLE_MINUTES:-10}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GO=0
AUTO_STOP=0
EXTRA=()
HOURS=""
WHAT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --go)        GO=1; shift ;;
    --auto-stop) AUTO_STOP=1; shift ;;
    --config)    CONFIG=$2; shift 2 ;;
    --hours)     HOURS=$2; shift 2 ;;
    --what)      WHAT=$2; shift 2 ;;
    --help|-h)   sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)           EXTRA+=("$1"); shift ;;   # passed through to vmem.experiments.run, e.g. --set
  esac
done

cd "$REPO"

cfg() {  # one value of the resolved config, e.g. `cfg paths.persist_root`
  python -c "
import sys
sys.path.insert(0, '.')
from vmem.config import load_config
value = load_config('$CONFIG')
for key in '$1'.split('.'):
    value = value[key]
print(value)
"
}

echo "== config: $CONFIG"
git rev-parse --short HEAD >/dev/null 2>&1 && echo "== vmem: $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"

# ---------------------------------------------------------------- 1. pre-flight
echo
echo "== Pre-flight (no GPU work): cost, disk, inputs"
python -m vmem.experiments.run --config "$CONFIG" --dry-run --plan-scoring "${EXTRA[@]+"${EXTRA[@]}"}"
if [ "$AUTO_STOP" -eq 1 ] && ! python -m vmem.cloud.autostop check && [ "$GO" -eq 1 ]; then
  exit 1   # refuse now, rather than find out at the end from an idle GPU that is still billing
fi

if [ "$GO" -eq 0 ]; then
  echo
  echo "Plan only. Re-run with --go to generate:"
  echo "  bash scripts/first_ablation.sh --config $CONFIG --go --auto-stop"
  exit 0
fi

# ---------------------------------------------------------------- auto-stop
# The idle watchdog does the stopping. This script holds a busy marker for its own pid, so the
# watchdog leaves the pod alone while any step runs - loading the model, generating, ranking - and
# stops it once the script is gone, however it went.
if [ "$AUTO_STOP" -eq 1 ]; then
  python -m vmem.cloud.autostop hold --config "$CONFIG" --pid $$ --label "first_ablation.sh"
  # Anchored to the interpreter, so a wrapper whose command line merely mentions the watchdog
  # (`bash -c "..."`, a tmux session) is not taken for one and the pod is not left without it.
  if pgrep -f '^[^ ]*python[^ ]* -m vmem[.]cloud[.]watchdog' >/dev/null; then
    echo "== Idle watchdog already running"
  else
    WATCHLOG=$(cfg paths.persist_root)/logs/watchdog.log
    mkdir -p "$(dirname "$WATCHLOG")"
    nohup setsid python -m vmem.cloud.watchdog --config "$CONFIG" --idle-minutes "$IDLE_MINUTES" \
      >>"$WATCHLOG" 2>&1 </dev/null &
    echo "== Idle watchdog started: it stops the pod $IDLE_MINUTES min after this script ends ($WATCHLOG)"
  fi
fi

# ---------------------------------------------------------------- 2. generate
echo
echo "== Generate (resumable; re-run this same command to continue)"
python -m vmem.experiments.run --config "$CONFIG" --yes "${EXTRA[@]+"${EXTRA[@]}"}"

# ---------------------------------------------------------------- 3. rank
echo
echo "== Rank the blocks by how far their removal moved the output"
VOLUME_LOGS=$(cfg paths.persist_root)/logs
mkdir -p logs "$VOLUME_LOGS"
RANK=$VOLUME_LOGS/$(cfg experiment)_rank.csv   # on the volume: a stop clears the pod disk, repo included
if python -m vmem.analysis.ablation --config "$CONFIG" --out "$RANK"; then
  cp "$RANK" logs/                              # the copy end_session.sh commits
else
  echo "ranking failed; the clips are safe on the volume. Re-run just this step with:"
  echo "  python -m vmem.analysis.ablation --config $CONFIG"
fi

# ---------------------------------------------------------------- 4. session
echo
if [ -n "$HOURS" ]; then
  bash scripts/end_session.sh --hours "$HOURS" --what "${WHAT:-ablation sweep from $CONFIG}"
else
  echo "== Done. To close the session (spend record, merge logs, push):"
  echo "   bash scripts/end_session.sh --hours <billed hours> --what \"ablation sweep: $CONFIG\""
fi
echo
echo "Then, when the metric stack is ready, score the conditions you care about:"
echo "   python -m vmem.metrics.pipeline --config $CONFIG --condition baseline --judge qwen3vl-8b-local"
echo
if [ "$AUTO_STOP" -eq 1 ]; then
  echo "*** The idle watchdog stops this pod about $IDLE_MINUTES min from now. To keep it up:"
  echo "    touch $(cfg paths.stage_root)/watchdog.pause ***"
else
  echo "*** STOP THE POD in the console. ***"
fi
