#!/usr/bin/env bash
# hans_e1 Phase 6, checklist step 6: Time-to-Move guides for the 20 drawn cases and the 6 spares, in rank order
# (selection 1-20 with any replacement from p6_replacements.csv in its slot, then the unused spares; replaced cases
# are not built), on the Mac (MPS fp32, as the depth job that fitted the draw's s).
# Runs alongside media prep: each pass builds a guide only where <data>/static/<uid>/case.json exists (prepare_case
# writes it last, so the media are complete) and no warp.json exists yet; then sleeps 60 s and repeats until all 26
# are built. A case that fails twice is given up (logged). The loop also stops if a pass finds cases still without
# media while p6_media.py is no longer running (their media failed: replacement rule (a)).
# After each guide, replacement rule (b) is re-checked for all cases (p6/check_guides.py -> ~/e3m_results/p6/guides_gate.csv).
#
#   bash experiments/08_scaling_ablations/scripts/p6/build_guides.sh          # starts itself detached (nohup caffeinate -i), prints the PID
#   bash experiments/08_scaling_ablations/scripts/p6/build_guides.sh --run    # the loop itself (what the detached process runs)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
PY="${PY:-$REPO/.venv/bin/python}"
DATA="${DATA:-$HOME/hans_e1_runpod/p6/data}"
CKPT="${CKPT:-$HOME/e3m_results/p4/tools/ml-depth-pro/checkpoints/depth_pro.pt}"
LOG="${LOG:-$HOME/e3m_results/p6/guides.log}"
WAIT="${WAIT:-60}"

if [[ "${1:-}" != "--run" ]]; then
  mkdir -p "$(dirname "$LOG")"
  nohup caffeinate -i bash "$0" --run >> "$LOG" 2>&1 & disown
  echo "started PID $! -> $LOG"
  exit 0
fi

cd "$REPO" || exit 1
uids=$("$PY" "$HERE/check_guides.py" --order)       # replacements in their slots, replaced cases left out
n=$(echo "$uids" | wc -l | tr -d ' ')
FAILS="$DATA/ttm/.fails"; mkdir -p "$FAILS"      # one line per failed attempt (bash 3.2: no assoc arrays)
nfail() { [[ -f "$FAILS/$1" ]] && wc -l < "$FAILS/$1" | tr -d " " || echo 0; }
echo "[$(date '+%F %T')] guides for $n cases -> $DATA/ttm (device mps), pass every ${WAIT}s (PID $$)"
while true; do
  built=0; waiting=0; given_up=0
  i=0
  for u in $uids; do
    i=$((i + 1))
    out="$DATA/ttm/$u"
    [[ -f "$out/warp.json" ]] && { built=$((built + 1)); continue; }
    if [[ "$(nfail "$u")" -ge 2 ]]; then given_up=$((given_up + 1)); continue; fi
    if [[ ! -f "$DATA/static/$u/case.json" ]]; then waiting=$((waiting + 1)); continue; fi
    t0=$(date +%s)
    echo "[$(date '+%F %T')] [$i/$n] $u: building"
    if "$PY" "$HERE/build_guide_mps.py" --case-dir "$DATA/static/$u" --out "$out" --checkpoint "$CKPT"; then
      echo "[$(date '+%F %T')] [$i/$n] $u: built in $(( $(date +%s) - t0 )) s"
      built=$((built + 1))
    else
      echo x >> "$FAILS/$u"
      echo "[$(date '+%F %T')] [$i/$n] $u: FAILED ($(nfail "$u")/2) after $(( $(date +%s) - t0 )) s"; rm -rf "$out"
    fi
    "$PY" "$HERE/check_guides.py" --guides "$DATA/ttm" | tail -1
  done
  echo "[$(date '+%F %T')] pass: $built/$n built, $waiting waiting for media, $given_up given up"
  if [[ $((built + given_up)) -ge $n ]]; then break; fi
  if [[ $waiting -gt 0 ]] && ! pgrep -f "p6/p6_media.py" > /dev/null; then
    echo "[$(date '+%F %T')] $waiting case(s) have no media and p6_media.py is not running: stopping (rule (a))"
    break
  fi
  sleep "$WAIT"
done
echo "[$(date '+%F %T')] done"
"$PY" "$HERE/check_guides.py" --guides "$DATA/ttm"
