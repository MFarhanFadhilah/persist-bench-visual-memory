#!/usr/bin/env bash
# Run before stopping a pod:
#   1. writes this session's spend record (one file, on the volume);
#   2. merges all per-run / per-session records into logs/*.csv in the repo;
#   3. commits and pushes logs/ (the repo on /root is wiped on terminate).
#
#   bash scripts/end_session.sh --hours 1.4 --what "E0 cases 1-3"
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/log_spend.py "$@"
git pull -q --rebase --autostash || echo "WARN: git pull failed; merging anyway"
python scripts/merge_logs.py
git add logs/
if git diff --cached --quiet; then
  echo "No log changes to commit."
else
  git commit -q -m "logs: session $(date -u +%Y-%m-%dT%H:%MZ) ${VMEM_PERSON:-}"
  git push -q && echo "Pushed logs." || echo "WARN: push failed. Push before terminating, or rerun merge_logs.py later (records stay on the volume)."
fi
echo
echo ">>> STOP OR TERMINATE THE POD NOW in the RunPod console. An idle 4090 overnight is ~\$7. <<<"
