#!/usr/bin/env bash
# Run before stopping a pod:
#   1. writes this session's spend record (one file, on the volume);
#   2. merges all per-run / per-session records into logs/*.csv in the repo;
#   3. commits logs/ to a new logs/<person>-<time> branch and pushes it
#      (the repo on /root is wiped on terminate). main is protected: the
#      logs reach it only when the repo owner merges the pull request.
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
  STAMP=$(date -u +%Y-%m-%dT%H%MZ)
  LOG_BRANCH="logs/${VMEM_PERSON:-pod}-$STAMP"
  BASE=$(git rev-parse --abbrev-ref HEAD)
  git switch -q -c "$LOG_BRANCH"
  git commit -q -m "logs: session $STAMP ${VMEM_PERSON:-}"
  if git push -q -u origin "$LOG_BRANCH"; then
    echo "Pushed $LOG_BRANCH. Open the pull request for review:"
    echo "  https://github.com/${VMEM_REPO:-<owner>/<repo>}/compare/$BASE...$LOG_BRANCH?expand=1"
  else
    echo "WARN: push failed. Push before terminating, or rerun merge_logs.py later (records stay on the volume)."
  fi
  git switch -q "$BASE"
fi
echo
echo ">>> STOP OR TERMINATE THE POD NOW in the RunPod console. An idle 4090 overnight is ~\$7. <<<"
