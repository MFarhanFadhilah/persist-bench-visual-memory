# logs/

Generated, committed CSVs — do not edit by hand; rebuild with
`python scripts/merge_logs.py` (on a pod, or anywhere `/workspace` is mounted).

- `manifest.csv` — one row per generated clip (playbook §8 columns + extras).
  Source: `/workspace/logs/manifest/<run_id>.json`, written by the runner.
- `spend_log.csv` — one row per pod session or manual charge (§7).
  Sources: `/workspace/logs/spend/*.json` (`scripts/log_spend.py` on a pod)
  and `logs/spend_manual/*.json` (`--to-repo`, e.g. the storage charge).

Why per-record files: the global volume has no file locking (last write
wins) and charges per request, so nothing appends to a shared file.
