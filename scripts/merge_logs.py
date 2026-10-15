"""Merge per-run / per-session JSON records into committed CSVs.

    python scripts/merge_logs.py [--persist-root /workspace]

Reads  /workspace/logs/manifest/*.json, /workspace/logs/spend/*.json and
       logs/spend_manual/*.json (repo)
Writes logs/manifest.csv, logs/spend_log.csv (repo) and prints the budget
       against the hard cap and the weekly phase caps.
Safe to rerun any time: the CSVs are always rebuilt from the records.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem import runlog  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persist-root", default="/workspace")
    a = ap.parse_args()
    if not Path(a.persist_root).exists():
        print(f"{a.persist_root} not found; merging repo-side records only")
    res = runlog.merge(a.persist_root, ROOT / "logs")
    manual = []
    for p in sorted((ROOT / "logs" / "spend_manual").glob("*.json")):
        manual.append(json.loads(p.read_text()))
    spend = sorted(res["spend"] + manual, key=lambda r: (r.get("date") or "", r.get("session_id") or ""))
    runlog._write_csv(ROOT / "logs" / "spend_log.csv", spend, runlog.SPEND_COLUMNS)

    m = res["manifest"]
    done = [r for r in m if r.get("status") == "done"]
    print(f"Manifest: {len(m)} records ({len(done)} done, {len(m) - len(done)} failed) -> logs/manifest.csv")
    gpu_min = sum(float(r.get("minutes") or 0) for r in m)
    print(f"Generation time logged: {gpu_min:.0f} min (excludes model load and idle; spend log is authoritative)")
    print(f"Spend: {len(spend)} records -> logs/spend_log.csv")
    print(runlog.budget_report(spend))


if __name__ == "__main__":
    main()
