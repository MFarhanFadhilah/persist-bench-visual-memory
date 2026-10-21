"""Run manifest and spend log (playbook §7, §8).

One JSON file per record on the volume, merged into CSVs later:

    /workspace/logs/manifest/<run_id>.json      one per generated clip
    /workspace/logs/spend/<session_id>.json     one per pod session
    /workspace/logs/sessions/<session_id>.json  one per runner process

``scripts/merge_logs.py`` turns these into ``logs/manifest.csv`` and
``logs/spend_log.csv`` in the repo, which are committed.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import socket
from pathlib import Path

# Columns required by playbook §8, plus a few that make debugging possible.
MANIFEST_COLUMNS = [
    "run_id", "case_uid", "subset", "split", "experiment", "condition", "seed",
    "steps", "config_hash", "gpu_type", "minutes", "cost_usd", "scorer_tier",
    "output_path", "status",
    # extras
    "early_stop_step", "peak_vram_gb", "pod_id", "session_id", "person",
    "git_commit", "recammaster_commit", "started_at", "finished_at", "error",
]

SPEND_COLUMNS = [
    "session_id", "date", "person", "kind", "gpu_type", "hours", "usd_per_hour",
    "usd", "what_ran", "pod_id",
]

# Playbook §7 phase caps (USD). Week boundaries are inclusive end dates.
PHASE_CAPS = [
    ("Week 1", dt.date(2026, 10, 15), dt.date(2026, 10, 21), 5.00),
    ("Week 2", dt.date(2026, 10, 22), dt.date(2026, 10, 28), 6.00),
    ("Week 3", dt.date(2026, 10, 29), dt.date(2026, 11, 4), 3.50),
    ("Week 4", dt.date(2026, 11, 5), dt.date(2026, 11, 11), 4.50),
]
HARD_CAP_USD = 20.00


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def pod_id() -> str:
    return os.environ.get("RUNPOD_POD_ID", socket.gethostname())


def person() -> str:
    return os.environ.get("VMEM_PERSON", "unknown")


def make_run_id(experiment: str, condition: str, uid: str, seed: int) -> str:
    def safe(s):
        return str(s).replace("/", "-").replace(" ", "_")

    return f"{safe(experiment)}__{safe(condition)}__{safe(uid)}__s{seed}"


def manifest_dir(persist_root: str | Path) -> Path:
    return Path(persist_root) / "logs" / "manifest"


def spend_dir(persist_root: str | Path) -> Path:
    return Path(persist_root) / "logs" / "spend"


def sessions_dir(persist_root: str | Path) -> Path:
    return Path(persist_root) / "logs" / "sessions"


def is_done(persist_root: str | Path, run_id: str) -> bool:
    p = manifest_dir(persist_root) / f"{run_id}.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "done"
    except Exception:
        return False


def _read_records(folder: Path) -> list[dict]:
    rows = []
    if not folder.exists():
        return rows
    for p in sorted(folder.glob("*.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except Exception as e:  # half-synced file on the volume
            print(f"[merge] skipping unreadable {p.name}: {e}")
    return rows


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted({k for r in rows for k in r} - set(columns))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns + extra, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def merge(persist_root: str | Path, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    manifest = _read_records(manifest_dir(persist_root))
    manifest.sort(key=lambda r: (r.get("started_at") or "", r.get("run_id") or ""))
    spend = _read_records(spend_dir(persist_root))
    spend.sort(key=lambda r: (r.get("date") or "", r.get("session_id") or ""))
    _write_csv(out_dir / "manifest.csv", manifest, MANIFEST_COLUMNS)
    _write_csv(out_dir / "spend_log.csv", spend, SPEND_COLUMNS)
    return {"manifest": manifest, "spend": spend}


def budget_report(spend: list[dict]) -> str:
    total = sum(float(r.get("usd") or 0) for r in spend)
    lines = [f"Total spend: ${total:.2f} of ${HARD_CAP_USD:.2f} hard cap "
             f"(${HARD_CAP_USD - total:.2f} left)"]
    for name, start, end, cap in PHASE_CAPS:
        s = sum(float(r.get("usd") or 0) for r in spend
                if start <= dt.date.fromisoformat(str(r.get("date"))[:10]) <= end)
        flag = "  <-- OVER CAP, needs team agreement" if s > cap else ""
        lines.append(f"  {name} ({start}..{end}): ${s:.2f} / ${cap:.2f}{flag}")
    return "\n".join(lines)
