"""Write one spend record (playbook §7 "Spend controls").

On a pod (default): written to /workspace/logs/spend/<id>.json.
Off a pod (e.g. the monthly storage charge): use --to-repo, which writes to
logs/spend_manual/<id>.json in the repo; commit it.

    python scripts/log_spend.py --hours 1.4 --what "E0 cases 1-3"
    python scripts/log_spend.py --kind storage --usd 2.10 --what "volume Oct" --to-repo
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem import runlog  # noqa: E402
from vmem.storage import write_json, write_json_to_volume  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, help="billed pod hours (from the RunPod console, incl. idle)")
    ap.add_argument("--usd-per-hour", type=float, default=None, help="pod rate from the RunPod console")
    ap.add_argument("--usd", type=float, help="total dollars, overrides hours x rate")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--kind", default="gpu", choices=["gpu", "storage", "other"])
    ap.add_argument("--what", default=None, help="what ran")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--person", default=runlog.person())
    ap.add_argument("--persist-root", default="/workspace")
    ap.add_argument("--to-repo", action="store_true")
    a = ap.parse_args()

    if a.person in ("", "unknown"):
        sys.exit("VMEM_PERSON is not set: export VMEM_PERSON=<your name> (or pass --person)")
    if a.hours is None and a.usd is None:
        a.hours = float(input("Billed pod hours for this session (RunPod console): "))
    if a.usd is None and a.usd_per_hour is None:
        a.usd_per_hour = float(input("Pod rate in $/h (RunPod console; RTX 4090 was 0.89): "))
    if a.what is None:
        a.what = input("What ran: ")
    if a.gpu is None and a.kind == "gpu":
        try:
            import torch
            a.gpu = torch.cuda.get_device_name(0)
        except Exception:
            a.gpu = "unknown"
    usd = a.usd if a.usd is not None else round(a.hours * a.usd_per_hour, 2)
    sid = f"{a.date}_{dt.datetime.now().strftime('%H%M%S')}_{a.person}_{a.kind}"
    rec = {"session_id": sid, "date": a.date, "person": a.person, "kind": a.kind, "gpu_type": a.gpu,
           "hours": a.hours, "usd_per_hour": a.usd_per_hour if a.usd is None else None, "usd": usd,
           "what_ran": a.what, "pod_id": runlog.pod_id() if a.kind == "gpu" else None}
    if a.to_repo:
        p = write_json(ROOT / "logs" / "spend_manual" / f"{sid}.json", rec)
    else:
        p = write_json_to_volume(runlog.spend_dir(a.persist_root) / f"{sid}.json", rec, "/root/stage")
    print(f"Logged ${usd:.2f} -> {p}")


if __name__ == "__main__":
    main()
