#!/usr/bin/env python3
"""Write a case table whose prompts are the team's captions (H2), for a run before they reach dev.csv.

    python scripts/case_table_with_captions.py --captions captions.csv --out /content/e3m_cases.csv \
        --uids People_Blogs_r9Cw76zHxLY_0000140_obj_0001 Travel_Events_6qYUTQMay3Q_0000132_obj_0002

``vmem.data.prepare`` copies reviewed captions into the committed tables' ``prompt`` once H2's review
is done, and ``vmem.experiments.run`` refuses an empty prompt until then. This bridges the gap for one
run, without a second way to choose cases: the rows are ``dev.csv``'s own, only ``prompt`` is filled -
from ``caption_final`` where the review has set it, else ``caption_raw`` - and ``prompt_source`` says
which. Every clip's ``meta.json`` records the prompt it was generated with. Refuses a uid that is not in
the table or has no caption, rather than run it with an empty or guessed prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _text(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def with_captions(table: pd.DataFrame, captions: pd.DataFrame, uids: list[str]) -> pd.DataFrame:
    """The rows of ``table`` for ``uids``, in that order, with ``prompt`` from ``captions``."""
    missing = [u for u in uids if u not in set(table.uid)]
    if missing:
        raise ValueError(f"not in the case table: {missing}")
    rows = table.set_index("uid").loc[uids].reset_index()
    caps = captions.set_index("uid")
    prompts, sources = [], []
    for uid in uids:
        if uid not in caps.index:
            raise ValueError(f"{uid}: no caption in the captions table")
        final = _text(caps.at[uid, "caption_final"]) if "caption_final" in caps.columns else ""
        raw = _text(caps.at[uid, "caption_raw"])
        if final:
            prompts.append(final)
            sources.append("caption_final")
        elif raw:
            prompts.append(raw)
            sources.append("caption_raw (not yet reviewed by all three)")
        else:
            raise ValueError(f"{uid}: caption is empty")
    rows["prompt"] = prompts
    rows["prompt_source"] = sources
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=str(ROOT / "data" / "cases" / "dev.csv"))
    ap.add_argument("--captions", required=True, help="data/cases/captions.csv from the data/captions branch")
    ap.add_argument("--uids", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = with_captions(pd.read_csv(args.table), pd.read_csv(args.captions), args.uids)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    for r in rows.itertuples():
        digest = hashlib.sha256(r.prompt.encode()).hexdigest()[:12]
        print(f"{r.uid}: {len(r.prompt.split())} words, sha256 {digest}, from {r.prompt_source}")
        print(f"    {r.prompt[:120]}...")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
