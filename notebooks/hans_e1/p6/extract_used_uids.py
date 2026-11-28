"""hans_e1 Phase 6, one-off: uid-only copies of the earlier lists that carry score columns.

Each file is read with pandas usecols=["uid"]: no other column is loaded, and nothing but counts is printed.
draw_p6.py reads only the resulting p6/used_uids/<name>.txt (one uid per line, sorted, unique), never the CSVs.

    python notebooks/hans_e1/p6/extract_used_uids.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HANS_E1 = HERE.parent
OUT = HERE / "used_uids"
# <name>.txt <- notebooks/hans_e1/<csv>; draw_p6.USED_UID_LISTS must list the same names
SOURCES = {
    "e2c_selection": "e2c_selection.csv",
    "short_path_failures": "short_path_failures.csv",
    "step5b_screen": "step5_results/step5b_screen.csv",
}


def extract(src: Path, dst: Path) -> int:
    uids = pd.read_csv(src, usecols=["uid"], dtype=str, keep_default_na=False)["uid"]
    keep = sorted({u.strip() for u in uids if u.strip()})
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(f"{u}\n" for u in keep))
    return len(keep)


def main(root: Path = HANS_E1, out: Path = OUT) -> int:
    for name, rel in SOURCES.items():
        n = extract(root / rel, out / f"{name}.txt")
        print(f"{rel} -> {(out / f'{name}.txt').relative_to(root)}: {n} uids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
