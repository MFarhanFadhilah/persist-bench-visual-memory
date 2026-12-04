"""hans_e1 Phase 6 smoke: the 2-case scoring dataset (PersistBench layout) for p6_smoke_colab.ipynb. CPU only, Mac.

PersistBench scores one run over every case in its dataset's data.db, so the smoke needs a dataset holding only its
2 cases. Both were Phase 3 cases, so they are taken from the Phase 3 scoring dataset (pb_p3_dataset_v2, built with
vmem.data.scoring_dataset) as they are: each case folder copied with its own .complete (which says whether it came
from the v2 PNGs or was converted from v7), then vmem.data.scoring_dataset.write_index keeps only these 2 rows of
that dataset's data.db, and vmem.data.scoring_dataset.check runs PersistBench's own loader over the result.
Nothing here reads a score: data.db is the release's metadata index.

    python experiments/08_scaling_ablations/scripts/p6/p6_smoke_dataset.py --src ~/pb_p3_dataset_v2 --out ~/pb_p6_smoke_dataset \\
        --tar ~/hans_p6_smoke_dataset.tar
    # then copy the tar to MyDrive/vmem_e3m/hans_p6_smoke_dataset.tar
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TABLE = HERE / "p6_smoke_cases_scaled.csv"
DONE = ".complete"


def cases(table: Path = TABLE) -> pd.DataFrame:
    t = pd.read_csv(table, dtype=str, keep_default_na=False)
    return t[["subset", "uid"]].reset_index(drop=True)


def build(src: Path, out: Path, cs: pd.DataFrame) -> int:
    from vmem.data.scoring_dataset import write_index

    for s, u in zip(cs.subset, cs.uid):
        a, b = Path(src) / s / u, Path(out) / s / u
        if not (a / DONE).is_file():
            raise SystemExit(f"{a} is not a finished case of the source dataset (no {DONE})")
        if not (b / DONE).is_file():
            if b.exists():
                shutil.rmtree(b)
            shutil.copytree(a, b, ignore=shutil.ignore_patterns(".DS_Store", "._*"))
        print(f"{s}/{u}: {(b / DONE).read_text().strip()}")
    return write_index(Path(src) / "data.db", out, cs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="the Phase 3 scoring dataset (pb_p3_dataset_v2)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tar", type=Path, help="also pack <out> into this tar (folder name kept)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO))
    from vmem.data.scoring_dataset import check

    cs = cases()
    n = build(a.src, a.out, cs)
    if n != len(cs):
        raise SystemExit(f"data.db has {n} usable rows, expected {len(cs)}")
    problems = check(a.out)
    for p in problems:
        print("PROBLEM", p)
    if problems:
        return 1
    if a.tar:
        with tarfile.open(a.tar, "w") as t:
            t.add(a.out, arcname=a.out.name, filter=lambda i: None if Path(i.name).name in (".DS_Store",) else i)
        print(f"-> {a.tar} ({a.tar.stat().st_size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
