"""E2C balanced screen, counted per case (report §6.2): did downscaling (x0.1794) improve, leave unchanged or
worsen each of the 18 cases?

Rule: per case, count the seeds whose generation is in place (the `in_place` column of e2c_readout.csv, Hans's
E2 rule: present in >= half of the hidden frames and hidden IoU >= 0.15, as in Table 4's E3P readout) at x0.1794
and at x1.0. More seeds in place at x0.1794 = improved, the same number = unchanged, fewer = worse.

    python experiments/07_translation_downscaling/scripts/e2c_per_case.py \
        [--readout experiments/07_translation_downscaling/results/e2c_readout.csv] \
        [--out experiments/07_translation_downscaling/results/e2c_per_case.csv]
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
BASE, SCALED = "x1.0", "x0.1794"


def per_case(rows: list[dict]) -> list[dict]:
    """One row per case: seeds in place at x1.0 and at x0.1794, and the change."""
    cases: dict[str, dict] = {}
    for r in rows:
        if r["setting"] not in (BASE, SCALED):
            continue
        c = cases.setdefault(r["uid"], {"uid": r["uid"], "role": r["role"], "cell": r["cell"], BASE: 0, SCALED: 0})
        c[r["setting"]] += r["in_place"] == "True"
    out = []
    for c in cases.values():
        diff = c[SCALED] - c[BASE]
        change = "improved" if diff > 0 else "worse" if diff < 0 else "unchanged"
        out.append({"uid": c["uid"], "role": c["role"], "cell": c["cell"],
                    "in_place_x1.0": c[BASE], "in_place_x0.1794": c[SCALED], "change": change})
    return sorted(out, key=lambda c: (c["role"], c["cell"], c["uid"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readout", type=Path, default=RESULTS / "e2c_readout.csv")
    ap.add_argument("--out", type=Path, default=RESULTS / "e2c_per_case.csv")
    a = ap.parse_args()
    with a.readout.open(newline="") as f:
        cases = per_case(list(csv.DictReader(f)))
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    n = Counter(c["change"] for c in cases)
    print(f"{len(cases)} cases: {n['improved']} improved, {n['unchanged']} unchanged, {n['worse']} worse -> {a.out}")


if __name__ == "__main__":
    main()
