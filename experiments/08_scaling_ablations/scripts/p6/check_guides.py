"""hans_e1 Phase 6, replacement rule (b), as registered: a case is replaced if its guide's depth-scale fit
(warp.json) is at the edge of its range, or its depth_scale differs from the draw's s by more than 5%.

Reads only warp.json (input-only) and the draw's s (p6_selection.csv / p6_spares.csv), for the cases in build
order (replacements from p6_replacements.csv in their slots; replaced cases left out). Writes one row per case to
--out (rewritten on every call); cases without a finished guide are 'pending'.

    python experiments/08_scaling_ablations/scripts/p6/check_guides.py --guides ~/hans_e1_runpod/p6/data/ttm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TOL = 0.05


def order() -> list[tuple[str, int, str, float]]:
    """(role, rank, uid, draw s) in build order: the selection with each replaced case swapped for its replacement
    (p6_replacements.csv) in the same slot, then the spares not used as replacements. Replaced cases are left out."""
    sel = pd.read_csv(HERE / "p6_selection.csv").sort_values("rank")
    sp = pd.read_csv(HERE / "p6_spares.csv").sort_values("rank")
    rep_path = HERE / "p6_replacements.csv"
    rep = pd.read_csv(rep_path) if rep_path.is_file() else pd.DataFrame(columns=["uid", "replaced_by"])
    swap = dict(zip(rep.uid, rep.replaced_by))
    s_of = {**dict(zip(sel.uid, sel.s)), **dict(zip(sp.uid, sp.s))}
    out = [("selection", r.rank, swap.get(r.uid, r.uid), s_of[swap.get(r.uid, r.uid)]) for r in sel.itertuples()]
    used = set(swap.values())
    out += [("spare", r.rank, r.uid, r.s) for r in sp.itertuples() if r.uid not in used]
    assert len({u for _, _, u, _ in out}) == len(out)
    return out


def gate(guides: Path) -> pd.DataFrame:
    rows = []
    for role, rank, uid, s in order():
        w = Path(guides) / uid / "warp.json"
        row = {"role": role, "rank": rank, "uid": uid, "draw_s": s, "guide_s": None, "ratio": None,
               "scale_at_edge": None, "rule_b": "pending"}
        if w.is_file():
            j = json.loads(w.read_text())
            ratio = j["depth_scale"] / s
            row.update(guide_s=j["depth_scale"], ratio=round(ratio, 4), scale_at_edge=bool(j["scale_at_edge"]))
            row["rule_b"] = "REPLACE" if row["scale_at_edge"] or abs(ratio - 1) > TOL else "ok"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    home = Path("~").expanduser()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--guides", type=Path, default=home / "hans_e1_runpod" / "p6" / "data" / "ttm")
    ap.add_argument("--out", type=Path, default=home / "e3m_results" / "p6" / "guides_gate.csv")
    ap.add_argument("--order", action="store_true", help="only print the build order (uids, one per line)")
    a = ap.parse_args(argv)
    if a.order:
        print("\n".join(u for _, _, u, _ in order()))
        return 0
    g = gate(a.guides)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(a.out, index=False)
    print(g.to_string(index=False))
    c = g.rule_b.value_counts().to_dict()
    print(f"rule (b): {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
