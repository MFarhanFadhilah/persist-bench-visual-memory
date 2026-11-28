"""hans_e2 E2-S (drafts/E2-S.md; NOT registered yet): slots, case tables, scaled cameras, check, guide registry.

hans_e1/p6/p6_prepare.py, loaded read-only and pointed at E2-S's files (its functions unchanged). Differences:
  - files under notebooks/hans_e2/e2s/ (e2s_selection.csv, e2s_spares.csv, e2s_replacements.csv, e2s_captions.csv
    -> e2s_slots.csv, e2s_cases.csv, e2s_cases_scaled.csv); scaled cameras under <data>/e2s_scaled/<uid>/;
  - 40 cases in 4 generation blocks of 10 slots; slots carry factor_side;
  - the factor is min(1, 15 / z_input): check() replaces p6's "factor = 15 / z_input" test with that one;
  - hidden frames are PersistBench's (input label < 0.3, <data>/static/<uid>/visibility_dict.npy): check() requires
    every table's hidden_frames (what tower.py and the sheets use) to be exactly that set, as one range.

    python notebooks/hans_e2/e2s/e2s_prepare.py slots | table --data-root D | scaled --data-root D | check --data-root D
    python notebooks/hans_e2/e2s/e2s_prepare.py registry --data-root D --out <stage>/ttm_registry_e2s.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e1 import load  # noqa: E402

pp = load("p6/p6_prepare.py")
N_CASES = 40
pp.SELECTION, pp.SPARES = HERE / "e2s_selection.csv", HERE / "e2s_spares.csv"
pp.REPLACEMENTS, pp.CAPTIONS = HERE / "e2s_replacements.csv", HERE / "e2s_captions.csv"
pp.SLOTS, pp.TABLE, pp.SCALED = HERE / "e2s_slots.csv", HERE / "e2s_cases.csv", HERE / "e2s_cases_scaled.csv"
pp.SCALED_DIR = "e2s_scaled"
pp.N_CASES = N_CASES
pp.BLOCKS = ((1, 10), (11, 20), (21, 30), (31, 40))
pp.PROMPT_SOURCE = "notebooks/hans_e2/e2s/e2s_captions.csv (drafted by Claude Code from input frames, reviewed by Hans)"
P6_FACTOR_PROBLEM = "slots: factor is not 15 / z_input"
_p6_slots, _p6_check = pp.slots, pp.check


def slots(selection, spares, replacements, include_unused=False):
    t = _p6_slots(selection, spares, replacements, include_unused)
    side = pd.concat([selection, spares]).set_index("uid")["factor_side"]
    t["factor_side"] = [side[u] for u in t["uid"]]
    return t


def check(data_root, slot_table, table, scaled) -> list[str]:
    problems = [p for p in _p6_check(data_root, slot_table, table, scaled) if p != P6_FACTOR_PROBLEM]
    use = pp.in_use(slot_table)
    want = np.minimum(1.0, pp.D_ASSUMED / use["z_input"].astype(float))
    if not np.allclose(use["factor"].astype(float), want, rtol=1e-5):
        problems.append("slots: factor is not min(1, 15 / z_input)")
    side = np.where(use["z_input"].astype(float) > pp.D_ASSUMED, "shrink", "unchanged")
    if list(use["factor_side"]) != list(side):
        problems.append("slots: factor_side does not follow z_input > 15")
    from vmem.data.matching import model_indices
    from vmem.data.visibility import view0
    for r in table.itertuples():
        v = view0(Path(data_root) / "static" / r.uid / "visibility_dict.npy")
        pb = set(np.flatnonzero(v[model_indices(len(v))] < 0.3).tolist())
        a, _, b = str(r.hidden_frames).partition("-")
        got = set(range(int(a), int(b or a) + 1)) if r.hidden_frames else set()
        if got != pb:
            problems.append(f"{r.uid}: hidden_frames {r.hidden_frames} is not PersistBench's label < 0.3 set")
    return problems


pp.slots, pp.check = slots, check

if __name__ == "__main__":
    sys.exit(pp.main())
