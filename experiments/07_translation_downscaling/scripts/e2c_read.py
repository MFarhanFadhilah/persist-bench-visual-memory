"""hans_e1 E2C read-out: which camera setting keeps the object in place on the clean cases, applied as registered.

E2C = E2's question on cases chosen by select_cases.py (start_overlap >= 0.5, static, spread over path length and
direction; PREREG.md "E2C"). Reads tower.py's <name>.json (name = e2c_<setting>_<uid>_s<seed>) and the case table's
``role`` column (failure / kept):
  - a clip-seed is "in place" if present_hidden >= 0.5 and iou_hidden >= 0.15 (as E2);
  - a setting HELPS if, over the failure clip-seeds, it has at least ceil(25% of them) more in place than x1.0
    (12 failures x 2 seeds = 24 -> +6; E2's bar was +4 of 15);
  - it does NO HARM if, over the kept clip-seeds, it has at most one fewer in place than x1.0 and their mean
    iou_hidden is >= 90% of x1.0's;
  - among settings that pass both, the one with the most failure clip-seeds in place goes to full runs; on a tie,
    fwd0.1794 (it changes less of the requested camera).
Also prints, without a rule, in-place counts per selection cell (path bin x direction).

    python experiments/07_translation_downscaling/scripts/e2c_read.py --checks <drive>/hans_e1_e2c_checks --cases experiments/07_translation_downscaling/scripts/e2c_cases.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

SETTINGS = ["x1.0", "x0.1794", "fwd0.1794"]
TIE_PREFERENCE = "fwd0.1794"
SEEDS = [0, 1]
PRESENT, IOU = 0.5, 0.15
HELPS_SHARE = 0.25
KEPT_SLACK, KEPT_IOU_SHARE = 1, 0.9


def check_name(setting: str, uid: str, seed: int) -> str:
    return f"e2c_{setting}_{uid}_s{seed}"


def load(checks: Path, cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for setting in SETTINGS:
        for c in cases.itertuples(index=False):
            for seed in SEEDS:
                f = Path(checks) / f"{check_name(setting, c.uid, seed)}.json"
                row = {"setting": setting, "uid": c.uid, "role": c.role, "cell": getattr(c, "cell", ""),
                       "seed": seed, "found": f.exists()}
                if f.exists():
                    s = json.loads(f.read_text())
                    row.update({k: s.get(k) for k in ("present_hidden", "iou_hidden", "iou_visible")})
                rows.append(row)
    t = pd.DataFrame(rows)
    for k in ("present_hidden", "iou_hidden", "iou_visible"):
        if k not in t:
            t[k] = math.nan
    t["in_place"] = (t["present_hidden"].fillna(0) >= PRESENT) & (t["iou_hidden"].fillna(0) >= IOU)
    return t


def verdict(t: pd.DataFrame) -> tuple[str, dict]:
    lines = []
    missing = t[~t["found"]]
    if len(missing):
        lines.append(f"MISSING {len(missing)} checks (verdict not final): "
                     + ", ".join(f"{r.setting}/{r.uid[:24]}/s{r.seed}" for r in missing.itertuples()))
    fail, kept = t[t["role"] == "failure"], t[t["role"] == "kept"]
    n_fail = len(fail) // len(SETTINGS)
    need = math.ceil(HELPS_SHARE * n_fail)
    fc = fail.groupby("setting")["in_place"].sum().reindex(SETTINGS).astype(int)
    kc = kept.groupby("setting")["in_place"].sum().reindex(SETTINGS).astype(int)
    ki = kept.groupby("setting")["iou_hidden"].mean().reindex(SETTINGS)
    n_kept = len(kept) // len(SETTINGS)
    result = {}
    for s in SETTINGS[1:]:
        helps = fc[s] - fc["x1.0"] >= need
        harmless = bool(kc[s] >= kc["x1.0"] - KEPT_SLACK and ki[s] >= KEPT_IOU_SHARE * ki["x1.0"])
        result[s] = {"in_place": int(fc[s]), "gain": int(fc[s] - fc["x1.0"]), "helps": bool(helps),
                     "no_harm": harmless}
        lines.append(f"{s:10s}: failures in place {fc[s]}/{n_fail} (x1.0 {fc['x1.0']}, gain {fc[s] - fc['x1.0']:+d}, "
                     f"needs +{need}) -> {'helps' if helps else 'does not help'}; kept in place {kc[s]}/{n_kept} "
                     f"(x1.0 {kc['x1.0']}), mean iou_hidden {ki[s]:.2f} vs {ki['x1.0']:.2f} -> "
                     f"{'no harm' if harmless else 'HARM'}")
    winners = [s for s in SETTINGS[1:] if result[s]["helps"] and result[s]["no_harm"]]
    if not winners:
        pick = "no setting passes: no camera-size fix goes to full runs"
    else:
        best = max(result[s]["in_place"] for s in winners)
        tied = [s for s in winners if result[s]["in_place"] == best]
        pick = f"{TIE_PREFERENCE if TIE_PREFERENCE in tied else tied[0]} goes to full runs"
    lines += ["", f"Registered E2C verdict: {pick}." + (" (Incomplete: see MISSING.)" if len(missing) else "")]
    cells = t.pivot_table(index=["role", "cell"], columns="setting", values="in_place", aggfunc="sum")
    lines += ["", "Not part of the rule - clip-seeds in place per selection cell:",
              cells.reindex(columns=SETTINGS).fillna(0).astype(int).to_string()]
    return "\n".join(lines), result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True, help="e2c_cases.csv (uid, role, cell)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    t = load(a.checks, pd.read_csv(a.cases))
    text, _ = verdict(t)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        t.to_csv(a.out.with_suffix(".csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
