"""hans_e1 S1 read-out: does turning the input to the requested start view put the object in place? (registered rule)

Reads tower.py's <name>.json (name = s1_<setting>_<uid>_s<seed>) for x1.0, frame0 and rotate, and applies
PREREG.md "S1":
  - primary: on the 4 POOR-START cases x 2 seeds (8 pairs), iou_visible (overlap with the requested position while
    the object is in view; tracks PersistBench's motion continuity) of the variant against x1.0, same case and seed;
  - a variant WORKS if it beats x1.0 in >= 6 of the 8 pairs AND the mean gain is >= 0.05;
  - it does NO HARM if (i) on the poor-start cases its hidden-frame in-place count (present_hidden >= 0.5 and
    iou_hidden >= 0.15) is at most 1 lower than x1.0's, and (ii) on the 2 GOOD-START controls x 2 seeds its mean
    iou_visible is >= 90% of x1.0's and its in-place count is at most 1 lower;
  - if both variants pass, the larger mean gain wins; within 0.01 of each other, rotate wins.

    python notebooks/hans_e1/s1_read.py --checks <drive>/hans_e1_s1_checks
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

POOR = ["People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "Travel_Events_6qYUTQMay3Q_0000132_obj_0002",
        "People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001", "Travel_Events_NUIUeDoy7SI_0000084_obj_0006"]
GOOD = ["Film_Animation_vwTFMeeFads_0000017_obj_0003", "Autos_Vehicles_sjaI08l3M1I_0000000_obj_0005"]
SETTINGS = ["x1.0", "frame0", "rotate"]
SEEDS = [0, 1]
PRESENT, IOU = 0.5, 0.15
WINS_NEEDED, MIN_GAIN = 6, 0.05
SLACK, CONTROL_SHARE, TIE = 1, 0.9, 0.01


def check_name(setting: str, uid: str, seed: int) -> str:
    return f"s1_{setting}_{uid}_s{seed}"


def load(checks: Path) -> pd.DataFrame:
    rows = []
    for setting in SETTINGS:
        for uid in POOR + GOOD:
            for seed in SEEDS:
                f = Path(checks) / f"{check_name(setting, uid, seed)}.json"
                row = {"setting": setting, "uid": uid, "group": "poor" if uid in POOR else "good", "seed": seed,
                       "found": f.exists(), "present_hidden": None, "iou_hidden": None, "iou_visible": None}
                if f.exists():
                    s = json.loads(f.read_text())
                    row.update({k: s.get(k) for k in ("present_hidden", "iou_hidden", "iou_visible")})
                rows.append(row)
    t = pd.DataFrame(rows)
    for k in ("present_hidden", "iou_hidden", "iou_visible"):
        t[k] = pd.to_numeric(t[k])
    t["in_place"] = (t["present_hidden"].fillna(0) >= PRESENT) & (t["iou_hidden"].fillna(0) >= IOU)
    return t


def verdict(t: pd.DataFrame) -> tuple[str, dict]:
    lines, result = [], {}
    missing = t[~t["found"]]
    if len(missing):
        lines.append(f"MISSING {len(missing)} checks (verdict not final): "
                     + ", ".join(f"{r.setting}/{r.uid[:24]}/s{r.seed}" for r in missing.itertuples()))
    wide = t.pivot_table(index=["group", "uid", "seed"], columns="setting", values="iou_visible", aggfunc="first")
    place = t.pivot_table(index=["group", "uid", "seed"], columns="setting", values="in_place", aggfunc="first")
    poor, good = wide.loc["poor"], wide.loc["good"]
    for s in SETTINGS[1:]:
        diff = (poor[s] - poor["x1.0"]).fillna(-1)
        wins, gain = int((diff > 0).sum()), float((poor[s] - poor["x1.0"]).mean())
        works = wins >= WINS_NEEDED and gain >= MIN_GAIN
        poor_place = int(place.loc["poor"][s].sum()), int(place.loc["poor"]["x1.0"].sum())
        good_place = int(place.loc["good"][s].sum()), int(place.loc["good"]["x1.0"].sum())
        good_iou = float(good[s].mean()), float(good["x1.0"].mean())
        harmless = (poor_place[0] >= poor_place[1] - SLACK and good_place[0] >= good_place[1] - SLACK
                    and good_iou[0] >= CONTROL_SHARE * good_iou[1])
        result[s] = {"wins": wins, "gain": gain, "works": works, "no_harm": harmless}
        lines.append(f"{s:7s}: poor-start iou_visible beats x1.0 in {wins}/8 pairs (needs {WINS_NEEDED}), mean gain "
                     f"{gain:+.3f} (needs +{MIN_GAIN}) -> {'WORKS' if works else 'does not work'}; hidden in place "
                     f"poor {poor_place[0]} vs {poor_place[1]}, controls {good_place[0]} vs {good_place[1]}, "
                     f"controls iou_visible {good_iou[0]:.2f} vs {good_iou[1]:.2f} -> "
                     f"{'no harm' if harmless else 'HARM'}")
    winners = [s for s in SETTINGS[1:] if result[s]["works"] and result[s]["no_harm"]]
    if not winners:
        pick = "neither variant passes: no start fix is adopted"
    elif len(winners) == 2 and abs(result["frame0"]["gain"] - result["rotate"]["gain"]) <= TIE:
        pick = "rotate is adopted (tie)"
    else:
        pick = f"{max(winners, key=lambda s: result[s]['gain'])} is adopted"
    lines += ["", f"Registered S1 verdict: {pick}." + (" (Incomplete: see MISSING.)" if len(missing) else ""),
              "", "iou_visible per clip-seed:", wide.round(2).to_string(),
              "", "hidden in place per clip-seed:", place.astype("boolean").to_string()]
    return "\n".join(lines), result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    t = load(a.checks)
    text, _ = verdict(t)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        t.to_csv(a.out.with_suffix(".csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
