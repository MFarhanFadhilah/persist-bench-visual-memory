"""hans_e1 E2 read-out: which camera-scale setting keeps the object in place, applied as pre-registered.

Reads the tower checks the E2 notebook writes (tower.py's <name>.json, name = e2_<setting>_<uid>_s<seed>) and applies
PREREG.md's E2 rule:
  - a clip-seed is "in place" if present_hidden >= 0.5 and iou_hidden >= 0.15 (the object is at its requested
    position in the hidden frames);
  - over the 5 failure clips x 3 seeds, a setting "helps" if it has >= 4 more clip-seeds in place than x1.0;
  - it "does no harm" if the kept clip is in place in >= 2 of 3 seeds and its mean iou_hidden is >= 90% of x1.0's;
  - the cap leaves paths <= 10 m untouched, so for those clips its result IS x1.0's (not generated twice).

    python experiments/_shared/e2_read.py --checks <drive>/hans_e1_e2_checks
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

KEPT = "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"
CLIPS = [KEPT, "Film_Animation_vwTFMeeFads_0000017_obj_0003", "Travel_Events_yd5rmt7dn0s_0000035_obj_0001",
         "Travel_Events_6qYUTQMay3Q_0000132_obj_0002", "People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001",
         "Travel_Events_NUIUeDoy7SI_0000084_obj_0006"]
CAP_IS_BASELINE = {"People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001", "Travel_Events_NUIUeDoy7SI_0000084_obj_0006"}
SETTINGS = ["x1.0", "x0.1794", "cap10m"]
SEEDS = [0, 1, 2]
PRESENT, IOU = 0.5, 0.15
HELPS_BY = 4
KEPT_SEEDS, KEPT_IOU_SHARE = 2, 0.9


def check_name(setting: str, uid: str, seed: int) -> str:
    return f"e2_{setting}_{uid}_s{seed}"


def load(checks: Path) -> pd.DataFrame:
    """One row per setting x clip x seed; the cap's rows for clips it leaves alone are x1.0's, marked as such."""
    rows = []
    for setting in SETTINGS:
        for uid in CLIPS:
            for seed in SEEDS:
                source = "x1.0" if (setting == "cap10m" and uid in CAP_IS_BASELINE) else setting
                f = Path(checks) / f"{check_name(source, uid, seed)}.json"
                row = {"setting": setting, "uid": uid, "seed": seed, "from": source, "found": f.exists()}
                if f.exists():
                    s = json.loads(f.read_text())
                    row.update({k: s.get(k) for k in ("present_hidden", "iou_hidden", "iou_visible",
                                                      "first_latent_off_position")})
                rows.append(row)
    t = pd.DataFrame(rows)
    t["in_place"] = (t["present_hidden"].fillna(0) >= PRESENT) & (t["iou_hidden"].fillna(0) >= IOU)
    return t


def verdict(t: pd.DataFrame) -> tuple[str, dict]:
    missing = t[~t["found"]]
    lines = []
    if len(missing):
        lines.append(f"MISSING {len(missing)} checks (verdict not final): "
                     + ", ".join(f"{r.setting}/{r.uid[:24]}/s{r.seed}" for r in missing.itertuples()))
    per_clip = t.pivot_table(index="uid", columns="setting", values="in_place", aggfunc="sum").reindex(CLIPS)
    per_clip = per_clip[SETTINGS].astype(int)
    per_clip.index = [u + ("  (kept)" if u == KEPT else "") for u in per_clip.index]
    lines += ["Clip-seeds in place (of 3) per setting:", per_clip.to_string(), ""]
    fail = t[t["uid"] != KEPT]
    count = fail.groupby("setting")["in_place"].sum().reindex(SETTINGS).astype(int)
    kept = t[t["uid"] == KEPT].groupby("setting").agg(in_place=("in_place", "sum"), iou=("iou_hidden", "mean"))
    base = count["x1.0"]
    result = {}
    for s in SETTINGS[1:]:
        helps = count[s] - base >= HELPS_BY
        harmless = (kept.loc[s, "in_place"] >= KEPT_SEEDS
                    and kept.loc[s, "iou"] >= KEPT_IOU_SHARE * kept.loc["x1.0", "iou"])
        result[s] = {"in_place": int(count[s]), "gain": int(count[s] - base), "helps": bool(helps),
                     "no_harm": bool(harmless)}
        lines.append(f"{s:8s}: failure clips in place {count[s]}/15 (x1.0: {base}/15, gain {count[s] - base:+d}, "
                     f"needs +{HELPS_BY}) -> {'helps' if helps else 'does not help'}; kept clip in place "
                     f"{int(kept.loc[s, 'in_place'])}/3, mean iou_hidden {kept.loc[s, 'iou']:.2f} vs x1.0 "
                     f"{kept.loc['x1.0', 'iou']:.2f} -> {'no harm' if harmless else 'HARM'}")
    winners = [s for s in SETTINGS[1:] if result[s]["helps"] and result[s]["no_harm"]]
    if not winners:
        pick = "neither setting passes: no fix goes to full runs"
    else:
        best = max(result[s]["in_place"] for s in winners)
        tied = [s for s in winners if result[s]["in_place"] == best]
        pick = "cap10m" if "cap10m" in tied else tied[0]
        pick = f"{pick} goes to full runs (E8)"
    lines += ["", f"Pre-registered E2 verdict: {pick}." + (" (Incomplete: see MISSING.)" if len(missing) else "")]
    return "\n".join(lines), result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", type=Path, required=True, help="folder with tower.py's <name>.json files")
    ap.add_argument("--out", type=Path, help="also write the read-out here")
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
