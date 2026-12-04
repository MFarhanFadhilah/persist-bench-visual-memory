"""hans_e1 Phase 5 read-out: the registered rule (PREREG.md "Phase 5: depth-matched camera scale + masked-start
guidance (screen)"), on tower.py's check JSONs named p5_<arm>_<uid>_s0.json.

  - 12 cases (p5_selection.csv), seed 0, step-10 previews; arms x1.0 (baseline), scale_15_over_Z, ttm_masked,
    ttm_masked_scale;
  - in place = present_hidden >= 0.5 AND iou_hidden >= 0.15 (tower.py, hidden frames);
  - an arm WORKS if its in-place count is >= x1.0's + 2 AND its mean iou_hidden gain over x1.0 (same case) is
    >= 0.10;
  - it does NO HARM if its mean iou_visible is >= 90% of x1.0's AND at most 1 case in place under x1.0 is not in
    place under the arm;
  - verdict per arm: works and no harm -> carried to a confirmation phase on fresh cases; otherwise not;
  - also reported, same rule, DESCRIPTIVE: ttm_masked_scale against ttm_masked (what the scale adds on top).
A missing check JSON leaves the verdict "not final" and is listed. Placement only (tower.py is a proxy for
PersistBench's metrics); no score file is read.

    python experiments/08_scaling_ablations/scripts/p5/p5_read.py --checks <checks dir> [--out <verdict.txt>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SELECTION = HERE / "p5_selection.csv"
BASE = "x1.0"
ARMS = ["x1.0", "scale_15_over_Z", "ttm_masked", "ttm_masked_scale"]
DESCRIPTIVE = ("ttm_masked_scale", "ttm_masked")          # (arm, its comparison)
SEED = 0
PRESENT, IOU = 0.5, 0.15
MORE_IN_PLACE, MIN_GAIN = 2, 0.10
SLACK, VISIBLE_SHARE = 1, 0.9
FIELDS = ("present_hidden", "iou_hidden", "iou_visible")


def cases(selection: Path = SELECTION) -> list[str]:
    return pd.read_csv(selection)["uid"].tolist()


def check_name(arm: str, uid: str, seed: int = SEED) -> str:
    return f"p5_{arm}_{uid}_s{seed}"


def load(checks: Path, uids: list[str], arms=ARMS) -> pd.DataFrame:
    rows = []
    for arm in arms:
        for uid in uids:
            f = Path(checks) / f"{check_name(arm, uid)}.json"
            row = {"arm": arm, "uid": uid, "found": f.exists(), **dict.fromkeys(FIELDS)}
            if f.exists():
                s = json.loads(f.read_text())
                row.update({k: s.get(k) for k in FIELDS})
            rows.append(row)
    t = pd.DataFrame(rows)
    for k in FIELDS:
        t[k] = pd.to_numeric(t[k])
    t["in_place"] = (t["present_hidden"].fillna(0) >= PRESENT) & (t["iou_hidden"].fillna(0) >= IOU)
    return t


def compare(t: pd.DataFrame, arm: str, base: str) -> dict:
    """The registered rule, ``arm`` against ``base``."""
    vis = t.pivot(index="uid", columns="arm", values="iou_visible")
    hid = t.pivot(index="uid", columns="arm", values="iou_hidden").fillna(0)
    place = t.pivot(index="uid", columns="arm", values="in_place")
    n, base_n = int(place[arm].sum()), int(place[base].sum())
    gain = float((hid[arm] - hid[base]).mean())
    lost = int((place[base] & ~place[arm]).sum())
    share = float(vis[arm].mean() / vis[base].mean()) if vis[base].mean() > 0 else float("inf")
    works = n >= base_n + MORE_IN_PLACE and gain >= MIN_GAIN
    harmless = share >= VISIBLE_SHARE and lost <= SLACK
    return {"in_place": n, "base_in_place": base_n, "gain": gain, "visible_share": share, "lost": lost,
            "works": works, "no_harm": harmless,
            "call": "carried to a confirmation phase" if works and harmless else "not carried"}


def verdict(t: pd.DataFrame) -> tuple[str, dict]:
    n_cases = t["uid"].nunique()
    lines, result = [], {}
    missing = t[~t["found"]]
    if len(missing):
        lines.append(f"MISSING {len(missing)} checks (verdict not final): "
                     + ", ".join(f"{r.arm}/{r.uid[:24]}" for r in missing.itertuples()))

    def line(arm, base, r, tag=""):
        return (f"{tag}{arm} vs {base}: in place {r['in_place']}/{n_cases} vs {r['base_in_place']}/{n_cases} "
                f"(needs +{MORE_IN_PLACE}), mean iou_hidden gain {r['gain']:+.3f} (needs +{MIN_GAIN}) -> "
                f"{'WORKS' if r['works'] else 'does not work'}; iou_visible {r['visible_share']:.2f}x "
                f"(needs {VISIBLE_SHARE}), {r['lost']} case(s) lost that {base} kept (max {SLACK}) -> "
                f"{'no harm' if r['no_harm'] else 'HARM'}")

    for arm in ARMS[1:]:
        result[arm] = compare(t, arm, BASE)
        lines.append(line(arm, BASE, result[arm]) + f" => {result[arm]['call']}")
    arm, base = DESCRIPTIVE
    result["descriptive"] = compare(t, arm, base)
    lines += ["", line(arm, base, result["descriptive"], "DESCRIPTIVE (not part of the verdict): ")]
    lines += ["", "Registered Phase 5 verdict: " + "; ".join(f"{a} {result[a]['call']}" for a in ARMS[1:])
              + (". (Incomplete: see MISSING.)" if len(missing) else ".")]
    for name, col in (("in place", "in_place"), ("iou_hidden", "iou_hidden"), ("iou_visible", "iou_visible")):
        p = t.pivot(index="uid", columns="arm", values=col)[ARMS]
        lines += ["", f"{name}:", (p.astype("boolean") if col == "in_place" else p.round(2)).to_string()]
    return "\n".join(lines), result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--selection", type=Path, default=SELECTION)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    t = load(a.checks, cases(a.selection))
    text, _ = verdict(t)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        t.to_csv(a.out.with_suffix(".csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
