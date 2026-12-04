"""Phase 4, step 3·0: the eligible cohort (cameras and masks only; no score is read).

From p4/analysis/distance_limit_cases.csv, one row per static case with:
  excluded_reason               why the case leaves the PRIMARY cohort ("" = eligible); first matching reason wins:
                                  possible memory failure (VmhpQ, 6qYUT) | tracking failure (yd5rm, both cases) |
                                  known broken scene (sjaI08) | test-split video | pose jump (pose_jump below) |
                                  no usable P/M (guide's border rule)
  eligible                      excluded_reason == ""
  excluded_reason_incl_border   the same, but "no usable P/M" judged on the incl_border columns (sensitivity cohort)
  eligible_incl_border          excluded_reason_incl_border == ""
  pilot                         one of the 23 static request_46 cases (E3T superset): excluded from parts A and B
  no_translation                path < 0.01 pose units: excluded from part C only
  path_gt_100                   path > 100: registered sensitivity analysis without them
  pose_jump                     max_step > POSE_JUMP x median step AND > JUMP_SHARE x path: excluded
  eligible_with_pose_jump       the primary rule without the pose-jump exclusion (registered sensitivity)

    python experiments/08_scaling_ablations/scripts/p4/scripts/eligible.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.splits import video_id

P4 = Path(__file__).resolve().parents[1]                 # experiments/08_scaling_ablations/scripts/p4
REPO = P4.parents[3]

EXCLUDE = {
    "possible memory failure": ["People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001",
                                "Travel_Events_6qYUTQMay3Q_0000132_obj_0002"],
    "tracking failure": ["Travel_Events_yd5rmt7dn0s_0000035_obj_0001",
                         "Travel_Events_yd5rmt7dn0s_0000251_obj_0009"],
    "known broken scene": ["Autos_Vehicles_sjaI08l3M1I_0000000_obj_0005"],
}
# Pose-jump rule (registered 25 Nov 2026, final; objective, no eye check): a case whose largest step between the
# 21 latent requested poses is more than POSE_JUMP x its median step AND more than JUMP_SHARE of its path is
# excluded ("pose jump"). Results with these cases kept are a registered sensitivity analysis
# (eligible_with_pose_jump).
POSE_JUMP = 20.0
JUMP_SHARE = 0.10
NO_TRANSLATION = 0.01
PATH_OUTLIER = 100.0


def build(cases: pd.DataFrame, pilot_uids: set[str], test_videos: set[str], exclude=EXCLUDE) -> pd.DataFrame:
    t = cases[cases.subset == "static"].copy()
    listed = {u: reason for reason, uids in exclude.items() for u in uids}
    unknown = set(listed) - set(t.uid)
    if unknown:
        raise ValueError(f"exclusion uids not in the case table: {sorted(unknown)}")

    t["pose_jump"] = (t.max_step_ratio > POSE_JUMP) & (t.max_step > JUMP_SHARE * t.path)

    def reasons(pm_col: str, pose_rule: bool = True) -> pd.Series:
        r = pd.Series("", index=t.index, dtype=object)
        r[t.uid.isin(listed)] = t.uid.map(listed)
        free = r == ""
        r[free & t.video.isin(test_videos)] = "test-split video"
        free = r == ""
        if pose_rule:
            r[free & t.pose_jump] = "pose jump"
            free = r == ""
        r[free & t[pm_col].isna()] = "no usable P/M"
        return r

    t["excluded_reason"] = reasons("P_deg")
    t["eligible"] = t.excluded_reason == ""
    t["excluded_reason_incl_border"] = reasons("P_deg_incl_border")
    t["eligible_incl_border"] = t.excluded_reason_incl_border == ""
    t["eligible_with_pose_jump"] = reasons("P_deg", pose_rule=False) == ""      # sensitivity: pose jumps kept
    t["pilot"] = t.uid.isin(pilot_uids)
    t["no_translation"] = t.path < NO_TRANSLATION
    t["path_gt_100"] = t.path > PATH_OUTLIER
    keep = ["subset", "uid", "video", "dir_primary", "dir_dominant", "looping", "path", "P_deg", "P_deg_incl_border",
            "frame0_flag", "frame0_area_frac", "n_hidden_used", "excluded_reason", "eligible",
            "excluded_reason_incl_border", "eligible_incl_border", "eligible_with_pose_jump", "pilot",
            "no_translation", "path_gt_100", "max_step_ratio", "max_step", "pose_jump"]
    return t[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=P4 / "analysis" / "distance_limit_cases.csv")
    ap.add_argument("--request", type=Path, default=REPO / "data" / "cases" / "request_46.csv")
    ap.add_argument("--test", type=Path, default=REPO / "data" / "cases" / "test_candidates.csv")
    ap.add_argument("--out", type=Path, default=P4 / "analysis" / "eligible.csv")
    a = ap.parse_args()
    cases = pd.read_csv(a.cases)
    req = pd.read_csv(a.request, usecols=["subset", "uid"])
    pilot = set(req[req.subset == "static"].uid)
    test = pd.read_csv(a.test, usecols=["subset", "uid"])
    test_videos = set(video_id(test.uid))
    e = build(cases, pilot, test_videos)
    e.to_csv(a.out, index=False)
    print(f"wrote {len(e)} rows to {a.out}")
    print(f"pilot (request_46 static): {len(pilot)} listed, {int(e.pilot.sum())} in the table")

    print(f"pose jumps (ratio > {POSE_JUMP:g} and max step > {JUMP_SHARE:g} x path): {int(e.pose_jump.sum())}")
    for col in ("excluded_reason", "excluded_reason_incl_border"):
        print(f"\n{col}:")
        print(e[col].replace("", "(eligible)").value_counts().to_string())
    for name, col in (("primary", "eligible"), ("incl_border", "eligible_incl_border"),
                      ("with pose jumps", "eligible_with_pose_jump")):
        s = e[e[col]]
        print(f"\n{name} cohort: {len(s)} cases, {s.video.nunique()} videos; pilot {int(s.pilot.sum())}, "
              f"no_translation {int(s.no_translation.sum())}, path > 100 {int(s.path_gt_100.sum())}, "
              f"looping {int(s.looping.sum())}, pose_jump {int(s.pose_jump.sum())}")
        print(pd.crosstab(e.dir_primary, np.where(e[col], "eligible", "excluded"), margins=True).to_string())
        ab = s[~s.pilot]
        print(f"  parts A/B (eligible, not pilot): {len(ab)} "
              f"({ab.dir_primary.value_counts().to_dict()}); part C (eligible, path >= 0.01): "
              f"{int((~s.no_translation).sum())}")


if __name__ == "__main__":
    main()
