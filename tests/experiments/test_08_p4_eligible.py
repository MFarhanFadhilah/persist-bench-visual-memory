"""experiments/08_scaling_ablations/scripts/p4/scripts/eligible.py: exclusion order, cohorts and flags on a synthetic case table."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "hans_e1_p4_eligible", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p4/scripts" / "eligible.py")
el = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(el)


def _cases():
    uids = ["Cat_aaaaaaaaaaa_0000001_obj_0001", "Cat_bbbbbbbbbbb_0000002_obj_0002", "Cat_ccccccccccc_0000003_obj_0003",
            "Cat_ddddddddddd_0000004_obj_0004", "Cat_eeeeeeeeeee_0000005_obj_0005", "Cat_fffffffffff_0000006_obj_0006"]
    t = pd.DataFrame({"subset": "static", "uid": uids, "dir_primary": ["forward", "backward"] * 3,
                      "dir_dominant": "sideways", "looping": False,
                      "path": [10.0, 0.001, 150.0, 5.0, 8.0, 3.0],
                      "P_deg": [1.0, 2.0, 3.0, np.nan, np.nan, 4.0],
                      "P_deg_incl_border": [1.0, 2.0, 3.0, 5.0, np.nan, 4.0],
                      "frame0_flag": ["", "", "", "border", "border", ""], "frame0_area_frac": 0.05,
                      "n_hidden_used": 10, "max_step_ratio": [1.2, 1.5, 107.0, 2.0, 1.1, 30.0],
                      "max_step": [1.0, 0.0001, 35.0, 1.0, 1.0, 0.6]})
    t["video"] = t.uid.str.replace(r"_\d{7}_obj_\d+$", "", regex=True)
    return t


def test_reasons_cohorts_and_flags():
    t = _cases()
    ex = {"tracking failure": [t.uid[4]]}
    e = el.build(t, pilot_uids={t.uid[0]}, test_videos={t.video[5]}, exclude=ex).set_index("uid")
    r = e.excluded_reason
    assert r[t.uid[0]] == "" and e.pilot[t.uid[0]]
    assert r[t.uid[1]] == "" and e.no_translation[t.uid[1]]          # part C flag only
    assert r[t.uid[2]] == "pose jump" and e.path_gt_100[t.uid[2]]     # ratio 107, step 35 of a 150 path
    assert r[t.uid[3]] == "no usable P/M" and e.eligible_incl_border[t.uid[3]]
    assert r[t.uid[4]] == "tracking failure"                          # listed reason wins over no P/M
    assert r[t.uid[5]] == "test-split video"                          # listed before the pose-jump case 5 is
    assert list(e.eligible) == [True, True, False, False, False, False]
    assert list(e.pose_jump) == [False, False, True, False, False, True]
    assert list(e.eligible_with_pose_jump) == [True, True, True, False, False, False]   # sensitivity cohort
    assert not e.eligible_incl_border[t.uid[2]]                       # the pose rule applies to incl_border too


def test_pose_jump_needs_both_conditions():
    t = _cases()
    t.loc[5, "max_step"] = 0.25                                      # ratio 30 but 0.083 of the path
    e = el.build(t, set(), set(), exclude={}).set_index("uid")
    assert not e.pose_jump[t.uid[5]] and e.excluded_reason[t.uid[5]] == ""
    t.loc[2, "max_step_ratio"] = 15.0                                # a big share but not 20x the median
    assert not el.build(t, set(), set(), exclude={}).set_index("uid").pose_jump[t.uid[2]]


def test_unknown_exclusion_uid_is_an_error():
    with pytest.raises(ValueError):
        el.build(_cases(), set(), set(), exclude={"tracking failure": ["nope"]})
