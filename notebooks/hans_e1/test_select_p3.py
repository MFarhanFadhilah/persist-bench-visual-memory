"""select_p3 on synthetic tables: pool rules, one case per video, strata, the draw and its shortfall."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("hans_e1_select_p3", Path(__file__).with_name("select_p3.py"))
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)


def uid(video: str, obj: int = 0) -> str:
    return f"Travel_Events_{video}_0000001_obj_{obj:04d}"


def scores(rows: dict[str, tuple[float, float | None]]) -> pd.DataFrame:
    return pd.DataFrame([{"subset": "static", "method": "recammaster", "uid": u, "object_permanence_invisible": op,
                          "motion_continuity_invisible": np.nan if mc is None else mc}
                         for u, (op, mc) in rows.items()])


def test_uids_in_and_video_id():
    text = f"x,{uid('aaaaaaaaaaa', 3)}\n`{uid('b-b_bbbbbbb')}` Comedy_x_0000001_obj_00012"
    assert sp.uids_in(text) == {uid("aaaaaaaaaaa", 3), uid("b-b_bbbbbbb")}
    assert sp.video_id(uid("aaaaaaaaaaa", 3)) == "Travel_Events_aaaaaaaaaaa"


def test_pools_apply_every_rule():
    dev_ok, dev_used_video = uid("dev00000001"), uid("usedvideo01", 1)
    rows = [(sp.DEV_TABLE, dev_ok, "static"), (sp.DEV_TABLE, dev_used_video, "static"),
            (sp.DEV_TABLE, uid("devdynamic1"), "dynamic"),
            ("t", uid("ok000000001"), "static"), ("t", uid("ok000000001"), "static"),   # listed twice
            ("t", uid("usedvideo01", 2), "static"),                                    # video used
            ("t", uid("testvideo01", 2), "static"),                                    # Test video
            ("t", uid("dynamic0001"), "dynamic"),
            ("t", uid("used0000001"), "static")]                                       # used itself
    cands = pd.DataFrame(rows, columns=["table", "uid", "subset"])
    dev, spare = sp.pools(cands, used={uid("usedvideo01"), uid("used0000001")}, test={uid("testvideo01")})
    assert dev == [dev_ok]
    assert spare == [uid("ok000000001")]


def test_one_per_video_drops_dev_videos_and_duplicates():
    spare = [uid("v0000000001", 1), uid("v0000000001", 2), uid("v0000000002"), uid("devvideo001", 5)]
    out = sp.one_per_video(spare, [uid("devvideo001")], np.random.default_rng(0))
    assert len(out) == 2
    assert {sp.video_id(u) for u in out} == {sp.video_id(uid("v0000000001")), sp.video_id(uid("v0000000002"))}


def test_strata_rules():
    s = scores({uid("a0000000001"): (0.4, 0.9), uid("a0000000002"): (1.0, None), uid("a0000000003"): (0.5, 0.1)})
    got = sp.strata([uid("a0000000001"), uid("a0000000002"), uid("a0000000003")], s)
    assert got.tolist() == ["lost", "lost", "kept"]


def test_draw_counts_order_and_determinism():
    strata = pd.Series(["lost"] * 20 + ["kept"] * 8, index=[uid(f"v{i:010d}") for i in range(28)])
    a, short = sp.draw(strata, np.random.default_rng(sp.SEED))
    b, _ = sp.draw(strata, np.random.default_rng(sp.SEED))
    pd.testing.assert_frame_equal(a, b)
    assert short == {"lost": 0, "kept": 0}
    assert a.groupby(["stratum", "role"]).size().to_dict() == {
        ("kept", "alternate"): 3, ("kept", "drawn"): 5, ("lost", "alternate"): 6, ("lost", "drawn"): 14}
    for _, g in a.groupby("stratum"):
        assert g["rank"].tolist() == list(range(1, len(g) + 1))
        assert (g["role"] == "drawn").tolist() == sorted((g["role"] == "drawn").tolist(), reverse=True)


def test_draw_fills_a_short_stratum_from_the_other():
    strata = pd.Series(["lost"] * 20 + ["kept"] * 3, index=[uid(f"v{i:010d}") for i in range(23)])
    rows, short = sp.draw(strata, np.random.default_rng(1))
    assert short == {"lost": 0, "kept": 2}
    drawn = rows[rows["role"] == "drawn"].groupby("stratum").size().to_dict()
    assert drawn == {"lost": 16, "kept": 3}


def test_select_end_to_end_holds_no_scores():
    spare = [uid(f"s{i:010d}") for i in range(25)]
    dev = [uid("dev00000001")]
    cands = pd.DataFrame([(sp.DEV_TABLE, u, "static") for u in dev] + [("t", u, "static") for u in spare],
                         columns=["table", "uid", "subset"])
    sc = scores({u: (0.0 if i < 18 else 1.0, 0.5) for i, u in enumerate(spare + dev)})
    out, short, n = sp.select(cands, used=set(), test=set(), scores=sc)
    assert list(out.columns) == ["uid", "source", "stratum", "rank", "role"]
    assert n == {"pool": 25, "one_per_video": 25} and short == {"lost": 0, "kept": 0}
    assert out.iloc[0].to_dict() == {"uid": dev[0], "source": "dev", "stratum": "kept", "rank": 1, "role": "drawn"}
    assert (out["role"] == "drawn").sum() == 1 + 19
    assert out["uid"].map(sp.video_id).is_unique
