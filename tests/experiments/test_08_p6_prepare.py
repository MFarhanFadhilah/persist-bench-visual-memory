"""experiments/08_scaling_ablations/scripts/p6/p6_prepare.py: slots, replacements, rule (b), the table check (synthetic; no media, no GPU)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_p6_prepare", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p6/p6_prepare.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)
_cu_spec = importlib.util.spec_from_file_location("hans_e1_camera_units", pp.HANS_E1.parents[1] / "_shared" / "camera_units.py")
cu = importlib.util.module_from_spec(_cu_spec)
_cu_spec.loader.exec_module(cu)


def draw(n, prefix, cats=("A", "B")):
    return pd.DataFrame({"uid": [f"{prefix}{i}" for i in range(1, n + 1)], "rank": range(1, n + 1),
                         "category": [cats[i % len(cats)] for i in range(n)], "path": 5.0, "path_stratum": "short",
                         "s": 2.0, "z_input": 10.0, "factor": 1.5})


# ------------------------------------------------------------------ slots
def test_a_replacement_takes_the_replaced_case_slot_with_its_own_values():
    sel, sp = draw(20, "c"), draw(6, "sp")
    sp.loc[sp.uid == "sp3", ["path", "path_stratum", "s", "z_input", "factor"]] = [12.0, "long", 3.0, 30.0, 0.5]
    rep = pd.DataFrame({"uid": ["c16"], "replaced_by": ["sp3"]})
    t = pp.slots(sel, sp, rep)
    assert len(t) == 20 and t.slot.tolist() == list(range(1, 21)) and "c16" not in set(t.uid)
    r = t.set_index("slot").loc[16]
    assert (r.uid, r.role, r.replaces, r.path_stratum, r.factor, r.block) == ("sp3", "replacement", "c16", "long",
                                                                               0.5, 3)
    assert t.block.value_counts().sort_index().tolist() == [7, 7, 6]
    full = pp.slots(sel, sp, rep, include_unused=True)
    assert full.slot.tolist() == list(range(1, 26)) and "sp3" not in set(full.uid[20:])
    assert full.block[20:].isna().all()


def test_bad_replacements_are_refused():
    sel, sp = draw(20, "c"), draw(6, "sp")
    for rep in ({"uid": ["x"], "replaced_by": ["sp1"]}, {"uid": ["c1"], "replaced_by": ["c2"]},
                {"uid": ["c1", "c2"], "replaced_by": ["sp1", "sp1"]}):
        with pytest.raises(ValueError):
            pp.slots(sel, sp, pd.DataFrame(rep))


def test_the_committed_slots_follow_the_draw_and_the_replacements():
    st = pp.read_slots()
    rep = pd.read_csv(pp.REPLACEMENTS)
    again = pp.slots(pd.read_csv(pp.SELECTION), pd.read_csv(pp.SPARES), rep)
    pd.testing.assert_frame_equal(st.reset_index(drop=True), again.astype({"block": "int64"}), check_dtype=False)
    use = pp.in_use(st)
    assert len(use) == 20 and use.uid.is_unique and not set(rep.uid) & set(use.uid)
    assert set(use.loc[use.role == "replacement", "slot"]) == {16, 17}
    assert np.allclose(use.factor, 15 / use.z_input, rtol=1e-5)


def test_the_committed_tables_are_the_slots_with_the_reviewed_captions():
    use = pp.in_use(pp.read_slots())
    caps = pd.read_csv(pp.CAPTIONS, dtype=str).set_index("uid")["prompt"]
    for f in (pp.TABLE, pp.SCALED):
        t = pd.read_csv(f, dtype=str, keep_default_na=False)
        assert t.uid.tolist() == use.uid.tolist()
        assert (t.prompt.str.strip() == caps.loc[t.uid].str.strip().values).all()
        assert not [c for c in t.columns if c in pp.SCORE_DERIVED or c.startswith(("rcm_", "gen3c_"))]
    sc = pd.read_csv(pp.SCALED)
    assert np.allclose(sc.scale, use.factor) and sc.camera.str.startswith(f"{pp.SCALED_DIR}/").all()


# ------------------------------------------------------------------ rule (b) and the registry
def guide(root, uid, s, at_edge=False):
    d = Path(root) / uid
    d.mkdir(parents=True)
    (d / "warp.json").write_text(json.dumps({"depth_scale": s, "scale_at_edge": at_edge}))
    (d / "warp.mp4").write_bytes(b"x")
    np.savez(d / "warp_mask.npz", masks=np.zeros((1, 2, 2), bool))


def test_rule_b_and_the_registry_refuse_edge_fits_and_s_beyond_5_percent(tmp_path):
    st = pp.slots(draw(20, "c"), draw(6, "sp"), pd.DataFrame(columns=["uid", "replaced_by"]))
    for i, u in enumerate(st.uid):
        guide(tmp_path, u, 2.0 * (1.04 if i == 0 else 1.0))                 # 4% off: ok
    assert pp.rule_b(tmp_path, st) == []
    table = pd.DataFrame({"uid": st.uid, "prompt": [f"prompt {u}" for u in st.uid]})
    reg = pp.registry(table, tmp_path, st)
    assert len(reg) == 20 and {v["uid"] for v in reg.values()} == set(st.uid)
    (tmp_path / "c2" / "warp.json").write_text(json.dumps({"depth_scale": 2.0 * 1.105, "scale_at_edge": False}))
    (tmp_path / "c3" / "warp.json").write_text(json.dumps({"depth_scale": 2.0, "scale_at_edge": True}))
    import shutil
    shutil.rmtree(tmp_path / "c4")
    bad = pp.rule_b(tmp_path, st)
    assert [b.split(":")[0] for b in bad] == ["c2", "c3", "c4"]
    with pytest.raises(SystemExit):
        pp.registry(table, tmp_path, st)


# ------------------------------------------------------------------ check
def test_check_accepts_correct_tables_and_catches_a_wrong_camera(tmp_path):
    st = pp.slots(draw(20, "c"), draw(6, "sp"), pd.DataFrame(columns=["uid", "replaced_by"]))
    rng = np.random.default_rng(0)
    rows, srows = [], []
    for u, f in zip(st.uid, st.factor):
        d, sd = tmp_path / "static" / u, tmp_path / pp.SCALED_DIR / u
        d.mkdir(parents=True)
        sd.mkdir(parents=True)
        tgt, ref = np.tile(np.eye(4), (5, 1, 1)), np.tile(np.eye(4), (5, 1, 1))
        tgt[:, :3, 3] = rng.normal(size=(5, 3))
        np.save(d / "target_c2w.npy", tgt)
        np.save(d / "input_c2w.npy", ref)
        np.save(sd / "target_c2w.npy", cu.scale_translations(tgt, ref, f))
        base = {"uid": u, "prompt": f"p {u}", "camera": f"static/{u}/target_c2w.npy",
                "camera_reference": f"static/{u}/input_c2w.npy"}
        rows.append(base)
        srows.append({**base, "camera": f"{pp.SCALED_DIR}/{u}/target_c2w.npy", "scale": str(f)})
    table, scaled = pd.DataFrame(rows), pd.DataFrame(srows)
    assert pp.check(tmp_path, st, table, scaled) == []
    np.save(tmp_path / pp.SCALED_DIR / "c5" / "target_c2w.npy", np.tile(np.eye(4), (5, 1, 1)))
    assert any("c5" in p for p in pp.check(tmp_path, st, table, scaled))
    assert any("slot order" in p for p in pp.check(tmp_path, st, table.iloc[::-1], scaled))
