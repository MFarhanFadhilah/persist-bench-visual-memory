"""draw_e2s on a synthetic pool (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import draw_e2s as d  # noqa: E402

CATS = ["Travel_Events", "People_Blogs", "Film_Animation"]


def _pool(n_videos=160, seed=0, short_shrink_videos=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_videos):
        vid = f"{v:011d}"
        cat = CATS[v % 3]
        for j in range(int(rng.integers(1, 3))):
            z = float(np.exp(rng.normal(np.log(15), 1.0)))
            path = float(np.exp(rng.normal(np.log(10), 0.5)))
            if short_shrink_videos is not None and z > 15 and path <= 10 and v >= short_shrink_videos:
                path = 12.0
            rows.append({"uid": f"{cat}_{vid}_{j:07d}_obj_0000", "category": cat, "video_id": vid, "path": path,
                         "s": 2.0, "Z_input": z, "mask_frac": 0.05})
    t = pd.DataFrame(rows)
    t = t.assign(z_input=t.Z_input, factor=np.minimum(1.0, 15 / t.Z_input), mask_area=t.mask_frac,
                 path_stratum=np.where(t.path > 10, "long", "short"))
    t["factor_side"] = d.factor_side(t.z_input)
    return t


def test_draw_is_seeded_stratified_and_factor_capped():
    t = _pool()
    sel, sp, notes = d.draw(t)
    sel2, sp2, _ = d.draw(t.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(sel, sel2)                           # input order does not matter
    assert len(sel) == sum(d.N_PER_STRATUM.values()) and len(sp) == sum(d.SPARES_PER_STRATUM.values())
    assert sel.video_id.is_unique and not set(sel.uid) & set(sp.uid)
    assert not set(sel.video_id) & set(sp.video_id)
    assert (sel.factor <= 1).all() and (sel.factor[sel.factor_side == "unchanged"] == 1).all()
    assert (sel.groupby(["factor_side", "path_stratum"]).size() == pd.Series(d.N_PER_STRATUM)).all() or notes
    assert list(sel["rank"]) == list(range(1, len(sel) + 1))


def test_short_stratum_is_filled_within_its_factor_side():
    t = _pool(short_shrink_videos=12)                                 # few shrink-short videos
    sel, sp, notes = d.draw(t)
    g = sel.groupby(["factor_side", "path_stratum"]).size()
    assert g[("shrink", "long")] + g.get(("shrink", "short"), 0) == 32
    assert g[("unchanged", "long")] == 4 and g[("unchanged", "short")] == 4
    assert any("moved to ('shrink', 'long')" in n for n in notes)


def test_too_small_pool_stops():
    with pytest.raises(SystemExit):
        d.draw(_pool(n_videos=30))
