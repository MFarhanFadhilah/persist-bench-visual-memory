"""The scoring dataset (H8) on synthetic archives: one case already in PersistBench's layout (v2),
one converted from the first archive (v7), a release index with an extra row to drop, and the
result checked through PersistBench's own loader."""
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("persistbench")
imageio = pytest.importorskip("imageio.v2")
pytest.importorskip("imageio_ffmpeg")

from test_prepare import H, W, write_case  # noqa: E402  (writes a first-archive case)
from vmem.data import scoring_dataset as sd  # noqa: E402
from vmem.data.visibility import make_dict  # noqa: E402

N = 61
COLS = ["uid", "fov", "use_stationary", "success", "output_dir", "obj_id", "overlap_mode", "window_ratio",
        "window_move_ratio", "visibility_dict_path", "object_dir", "subset", "frame_count"]


def write_v2_case(root: Path, subset: str, uid: str, n: int = N):
    d = root / subset / uid
    for view in ("view_0", "center"):
        (d / view / "frames").mkdir(parents=True)
        (d / view / "masks").mkdir(parents=True)
        for i in range(n):
            imageio.imwrite(d / view / "frames" / f"frame_{i:04d}.png", np.full((H, W, 3), i % 255, np.uint8))
            imageio.imwrite(d / view / "masks" / f"mask_{i:04d}.png", np.full((H, W), 255, np.uint8))
        np.save(d / view / "camera_params.npy", {"cam_poses": np.tile(np.eye(4), (n, 1, 1)),
                                                 "cam_intrinsic": np.eye(3)})
    np.save(d / "visibility_dict.npy", make_dict(n, 0.3, 0.1), allow_pickle=True)
    (d / ".DS_Store").write_text("finder junk")


def write_release_db(path: Path, keys):
    with sqlite3.connect(path) as con:
        con.execute(f"CREATE TABLE data ({', '.join(COLS)})")
        for s, u in keys:
            con.execute(f"INSERT INTO data VALUES ({', '.join('?' * len(COLS))})",
                        (u, 90.0, int(s == "static"), 1, f"{s}/{u}", u, "persist", 0.3, 0.1,
                         f"{s}/{u}/visibility_dict.npy", f"{s}/{u}", s, N))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "data/cases").mkdir(parents=True)
    ours = [("static", "A_aaaaaaaaaaa_0000001_obj_0001"), ("dynamic", "B_bbbbbbbbbbb_0000002_obj_0002")]
    pd.DataFrame({"uid": [ours[0][1]], "subset": [ours[0][0]]}).to_csv(tmp_path / "data/cases/dev.csv", index=False)
    pd.DataFrame({"uid": [ours[1][1]], "subset": [ours[1][0]]}).to_csv(
        tmp_path / "data/cases/test_candidates.csv", index=False)
    monkeypatch.chdir(tmp_path)
    v2, v7, vis = tmp_path / "v2", tmp_path / "v7", tmp_path / "vis"
    write_v2_case(v2, *ours[0])                         # first case: already in PersistBench layout
    write_case(v7, *ours[1], n=N, exit_at=40, turn=30.0)  # second: only in the first archive
    (vis / ours[1][0] / ours[1][1]).mkdir(parents=True)
    np.save(vis / ours[1][0] / ours[1][1] / "visibility_dict.npy", make_dict(N, 0.3, 0.1), allow_pickle=True)
    db = tmp_path / "release.db"
    write_release_db(db, ours + [("static", "C_ccccccccccc_0000003_obj_0003")])  # one row that is not ours
    args = ["--v2", str(v2), "--v7", str(v7), "--visibility", str(vis), "--db", str(db), "--out", str(tmp_path / "out")]
    return tmp_path, ours, args


def test_build_and_check(setup):
    tmp, ours, args = setup
    assert sd.main(args) == 0
    out = tmp / "out"
    with sqlite3.connect(out / "data.db") as con:
        assert sorted(con.execute("SELECT subset, uid FROM data").fetchall()) == sorted(ours)  # extra row gone
    src = pd.read_csv(out / "sources.csv").set_index("uid").source
    assert src[ours[0][1]].startswith("v2") and src[ours[1][1]].startswith("v7")
    conv = out / ours[1][0] / ours[1][1]
    assert len(list((conv / "view_0/frames").glob("*.png"))) == N
    assert len(list((conv / "center/masks").glob("mask_*.png"))) == N
    m = imageio.imread(conv / "view_0/masks/mask_0000.png")
    assert set(np.unique(m)) <= {0, 255} and m.max() == 255
    assert not (out / ours[0][0] / ours[0][1] / ".DS_Store").exists()      # Finder junk not copied
    from vmem.metrics.persistbench import load_cases
    rows, _ = load_cases(out)
    assert sorted(r["uid"] for r in rows) == sorted(f"{s}__{u}" for s, u in ours)  # PersistBench's own ids


def test_rerun_skips_done_cases_and_check_catches_damage(setup):
    tmp, ours, args = setup
    assert sd.main(args) == 0
    conv = tmp / "out" / ours[1][0] / ours[1][1]
    stamp = (conv / "view_0/frames/frame_0000.png").stat().st_mtime_ns
    assert sd.main(args) == 0
    assert (conv / "view_0/frames/frame_0000.png").stat().st_mtime_ns == stamp   # not rebuilt
    (conv / "center/masks/mask_0003.png").unlink()
    (conv / "visibility_dict.npy").unlink()
    assert sd.main(["--out", str(tmp / "out"), "--check-only"]) == 1
    problems = sd.check(tmp / "out")
    assert any("center has" in p for p in problems) and any("visibility_dict.npy" in p for p in problems)


def test_interrupted_case_is_rebuilt(setup):
    tmp, ours, args = setup
    half = tmp / "out" / ours[1][0] / ours[1][1] / "view_0" / "frames"
    half.mkdir(parents=True)                        # a run that stopped half way: no .complete marker
    (half / "frame_0000.png").write_bytes(b"broken")
    assert sd.main(args) == 0
    assert len(list(half.glob("*.png"))) == N


def test_refuses_cases_missing_from_the_index(setup, tmp_path):
    tmp, ours, args = setup
    db = tmp / "small.db"
    write_release_db(db, ours[:1])
    with pytest.raises(SystemExit):
        sd.write_index(db, tmp / "out2", sd.our_cases())
    shutil.rmtree(tmp / "out2", ignore_errors=True)
