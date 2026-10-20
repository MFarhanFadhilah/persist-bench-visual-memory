"""scripts/rebuild_visibility.py: rebuild from annotations, refuse on any mismatch."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("pyarrow")

from vmem.data.visibility import load, make_dict, schedule  # noqa: E402


def setup(tmp_path, tamper=False):
    cases = pd.DataFrame({"subset": ["static", "dynamic", "static"],
                          "uid": ["A_x_0000001_obj_0001", "B_y_0000002_obj_0002", "C_z_0000003_obj_0003"],
                          "purpose": ["dev", "dev", "test_candidate"]})
    cases.to_csv(tmp_path / "cases.csv", index=False)
    ann = cases[["subset", "uid"]].rename(columns={"uid": "id"}).assign(
        frame_count=[75, 61, 76], window_ratio=[0.57, 0.31, 0.12], window_move_ratio=[0.016, 0.2, 0.05])
    (tmp_path / "meta/annotations/static").mkdir(parents=True)
    ann.to_parquet(tmp_path / "meta/annotations/static/test-00000-of-00001.parquet")
    real = tmp_path / "real"
    for r in ann.iloc[:2].itertuples():  # first two have real files
        (real / r.subset / r.id).mkdir(parents=True)
        d = make_dict(r.frame_count, r.window_ratio, r.window_move_ratio)
        if tamper:
            d["view_0_visibility"][40] = 0.0
        np.save(real / r.subset / r.id / "visibility_dict.npy", d, allow_pickle=True)
    return ["--real", str(real), "--out", str(tmp_path / "out"), "--metadata", str(tmp_path / "meta"),
            "--cases", str(tmp_path / "cases.csv")]


def run(args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/rebuild_visibility.py"), *args],
                          cwd=ROOT, capture_output=True, text=True, env={"PYTHONPATH": str(ROOT), "PATH": ""})


def test_rebuild_writes_all_when_real_files_match(tmp_path):
    p = run(setup(tmp_path))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "2/2" in p.stdout
    v = load(tmp_path / "out/static/C_z_0000003_obj_0003/visibility_dict.npy")["view_0_visibility"]
    assert np.array_equal(v, schedule(76, 0.12, 0.05))
    src = pd.read_csv(tmp_path / "out/visibility_sources.csv")
    assert sorted(src.source) == ["real", "real", "rebuilt"]


def test_rebuild_refuses_on_mismatch(tmp_path):
    p = run(setup(tmp_path, tamper=True))
    assert p.returncode != 0 and "nothing written" in (p.stdout + p.stderr)
    assert not (tmp_path / "out").exists()
