"""Camera conventions for PersistBench cases (numpy only; torch-free so it is testable on CI).

ReCamMaster conditions on target poses expressed relative to one reference pose:
``rel_i = inv(origin) @ target_i`` (its ``get_relative_pose([cam0, cam_i])``). Which pose is
``origin`` matters for PersistBench, because the input and target trajectories do not start at
the same pose:

* the inference script makes target poses relative to the first **target** pose, so frame 0 of
  the target looks like "no camera change", even though the target camera starts somewhere else;
* training (``train_recammaster.py``) makes them relative to the first **input** pose, so the
  embedding carries the offset between where the input camera is and where the target camera is.

The case tables carry ``camera`` (the target trajectory, ``target_c2w.npy``) and, optionally,
``camera_reference`` (the input trajectory, ``input_c2w.npy``). When ``camera_reference`` is set,
poses are relative to its first pose (training convention); when blank, to the target's first pose
(inference-script convention). `first_pose_offsets` measures how far apart the two first poses
are, which is the whole difference between the conventions (H1):

    python -m vmem.data.cameras --media ~/pb_prepared
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def relative_poses(target_c2w: np.ndarray, reference_c2w: np.ndarray | None = None) -> np.ndarray:
    """(N, 4, 4) target poses relative to ``reference_c2w[0]`` (or ``target_c2w[0]`` if None)."""
    target = np.asarray(target_c2w, dtype=np.float64)
    origin = target[0] if reference_c2w is None else np.asarray(reference_c2w, dtype=np.float64)[0]
    return np.linalg.inv(origin) @ target


def rotation_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle of the rotation between two camera-to-world poses, in degrees."""
    r = a[:3, :3].T @ b[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))))


def first_pose_offsets(input_c2w: np.ndarray, target_c2w: np.ndarray) -> dict:
    """How far the target camera's first pose is from the input camera's first pose."""
    a, b = np.asarray(input_c2w, dtype=np.float64)[0], np.asarray(target_c2w, dtype=np.float64)[0]
    return {"rotation_deg": round(rotation_deg(a, b), 4),
            "translation": float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
            "identical": bool(np.allclose(a, b, atol=1e-6))}


def report(media: Path, tables: list[Path]) -> pd.DataFrame:
    import pandas as pd

    rows = []
    for t in tables:
        for r in pd.read_csv(t, dtype=str, keep_default_na=False).itertuples():
            d = Path(media) / r.subset / r.uid
            rows.append({"subset": r.subset, "uid": r.uid,
                         **first_pose_offsets(np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy"))})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H1: first input pose vs first target pose, per case")
    ap.add_argument("--media", required=True, type=Path, help="prepared media root (<subset>/<uid>/...)")
    ap.add_argument("--tables", nargs="+", type=Path,
                    default=[Path("data/cases/dev.csv"), Path("data/cases/test_candidates.csv")])
    a = ap.parse_args(argv)
    df = report(a.media, a.tables)
    print(df.to_string(index=False))
    print(f"\n{len(df)} cases; identical first pose in {int(df.identical.sum())}; "
          f"rotation {df.rotation_deg.min():.2f}-{df.rotation_deg.max():.2f} deg "
          f"(median {df.rotation_deg.median():.2f}); max translation {df.translation.max():.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
