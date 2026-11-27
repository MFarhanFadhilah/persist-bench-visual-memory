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
    python -m vmem.data.cameras --media ~/pb_prepared --scale-report

**Translation scale (H1, part 2).** ReCamMaster was trained on Unreal Engine cameras converted to
metres (``/100`` in its scripts): starting 3-10 m from the subject and moving 1/4-1 of that
distance; its presets move 1-2 m over the 21 latent poses. PersistBench's poses come from
reconstructions of 360-degree videos and pass through its data generation unchanged, so their
translation unit is not metres by construction. ``--scale-report`` prints each case's camera path
over the 21 latent poses and the single global factor that would bring the median case to a
preset-like path. ``sampling.camera_translation_scale`` (default 1.0, i.e. unchanged) applies such
a factor to the translations of the relative poses; rotations are never changed. It is a setting
to test, not a correction: whether it helps is decided by ``prereg/E0C.md``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


OFFSET_KEYS = {"x", "y", "z", "ramp_latent"}


def check_offset(offset: dict | None) -> dict | None:
    """Validate ``sampling.camera_offset``: ``{x, y, z, ramp_latent}``. x right, y down, z forward (OpenCV axes of
    the origin pose), in the units the model reads (after ``translation_scale``); ``ramp_latent`` >= 0 is the latent
    pose by which the shift is complete (0 = from the first pose on). None or {} = no offset."""
    if not offset:
        return None
    if not isinstance(offset, dict) or set(offset) - OFFSET_KEYS:
        raise ValueError(f"camera_offset must be a mapping with keys from {sorted(OFFSET_KEYS)}, got {offset!r}")
    vals = {k: offset.get(k, 0) for k in OFFSET_KEYS}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals.values()):
        raise ValueError(f"camera_offset values must be numbers, got {offset!r}")
    if vals["ramp_latent"] < 0 or int(vals["ramp_latent"]) != vals["ramp_latent"]:
        raise ValueError(f"camera_offset.ramp_latent must be a whole number >= 0, got {vals['ramp_latent']!r}")
    return {k: float(v) for k, v in vals.items()}


def relative_poses(target_c2w: np.ndarray, reference_c2w: np.ndarray | None = None,
                   translation_scale: float = 1.0, offset: dict | None = None,
                   rotation_only: bool = False) -> np.ndarray:
    """(N, 4, 4) target poses relative to ``reference_c2w[0]`` (or ``target_c2w[0]`` if None), with
    the relative translations multiplied by ``translation_scale`` (1.0 = unchanged), then shifted by ``offset``
    (``check_offset``): the shift is applied in the origin pose's camera axes, growing linearly from nothing at
    pose 0 to its full size at pose ``ramp_latent`` and constant after. Rotations are never changed.

    ``rotation_only`` (``sampling.camera_rotation_only``): every relative translation is set to 0 and the rotations
    kept, i.e. the camera turns as requested but stays at the origin pose's position. It cannot be combined with a
    translation scale or an offset (both would be dropped)."""
    if rotation_only and (translation_scale != 1.0 or check_offset(offset) is not None):
        raise ValueError("camera_rotation_only drops every translation: it cannot be combined with "
                         "camera_translation_scale or camera_offset")
    target = np.asarray(target_c2w, dtype=np.float64)
    origin = target[0] if reference_c2w is None else np.asarray(reference_c2w, dtype=np.float64)[0]
    rel = np.linalg.inv(origin) @ target
    if translation_scale != 1.0:
        if not translation_scale > 0:
            raise ValueError(f"translation_scale must be > 0, got {translation_scale}")
        rel[:, :3, 3] *= float(translation_scale)
    off = check_offset(offset)
    if off is not None:
        ramp = off["ramp_latent"]
        w = np.ones(len(rel)) if ramp == 0 else np.clip(np.arange(len(rel)) / ramp, 0.0, 1.0)
        rel[:, :3, 3] += w[:, None] * np.array([off["x"], off["y"], off["z"]])
    if rotation_only:
        rel[:, :3, 3] = 0.0
    return rel


def path_length(c2w: np.ndarray) -> float:
    """Total distance travelled by the camera centre (same unit as the poses)."""
    t = np.asarray(c2w, dtype=np.float64)[:, :3, 3]
    return float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum())


PRESET_PATH = 2.0   # metres over the 21 latent poses: ReCamMaster presets 5-6, 9-10 move 2.0; 7-8 move 1.0
LATENT_STRIDE = 4   # 81 frames -> 21 latent poses, as ReCamMaster samples them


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


def scale_report(media: Path, tables: list[Path], target_path: float = PRESET_PATH) -> tuple[pd.DataFrame, float]:
    """Per case: camera path over the 21 latent poses; and the global factor for the median case."""
    import pandas as pd

    rows = []
    for t in tables:
        for r in pd.read_csv(t, dtype=str, keep_default_na=False).itertuples():
            d = Path(media) / r.subset / r.uid
            tgt = np.load(d / "target_c2w.npy")[::LATENT_STRIDE]
            inp = np.load(d / "input_c2w.npy")[::LATENT_STRIDE]
            rows.append({"subset": r.subset, "uid": r.uid, "target_path": round(path_length(tgt), 4),
                         "input_path": round(path_length(inp), 4),
                         "target_turn_deg": round(rotation_deg(tgt[0], tgt[-1]), 2),
                         "input_turn_deg": round(rotation_deg(inp[0], inp[-1]), 2)})
    df = pd.DataFrame(rows)
    return df, float(target_path / df.target_path.median())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H1: first input pose vs first target pose, per case")
    ap.add_argument("--media", required=True, type=Path, help="prepared media root (<subset>/<uid>/...)")
    ap.add_argument("--tables", nargs="+", type=Path,
                    default=[Path("data/cases/dev.csv"), Path("data/cases/test_candidates.csv")])
    ap.add_argument("--scale-report", action="store_true",
                    help="camera path lengths and the global translation factor for a preset-like path")
    a = ap.parse_args(argv)
    if a.scale_report:
        df, factor = scale_report(a.media, a.tables)
        print(df.to_string(index=False))
        print(f"\n{len(df)} cases; target path over 21 latent poses: median {df.target_path.median():.3f}, "
              f"range {df.target_path.min():.3f}-{df.target_path.max():.3f}. ReCamMaster presets: 1-2 m.")
        print(f"factor that brings the median case to {PRESET_PATH} m: {factor:.4f} "
              f"(sampling.camera_translation_scale; one factor for all cases)")
        return 0
    df = report(a.media, a.tables)
    print(df.to_string(index=False))
    print(f"\n{len(df)} cases; identical first pose in {int(df.identical.sum())}; "
          f"rotation {df.rotation_deg.min():.2f}-{df.rotation_deg.max():.2f} deg "
          f"(median {df.rotation_deg.median():.2f}); max translation {df.translation.max():.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
