"""The requested camera's path, and a copy of it with smaller translations (hans_e1, the camera-units run).

PersistBench's camera translations are not in metres (prereg/E0C.md): the two clips' requested paths are 23.25
(lost) and 12.49 (kept) units over the 21 latent poses, against 1-2 m for ReCamMaster's presets. If the model reads
them as metres it slides the camera sideways far more than intended, and nearby objects shift in the picture without
any turn: the "unexplained" movement in tower.py could be that. This tool tests it without touching the repo's code:

  --report      the requested camera's path per latent frame, relative to the input camera's first pose (the
                convention the runs use): sideways (x, + right), down (y), forward (z), yaw, distance so far.
  --build-table copies the case table with each row's requested camera (the `camera` column, target_c2w.npy)
                replaced by a copy whose translations are scaled by --scale about the input camera's first pose.
                Rotations are unchanged. This is exactly main's `sampling.camera_translation_scale` (relative pose
                inv(ref0) @ pose, translation times the scale), which this branch does not have; nothing else in
                the table changes.

    python experiments/_shared/camera_units.py --report --case-dir <data>/static/<uid>
    python experiments/_shared/camera_units.py --build-table <cases.csv> --data-root <data> --scale 0.1794 \\
        --out-dir <drive>/hans_e1_units/x0.1794 --out-table /content/hans_e1_cases_units.csv
    python experiments/_shared/camera_units.py --build-table <cases.csv> --data-root <data> \\
        --scales-json <uid -> factor .json> --out-dir ... --out-table ...      # one factor per case (TTM Phase 2)

0.1794 = 2.0 / 11.146: brings the median PersistBench path (11.146 units over the 21 latent poses, 34 cases) to
the presets' 2.0 m (prereg/E0C.md). Tests: tests/experiments/test_shared_camera_units.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LATENT_STRIDE = 4   # 81 frames -> 21 latent poses, as ReCamMaster samples them


def scale_translations(target_c2w: np.ndarray, reference_c2w: np.ndarray | None, scale: float) -> np.ndarray:
    """Camera-to-world poses with every camera centre moved toward the reference's first centre by ``scale``.

    t' = t0 + scale * (t - t0), rotations unchanged. The runs feed inv(ref0) @ pose to the model, whose translation
    is R0^T (t - t0): scaling the centres this way scales exactly that, as main's camera_translation_scale does.
    """
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    target = np.asarray(target_c2w, dtype=np.float64).copy()
    origin = target[0] if reference_c2w is None else np.asarray(reference_c2w, dtype=np.float64)[0]
    t0 = origin[:3, 3]
    target[:, :3, 3] = t0 + scale * (target[:, :3, 3] - t0)
    return target


def scale_forward(target_c2w: np.ndarray, reference_c2w: np.ndarray | None, scale: float) -> np.ndarray:
    """Camera-to-world poses whose FORWARD movement only is scaled: in the reference's first-pose axes (OpenCV, z =
    the input camera's initial viewing direction) the z part of each camera centre's offset is multiplied by
    ``scale``; sideways (x), vertical (y) and every rotation are unchanged. The model's input inv(ref0) @ pose then
    has exactly its z translation scaled."""
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    target = np.asarray(target_c2w, dtype=np.float64)
    origin = target[0] if reference_c2w is None else np.asarray(reference_c2w, dtype=np.float64)[0]
    rel = np.linalg.inv(origin) @ target
    rel[:, 2, 3] *= scale
    return origin @ rel


def relative_to(target_c2w: np.ndarray, reference_c2w: np.ndarray | None) -> np.ndarray:
    target = np.asarray(target_c2w, dtype=np.float64)
    origin = target[0] if reference_c2w is None else np.asarray(reference_c2w, dtype=np.float64)[0]
    return np.linalg.inv(origin) @ target


def path_table(target_c2w: np.ndarray, reference_c2w: np.ndarray | None) -> pd.DataFrame:
    """One row per latent pose: where the requested camera is, in the input camera's first-pose axes
    (OpenCV: x right, y down, z forward), its yaw (+ = turned right) and the distance travelled so far."""
    target_c2w = np.asarray(target_c2w)
    if target_c2w.ndim != 3 or target_c2w.shape[1:] != (4, 4):
        raise ValueError(f"expected (N, 4, 4) camera-to-world poses, got {target_c2w.shape} (a ready-made embedding?)")
    rel = relative_to(target_c2w[::LATENT_STRIDE] if len(target_c2w) == 81 else target_c2w, reference_c2w)
    t = rel[:, :3, 3]
    fwd = rel[:, :3, 2]
    step = np.r_[0.0, np.linalg.norm(np.diff(t, axis=0), axis=1)]
    return pd.DataFrame({
        "latent_frame": np.arange(len(rel)), "video_frame": np.arange(len(rel)) * LATENT_STRIDE,
        "sideways_x": t[:, 0], "down_y": t[:, 1], "forward_z": t[:, 2],
        "yaw_deg": np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2])), "distance_so_far": np.cumsum(step),
    })


def cap_scale(target_c2w: np.ndarray, reference_c2w: np.ndarray | None, cap: float) -> float:
    """min(1, cap / path): the factor that shortens a requested path longer than ``cap`` (same units) to ``cap``,
    path measured as in path_table (21 latent poses, relative to the reference's first pose); shorter paths keep 1."""
    path = float(path_table(target_c2w, reference_c2w)["distance_so_far"].iloc[-1])
    return 1.0 if path <= cap else cap / path


def build_table(table: Path, data_root: Path, scale: float, out_dir: Path, out_table: Path,
                uids: list[str] | None = None, cap: float | None = None, forward_only: bool = False,
                scales: dict[str, float] | None = None) -> pd.DataFrame:
    """Write scaled copies of the requested camera of every row (or only the rows in ``uids``) under
    out_dir/<uid>/, and a table pointing at them; other rows keep their camera unchanged. With ``cap``, each row's
    factor is cap_scale() instead of ``scale``; rows whose factor is 1 keep their own camera file. With ``scales``
    (uid -> factor), each listed row gets its own factor and only those rows are scaled."""
    df = pd.read_csv(table, dtype=str, keep_default_na=False)
    if scales is not None:
        if cap is not None or uids is not None:
            raise ValueError("scales replaces both cap and uids")
        uids = list(scales)
        df["scale"] = "1.0"

    def resolve(p: str) -> Path | None:
        return None if not p else (Path(p) if Path(p).is_absolute() else Path(data_root) / p)

    out_dir.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(uids or []) - set(df["uid"]))
    if unknown:
        raise ValueError(f"--uids not in {table}: {unknown}")
    for i, row in df.iterrows():
        if uids is not None and row["uid"] not in uids:
            continue
        target, ref = resolve(row["camera"]), resolve(row.get("camera_reference", ""))
        if target is None or target.suffix != ".npy":
            raise ValueError(f"{row['uid']}: camera {row['camera']!r} is not a c2w .npy file; nothing to scale")
        tgt_c2w, ref_c2w = np.load(target), (np.load(ref) if ref else None)
        factor = scale if cap is None else cap_scale(tgt_c2w, ref_c2w, cap)
        if scales is not None:
            factor = float(scales[row["uid"]])
            df.loc[i, "scale"] = f"{factor:.6g}"
        if cap is not None and "scale" not in df:
            df["scale"] = "1.0"
        if cap is not None:
            df.loc[i, "scale"] = f"{factor:.6g}"
            if factor == 1.0:
                continue
        scaled = (scale_forward if forward_only else scale_translations)(tgt_c2w, ref_c2w, factor)
        dest = out_dir / row["uid"] / "target_c2w.npy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, scaled)
        (dest.parent / "scale.json").write_text(json.dumps(
            {"scale": factor, "cap": cap, "forward_only": forward_only, "from": str(target),
             "about_first_pose_of": str(ref) if ref else "target itself"}, indent=1))
        df.loc[i, "camera"] = str(dest.resolve())
    out_table.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_table, index=False)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", action="store_true", help="print the requested camera's path for --case-dir")
    ap.add_argument("--case-dir", type=Path, help="<data_root>/<subset>/<uid> (target_c2w.npy, input_c2w.npy)")
    ap.add_argument("--build-table", type=Path, help="case table to copy with scaled requested cameras")
    ap.add_argument("--data-root", type=Path, help="what the table's relative paths are relative to")
    ap.add_argument("--scale", type=float, default=0.1794)
    ap.add_argument("--out-dir", type=Path, help="where the scaled camera files go")
    ap.add_argument("--out-table", type=Path, help="the new case table")
    ap.add_argument("--uids", nargs="+", help="scale only these cases (default: every row)")
    ap.add_argument("--cap", type=float, help="instead of --scale: shorten each path longer than this to it")
    ap.add_argument("--forward-only", action="store_true", help="apply --scale to the forward (z) movement only")
    ap.add_argument("--scales-json", type=Path, help="instead of --scale: a JSON {uid: factor}, one per case")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    if a.report:
        if a.case_dir is None:
            ap.error("--report needs --case-dir")
        d = a.case_dir.expanduser()
        ref = d / "input_c2w.npy"
        t = path_table(np.load(d / "target_c2w.npy"), np.load(ref) if ref.exists() else None)
        print(f"{d.name}: requested camera relative to the input camera's first pose (dataset units)")
        print(t.round(3).to_string(index=False))
        print(f"\npath over the 21 latent poses: {t['distance_so_far'].iloc[-1]:.2f} units; sideways at latent 5: "
              f"{t['sideways_x'].iloc[5]:+.3f}, at latent 20: {t['sideways_x'].iloc[-1]:+.3f}; "
              f"yaw at latent 20: {t['yaw_deg'].iloc[-1]:+.1f} deg")
        return 0
    if a.build_table is None or a.data_root is None or a.out_dir is None or a.out_table is None:
        ap.error("--build-table needs --data-root, --out-dir and --out-table (or use --report)")
    if a.cap is not None and a.forward_only:
        ap.error("--cap and --forward-only do not combine")
    if a.scales_json is not None and (a.cap is not None or a.uids):
        ap.error("--scales-json does not combine with --cap or --uids")
    scales = json.loads(a.scales_json.read_text()) if a.scales_json else None
    df = build_table(a.build_table, a.data_root, a.scale, a.out_dir, a.out_table, a.uids, a.cap, a.forward_only,
                     scales)
    if a.cap is not None:
        print(f"cap {a.cap}: per-case factors " + ", ".join(f"{u}={f}" for u, f in zip(df["uid"], df["scale"])))
    if a.cap is not None:
        n = int((df["scale"].astype(float) != 1.0).sum())
        print(f"shortened {n} of {len(df)} requested paths to {a.cap} -> {a.out_table}")
    elif scales is not None:
        print("per-case factors: " + ", ".join(f"{u}={f:.4g}" for u, f in scales.items()) + f" -> {a.out_table}")
    else:
        what = "forward movement of the requested cameras" if a.forward_only else "the requested cameras"
        print(f"scaled {what} by {a.scale} for {len(a.uids) if a.uids else len(df)} of {len(df)} "
              f"cases -> {a.out_table}")
    for _, row in df.iterrows():
        print(f"  {row['uid']}: {row['camera']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
