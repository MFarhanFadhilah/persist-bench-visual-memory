"""E2-R (PREREG.md), the measure: how much the INPUT camera's rotation moves the object across the input view.

Input-only (input video's masks and the input cameras; no reference-view pixel, mask or camera; no score). Per
case, on the 81 model frames (vmem.data.matching.model_indices), with K the input intrinsics and R_k the input
camera-to-world rotation:
  d_k        unit ray through the input object-mask centroid at frame k, in camera k's own axes: inv(K) [u, v, 1]
  dhat_k     where the frame-0 ray would point in camera k if the object direction stayed fixed in the world (pure
             rotation, object at infinity): R_k^T R_0 d_0
  usable k   input mask non-empty, not touching the border, >= 0.1% of the image (Phase 4's mask_state == "ok");
             frame 0 must be usable, otherwise the case gets no measure (in_frame0_state says why)
Columns (degrees):
  in_obs_mean_deg / _max   mean / max over usable k >= 1 of angle(d_0, d_k): the object's observed motion in the input
  in_rot_mean_deg / _max   mean / max of angle(d_0, dhat_k): the part the input camera's rotation explains
  in_resid_mean_deg / _max mean / max of angle(d_k, dhat_k): the residual (translation parallax, object motion,
                           mask changes)
  in_turn_mean_deg / _max  mean / max over all 81 model frames of rotation_deg(input_k, input_0): the input camera's
                           own turn, whether or not the object is visible
  n_in_usable              usable frames k >= 1
in_rot_mean_deg is E2-R's "input-rotation motion". Phase 4's mask_state, ray and angle helpers are used unchanged
(hans_e1/p4/scripts/case_geometry.py).

    ARCHIVE=~/pb_archive/motion_persistence_v7_sampled_2k \\
        python notebooks/hans_e2/scripts/rotation_measure.py --uid <uid> ...          # print a few cases
    python notebooks/hans_e2/scripts/rotation_measure.py --out notebooks/hans_e2/t3/rotation_cases.csv   # all 945
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1 import HANS_E1, load  # noqa: E402

cg = load("p4/scripts/case_geometry.py")
CASE_TABLE = HANS_E1 / "p4" / "analysis" / "distance_limit_cases.csv"


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def measure(input_c2w: np.ndarray, input_masks: np.ndarray, K: np.ndarray) -> dict:
    """input_c2w (81, 4, 4), input_masks (81, H, W) on model frames; K (3, 3)."""
    from vmem.data.cameras import rotation_deg
    Kinv = np.linalg.inv(K)
    R = input_c2w[:, :3, :3]
    turn = np.array([rotation_deg(input_c2w[k], input_c2w[0]) for k in range(len(input_c2w))])
    out = {"in_turn_mean_deg": float(turn.mean()), "in_turn_max_deg": float(turn.max())}
    state0 = cg.mask_state(input_masks[0])
    out["in_frame0_state"] = state0
    keys = ("obs", "rot", "resid")
    if state0 != "ok":
        out.update({f"in_{k}_{s}_deg": np.nan for k in keys for s in ("mean", "max")}, n_in_usable=0)
        return out
    d0 = unit(Kinv @ np.r_[cg.centroid(input_masks[0]), 1.0])
    vals = {k: [] for k in keys}
    for k in range(1, len(input_masks)):
        if cg.mask_state(input_masks[k]) != "ok":
            continue
        dk = unit(Kinv @ np.r_[cg.centroid(input_masks[k]), 1.0])
        dhat = R[k].T @ R[0] @ d0
        vals["obs"].append(cg.ang(d0, dk))
        vals["rot"].append(cg.ang(d0, dhat))
        vals["resid"].append(cg.ang(dk, dhat))
    for k in keys:
        v = np.asarray(vals[k])
        out[f"in_{k}_mean_deg"] = float(v.mean()) if len(v) else np.nan
        out[f"in_{k}_max_deg"] = float(v.max()) if len(v) else np.nan
    out["n_in_usable"] = len(vals["obs"])
    return out


def case_measure(archive: str | Path, subset: str, uid: str) -> dict:
    from vmem.data.archive import ArchiveCase
    from vmem.data.matching import model_indices
    c = ArchiveCase.open(archive, subset, uid)
    cam = c.camera("input")
    m = c.masks("input")
    K = cam["cam_intrinsic"]
    H, W = m.shape[1:]
    if (round(2 * K[1, 2]), round(2 * K[0, 2])) != (H, W):
        raise ValueError(f"{uid}: input masks {H}x{W} vs K principal point")
    idx = model_indices(len(cam["cam_poses"]))
    return {"subset": subset, "uid": uid, **measure(cam["cam_poses"][idx], m[idx], K)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=os.environ.get("ARCHIVE", str(Path.home() / "pb_archive" /
                                                                       "motion_persistence_v7_sampled_2k")))
    ap.add_argument("--uid", nargs="*", help="only these static uids (default: every static case of Phase 4)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cases = pd.read_csv(CASE_TABLE, usecols=["subset", "uid"])
    cases = cases[cases.subset == "static"]
    if a.uid:
        cases = cases[cases.uid.isin(a.uid)]
        missing = set(a.uid) - set(cases.uid)
        if missing:
            raise SystemExit(f"not in Phase 4's static table: {sorted(missing)}")
    rows, errors = [], []
    for i, (s, u) in enumerate(zip(cases.subset, cases.uid), 1):
        try:
            rows.append(case_measure(a.archive, s, u))
        except Exception as e:
            errors.append(f"{u}: {type(e).__name__}: {e}")
        if i % 100 == 0:
            print(f"[{i}/{len(cases)}]", flush=True)
    for e in errors:
        print("ERROR", e)
    t = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.out, index=False, float_format="%.5g")
        print(f"wrote {len(t)} rows to {a.out}")
    if len(t) <= 10:
        with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
            print(t.drop(columns="subset").set_index("uid").T.to_string())
    print(f"{len(t)} cases, {len(errors)} errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
