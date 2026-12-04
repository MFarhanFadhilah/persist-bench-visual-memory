"""Phase 4, step 2: per-case camera geometry for the translation-distance limit (cameras and masks only).

Per case, on the 81 model frames (vmem.data.matching.model_indices), with every pose relative to input frame 0
(vmem.data.cameras.relative_poses; OpenCV axes: x right, y down, z forward):

  video                 vmem.data.splits.video_id(uid), the bootstrap cluster
  path                  sum of steps between the 21 latent requested poses (::LATENT_STRIDE)
  net_forward/side/y    z, x, y of the last relative requested pose (y points down: net_y > 0 is downward)
  net_disp, loopiness   length of the last relative position; path / net_disp (empty when net_disp < 1e-6)
  dir_primary           forward if net_forward > 0 else backward (as E2C)
  dir_dominant          largest of |net_forward|, |net_side|, |net_y|: forward/backward, sideways or vertical
  looping               loopiness > 2, or net_disp < 1e-6
  max_turn_deg          max rotation_deg(requested_k, input_k) over the hidden window (the input's turn-away)
  max_target_turn_deg   max rotation_deg(requested_k, requested_0) over all model frames
  start_turn_deg        first_pose_offsets(input, requested)["rotation_deg"]
  P_deg                 mean over hidden k of angle(r_0, r_k), r_k the world ray through the reference-mask centroid
  M_<D>_deg             mean over hidden k of angle(C_0 + D r_0 - C_k, r_k), D in DEPTHS (pose units)
  offcentre0_deg        angle(r_0, optical axis R_0[:, 2]); offcentre_hidden_deg its mean over hidden frames
  n_hidden, vis_source  hidden-window length (model frames) and its source ("official")
  n_empty_ref           frames among {0} + hidden with an empty reference mask (no ray at all)
  n_border              hidden frames with a ray but left out of P/M: mask touches the border or < 0.1% of the image
  n_undefined_M         (hidden frame, D) pairs skipped because C_0 + D r_0 - C_k is ~0 (point at the camera)
  frame0_flag           "", "empty", "border" or "tiny": frame 0 unusable, so P and M are left empty
  frame0_area_frac      frame-0 reference mask area / image area
  max_step_ratio        largest / median translation step between the 21 latent requested poses (pose-jump screen)
  max_step              largest translation step between the 21 latent requested poses
  n_hidden_used         hidden frames that enter P and M (0 when frame 0 is unusable)
  *_incl_border         P and M(D) again, keeping border-touching and tiny (nonempty) frames, frame 0 included
                        (sensitivity; only an empty frame-0 mask leaves them empty)

r_k = normalize(R_k @ inv(K) @ [u, v, 1]), (u, v) = (column, row) mean of the mask, R_k camera-to-world.
Hidden window: OFFICIAL labels (<visibility>/<subset>/<uid>/visibility_dict.npy, written by
scripts/rebuild_visibility.py) through vmem.data.matching.case_features(..., official=...).

Reads only subset and uid from the camera table: no score column is read or written.

    ARCHIVE=~/pb_archive/motion_persistence_v7_sampled_2k E3M_RESULTS=~/e3m_results \\
        python experiments/08_scaling_ablations/scripts/p4/scripts/case_geometry.py --uid Film_Animation_vwTFMeeFads_0000017_obj_0003
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data import visibility as official_vis
from vmem.data.archive import ArchiveCase
from vmem.data.cameras import LATENT_STRIDE, first_pose_offsets, path_length, relative_poses, rotation_deg
from vmem.data.matching import case_features, model_indices
from vmem.data.splits import video_id

HERE = Path(__file__).resolve().parents[2]          # experiments/08_scaling_ablations/scripts
DEPTHS = (5, 10, 15, 20, 30, 50, 100)
MIN_AREA = 0.001                                     # fraction of the image
EPS_DISP = 1e-6
EPS_M = 1e-9                                         # |C_0 + D r_0 - C_k| below this (relative to D) = undefined
LOOPY = 2.0


def ang(a: np.ndarray, b: np.ndarray) -> float:
    c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def centroid(mask: np.ndarray) -> np.ndarray:
    """(u, v) = (column, row) mean of the mask pixels."""
    v, u = np.nonzero(mask)
    return np.array([u.mean(), v.mean()])


def ray_uv(K: np.ndarray, R: np.ndarray, uv) -> np.ndarray:
    """World-space unit ray through pixel (u, v), R camera-to-world."""
    r = R @ (np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]))
    return r / np.linalg.norm(r)


def ray(K: np.ndarray, R: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """World-space unit ray through the mask centroid (rows are v, columns are u)."""
    return ray_uv(K, R, centroid(mask))


def mask_state(mask: np.ndarray) -> str:
    """"empty", "border" (touches the image edge), "tiny" (< MIN_AREA of the image) or "ok"."""
    if not mask.any():
        return "empty"
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return "border"
    if mask.mean() < MIN_AREA:
        return "tiny"
    return "ok"


def m_of_d(D: float, r: dict, C: dict, frames: list[int]) -> tuple[float, int]:
    """M(D) over `frames` (each must have a ray), and the number of frames skipped as undefined."""
    vals, undefined = [], 0
    for k in frames:
        x = C[0] + D * r[0] - C[k]
        if np.linalg.norm(x) < EPS_M * max(1.0, D):
            undefined += 1
            continue
        vals.append(ang(x, r[k]))
    return (float(np.mean(vals)) if vals else np.nan), undefined


def geometry(input_c2w: np.ndarray, ref_c2w: np.ndarray, ref_masks: np.ndarray, K: np.ndarray,
             hidden: np.ndarray, depths=DEPTHS) -> dict:
    """Core computation on model frames. input_c2w, ref_c2w: (81, 4, 4); ref_masks: (81, H, W) bool;
    hidden: model-frame indices of the hidden window."""
    hidden = [int(k) for k in hidden]
    rel_ref = relative_poses(ref_c2w, input_c2w)      # requested camera, relative to input frame 0
    last = rel_ref[-1, :3, 3]
    net_side, net_y, net_fwd = (float(x) for x in last)
    net_disp = float(np.linalg.norm(last))
    path = path_length(rel_ref[::LATENT_STRIDE])
    lat_steps = np.linalg.norm(np.diff(rel_ref[::LATENT_STRIDE, :3, 3], axis=0), axis=1)
    loop = path / net_disp if net_disp >= EPS_DISP else np.nan
    dom = int(np.argmax(np.abs([net_fwd, net_side, net_y])))
    out = {
        "path": path, "net_forward": net_fwd, "net_side": net_side, "net_y": net_y, "net_disp": net_disp,
        "loopiness": loop,
        "dir_primary": "forward" if net_fwd > 0 else "backward",
        "dir_dominant": [("forward" if net_fwd > 0 else "backward"), "sideways", "vertical"][dom],
        "looping": bool(net_disp < EPS_DISP or loop > LOOPY),
        "max_turn_deg": max((rotation_deg(ref_c2w[k], input_c2w[k]) for k in hidden), default=np.nan),
        "max_target_turn_deg": max(rotation_deg(rel_ref[k], rel_ref[0]) for k in range(len(rel_ref))),
        "start_turn_deg": first_pose_offsets(input_c2w, ref_c2w)["rotation_deg"],
        "n_hidden": len(hidden),
    }

    frames = [0, *[k for k in hidden if k != 0]]
    state = {k: mask_state(ref_masks[k]) for k in frames}
    r = {k: ray(K, rel_ref[k][:3, :3], ref_masks[k]) for k in frames if state[k] != "empty"}
    C = {k: rel_ref[k][:3, 3] for k in r}
    off = {k: ang(r[k], rel_ref[k][:3, 2]) for k in r}
    out["offcentre0_deg"] = off.get(0, np.nan)
    hid_off = [off[k] for k in hidden if k in off]
    out["offcentre_hidden_deg"] = float(np.mean(hid_off)) if hid_off else np.nan
    out["n_empty_ref"] = sum(state[k] == "empty" for k in frames)
    usable = [k for k in hidden if k != 0 and state[k] == "ok"]
    out["n_border"] = sum(state[k] in ("border", "tiny") for k in hidden if k != 0)
    out["frame0_flag"] = "" if state[0] == "ok" else state[0]

    out.update(p_and_m(r, C, usable if not out["frame0_flag"] else [], depths))
    out["frame0_area_frac"] = float(ref_masks[0].mean())
    med = float(np.median(lat_steps))
    out["max_step_ratio"] = float(lat_steps.max() / med) if med > 0 else np.inf
    out["max_step"] = float(lat_steps.max())
    out["n_hidden_used"] = len(usable) if not out["frame0_flag"] else 0
    # Sensitivity: the same, keeping border-touching and tiny (but nonempty) frames, frame 0 included.
    loose = [k for k in hidden if k != 0 and state[k] != "empty"] if state[0] != "empty" else []
    incl = p_and_m(r, C, loose, depths)
    out["P_deg_incl_border"] = incl["P_deg"]
    for D in depths:
        out[f"M_{D:g}_deg_incl_border"] = incl[f"M_{D:g}_deg"]
    return out


def p_and_m(r: dict, C: dict, frames: list[int], depths=DEPTHS) -> dict:
    """P and M(D) over `frames` (hidden frames with a ray, frame 0 excluded); NaN if there are none."""
    out = {"P_deg": np.nan, **{f"M_{D:g}_deg": np.nan for D in depths}, "n_undefined_M": 0}
    if not frames:
        return out
    out["P_deg"] = float(np.mean([ang(r[0], r[k]) for k in frames]))
    for D in depths:
        out[f"M_{D:g}_deg"], u = m_of_d(D, r, C, frames)
        out["n_undefined_M"] += u
    return out


def load_case(archive: str | Path, vis_root: str | Path, subset: str, uid: str) -> dict:
    """The case on its 81 model frames: input/reference c2w (raw), reference masks, K, hidden window, features."""
    c = ArchiveCase.open(archive, subset, uid)
    cam_in, cam_ref = c.camera("input"), c.camera("reference")
    cin, cref, K = cam_in["cam_poses"], cam_ref["cam_poses"], cam_ref["cam_intrinsic"]
    m_in, m_ref = c.masks("input"), c.masks("reference")
    H, W = m_ref.shape[1:]
    k_size = (round(2 * K[1, 2]), round(2 * K[0, 2]))         # (H, W) implied by the principal point
    if k_size != (H, W) or not np.allclose(K, cam_in["cam_intrinsic"]):
        raise ValueError(f"{uid}: masks {H}x{W} vs K principal point {k_size} (or input/reference K differ)")
    off = official_vis.view0(Path(vis_root) / subset / uid / "visibility_dict.npy")
    feats = case_features(m_in, cin, cref, official=off)
    idx = model_indices(len(cin))
    a, b = (int(x) for x in feats["hidden_frames"].split("-")) if feats["hidden_frames"] else (0, -1)
    return {"input_c2w": cin[idx], "ref_c2w": cref[idx], "ref_masks": m_ref[idx], "K": K,
            "hidden": np.arange(a, b + 1), "features": feats}


def case_row(archive: str | Path, vis_root: str | Path, subset: str, uid: str, depths=DEPTHS) -> dict:
    d = load_case(archive, vis_root, subset, uid)
    feats = d["features"]
    g = geometry(d["input_c2w"], d["ref_c2w"], d["ref_masks"], d["K"], d["hidden"], depths)
    late = ("frame0_area_frac", "n_hidden_used", "max_step_ratio", "max_step")
    added = {k: g.pop(k) for k in list(g) if k in late or k.endswith("_incl_border")}
    return {"subset": subset, "uid": uid, "video": video_id(pd.Series([uid]))[0], **g,
            "vis_source": feats["visibility_source"], "hidden_frames": feats["hidden_frames"], **added}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=os.environ.get("ARCHIVE"))
    ap.add_argument("--visibility", default=(Path(os.environ["E3M_RESULTS"]) / "p4" / "visibility")
                    if os.environ.get("E3M_RESULTS") else None)
    ap.add_argument("--paths", type=Path, default=HERE.parents[1] / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    ap.add_argument("--uid", nargs="*", help="only these static uids (default: every static row)")
    ap.add_argument("--extra-depths", nargs="*", type=float, default=[],
                    help="extra D values to print (e.g. 1e4), not written to the table")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if not a.archive or not a.visibility:
        raise SystemExit("set ARCHIVE and E3M_RESULTS (or pass --archive / --visibility)")
    cases = pd.read_csv(a.paths, usecols=["subset", "uid"])
    cases = cases[cases.subset == "static"]
    if a.uid:
        missing = set(a.uid) - set(cases.uid)
        if missing:
            raise SystemExit(f"not static rows of {a.paths.name}: {sorted(missing)}")
        cases = cases[cases.uid.isin(a.uid)]
    depths = tuple(DEPTHS) + tuple(a.extra_depths)
    rows, errors = [], []
    for i, (s, u) in enumerate(zip(cases.subset, cases.uid), 1):
        try:
            rows.append(case_row(a.archive, a.visibility, s, u, depths))
        except Exception as e:                       # report every failing case, keep going
            errors.append(f"{s}/{u}: {type(e).__name__}: {e}")
        if i % 100 == 0:
            print(f"[{i}/{len(cases)}]", flush=True)
    for e in errors:
        print("ERROR", e)
    t = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        extra = [f"M_{D:g}_deg{x}" for D in a.extra_depths for x in ("", "_incl_border")]
        t.drop(columns=extra).to_csv(a.out, index=False)
        print(f"wrote {len(t)} rows to {a.out}")
    if len(t) <= 10:
        with pd.option_context("display.width", 200, "display.max_columns", None,
                               "display.float_format", "{:.4g}".format):
            print(t.drop(columns=["subset"]).set_index("uid").T.to_string())
    print(f"{len(t)} cases, {len(errors)} errors")


if __name__ == "__main__":
    main()
