"""E3I amendment 9d: can a rotation-only camera place each object at all, geometrically?

A perfect rotation-only render looks from the camera's first position, turned as the requested camera is at frame k
(ReCamMaster's rotation-only input: the requested rotations relative to the input's first pose, translation 0; the two
cameras share their centre, so that first position is the requested camera's too). It puts the object where its
frame-0 direction lands, p'_k ~ K R_k^T d_0, with d_0 the world ray through the object's reference-mask centroid at
frame 0. The truth is the centroid at frame k. Moving the reference mask at k by (p'_k - p_k) and comparing it with
itself gives the IoU a perfect rotation-only render would score (Hans's rule needs >= 0.15 in the hidden frames).
Also: the object's parallax (angle between d_0 and d_k) and the depth it implies (the two rays triangulated).

Decision (prereg/E3I.md 9d): the far-versus-travel explanation accounts for the data if the predicted IoU is < 0.15
where rotation-only failed (neg4, neg6) and >= 0.15 where the object stayed in place (lost, kept). The reference mask
only measures here (it never generates). A mask centroid is not a fixed 3D point (E3T's caveat).

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3i_rotonly_geometry.py
Writes $E3M_RESULTS/analysis/e3i_rotonly_geometry.json.
"""
import json
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.data.inputs import load_mask
from vmem.data.tokens import TokenGrid, latent_frames_from_video_frames, parse_frame_ranges

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
import e3i_results as R  # noqa: E402  (PAIR, MORE, hidden_frames)
import e3o_measure as m  # noqa: E402  (model_K: intrinsics after the model's crop)

G = TokenGrid()
OUTCOME = {"kept": "in place in every condition", "lost": "rescued by inject10_rotonly",
           "neg4": "not in place (rotation-only)", "neg6": "not in place (rotation-only)"}


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5]) if len(xs) else None


def shifted(mask, dx, dy):
    out = np.zeros_like(mask)
    H, W = mask.shape
    dx, dy = int(round(dx)), int(round(dy))
    if abs(dx) >= W or abs(dy) >= H:
        return out
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = mask[max(-dy, 0):H + min(-dy, 0),
                                                                     max(-dx, 0):W + min(-dx, 0)]
    return out


def triangulate(C0, d0, Ck, dk):
    """Closest points of the rays C0 + s d0 and Ck + t dk (unit d): (s, t), or None when nearly parallel."""
    w = C0 - Ck
    a, b, c, d, e = d0 @ d0, d0 @ dk, dk @ dk, d0 @ w, dk @ w
    den = a * c - b * b
    if den < 1e-10:
        return None
    return (b * e - c * d) / den, (a * e - b * d) / den


def main() -> int:
    out = {}
    for role, uid in {**R.PAIR, **R.MORE}.items():
        d = _paths.MEDIA / "static" / uid
        K, Ki = m.model_K(d), np.linalg.inv(m.model_K(d))
        c2w = np.load(d / "target_c2w.npy")
        refm = load_mask(str(d / "reference_mask.npz"), G) > 0
        hid = latent_frames_from_video_frames(parse_frame_ranges(R.hidden_frames(uid)), G)
        c0 = centroid(refm[0])
        d0 = c2w[0][:3, :3] @ (Ki @ np.array([*c0, 1.0]))
        d0 /= np.linalg.norm(d0)
        C0 = c2w[0][:3, 3]
        rows = []
        for lat in range(G.f):
            k = 4 * lat
            ck = centroid(refm[k])
            if ck is None:
                rows.append({"latent": lat, "visible": False})
                continue
            Rk, Ck = c2w[k][:3, :3], c2w[k][:3, 3]
            cam = Rk.T @ d0                                       # the frame-0 direction in the turned camera
            dk = Rk @ (Ki @ np.array([*ck, 1.0]))
            dk /= np.linalg.norm(dk)
            par = float(np.degrees(np.arccos(np.clip(d0 @ dk, -1, 1))))
            tri = triangulate(C0, d0, Ck, dk)
            travel = float(np.linalg.norm(Ck - C0))
            r = {"latent": lat, "visible": True, "travel": travel, "parallax_deg": par,
                 "depth_now": float(tri[1]) if tri and tri[1] > 0 and par >= 0.5 else None}
            if cam[2] <= 0:
                r.update({"offset_px": None, "predicted_iou": 0.0})
            else:
                p = (K @ cam)[:2] / cam[2]
                off = p - ck
                mk = refm[k]
                s = shifted(mk, *off)
                r.update({"offset_px": float(np.hypot(*off)), "predicted_iou": float((s & mk).sum() / max((s | mk).sum(), 1)),
                          "object_width_px": float(np.ptp(np.nonzero(mk)[1]) + 1)})
            rows.append(r)
        hrows = [r for r in rows if r["latent"] in hid and r["visible"]]
        pred = float(np.mean([r["predicted_iou"] for r in hrows])) if hrows else None
        depths = [r["depth_now"] for r in hrows if r["depth_now"]]
        out[role] = {"uid": uid, "hidden_latents": hid, "outcome": OUTCOME[role], "predicted_iou_hidden": pred,
                     "explained": None if pred is None else (pred < 0.15) == role.startswith("neg"),
                     "median_offset_px_hidden": float(np.median(offs)) if (offs := [r["offset_px"] for r in hrows
                                                                                  if r["offset_px"] is not None]) else None,
                     "behind_camera_share_hidden": float(np.mean([r["offset_px"] is None for r in hrows])) if hrows else None,
                     "median_parallax_deg_hidden": float(np.median([r["parallax_deg"] for r in hrows])) if hrows else None,
                     "median_depth_hidden": float(np.median(depths)) if depths else None,
                     "travel_end": float(np.linalg.norm(c2w[-1][:3, 3] - C0)), "per_latent": rows}
        o = out[role]
        off_txt = "behind the camera" if o["median_offset_px_hidden"] is None else f"{o['median_offset_px_hidden']:.0f} px"
        print(f"{role:<4} {OUTCOME[role]:<32} perfect rotation-only IoU (hidden) {o['predicted_iou_hidden']:.2f} | "
              f"offset {off_txt}, parallax {o['median_parallax_deg_hidden']:.1f} deg, "
              f"depth ~{o['median_depth_hidden'] if o['median_depth_hidden'] is None else round(o['median_depth_hidden'])} "
              f"vs travel {o['travel_end']:.1f} -> {'consistent' if o['explained'] else 'NOT explained by geometry'}")
    f = _paths.ANALYSIS / "e3i_rotonly_geometry.json"
    f.write_text(json.dumps(out, indent=1))
    print("wrote", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
