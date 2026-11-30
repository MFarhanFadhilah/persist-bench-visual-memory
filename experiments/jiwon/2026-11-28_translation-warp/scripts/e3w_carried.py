"""E3W amendment 2, descriptive (not registered): how much of the slide the rotation-only clip already carries. Per latent frame:
pred = the requested view's object mask moved back to the pure-turn camera (P0, R_req,k) at the tracked depth;
s = centroid(ref) - centroid(pred) (the slide needed); fraction = (centroid(clip) - centroid(pred)) . s / |s|^2
(0: a pure turn from P0, 1: the clip already sits where the requested camera sees it). Needs e3w_depth.py's tracks.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_carried.py
Writes $E3M_RESULTS/analysis/e3w_carried.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import e3w_depth as D
import e3w_turn as T
import e3w_warp as E
import numpy as np

from vmem.data.inputs import load_mask
from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges

z = np.load(_paths.ANALYSIS / "e3w_depth_tracks.npz")
out = {}
for role, uid in E.CASES.items():
    d = _paths.MEDIA / "static" / uid
    case = json.loads((d / "case.json").read_text())
    K, cin, creq = E.m.model_K(d), np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
    P0 = cin[0][:3, 3]
    hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), E.G)
    lat = [4 * k for k in range(E.G.f)]
    refm = (load_mask(str(d / "reference_mask.npz"), E.G) > 0)[lat]
    a = z[f"{role}_input"]
    tr = [{"fa": int(r[0]), "ua": [r[1], r[2]], "rho": r[4]} for r in a if r[6] > 0]
    vgr = E.tracked(E.CLIPS["rotonly_full"].format(role))[lat]
    rows = []
    for k in range(E.G.f):
        if not (refm[k].any() and vgr[k].any()):
            rows.append(None)
            continue
        zr = D.depth_in(tr, cin, K, creq[lat[k]])
        pred = D.slide_z(refm[k], zr, creq[lat[k]], T.pose(creq[lat[k]][:3, :3], P0), K)
        if not pred.any():
            rows.append(None)
            continue
        cp, cr, cc = E.centroid(pred), E.centroid(refm[k]), E.centroid(vgr[k])
        s = cr - cp
        n = float(s @ s)
        rows.append({"k": k, "slide_px": float(np.sqrt(n)), "fraction": float((cc - cp) @ s / n) if n > 1 else None,
                     "clip_to_ref_px": float(np.linalg.norm(cc - cr)), "clip_to_pred_px": float(np.linalg.norm(cc - cp)),
                     "area_clip_over_ref": float(vgr[k].sum() / refm[k].sum())})
    out[role] = rows
    print(E.NAMES[role])
    for r in rows:
        if r:
            tag = " hidden" if r["k"] in hid else ""
            fr = "  -  " if r["fraction"] is None else f"{r['fraction']:+.2f}"
            print(f"  latent {r['k']:>2}{tag:<7} slide needed {r['slide_px']:5.1f} px, carried {fr}, clip->real "
                  f"{r['clip_to_ref_px']:5.1f} px, clip->pure turn {r['clip_to_pred_px']:5.1f} px, area x{r['area_clip_over_ref']:.2f}")
    h = [r for r in rows if r and r["k"] in hid and r["fraction"] is not None]
    print(f"  hidden: median carried {np.median([r['fraction'] for r in h]):+.2f}, slide needed "
          f"{np.median([r['slide_px'] for r in h]):.0f} px")
(_paths.ANALYSIS / "e3w_carried.json").write_text(json.dumps(out, indent=1))
