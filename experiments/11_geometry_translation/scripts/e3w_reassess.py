"""E3W, the failing cases (descriptive; no generated clip is read): the tree (neg4) and the high-rise (neg6).

E3I lost both objects with every camera it tried (step-10 previews), and 9d said no rotation-only render can place
them: the tree is behind the turned camera, the high-rise lands 106 px off. Here, from points tracked on the object in
the INPUT (e3w_depth.py's method, its synthetic gate repeated with these cameras):

0. do the case's poses agree with its own footage? Per frame pair (f, f+5): the relative turn and heading that the
   pixels alone give (essential matrix from Lucas-Kanade tracks, RANSAC), against the poses', for the input and the
   requested view;
1. the object's 3D points X_i: the tracked points if >= 20 are valid (amendment 2's rule), otherwise E3W's
   mask-centroid point W if valid (its registered rule), otherwise none;
2. check (analysis only): projected into the requested camera at each frame, do the input's points land on the
   requested view's object mask?
3. the pure turn (ReCamMaster's rotation-only camera: position P0, turned as R_req,k): share of the points in front
   and inside the frame (can the clip contain the object at all?), and the slide still needed (px) for those in
   frame;
5. (analysis only, rule 12) the same pure-turn and pivot geometry from the requested view's own mask-centroid
   point (its rays from P_k through the reference-mask centroid, E3W's triangulation), for a case whose input gives
   no point;
4. the pivot: the smallest move from P0 straight toward P_k (camera turned as R_req,k) that brings >= half of the
   points in front and inside the frame, i.e. how much translation the model must be given before the object can be
   in its clip; the rest would be slid by geometry.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_reassess.py
Writes $E3M_RESULTS/analysis/e3w_reassess.json and $E3M_RESULTS/figures/e3w_reassess.jpg.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import e3w_depth as D
import e3w_turn as T
import e3w_warp as E
import numpy as np

from vmem.data import reproject
from vmem.data.inputs import load_mask
from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges

CASES = {"neg4": ("Science_Technology_NCV9Zaha1uY_0000035_obj_0016", "tree"),
         "neg6": ("Travel_Events_yd5rmt7dn0s_0000035_obj_0001", "high-rise")}
NINE_D = {"neg4": "behind the turned camera", "neg6": "106 px off"}
W_, H_ = 832, 480


def points(tr, c2ws, K):
    """3D points of the valid tracks with rho > 0."""
    Ki = np.linalg.inv(K)
    out = []
    for t in tr:
        if t["rho"] > 0:
            c = c2ws[t["fa"]]
            out.append(c[:3, 3] + c[:3, :3] @ (Ki @ np.array([t["ua"][0], t["ua"][1], 1.0])) / t["rho"])
    return np.array(out)


def view(X, c2w, K):
    """Pixels (OpenCV convention) of points X in camera c2w, and masks: in front, in front and inside the frame."""
    Xc = (c2w[:3, :3].T @ (X - c2w[:3, 3]).T).T
    front = Xc[:, 2] > 1e-6
    p = (K @ Xc.T).T
    px = p[:, :2] / np.where(front, p[:, 2], 1.0)[:, None] - 0.5
    inside = front & (px[:, 0] >= 0) & (px[:, 0] < W_) & (px[:, 1] >= 0) & (px[:, 1] < H_)
    return px, front, inside


def on_mask(px, inside, mask, grow=4):
    m = cv2.dilate(mask.astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8)) > 0
    q = np.round(px[inside]).astype(int)
    return float(m[q[:, 1], q[:, 0]].mean()) if len(q) else 0.0


def pose_agreement(gray, c2w, K):
    """Median (and 90th percentile) disagreement between the poses and the pixels over frame pairs (f, f+5)."""
    ang = lambda R: float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))   # noqa: E731
    rot, head = [], []
    for a in range(0, len(gray) - 9, 4):
        b = a + 5
        p0 = cv2.goodFeaturesToTrack(gray[a], 1500, 0.01, 7)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(gray[a], gray[b], p0, None, winSize=(21, 21), maxLevel=4)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray[b], gray[a], p1, None, winSize=(21, 21), maxLevel=4)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < 0.5)
        x0, x1 = p0.reshape(-1, 2)[ok] + 0.5, p1.reshape(-1, 2)[ok] + 0.5
        Em, inl = cv2.findEssentialMat(x0, x1, K, cv2.RANSAC, 0.999, 1.0)
        if Em is None or Em.shape != (3, 3):
            continue
        _, Ri, ti, _ = cv2.recoverPose(Em, x0, x1, K, mask=inl)
        Tm = reproject.c2c(c2w[a], c2w[b])
        rot.append(ang(Ri @ Tm[:3, :3].T))
        tn = Tm[:3, 3] / max(np.linalg.norm(Tm[:3, 3]), 1e-9)
        head.append(float(np.degrees(np.arccos(min(1.0, abs(float(ti.ravel() @ tn)))))))
    return {"rotationDeg": [float(np.median(rot)), float(np.percentile(rot, 90))],
            "headingDeg": [float(np.median(head)), float(np.percentile(head, 90))], "pairs": len(rot)}


def pivot(X, Rk, P0, Pk, K):
    """The smallest move from P0 straight toward Pk (turned as Rk) with >= half of X in front and in frame."""
    for s in np.linspace(0, 1, 201):
        if view(X, T.pose(Rk, P0 + s * (Pk - P0)), K)[2].mean() >= 0.5:
            return float(s * np.linalg.norm(Pk - P0))
    return None


def oracle_geometry(ref_m, creq, K, P0, hid):
    """Analysis only: the requested view's mask-centroid point, and per hidden latent frame the pure turn's view of
    it and the pivot."""
    frames = [f for f in range(len(ref_m)) if ref_m[f].any()]
    tri = E.triangulate(ref_m, creq, K, frames)
    out = {"triangulation": {k: v for k, v in tri.items() if k != "frames"}, "hidden": []}
    if tri["W"] is None:
        return out
    X = np.asarray(tri["W"])[None]
    for k in hid:
        f = 4 * k
        Rk, Pk = creq[f][:3, :3], creq[f][:3, 3]
        _, front, ins = view(X, T.pose(Rk, P0), K)
        pr, _, inr = view(X, creq[f], K)
        out["hidden"].append({"k": k, "turn_front": bool(front[0]), "turn_inFrame": bool(ins[0]),
                              "req_onMask": on_mask(pr, inr, ref_m[f]), "pivot": pivot(X, Rk, P0, Pk, K),
                              "travel": float(np.linalg.norm(Pk - P0)),
                              "depth_req": float((creq[f][:3, :3].T @ (X[0] - Pk))[2]),
                              "distance_P0": float(np.linalg.norm(X[0] - P0))})
    return out


def gate(cin, K, src_m, vis):
    """e3w_depth's synthetic gate with this case's cameras, anchored at the first visible frame."""
    f0 = vis[0]
    c = cin[f0:]
    rows = []
    for Z0 in (50.0, 200.0):
        gray, masks = D.render_synthetic(c, K, src_m[f0], Z0, len(vis))
        info, _ = D.object_depth(D.tracks_rho(gray, masks, range(len(vis)), c, K), c, K, c[0])
        z = info.get("depth0")
        rows.append({"Z0": Z0, "depth": z, "valid": info["valid"], "pass": z is not None and abs(z - Z0) / Z0 <= 0.1})
    return rows


def main() -> int:
    geo = json.loads((_paths.ANALYSIS / "e3i_rotonly_geometry.json").read_text())
    res, fig_rows = {}, []
    for role, (uid, name) in CASES.items():
        d = _paths.MEDIA / "static" / uid
        case = json.loads((d / "case.json").read_text())
        K = E.m.model_K(d)
        cin, creq = np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
        P0 = cin[0][:3, 3]
        hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), E.G)
        lat = [4 * k for k in range(E.G.f)]
        src_m = load_mask(str(d / "source_mask.npz"), E.G) > 0
        ref_m = load_mask(str(d / "reference_mask.npz"), E.G) > 0
        vis = D.visible_frames(case)
        g = gate(cin, K, src_m, vis)
        in_rgb = E.m.input_rgb(d / "source.mp4")
        gin = D.grey(in_rgb)
        poses = {"input": pose_agreement(gin, cin, K),
                 "requested": pose_agreement(D.grey(E.m.input_rgb(d / "reference.mp4")), creq, K)}
        info, tr = D.object_depth(D.tracks_rho(gin, src_m, vis, cin, K), cin, K, T.pose(creq[0][:3, :3], P0))
        tri = E.triangulate(src_m, cin, K, vis)
        orc = oracle_geometry(ref_m, creq, K, P0, hid)
        if info.get("enough"):
            X, source = points(tr, cin, K), "tracked points"
        elif tri["valid"]:
            X, source = np.asarray(tri["W"])[None], "mask-centroid point (E3W)"
        else:
            X, source = np.zeros((0, 3)), "none"
        per = []
        for k in (range(E.G.f) if len(X) else []):
            f = lat[k]
            pr, frr, inr = view(X, creq[f], K)                     # the requested camera (check)
            Rk = creq[f][:3, :3]
            pt, frt, int_ = view(X, T.pose(Rk, P0), K)            # the pure turn from P0
            row = {"k": k, "hidden": k in hid, "refVisible": bool(ref_m[f].any()),
                   "req_inFrame": float(inr.mean()), "req_onMask": on_mask(pr, inr, ref_m[f]),
                   "turn_front": float(frt.mean()), "turn_inFrame": float(int_.mean())}
            if int_.any() and ref_m[f].any():
                row["slide_px"] = float(np.linalg.norm(np.median(pt[int_], 0) - (E.centroid(ref_m[f]) - 0.5)))
            Pk = creq[f][:3, 3]
            row["pivot"] = pivot(X, Rk, P0, Pk, K)
            row["travel"] = float(np.linalg.norm(Pk - P0))
            zr = (creq[f][:3, :3].T @ (X - Pk).T)[2]
            row["depth_req"] = float(np.median(zr))
            row["depth_9d"] = geo[role]["per_latent"][k]["depth_now"]
            per.append(row)
        H = [r for r in per if r["hidden"]]

        def med(key, rows=H):
            v = [r[key] for r in rows if r.get(key) is not None]
            return float(np.median(v)) if v else None

        r = {"uid": uid, "name": name, "visible": case["visibility_runs"], "hiddenLatents": hid, "gate": g,
             "poses": poses, "tracked": info, "centroid": tri, "oracleGeometry": orc, "pointSource": source, "points": len(X), "depthHidden_9d": geo[role]["median_depth_hidden"],
             "nineD": NINE_D[role], "perLatent": per,
             "hidden": {"req_onMask": med("req_onMask"), "req_inFrame": med("req_inFrame"),
                        "turn_front": med("turn_front"), "turn_inFrame": med("turn_inFrame"),
                        "slide_px": med("slide_px"), "pivot": med("pivot"), "travel": med("travel"),
                        "pivot_none": int(sum(r["pivot"] is None for r in H))} if H else None}
        if X.size:
            r["distanceFromP0"] = [float(np.percentile(np.linalg.norm(X - P0, axis=1), q)) for q in (10, 50, 90)]
        res[role] = r
        print(f"{role} ({name}): visible {case['visibility_runs']}; gate {[(x['Z0'], _r(x['depth']), x['pass']) for x in g]}")
        print(f"  poses vs footage (median, 90%): input turn {poses['input']['rotationDeg']}, heading "
              f"{poses['input']['headingDeg']}; requested turn {poses['requested']['rotationDeg']}, heading "
              f"{poses['requested']['headingDeg']}")
        print(f"  centroid: {tri['n']} frames, valid {tri['valid']}, reprojection {tri.get('median_reproj_px')}, "
              f"distance from P0 {None if tri['W'] is None else _r(np.linalg.norm(np.asarray(tri['W']) - P0))}")
        print(f"  points from: {source} ({len(X)})")
        ot = orc["triangulation"]
        print(f"  requested-view centroid point (analysis only): {ot['n']} frames, valid {ot['valid']}, reprojection "
              f"{_r(ot.get('median_reproj_px'))} px, parallax {_r(ot.get('parallax_deg'))} deg")
        for o in orc["hidden"]:
            print(f"    hidden latent {o['k']}: distance from P0 {o['distance_P0']:.1f}, depth in requested camera "
                  f"{o['depth_req']:.1f}, on the requested mask {o['req_onMask']:.0%} | pure turn: in front "
                  f"{o['turn_front']}, in frame {o['turn_inFrame']} | pivot {_r(o['pivot'])} of {o['travel']:.1f}")
        print(f"  tracked: {info['valid']}/{info['tracks']} valid, depth in (P0, R_req,0) {_r(info.get('depth0'))} "
              f"(90% {[_r(x) for x in info.get('depth0_ci90', [])]}), resolved {info['resolved']}; distance from P0 "
              f"10/50/90% {[_r(x) for x in r.get('distanceFromP0', [])]}; 9d depth ~{_r(r['depthHidden_9d'])}")
        if not H:
            fig_rows.append(_figure_row(d, in_rgb, cin, creq, ref_m, X, K, P0, hid, name))
            continue
        print(f"  hidden frames: requested camera sees {r['hidden']['req_inFrame']:.0%} of the points in frame, "
              f"{r['hidden']['req_onMask']:.0%} of those on its object mask (check)")
        print(f"  pure turn from P0: in front {r['hidden']['turn_front']:.0%}, in frame {r['hidden']['turn_inFrame']:.0%}, "
              f"slide still needed {_r(r['hidden']['slide_px'])} px (9d: {NINE_D[role]})")
        print(f"  pivot: half the points in view after moving {_r(r['hidden']['pivot'])} of {_r(r['hidden']['travel'])} "
              f"units toward P_k (none reached in {r['hidden']['pivot_none']} hidden frames)")
        for rr in per:
            if rr["k"] % 4 == 0 or rr["hidden"]:
                print(f"    latent {rr['k']:>2}{' hidden' if rr['hidden'] else '       '} travel {rr['travel']:5.1f}: req in-frame "
                      f"{rr['req_inFrame']:.0%} on-mask {rr['req_onMask']:.0%} | turn front {rr['turn_front']:.0%} in-frame "
                      f"{rr['turn_inFrame']:.0%} slide {_r(rr.get('slide_px'))} (9d {_r(geo[role]['per_latent'][rr['k']]['offset_px'])}) | "
                      f"pivot {_r(rr['pivot'])} | depth {_r(rr['depth_req'])} (9d {_r(rr['depth_9d'])})")
        fig_rows.append(_figure_row(d, in_rgb, cin, creq, ref_m, X, K, P0, hid, name))
    (_paths.ANALYSIS / "e3w_reassess.json").write_text(json.dumps(res, indent=1, default=float))
    fig = _paths.FIGURES / "e3w_reassess.jpg"
    cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate(fig_rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", _paths.ANALYSIS / "e3w_reassess.json", "and", fig)
    return 0


def _r(x):
    return None if x is None else round(float(x), 1)


def _label(im, text):
    for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
        cv2.putText(im, text, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, th)


def _dots(im, px, ins, col):
    for p in px[ins][::2]:
        cv2.circle(im, (int(p[0]), int(p[1])), 3, col, -1)


def _figure_row(d, in_rgb, cin, creq, ref_m, X, K, P0, hid, name):
    """Per hidden frame: the requested footage with its object (white) and the input's points (green); then the
    pure turn from P0 (the input's frame 0 turned, exact without depth; black where frame 0 never looked) with the
    points where a perfect camera-only clip would show them (magenta)."""
    ref = E.m.input_rgb(d / "reference.mp4")
    zero = np.zeros(in_rgb.shape[1:3], np.float32)
    tiles = []
    for k in (hid[0], hid[len(hid) // 2], hid[-1]):
        f = 4 * k
        a = ref[f].copy()
        cnts, _ = cv2.findContours(ref_m[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(a, cnts, -1, (255, 255, 255), 3)
        if X.size:
            px, _, ins = view(X, creq[f], K)
            _dots(a, px, ins, (0, 255, 0))
        _label(a, f"{name} f{f} requested view")
        src = T.pose(creq[f][:3, :3], P0)
        img, known = reproject.warp(in_rgb[0].astype(np.float32), zero, K, K, reproject.c2c(cin[0], src))
        b = np.where(known[..., None], img, 0).clip(0, 255).astype(np.uint8)
        if X.size:
            px, front, ins = view(X, src, K)
            _dots(b, px, ins, (255, 0, 255))
            _label(b, f"pure turn from P0: {ins.mean():.0%} in view, {1 - front.mean():.0%} behind")
        tiles += [cv2.resize(a, (416, 240)), cv2.resize(b, (416, 240))]
    return np.concatenate(tiles, 1)


if __name__ == "__main__":
    raise SystemExit(main())
