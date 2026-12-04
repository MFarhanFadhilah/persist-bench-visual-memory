"""E3W amendment 2 (prereg/E3W.md): the object's depth from points tracked on it in the input, for far objects.

The mask-centroid depth of e3w_warp.py put the dam tower at 288 units (9d: ~695) and the slide over-moved it. Here:

1. seeds: Shi-Tomasi corners inside the input mask eroded by 4 px, at every 8th frame of the visible run V;
2. tracks: pyramidal Lucas-Kanade frame to frame, checked forward and backward (< 0.5 px), ended at the border or when
   the point leaves the input mask dilated by 4 px;
3. per track, its inverse depth rho in the camera of its first frame a, by least squares on the projection equations
   (linear in rho once multiplied out; rho <= 0 is kept: at or beyond infinity within the noise). Valid: >= 12 frames,
   RMS reprojection <= 1.0 px;
4. the object's depth in a slide camera: the reciprocal of the median, over the valid tracks, of each track's inverse
   depth in that camera (signed, so a track beyond infinity counts as farther than any finite one); a median <= 0
   is infinitely far;
5. valid depth: >= 20 valid tracks and the bootstrap 90 % interval of the median inverse depth in the camera
   (P0, R_req,0) excludes 0; otherwise the slide moves nothing.

Then e3w_warp's slide and readout, and amendment 1's turn + slide. Oracle (analysis only, rule 12): the same tracked
depth from the requested view's footage, and, for the tower, E3O's plane-sweep depth of that footage.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_depth.py check    # the synthetic gate
    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_depth.py
Writes $E3M_RESULTS/analysis/e3w_depth.json, $E3M_RESULTS/figures/e3w_depth_strip.jpg and e3w_depth_tracks.jpg.
"""
import json
import re
import sys

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import e3w_turn as T
import e3w_warp as E
import numpy as np

from vmem.data import reproject
from vmem.data.inputs import load_mask
from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges

SEED_EVERY, MAX_CORNERS, QUALITY, MIN_DIST = 8, 400, 0.01, 5
ERODE, DILATE, FB_MAX, BORDER, DUP_PX = 4, 4, 0.5, 2, 3.0
MIN_LEN, MAX_RMS, MIN_TRACKS, N_BOOT = 12, 1.0, 20, 2000
LK = dict(winSize=(21, 21), maxLevel=3)
REGISTERED = {"kept": {"unslid": 0.325, "centroid": 0.4999}, "lost": {"unslid": 0.862, "centroid": 0.686}}


def grey(rgb):
    return np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb])


def _kernel(r):
    return np.ones((2 * r + 1, 2 * r + 1), np.uint8)


def track(gray, masks, frames):
    """Tracks over the given frames: a list of {"f": [frame, ...], "p": [(x, y) in OpenCV pixels, ...]}."""
    frames = set(int(f) for f in frames)
    lo, hi = min(frames), max(frames)
    Hh, Ww = gray.shape[1:]
    done, live = [], []
    for f in range(lo, hi + 1):
        if f not in frames:
            done += live
            live = []
            continue
        if live and f - 1 in frames:
            p0 = np.array([t["p"][-1] for t in live], np.float32).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(gray[f - 1], gray[f], p0, None, **LK)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray[f], gray[f - 1], p1, None, **LK)
            p0, p1, pb = p0.reshape(-1, 2), p1.reshape(-1, 2), pb.reshape(-1, 2)
            dil = cv2.dilate(masks[f].astype(np.uint8), _kernel(DILATE)) > 0
            x, y = p1[:, 0], p1[:, 1]
            inside = (x >= BORDER) & (y >= BORDER) & (x <= Ww - 1 - BORDER) & (y <= Hh - 1 - BORDER)
            xi = np.clip(np.round(x), 0, Ww - 1).astype(int)
            yi = np.clip(np.round(y), 0, Hh - 1).astype(int)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pb - p0, axis=1) < FB_MAX) & inside \
                & dil[yi, xi]
            keep = []
            for t, o, q in zip(live, ok, p1):
                if o:
                    t["f"].append(f)
                    t["p"].append(q.astype(np.float64))
                    keep.append(t)
                else:
                    done.append(t)
            live = keep
        if (f - lo) % SEED_EVERY == 0:
            er = cv2.erode(masks[f].astype(np.uint8), _kernel(ERODE))
            c = cv2.goodFeaturesToTrack(gray[f], maxCorners=MAX_CORNERS, qualityLevel=QUALITY, minDistance=MIN_DIST,
                                        mask=er)
            if c is not None:
                c = c.reshape(-1, 2).astype(np.float64)
                if live:
                    cur = np.array([t["p"][-1] for t in live])
                    dmin = np.linalg.norm(c[:, None] - cur[None], axis=2).min(1)
                    c = c[dmin >= DUP_PX]
                live += [{"f": [f], "p": [q]} for q in c]
    return done + live


def fit_rho(t, c2ws, K):
    """Inverse depth of a track in the camera of its first frame (least squares, linear in rho), and its RMS
    reprojection error in px. OpenCV pixels + 0.5 = the pixel-centre convention of K (vmem.data.reproject)."""
    a, fa = np.asarray(t["p"][0]) + 0.5, t["f"][0]
    Ki = np.linalg.inv(K)
    ray = Ki @ np.array([a[0], a[1], 1.0])
    A, B = [], []
    for f, q in zip(t["f"][1:], t["p"][1:]):
        q = np.asarray(q) + 0.5
        Tm = reproject.c2c(c2ws[fa], c2ws[f])
        p, tt = K @ (Tm[:3, :3] @ ray), K @ Tm[:3, 3]
        for i in (0, 1):
            A.append(q[i] * tt[2] - tt[i])
            B.append(p[i] - q[i] * p[2])
    A, B = np.array(A), np.array(B)
    rho = float(A @ B / max(A @ A, 1e-12))
    err = []
    for f, q in zip(t["f"], t["p"]):
        qx, qy, _ = reproject.project(np.array(a[0]), np.array(a[1]), np.array(rho), K, K,
                                      reproject.c2c(c2ws[fa], c2ws[f]))
        err.append(np.hypot(float(qx) - (q[0] + 0.5), float(qy) - (q[1] + 0.5)))
    return rho, float(np.sqrt(np.mean(np.square(err))))


def shrink(gray, masks, K, scale):
    """Amendment 3: frames and masks at ``scale`` of the full size (cv2.INTER_AREA; masks > 0.5), K scaled to match in
    x and y. Pixel-centre convention: a full-resolution point u lands at scale * u."""
    h, w = gray.shape[1:]
    size = (int(round(w * scale)), int(round(h * scale)))
    g = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in gray])
    m_ = np.stack([cv2.resize(f.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5 for f in masks])
    return g, m_, np.diag([scale, scale, 1.0]) @ K


def tracks_rho(gray, masks, frames, c2ws, K, scale=1.0):
    """All tracks with their fits; valid ones flagged. ``scale`` (amendment 3): track and fit on the frames and masks
    shrunk to that scale, every rule kept at the working scale (seeds, erosion, dilation, window, levels, the 0.5 px
    forward-backward check, >= 12 frames, RMS <= 1.0 px). Points come back in full-resolution pixels, so depths are
    read with the full-resolution K; inverse depth does not depend on the scale. At scale 1 nothing changes."""
    Kw = K
    if scale != 1.0:
        gray, masks, Kw = shrink(gray, masks, K, scale)
    out = []
    for t in track(gray, masks, frames):
        if len(t["f"]) < 2:
            continue
        rho, rms = fit_rho(t, c2ws, Kw)
        out.append({"fa": t["f"][0], "ua": ((np.asarray(t["p"][0]) + 0.5) / scale).tolist(), "n": len(t["f"]),
                    "rho": rho, "rms": rms, "valid": len(t["f"]) >= MIN_LEN and rms <= MAX_RMS, "scale": scale,
                    "path": [list(map(float, (np.asarray(p) + 0.5) / scale - 0.5)) for p in t["p"]], "frames": t["f"]})
    return out


def rho_in(tr, c2ws, K, cam):
    """Each track's signed inverse depth in camera ``cam`` (c2w): x_cam * rho = R ray + rho t (rho continuous through
    infinity, so a track beyond infinity stays beyond it)."""
    Ki = np.linalg.inv(K)
    out = []
    for t in tr:
        ray = Ki @ np.array([t["ua"][0], t["ua"][1], 1.0])
        Tm = reproject.c2c(c2ws[t["fa"]], cam)
        zr = (Tm[:3, :3] @ ray)[2] + t["rho"] * Tm[2, 3]          # z_cam * rho_a
        out.append(t["rho"] / zr if abs(zr) > 1e-12 else 0.0)
    return np.array(out)


def depth_in(tr, c2ws, K, cam):
    """The object's depth in ``cam``: 1 / median inverse depth; None (infinitely far) if the median is <= 0."""
    if len(tr) == 0:
        return None
    med = float(np.median(rho_in(tr, c2ws, K, cam)))
    return 1.0 / med if med > 0 else None


def bootstrap(rho, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    meds = np.median(rho[rng.integers(0, len(rho), (n, len(rho)))], axis=1)
    return float(np.percentile(meds, 5)), float(np.percentile(meds, 95))


def object_depth(tr_all, c2ws, K, cam0):
    tr = [t for t in tr_all if t["valid"]]
    out = {"tracks": len(tr_all), "valid": len(tr), "lengths": [int(np.percentile([t["n"] for t in tr], q)) for q in
                                                                (10, 50, 90)] if tr else None}
    if len(tr) < MIN_TRACKS:
        out.update({"resolved": False, "enough": False, "why": f"{len(tr)} valid tracks (< {MIN_TRACKS})"})
        return out, []
    r0 = rho_in(tr, c2ws, K, cam0)
    lo, hi = bootstrap(r0)
    med = float(np.median(r0))
    out.update({"enough": True, "rho0_median": med, "rho0_ci90": [lo, hi], "depth0": 1 / med if med > 0 else None,
                "depth0_ci90": [1 / hi if hi > 0 else None, 1 / lo if lo > 0 else None],
                "rho0_spread": [float(np.percentile(r0, q)) for q in (10, 25, 50, 75, 90)],
                "share_beyond_infinity": float(np.mean(r0 <= 0)), "resolved": lo > 0})
    return out, tr


def slide_z(mask, z, src, c2w_target, K):
    """The mask of camera ``src`` seen from ``c2w_target``, the object at depth z in ``src`` (None: infinitely far)."""
    rho = np.zeros(mask.shape, np.float32)
    if z is not None and z > 0:
        rho[mask] = 1.0 / z
    img, known = reproject.warp(mask.astype(np.float32), rho, K, K, reproject.c2c(src, c2w_target))
    return (img > 0.5) & known


def visible_frames(case):
    return [f for a, b in re.findall(r"V (\d+)-(\d+)", case["visibility_runs"]) for f in range(int(a), int(b) + 1)]


# ------------------------------------------------------------------ the synthetic gate
def _noise(shape, rng, sigma):
    n = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), sigma)
    n = (n - n.min()) / max(n.max() - n.min(), 1e-6)
    return n


def render_synthetic(c2ws, K, mask0, Z0, n_frames, seed=0):
    """A textured patch on the plane z = Z0 of camera 0 (where mask0's bounding box is) over a textured background
    at infinity, seen by each camera. Returns grey frames and patch masks."""
    from scipy.ndimage import map_coordinates

    rng = np.random.default_rng(seed)
    Hh, Ww = mask0.shape
    ys, xs = np.nonzero(mask0)
    tex = np.zeros((Hh, Ww), np.float32)
    box = np.zeros((Hh, Ww), np.float32)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tex[y0:y1, x0:x1] = 40 + 180 * _noise((y1 - y0, x1 - x0), rng, 1.5)
    box[y0:y1, x0:x1] = 1
    grid = 40 + 180 * _noise((96, 96, 96), rng, 1.2)                  # background: a texture on directions
    Ki = np.linalg.inv(K)
    S, Si = np.eye(3), np.eye(3)
    S[:2, 2], Si[:2, 2] = 0.5, -0.5                                   # OpenCV pixels <-> pixel-centre convention
    qy, qx = np.mgrid[0:Hh, 0:Ww].astype(np.float64) + 0.5
    rays = np.stack([qx, qy, np.ones_like(qx)], -1) @ Ki.T
    frames, masks = [], []
    for j in range(n_frames):
        Tm = reproject.c2c(c2ws[0], c2ws[j])
        Hm = Si @ K @ (Tm[:3, :3] + np.outer(Tm[:3, 3], [0, 0, 1.0]) / Z0) @ Ki @ S
        pt = cv2.warpPerspective(tex, Hm, (Ww, Hh), flags=cv2.INTER_LINEAR)
        pm = cv2.warpPerspective(box, Hm, (Ww, Hh), flags=cv2.INTER_LINEAR) > 0.5
        d = rays @ c2ws[j][:3, :3].T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        bg = map_coordinates(grid, [(d[..., i] * 0.5 + 0.5) * 95 for i in range(3)], order=1, mode="wrap")
        frames.append(np.where(pm, pt, bg).clip(0, 255).astype(np.uint8))
        masks.append(pm)
    return np.stack(frames), np.stack(masks)


def check() -> int:
    ok = True
    for role, uid in E.CASES.items():
        d = _paths.MEDIA / "static" / uid
        case = json.loads((d / "case.json").read_text())
        K, cin = E.m.model_K(d), np.load(d / "input_c2w.npy")
        mask0 = (load_mask(str(d / "source_mask.npz"), E.G) > 0)[0]
        vis = visible_frames(case)
        for Z0 in (40.0, 700.0):
            gray, masks = render_synthetic(cin, K, mask0, Z0, vis[-1] + 1)
            info, tr = object_depth(tracks_rho(gray, masks, vis, cin, K), cin, K, cin[0])
            z = info.get("depth0")
            good = z is not None and abs(z - Z0) / Z0 <= 0.10
            ok &= good
            print(f"{role:<4} Z0 {Z0:>5.0f}: {info['valid']}/{info['tracks']} valid tracks, lengths {info['lengths']}, "
                  f"depth {z if z is None else round(z, 1)} (90% {info.get('depth0_ci90')}), resolved "
                  f"{info.get('resolved')} -> {'PASS' if good else 'FAIL'}")
    print("gate:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ------------------------------------------------------------------ the real run
def main() -> int:
    warp_res = json.loads((_paths.ANALYSIS / "e3w_warp.json").read_text())
    geo = json.loads((_paths.ANALYSIS / "e3i_rotonly_geometry.json").read_text())
    res, sheet, track_tiles, saved = {}, [], [], {}
    for role, uid in E.CASES.items():
        d = _paths.MEDIA / "static" / uid
        case = json.loads((d / "case.json").read_text())
        K = E.m.model_K(d)
        cin, creq = np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
        P0 = cin[0][:3, 3]
        hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), E.G)
        lat = [4 * k for k in range(E.G.f)]
        src_m = load_mask(str(d / "source_mask.npz"), E.G) > 0
        ref_m_all = load_mask(str(d / "reference_mask.npz"), E.G) > 0
        refm = ref_m_all[lat]
        in_rgb = E.m.input_rgb(d / "source.mp4")
        vis = visible_frames(case)
        tr_all = tracks_rho(grey(in_rgb), src_m, vis, cin, K)
        info, tr = object_depth(tr_all, cin, K, T.pose(creq[0][:3, :3], P0))
        use = tr if info["resolved"] else []
        cams = {"slide": [T.pose(creq[f][:3, :3], P0) for f in lat],
                "turnSlide": [T.pose(T.clip_rotation(cin[0], creq[0], creq[f]), P0) for f in lat]}
        z = {k: [depth_in(use, cin, K, c) if use else None for c in v] for k, v in cams.items()}
        # the centroid depth of e3w_warp (W), the same way, to check this script against the registered numbers
        tri = warp_res[role]["triangulation"]
        Wc = np.asarray(tri["W"]) if tri["valid"] else None
        zc = {k: [None if Wc is None else float((c[:3, :3].T @ (Wc - P0))[2]) for c in v] for k, v in cams.items()}
        # oracle (analysis only): the same tracked depth from the requested view's footage
        ref_frames = [f for f in range(len(ref_m_all)) if ref_m_all[f].any()]
        tr_ref_all = tracks_rho(grey(E.m.input_rgb(d / "reference.mp4")), ref_m_all, ref_frames, creq, K)
        info_ref, tr_ref = object_depth(tr_ref_all, creq, K, T.pose(creq[0][:3, :3], P0))
        z_ref = {k: [depth_in(tr_ref, creq, K, c) if info_ref.get("enough") else None for c in v]
                 for k, v in cams.items()}
        r = {"uid": uid, "hiddenLatents": hid, "tracked": info, "oracleTracked": info_ref,
             "depthHidden": {"tracked": _med([z["slide"][k] for k in hid]), "centroid": _med([zc["slide"][k] for k in hid]),
                             "oracleTracked": _med([z_ref["slide"][k] for k in hid]),
                             "9d": geo[role]["median_depth_hidden"]},
             "zPerLatent": {"tracked": z["slide"], "centroid": zc["slide"], "oracleTracked": z_ref["slide"]}}
        if role == "lost":
            r["e3oPlaneSweep"] = e3o_sweep_depth(ref_m_all, parse_frame_ranges(case["hidden_frames"]))
            r["depthHidden"]["e3oPlaneSweep"] = r["e3oPlaneSweep"]["depth"]
        for key, trs in (("input", tr_all), ("reference", tr_ref_all)):
            saved[f"{role}_{key}"] = np.array([[t["fa"], *t["ua"], t["n"], t["rho"], t["rms"], t["valid"]] for t in trs])
        for clip, name in E.CLIPS.items():
            vgr = E.tracked(name.format(role))[lat]
            out = {}
            for kind in ("slide", "turnSlide"):
                for src_name, zz in (("tracked", z[kind]), ("centroid", zc[kind]), ("oracleTracked", z_ref[kind])):
                    slid = [slide_z(vgr[k], zz[k], cams[kind][k], creq[lat[k]], K) for k in range(E.G.f)]
                    out[f"{kind}_{src_name}"] = E.readout(slid, refm, hid)
                    if clip == "rotonly_full" and kind == "slide" and src_name == "tracked":
                        sheet.append((role, d, refm, vgr, slid))
            out["unslid"] = E.readout(list(vgr), refm, hid)
            r[clip] = out
            print(f"{role:<4} {clip:<21} IoU hidden: unslid {out['unslid']['iouHidden']:.3f} | slide: centroid "
                  f"{out['slide_centroid']['iouHidden']:.3f}, tracked {out['slide_tracked']['iouHidden']:.3f}, oracle "
                  f"tracked {out['slide_oracleTracked']['iouHidden']:.3f} | turn+slide: centroid "
                  f"{out['turnSlide_centroid']['iouHidden']:.3f}, tracked {out['turnSlide_tracked']['iouHidden']:.3f}")
        reg = REGISTERED[role]
        for key, want in (("unslid", reg["unslid"]), ("slide_centroid", reg["centroid"])):
            got = r["rotonly_full"][key]["iouHidden"]
            if abs(got - want) > 2e-3:
                print(f"WARNING {role}: {key} reads {got:.4f}, registered {want}")
        print(f"{role:<4} depth: tracked {info['valid']}/{info['tracks']} valid tracks (lengths {info['lengths']}), "
              f"depth in (P0, R_req,0) {_r(info.get('depth0'))} (90% {[_r(x) for x in info.get('depth0_ci90', [])]}), "
              f"beyond infinity {info.get('share_beyond_infinity', float('nan')):.0%}, resolved {info['resolved']} | "
              f"hidden-frame depths {json.dumps({k: _r(v) for k, v in r['depthHidden'].items()})}")
        res[role] = r
        track_tiles.append(_track_tile(in_rgb, src_m, tr, vis, role))
    k_, l_ = res["kept"]["rotonly_full"], res["lost"]["rotonly_full"]
    lt = l_["slide_tracked"]["iouHidden"]
    how = "with a depth" if res["lost"]["tracked"]["resolved"] else "by leaving it"
    kt = k_["slide_tracked"]["iouHidden"]
    gain = kt - REGISTERED["kept"]["unslid"]
    res["reading"] = {
        "primary_tower": ("far depth fixed" if lt >= 0.80 else "still harm" if lt < 0.70 else "in between") + f" ({how})",
        "building_e3w_rule": "works" if kt >= 0.50 and gain >= 0.15 else "no gain" if gain < 0.05 else "partly",
        "building_no_loss": "no loss" if kt >= 0.47 else "the tracked depth costs the building",
        "building_depth_resolved": res["kept"]["tracked"]["resolved"]}
    print("reading:", res["reading"])
    _figures(sheet, track_tiles, res)
    np.savez_compressed(_paths.ANALYSIS / "e3w_depth_tracks.npz", **saved)   # fa, ua x, ua y, n, rho, rms, valid
    f = _paths.ANALYSIS / "e3w_depth.json"
    f.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", f)
    return 0


def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def _r(x):
    return None if x is None else round(float(x), 1)


def e3o_sweep_depth(ref_m_all, hidden_video_frames):
    """E3O's plane-sweep inverse depth of the requested view's footage (analysis only): median valid pixel in the
    reference mask over the hidden frames."""
    z = np.load(_paths.ANALYSIS / "e3o" / "stereo_all_far.npz")
    rho, valid = z["rho"].astype(np.float32), z["valid"]
    vals = np.concatenate([rho[f][valid[f] & ref_m_all[f]] for f in hidden_video_frames])
    med = float(np.median(vals)) if len(vals) else 0.0
    return {"depth": 1 / med if med > 0 else None, "pixels": int(len(vals)), "rho_step": float(z["rho_max"]) / 159}


def _track_tile(rgb, masks, tr, vis, role):
    """The input at the middle of V, with every valid track's point there coloured by its depth (log scale)."""
    f = vis[len(vis) // 2]
    im = rgb[f].copy()
    cnts, _ = cv2.findContours(masks[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cnts, -1, (255, 255, 255), 2)
    for t in tr:
        if f in t["frames"]:
            p = t["path"][t["frames"].index(f)]
            depth = 1 / t["rho"] if t["rho"] > 0 else 1e5
            v = float(np.clip((np.log10(depth) - 1) / 2.5, 0, 1))       # 10 .. ~3000 units
            col = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[255 * v]]), cv2.COLORMAP_TURBO)[0, 0][::-1])
            cv2.circle(im, (int(p[0]), int(p[1])), 3, col, -1)
    for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
        cv2.putText(im, f"{E.NAMES[role]} input f{f}: tracked points by depth", (10, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, col, th)
    return im


def _figures(sheet, track_tiles, res):
    rows = []
    for role, d, refm, vgr, slid in sheet:
        ref = E.m.input_rgb(d / "reference.mp4")
        tiles = []
        for k in (0, 8, 12, 16, 18, 20):
            im = ref[4 * k].copy()
            for msk, col in ((refm[k], (255, 255, 255)), (vgr[k], (255, 0, 255)), (slid[k], (0, 255, 0))):
                cnts, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cnts, -1, col, 3)
            hidden = " hidden" if k in res[role]["hiddenLatents"] else ""
            for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                cv2.putText(im, f"{E.NAMES[role]} f{4 * k}{hidden}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
            tiles.append(cv2.resize(im, (416, 240)))
        rows.append(np.concatenate(tiles, 1))
    fig = _paths.FIGURES / "e3w_depth_strip.jpg"
    cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    fig2 = _paths.FIGURES / "e3w_depth_tracks.jpg"
    cv2.imwrite(str(fig2), cv2.cvtColor(np.concatenate(track_tiles, 1), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", fig, "and", fig2)


if __name__ == "__main__":
    raise SystemExit(check() if sys.argv[1:] == ["check"] else main())
