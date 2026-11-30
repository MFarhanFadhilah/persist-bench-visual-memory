"""E3W amendment 3 (prereg/E3W.md): the slide on a failing case, the high-rise (neg6).

1. Depth from the input only (rule 12): amendment 2's tracker and fit (e3w_depth.py) at full, half and quarter
   resolution, in that order; the first scale with a valid depth (>= 20 valid tracks, resolved) is used. Decided from
   the input alone, before any clip is read. No scale passes: the slide moves nothing, and the reading is "not testing".
2. Gate: amendment 2's synthetic check with the high-rise's input cameras (anchored at the first visible frame, as
   e3w_reassess.py), at the chosen scale: a patch at 50 and at 200 units recovered within 10 %.
3. Slide: the camera-only clip's tracked object (E3I amendment 10a, `rotonly`, output_masks/e3i_rotonly_neg6.npz)
   from the pure-turn camera (P0, R_req,k) to the requested camera, at the chosen depth; IoU with the requested view's
   object mask per latent frame; Hans's in-place rule over the hidden frames.
4. Primary reading: "the split rescues the high-rise (step 10)" (in place after the slide) / "no rescue" / "nothing to
   slide" (the clip's tracked mask empty in more than half of the hidden frames before the slide) / "not testing".
   Unslid beside it (9d predicts 0.00).
5. Secondary, registered: the share of the move the clip already carries (e3w_carried.py's measure at the chosen depth;
   median over the hidden frames where the object is present): >= 0.5 carries most; <= 0.2 a turn; between, partly.
6. Descriptive: the same slide on E3I 10b's `inject10_rotonly_full` and 7b's `inject10_rotonly`; turn + slide
   (amendment 1); the slide at the requested view's own tracked depth (oracle, analysis only).

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_highrise.py
Needs the tracks from e3i_results.py highrise and highrise_full. Writes $E3M_RESULTS/analysis/e3w_highrise.json,
$E3M_RESULTS/figures/e3w_highrise_strip.jpg and e3w_highrise_tracks.jpg.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import e3w_depth as D
import e3w_turn as T
import e3w_warp as E
import numpy as np

from vmem.data.inputs import load_mask
from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges

UID = "Travel_Events_yd5rmt7dn0s_0000035_obj_0001"
SCALES = (1.0, 0.5, 0.25)
CLIPS = {"rotonly": "e3i_rotonly_neg6", "inject10_rotonly_full": "e3i_inject10_rotonly_full_neg6",
         "inject10_rotonly": "e3i_inject10_rotonly_neg6"}
PRIMARY = "rotonly"
SEEN_SCALE1 = {"tracks": 234, "long": 3, "valid": 0}     # e3w_reassess.py, declared in amendment 3
GATE_Z = (50.0, 200.0)


def depth_by_scale(gray, masks, frames, c2ws, K, cam0):
    """Every scale's depth (for the record) and the first that passes: (scale, valid tracks) or None."""
    rows, chosen = [], None
    for s in SCALES:
        tr_all = D.tracks_rho(gray, masks, frames, c2ws, K, scale=s)
        info, tr = D.object_depth(tr_all, c2ws, K, cam0)
        info.update({"scale": s, "long": int(sum(t["n"] >= D.MIN_LEN for t in tr_all))})
        rows.append(info)
        if chosen is None and info.get("enough") and info.get("resolved"):
            chosen = {"scale": s, "tracks": tr, "all": tr_all}
    return rows, chosen


def gate(cin, K, src_m, vis, scale):
    f0 = vis[0]
    c = cin[f0:]
    rows = []
    for Z0 in GATE_Z:
        gray, masks = D.render_synthetic(c, K, src_m[f0], Z0, len(vis))
        info, _ = D.object_depth(D.tracks_rho(gray, masks, range(len(vis)), c, K, scale=scale), c, K, c[0])
        z = info.get("depth0")
        rows.append({"Z0": Z0, "depth": z, "valid": info["valid"],
                     "pass": z is not None and abs(z - Z0) / Z0 <= 0.10})
    return rows


def carried(tr, vgr, refm, cin, creq, K, P0, lat, hid):
    """e3w_carried.py's measure per latent frame, and its median over the hidden frames where the object is present."""
    rows = []
    for k in range(len(lat)):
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
    h = [r["fraction"] for r in rows if r and r["k"] in hid and r["fraction"] is not None]
    med = float(np.median(h)) if h else None
    word = None if med is None else ("carries most of the move itself" if med >= 0.5 else
                                     "a turn, as the split assumes" if med <= 0.2 else "partly")
    return {"perLatent": rows, "medianHidden": med, "framesUsed": len(h), "reading": word}


def main() -> int:
    d = _paths.MEDIA / "static" / UID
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
    vis = D.visible_frames(case)
    cam0 = T.pose(creq[0][:3, :3], P0)

    # 1. depth, from the input alone
    rows, chosen = depth_by_scale(D.grey(in_rgb), src_m, vis, cin, K, cam0)
    s1 = rows[0]
    check1 = {"tracks": s1["tracks"], "long": s1["long"], "valid": s1["valid"]}
    for r in rows:
        print(f"scale {r['scale']:<4}: {r['tracks']} tracks, {r['long']} of >= {D.MIN_LEN} frames, {r['valid']} valid; "
              + (f"depth in (P0, R_req,0) {D._r(r.get('depth0'))} (90% {[D._r(x) for x in r['depth0_ci90']]}), resolved "
                 f"{r['resolved']}" if r.get("enough") else r.get("why", "")))
    if check1 != SEEN_SCALE1:
        print(f"WARNING: scale 1 reads {check1}; amendment 3 declared {SEEN_SCALE1}")

    # 2. the gate at the chosen scale
    g = gate(cin, K, src_m, vis, chosen["scale"]) if chosen else []
    gate_ok = bool(g) and all(x["pass"] for x in g)
    # descriptive, when no scale passes: does the method itself work at each scale on synthetic frames (with this case's
    # cameras and mask)? Separates "the facade defeats the tracker" from "the scale is too small for the method"
    gate_all = {} if chosen else {str(s): gate(cin, K, src_m, vis, s) for s in SCALES}
    for s, xs in gate_all.items():
        print(f"synthetic gate at scale {s} (descriptive): " + ", ".join(
            f"Z0 {x['Z0']:.0f} -> {D._r(x['depth'])} ({x['valid']} valid) {'PASS' if x['pass'] else 'FAIL'}" for x in xs))
    for x in g:
        print(f"gate at scale {chosen['scale']}: Z0 {x['Z0']:.0f} -> {D._r(x['depth'])} ({x['valid']} valid) "
              f"{'PASS' if x['pass'] else 'FAIL'}")

    use = chosen["tracks"] if chosen else []
    cams = {"slide": [T.pose(creq[f][:3, :3], P0) for f in lat],
            "turnSlide": [T.pose(T.clip_rotation(cin[0], creq[0], creq[f]), P0) for f in lat]}
    z = {k: [D.depth_in(use, cin, K, c) if use else None for c in v] for k, v in cams.items()}

    # oracle (analysis only): the same tracked depth from the requested view's footage, first passing scale
    ref_frames = [f for f in range(len(ref_m_all)) if ref_m_all[f].any()]
    o_rows, o_chosen = depth_by_scale(D.grey(E.m.input_rgb(d / "reference.mp4")), ref_m_all, ref_frames, creq, K, cam0)
    z_or = [D.depth_in(o_chosen["tracks"], creq, K, c) if o_chosen else None for c in cams["slide"]]

    # 3. the slide and the readouts
    res = {"uid": UID, "hiddenLatents": hid, "visible": case["visibility_runs"], "depthByScale": rows,
           "scale1Check": {"read": check1, "declared": SEEN_SCALE1, "same": check1 == SEEN_SCALE1},
           "chosenScale": chosen["scale"] if chosen else None, "gate": g, "gatePass": gate_ok, "gateAllScales": gate_all,
           "depthHidden": {"tracked": D._med([z["slide"][k] for k in hid]), "oracleTracked": D._med([z_or[k] for k in hid])},
           "oracleDepthByScale": o_rows, "oracleScale": o_chosen["scale"] if o_chosen else None,
           "zPerLatent": {"tracked": z["slide"], "oracleTracked": z_or}, "clips": {}}
    strip = {}
    for clip, name in CLIPS.items():
        vgr = E.tracked(name)[lat]
        out = {"unslid": E.readout(list(vgr), refm, hid),
               "emptyHiddenShare": float(np.mean([not vgr[k].any() for k in hid]))}
        for kind in cams:
            slid = [D.slide_z(vgr[k], z[kind][k], cams[kind][k], creq[lat[k]], K) for k in range(E.G.f)]
            out[kind] = E.readout(slid, refm, hid)
            if kind == "slide":
                strip[clip] = (vgr, slid)
        slid_or = [D.slide_z(vgr[k], z_or[k], cams["slide"][k], creq[lat[k]], K) for k in range(E.G.f)]
        out["slide_oracleTracked"] = E.readout(slid_or, refm, hid)
        res["clips"][clip] = out
        print(f"{clip:<22} IoU hidden: unslid {out['unslid']['iouHidden']:.3f} (in place {out['unslid']['inPlace']}) | "
              f"slide {out['slide']['iouHidden']:.3f} (in place {out['slide']['inPlace']}) | turn+slide "
              f"{out['turnSlide']['iouHidden']:.3f} | oracle-depth slide {out['slide_oracleTracked']['iouHidden']:.3f} | "
              f"empty in {out['emptyHiddenShare']:.0%} of hidden frames")

    # 4. the primary reading, and 5. the share carried
    p = res["clips"][PRIMARY]
    if not chosen or not gate_ok:
        primary = "not testing" + ("" if chosen else " (no scale gives a valid depth)") + \
                  ("" if gate_ok or not chosen else " (the gate fails at the chosen scale)")
    elif p["emptyHiddenShare"] > 0.5:
        primary = "nothing to slide"
    else:
        primary = "the split rescues the high-rise (step 10)" if p["slide"]["inPlace"] else "no rescue"
    vgr0 = strip[PRIMARY][0]
    res["carried"] = carried(use, vgr0, refm, cin, creq, K, P0, lat, hid) if use else None
    res["reading"] = {"primary": primary, "unslid": p["unslid"]["iouHidden"], "slid": p["slide"]["iouHidden"],
                      "carried": None if not res["carried"] else res["carried"]["reading"]}
    print("reading:", res["reading"])
    if res["carried"]:
        for r in res["carried"]["perLatent"]:
            if r and r["k"] in hid:
                fr = "  -  " if r["fraction"] is None else f"{r['fraction']:+.2f}"
                print(f"  latent {r['k']:>2} hidden: slide needed {r['slide_px']:5.1f} px, carried {fr}, clip->real "
                      f"{r['clip_to_ref_px']:5.1f} px, clip->pure turn {r['clip_to_pred_px']:5.1f} px, area x"
                      f"{r['area_clip_over_ref']:.2f}")
        print(f"  median carried over {res['carried']['framesUsed']} hidden frames: {res['carried']['medianHidden']}")

    _figures(d, refm, strip[PRIMARY], hid, in_rgb, src_m, use, vis)
    f = _paths.ANALYSIS / "e3w_highrise.json"
    f.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", f)
    return 0


def _figures(d, refm, primary, hid, in_rgb, src_m, tr, vis):
    vgr, slid = primary
    ref = E.m.input_rgb(d / "reference.mp4")
    tiles = []
    for k in (0, 8, 12, 16, 18, 20):
        im = ref[4 * k].copy()
        for msk, col in ((refm[k], (255, 255, 255)), (vgr[k], (255, 0, 255)), (slid[k], (0, 255, 0))):
            cnts, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cnts, -1, col, 3)
        for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
            cv2.putText(im, f"high-rise f{4 * k}{' hidden' if k in hid else ''}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, col, th)
        tiles.append(cv2.resize(im, (416, 240)))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    fig = _paths.FIGURES / "e3w_highrise_strip.jpg"
    cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    f = vis[len(vis) // 2]
    im = in_rgb[f].copy()
    cnts, _ = cv2.findContours(src_m[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cnts, -1, (255, 255, 255), 2)
    for t in tr:
        if f in t["frames"]:
            q = t["path"][t["frames"].index(f)]
            depth = 1 / t["rho"] if t["rho"] > 0 else 1e5
            v = float(np.clip((np.log10(depth) - 1) / 2.5, 0, 1))
            col = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[255 * v]]), cv2.COLORMAP_TURBO)[0, 0][::-1])
            cv2.circle(im, (int(q[0]), int(q[1])), 3, col, -1)
    for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
        cv2.putText(im, f"high-rise input f{f}: valid tracked points by depth", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    col, th)
    fig2 = _paths.FIGURES / "e3w_highrise_tracks.jpg"
    cv2.imwrite(str(fig2), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", fig, "and", fig2)


if __name__ == "__main__":
    raise SystemExit(main())
