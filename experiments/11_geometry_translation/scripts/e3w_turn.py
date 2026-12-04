"""E3W amendment 1 (prereg/E3W.md): turn, then slide.

ReCamMaster renders the input's own frame 0 and ignores the requested first turn (E3I 9e). H4: it keeps that offset,
i.e. it applies the requested motion since frame 0 from the input's first view, so the rotation-only clip's camera at
frame k looks along R_clip,k = R_in,0 · R_req,0ᵀ · R_req,k from P0 (without H4: along R_req,k).

Check A (input only): the clip and the input's frame 0 stand at P0, so the input's frame 0 turned into each candidate
camera is exact without depth. PSNR of the clip's frame 4k against both, on the pixels both know. H4 holds if (b)
beats (a) by >= 1 dB over the hidden frames; fails if (a) beats (b) by >= 1 dB.

Turn + slide: e3w_warp's slide from (P0, R_clip,k) instead of (P0, R_req,k); depth from the input (the method) and
from 9d (the oracle). Primary: the white building's hidden-frame IoU against 0.4999 (slide alone).

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_turn.py
Writes $E3M_RESULTS/analysis/e3w_turn.json and $E3M_RESULTS/figures/e3w_turn_strip.jpg.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import e3w_warp as E
import numpy as np

from vmem.data import reproject
from vmem.data.inputs import load_mask
from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges

SLIDE_ONLY = 0.4999          # the white building after the slide alone (E3W result, registered in amendment 1)


def pose(R, C):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, C
    return out


def clip_rotation(cin0, creq0, creqk):
    """H4: the requested motion since frame 0, applied from the input's first view."""
    return cin0[:3, :3] @ creq0[:3, :3].T @ creqk[:3, :3]


def turn_slide(mask, W, P0, R_src, c2w_target, K):
    """The object mask of the camera (P0, R_src), seen from c2w_target. W None: infinitely far (the turn only)."""
    z = None if W is None else float((R_src.T @ (np.asarray(W) - P0))[2])
    rho = np.zeros(mask.shape, np.float32)
    if z is not None and z > 0:
        rho[mask] = 1.0 / z
    img, known = reproject.warp(mask.astype(np.float32), rho, K, K, reproject.c2c(pose(R_src, P0), c2w_target))
    return (img > 0.5) & known


def masked_psnr(a, b, sel):
    if not sel.any():
        return float("nan")
    mse = np.mean((a[sel].astype(float) - b[sel].astype(float)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))


def check_a(clip_frames, in0, cin0, creq, K, R_of):
    """Per latent frame: PSNR of the clip against the input's frame 0 turned into (a) R_req,k and (b) R_clip,k."""
    zero = np.zeros(in0.shape[:2], np.float32)
    rows = []
    for k in range(E.G.f):
        f = 4 * k
        ims = []
        for R in (creq[f][:3, :3], R_of(k)):
            img, known = reproject.warp(in0.astype(np.float32), zero, K, K, reproject.c2c(cin0, pose(R, cin0[:3, 3])))
            ims.append((img, known))
        both = ims[0][1] & ims[1][1]
        rows.append({"latent": k, "psnrA": masked_psnr(clip_frames[f], ims[0][0], both),
                     "psnrB": masked_psnr(clip_frames[f], ims[1][0], both), "share": float(both.mean())})
    return rows


def centre_offset(a, b):
    return float(np.linalg.norm(E.centroid(a) - E.centroid(b))) if a.any() and b.any() else None


def main() -> int:
    warp_res = json.loads((_paths.ANALYSIS / "e3w_warp.json").read_text())
    geo = json.loads((_paths.ANALYSIS / "e3i_rotonly_geometry.json").read_text())
    res, sheet = {}, []
    for role, uid in E.CASES.items():
        d = _paths.MEDIA / "static" / uid
        case = json.loads((d / "case.json").read_text())
        K = E.m.model_K(d)
        cin, creq = np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
        P0 = cin[0][:3, 3]
        refm = (load_mask(str(d / "reference_mask.npz"), E.G) > 0)[[4 * k for k in range(E.G.f)]]
        hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), E.G)
        tri = warp_res[role]["triangulation"]
        W = tri["W"] if tri["valid"] else None
        D9, Ki = geo[role]["median_depth_hidden"], np.linalg.inv(K)
        R_of = lambda k, cin=cin, creq=creq: clip_rotation(cin[0], creq[0], creq[4 * k])   # noqa: E731
        gap0 = float(np.degrees(np.arccos(np.clip((np.trace(cin[0][:3, :3].T @ creq[0][:3, :3]) - 1) / 2, -1, 1))))
        in0 = E.m.input_rgb(d / "source.mp4")[0]
        r = {"uid": uid, "frame0GapDeg": gap0, "hiddenLatents": hid}
        for clip, name in E.CLIPS.items():
            vgr = E.tracked(name.format(role))[[4 * k for k in range(E.G.f)]]
            video = E.m.clip_frames(_paths.RESULTS / "outputs" / "E3I" / clip / f"{uid}_s0" / "video.mp4")
            a = check_a(video, in0, cin[0], creq, K, R_of)
            dh = [x["psnrB"] - x["psnrA"] for x in a if x["latent"] in hid]
            mean_d = float(np.nanmean(dh))
            h4 = "holds" if mean_d >= 1 else "fails" if mean_d <= -1 else "undecided"
            slide_only, ts, ts_or = [], [], []
            for k in range(E.G.f):
                c2w_t = creq[4 * k]
                slide_only.append(E.slide(vgr[k], W, P0, c2w_t, K)[0])
                ts.append(turn_slide(vgr[k], W, P0, R_of(k), c2w_t, K))
                if refm[k].any():
                    dk = c2w_t[:3, :3] @ (Ki @ np.array([*E.centroid(refm[k]), 1.0]))
                    Wk = c2w_t[:3, 3] + D9 * dk / np.linalg.norm(dk)
                else:
                    Wk = None
                ts_or.append(turn_slide(vgr[k], Wk, P0, R_of(k), c2w_t, K))
            before, so, after, oracle = (E.readout(x, refm, hid) for x in (list(vgr), slide_only, ts, ts_or))
            offs = [centre_offset(ts[k], refm[k]) for k in hid]
            r[clip] = {"checkA": a, "checkAHiddenMeanDb": mean_d, "H4": h4, "before": before, "slideOnly": so,
                       "turnSlide": after, "turnSlideOracle": oracle, "gainOverSlide": after["iouHidden"] - so["iouHidden"],
                       "centreOffsetHiddenPx": float(np.mean([o for o in offs if o is not None])),
                       "frame0": {"before": before["iouPerLatent"][0], "turnSlide": after["iouPerLatent"][0]}}
            print(f"{role:<4} {clip:<21} check A (hidden): turned-from-input-frame-0 PSNR, H4 camera minus requested "
                  f"{mean_d:+.1f} dB -> H4 {h4} | IoU hidden: before {before['iouHidden']:.3f}, slide {so['iouHidden']:.3f}, "
                  f"turn+slide {after['iouHidden']:.3f} ({after['iouHidden'] - so['iouHidden']:+.3f}), oracle depth "
                  f"{oracle['iouHidden']:.3f} | frame 0 {before['iouPerLatent'][0]:.2f} -> {after['iouPerLatent'][0]:.2f} | "
                  f"centre off {r[clip]['centreOffsetHiddenPx']:.0f} px")
            if clip == "rotonly_full":
                sheet.append((role, d, refm, slide_only, ts))
        res[role] = r
    k_ = res["kept"]["rotonly_full"]
    if abs(k_["slideOnly"]["iouHidden"] - SLIDE_ONLY) > 1e-3:
        print(f"WARNING: slide alone reads {k_['slideOnly']['iouHidden']:.4f}, the registered result {SLIDE_ONLY}")
    g = k_["gainOverSlide"]
    res["reading"] = {"primary": "the turn helps" if g >= 0.05 else "no help" if g < 0.02 else "slight",
                      "checkA_building": k_["H4"], "checkA_tower": res["lost"]["rotonly_full"]["H4"] + " (reported only)"}
    print("reading:", res["reading"])
    rows = []
    for role, d, refm, so, ts in sheet:
        ref = E.m.input_rgb(d / "reference.mp4")
        tiles = []
        for k in (0, 8, 12, 16, 18, 20):
            im = ref[4 * k].copy()
            for msk, col in ((refm[k], (255, 255, 255)), (so[k], (255, 0, 255)), (ts[k], (0, 255, 0))):
                cnts, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cnts, -1, col, 3)
            hidden = " hidden" if k in res[role]["hiddenLatents"] else ""
            for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                cv2.putText(im, f"{E.NAMES[role]} f{4 * k}{hidden}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
            tiles.append(cv2.resize(im, (416, 240)))
        rows.append(np.concatenate(tiles, 1))
    fig = _paths.FIGURES / "e3w_turn_strip.jpg"
    cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    f = _paths.ANALYSIS / "e3w_turn.json"
    f.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", f, "and", fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
