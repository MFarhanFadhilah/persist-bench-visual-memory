"""E3W (prereg/E3W.md): the model turns, we slide. Apply the camera's translation to E3I's rotation-only clip by
geometry, and see whether the object lands in its place in the requested view.

ReCamMaster's rotation-only clip (vgr) is rendered from the input camera's first position P0, turned as the requested
camera is at frame k. The requested camera stands at P_k (= the input camera's position at k; the views share their
centre). Per latent frame k (video frame 4k):

1. the object's 3D point W, triangulated once per case from the INPUT alone: rays from the input camera's centre
   through the input-view mask's centroid, over the visible run's frames where the mask is non-empty and >= 2 px from
   the border; least-squares closest point. Valid if >= 5 frames, median reprojection error <= 10 px, parallax >= 0.5
   deg and W in front of every camera; otherwise W is infinitely far and the slide moves nothing;
2. the slide: vgr's tracked object mask, inverse depth 1/z on it (z = W's depth in the turned camera at P0), 0
   elsewhere, warped by vmem.data.reproject.warp from (P0, R_k) to the requested camera at 4k;
3. IoU with the requested view's object mask, the mean over the hidden latent frames, and Hans's in-place rule.

Secondary: the same slide with the object's depth from E3I 9d (an oracle: it was triangulated from the requested
view's masks; analysis only), and on the injected clips.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3w_warp.py
Writes $E3M_RESULTS/analysis/e3w_warp.json and $E3M_RESULTS/figures/e3w_strip.jpg.
"""
import json
import re
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import numpy as np

from vmem.data import reproject
from vmem.data.inputs import load_mask
from vmem.data.tokens import TokenGrid, latent_frames_from_video_frames, parse_frame_ranges

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-26_injected-reprojection" / "scripts"))
import e3o_measure as m  # noqa: E402  (model_K: intrinsics after the model's crop)

G = TokenGrid()
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
NAMES = {"kept": "white building", "lost": "dam tower"}
CLIPS = {"rotonly_full": "e3i_rotonly_full_{}", "inject10_rotonly_full": "e3i_inject10_rotonly_full_{}"}
MIN_FRAMES, MAX_ERR_PX, MIN_PARALLAX_DEG, BORDER = 5, 10.0, 0.5, 2
BEFORE = {"kept": 0.33, "lost": 0.86}                 # E3I 9b, hidden-frame IoU of rotonly_full (registered)


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5])


def off_border(mask, b=BORDER):
    return mask.any() and not (mask[:b].any() or mask[-b:].any() or mask[:, :b].any() or mask[:, -b:].any())


def triangulate(masks, c2ws, K, frames):
    """The least-squares closest point to the rays through each frame's mask centroid, with its checks."""
    use = [f for f in frames if off_border(masks[f])]
    out = {"frames": use, "n": len(use), "W": None, "valid": False}
    if len(use) < MIN_FRAMES:
        out["why"] = f"{len(use)} usable frames (< {MIN_FRAMES})"
        return out
    Ki = np.linalg.inv(K)
    C = np.array([c2ws[f][:3, 3] for f in use])
    D = np.array([c2ws[f][:3, :3] @ (Ki @ np.array([*centroid(masks[f]), 1.0])) for f in use])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    P = np.eye(3)[None] - D[:, :, None] * D[:, None, :]
    W = np.linalg.solve(P.sum(0), np.einsum("nij,nj->i", P, C))
    cos = np.clip(D @ D.T, -1, 1)
    parallax = float(np.degrees(np.arccos(cos.min())))
    z = np.array([(c2ws[f][:3, :3].T @ (W - c2ws[f][:3, 3]))[2] for f in use])
    err = [float(np.linalg.norm(m.project(K, c2ws[f], W[None])[0] - centroid(masks[f]))) for f in use]
    out.update({"W": W.tolist(), "parallax_deg": parallax, "median_reproj_px": float(np.median(err)),
                "in_front": bool((z > 0).all())})
    out["valid"] = out["median_reproj_px"] <= MAX_ERR_PX and parallax >= MIN_PARALLAX_DEG and out["in_front"]
    if not out["valid"]:
        out["why"] = "reprojection, parallax or behind a camera"
    return out


def slide(mask, W, P0, c2w_target, K):
    """The object mask of the turned camera at P0, seen from c2w_target (same turn, moved to its centre). W None:
    infinitely far, the mask does not move."""
    R = c2w_target[:3, :3]
    src = np.eye(4)
    src[:3, :3], src[:3, 3] = R, P0
    z = None if W is None else float((R.T @ (np.asarray(W) - P0))[2])
    rho = np.zeros(mask.shape, np.float32)
    if z is not None and z > 0:
        rho[mask] = 1.0 / z
    img, known = reproject.warp(mask.astype(np.float32), rho, K, K, reproject.c2c(src, c2w_target))
    return (img > 0.5) & known, z


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def tracked(name):
    z = np.load(_paths.MASKS / f"{name}.npz")
    return np.unpackbits(z["masks"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)


def readout(slid, refm, hid):
    per = [iou(s, r) for s, r in zip(slid, refm)]
    present = float(np.mean([slid[k].any() for k in hid]))
    mean = float(np.mean([per[k] for k in hid]))
    return {"iouPerLatent": per, "iouHidden": mean, "presentHidden": present, "inPlace": present >= 0.5 and mean >= 0.15}


def main() -> int:
    geo = json.loads((_paths.ANALYSIS / "e3i_rotonly_geometry.json").read_text())
    res, sheet = {}, []
    for role, uid in CASES.items():
        d = _paths.MEDIA / "static" / uid
        case = json.loads((d / "case.json").read_text())
        K = m.model_K(d)
        cin, creq = np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
        P0 = cin[0][:3, 3]
        src = load_mask(str(d / "source_mask.npz"), G) > 0
        refm = (load_mask(str(d / "reference_mask.npz"), G) > 0)[[4 * k for k in range(G.f)]]
        hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), G)
        vis = [f for a, b in re.findall(r"V (\d+)-(\d+)", case["visibility_runs"]) for f in range(int(a), int(b) + 1)]
        tri = triangulate(src, cin, K, vis)
        W = tri["W"] if tri["valid"] else None
        # oracle (analysis only): 9d's object distance, placed along the requested view's own ray at each frame
        D9 = geo[role]["median_depth_hidden"]
        Ki = np.linalg.inv(K)
        r = {"uid": uid, "triangulation": tri, "depthFrom9d": D9, "hiddenLatents": hid}
        for clip, name in CLIPS.items():
            vgr = tracked(name.format(role))[[4 * k for k in range(G.f)]]
            before = readout(vgr, refm, hid)
            out, zs, slid_or = [], [], []
            for k in range(G.f):
                s, z = slide(vgr[k], W, P0, creq[4 * k], K)
                out.append(s)
                zs.append(z)
                if clip == "rotonly_full":
                    if refm[k].any():
                        dk = creq[4 * k][:3, :3] @ (Ki @ np.array([*centroid(refm[k]), 1.0]))
                        Wk = creq[4 * k][:3, 3] + D9 * dk / np.linalg.norm(dk)
                    else:
                        Wk = None
                    slid_or.append(slide(vgr[k], Wk, P0, creq[4 * k], K)[0])
            after = readout(out, refm, hid)
            r[clip] = {"before": before, "after": after, "zPerLatent": zs, "gain": after["iouHidden"] - before["iouHidden"]}
            if clip == "rotonly_full" and abs(before["iouHidden"] - BEFORE[role]) > 0.01:
                print(f"WARNING {role}: hidden IoU before the slide {before['iouHidden']:.3f}, E3I 9b read {BEFORE[role]}")
            if clip == "rotonly_full":
                r[clip]["oracle"] = readout(slid_or, refm, hid)
                sheet.append((role, d, refm, vgr, out))
            print(f"{role:<4} {clip:<21} hidden IoU {before['iouHidden']:.2f} -> {after['iouHidden']:.2f} "
                  f"({after['iouHidden'] - before['iouHidden']:+.2f}), in place {before['inPlace']} -> {after['inPlace']}"
                  + (f" | oracle depth {r[clip]['oracle']['iouHidden']:.2f}" if clip == "rotonly_full" else ""))
        W_txt = "infinitely far" if W is None else f"{np.linalg.norm(np.asarray(W) - P0):.1f} units from P0"
        print(f"{role:<4} depth: {tri['n']} frames, {W_txt}, valid {tri['valid']} "
              f"(reprojection {tri.get('median_reproj_px', float('nan')):.1f} px, parallax "
              f"{tri.get('parallax_deg', float('nan')):.1f} deg, in front {tri.get('in_front')}); 9d depth ~{D9:.0f}")
        res[role] = r
    # the reading (prereg/E3W.md)
    k_ = res["kept"]["rotonly_full"]
    after, gain = k_["after"]["iouHidden"], k_["gain"]
    reading = "works" if after >= 0.50 and gain >= 0.15 else "no gain" if gain < 0.05 else "partly"
    l_ = res["lost"]["rotonly_full"]["after"]["iouHidden"]
    harm = "no harm" if l_ >= 0.80 else "harm" if l_ < 0.70 else "in between"
    res["reading"] = {"primary": reading, "primaryDepthValid": res["kept"]["triangulation"]["valid"],
                      "noHarm": harm, "noHarmDepthValid": res["lost"]["triangulation"]["valid"]}
    print("reading:", res["reading"])
    # strip: requested footage with its object (white), the clip's object before (magenta) and after the slide (green)
    rows = []
    for role, d, refm, vgr, out in sheet:
        ref = m.input_rgb(d / "reference.mp4")
        tiles = []
        for k in (0, 8, 12, 16, 18, 20):
            im = ref[4 * k].copy()
            for msk, col in ((refm[k], (255, 255, 255)), (vgr[k], (255, 0, 255)), (out[k], (0, 255, 0))):
                cnts, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cnts, -1, col, 3)
            hidden = " hidden" if k in res[role]["hiddenLatents"] else ""
            for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                cv2.putText(im, f"{NAMES[role]} f{4 * k}{hidden}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
            tiles.append(cv2.resize(im, (416, 240)))
        rows.append(np.concatenate(tiles, 1))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    fig = _paths.FIGURES / "e3w_strip.jpg"
    cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    f = _paths.ANALYSIS / "e3w_warp.json"
    f.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", f, "and", fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
