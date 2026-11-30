"""E3J targets (prereg/E3J.md): E3I's target with the hidden object added by geometry, for E3I's four cases.

ReCamMaster renders the turn well and misreads the translation, so: pass 1 is E3I's rotation-only clip (the view from
the input camera's first position P0, turned as requested); here its object is translated by us, to where the
requested camera really stands, and written into the injection target for the hidden frames.

Per case and video frame f:
1. E3I's target, unchanged: the input frame of the same moment turned into the requested view (the two cameras share
   their centre, so this is exact with no depth); known where the input sees.
2. For the video frames of the hidden latent frames (the input's own visibility; latent j = video frames 4j-3 .. 4j):
   - the rotation-only clip's object mask in that frame: SAM2 over those frames of that clip, started from the
     registered track's mask at the video frame before them (itself tracked from the input's frame-0 mask);
   - its depth z in the turned camera (P0, R_req,f), from points tracked on the object in the INPUT (e3w_depth.py),
     by the first rule that gives one:
       a. E3W's: full, half, quarter resolution, the first with >= 20 valid tracks and a resolved depth;
       b. weak: the finest of those scales with >= 3 tracks of >= 12 frames; all of them, whatever their fit;
       c. none;
   - the slide: the clip's frame, inverse depth 1/z on the object and 0 elsewhere, warped by vmem.data.reproject from
     (P0, R_req,f) to the requested camera at f (a pure translation: the two share R_req,f);
   - the slid object's pixels are pasted where E3I's target is unknown, and become known.
3. What is still unknown is filled smoothly (as E3I: only so the VAE sees no hard edge; never injected).

A case with no rotation-only clip, no object in it, or no depth gets nothing pasted: its E3J target is E3I's files,
byte for byte.

Input-only (AGENTS.md rule 12): the input frames and mask, the input and requested cameras, and the model's own pass-1
clip. The reference footage and mask are read only for the check figure and the "where the paste lands" number
(analysis only; never written into a target).

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media SAM2_CHECKPOINT=... python e3j_target.py [kept lost neg4 neg6]
Writes <media>/static/<uid>/e3j_target.mp4 and e3j_mask.npz; $E3M_RESULTS/output_masks/e3j_<track>_dense.npz (the
dense tracks), analysis/e3j_target.json, analysis/e3j_paste_<case>.npz (the pasted footprints, for the readout) and
figures/e3j_target_<case>.jpg.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import imageio.v2 as imageio
import numpy as np

from vmem.data import reproject
from vmem.data.inputs import load_mask
from vmem.data.tokens import latent_frames_from_video_frames, parse_frame_ranges

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-28_translation-warp" / "scripts"))
import e3w_depth as D  # noqa: E402
import e3w_turn as T  # noqa: E402
import e3w_warp as E  # noqa: E402  (also puts e3o_measure, as E.m, on the path)

# per case: the pass-1 clip (the rotation-only camera, no injection) and its registered track (one frame per latent)
CASES = {
    "kept": dict(uid="People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", name="white building",
                 pass1="E3I/rotonly_full", track="e3i_rotonly_full_kept"),          # 50 steps
    "lost": dict(uid="Film_Animation_vwTFMeeFads_0000017_obj_0003", name="dam tower",
                 pass1="E3I/rotonly_full", track="e3i_rotonly_full_lost"),          # 50 steps
    "neg6": dict(uid="Travel_Events_yd5rmt7dn0s_0000035_obj_0001", name="high-rise",
                 pass1="E3I/rotonly", track="e3i_rotonly_neg6"),                    # the step-10 preview
    "neg4": dict(uid="Science_Technology_NCV9Zaha1uY_0000035_obj_0016", name="tree",
                 pass1=None, track=None),                                           # no rotation-only clip exists
}
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM2_CHUNK = 21                                                         # frames per SAM2 pass (this machine's RAM)
SCALES = (1.0, 0.5, 0.25)
WEAK_MIN = 3
ERODE = 1                                                               # hooks.inject.erode of the run (as E3I)
STRIP = (0, 40, 60, 64, 72, 80)


def dense_track(name, clip, prompt, frames):
    """SAM2 over ``frames`` of the clip (the first is the prompt's frame): (len(frames), H, W) bool. Longer runs go
    in passes of SAM2_CHUNK frames, each started from the previous pass's last mask."""
    f = _paths.MASKS / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        if list(z["frames"]) == list(frames):
            return np.unpackbits(z["masks"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    torch.set_num_threads(8)
    predictor = build_sam2_video_predictor(SAM2_CFG, os.environ["SAM2_CHECKPOINT"], device="cpu")
    masks = np.zeros((len(frames), *clip.shape[1:3]), bool)
    masks[0] = prompt
    a = 0
    while a < len(frames) - 1:
        b = min(a + SAM2_CHUNK, len(frames))
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            for i, fr in enumerate(frames[a:b]):
                imageio.imwrite(f"{tmp}/{i:05d}.jpg", clip[fr], quality=95)
            state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=masks[a])
            for idx, _, logits in predictor.propagate_in_video(state):
                masks[a + idx] = (logits[0, 0] > 0).cpu().numpy()
        a = b - 1
    np.savez_compressed(f, masks=np.packbits(masks, axis=None), shape=np.array(masks.shape), frames=np.array(frames))
    return masks


def object_tracks(gray, masks, vis, cin, K, cam0):
    """The tracks the depth is read from, by the registered rule: (tracks, rule, scale, per-scale counts)."""
    counts, weak = [], None
    for s in SCALES:
        tr_all = D.tracks_rho(gray, masks, vis, cin, K, scale=s)
        info, tr = D.object_depth(tr_all, cin, K, cam0)
        long_ = [t for t in tr_all if t["n"] >= D.MIN_LEN]
        counts.append({"scale": s, "tracks": len(tr_all), "long": len(long_), "valid": info["valid"],
                       "resolved": bool(info.get("resolved"))})
        if info.get("enough") and info.get("resolved"):
            return tr, "tracked", s, counts
        if weak is None and len(long_) >= WEAK_MIN:
            weak = (long_, s)
    if weak is not None and D.depth_in(weak[0], cin, K, cam0) is not None:
        return weak[0], "weak", weak[1], counts
    return [], "none", None, counts


def held_cells(known):
    """The latent cells hooks.inject holds for this known mask: every pixel of the cell known (vmem.models.seams),
    then ERODE cells off the edge (as the hook). (21, 60, 104) bool."""
    import torch

    from vmem.models import seams
    m = seams.latent_known_mask(known, (1, 16, 21, known.shape[1] // 8, known.shape[2] // 8))
    if ERODE:
        gone = torch.nn.functional.max_pool3d((~m).float(), kernel_size=(1, 2 * ERODE + 1, 2 * ERODE + 1), stride=1,
                                              padding=(0, ERODE, ERODE)) > 0
        m = m & ~gone
    return m[0, 0].numpy()


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build(role):
    c = CASES[role]
    uid = c["uid"]
    d = _paths.MEDIA / "static" / uid
    case = json.loads((d / "case.json").read_text())
    K = E.m.model_K(d)
    cin, creq = np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
    gap = float(np.abs(cin[:, :3, 3] - creq[:, :3, 3]).max())
    if gap > 1e-4:
        raise SystemExit(f"{uid}: the two cameras do not share a centre (gap {gap})")
    P0 = cin[0][:3, 3]
    frames = E.m.input_rgb(d / "source.mp4")
    n = len(frames)
    hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), E.G)
    paste_frames = sorted({f for k in hid for f in range(max(4 * k - 3, 0), 4 * k + 1)})
    lat = [4 * k for k in range(E.G.f)]
    refm = load_mask(str(d / "reference_mask.npz"), E.G) > 0             # analysis only
    report = {"uid": uid, "name": c["name"], "pass1": c["pass1"], "hiddenLatents": hid,
              "pasteFrames": [paste_frames[0], paste_frames[-1]], "erode": ERODE}

    # 1. E3I's target (e3i_targets.py's own lines), not yet filled
    flat = np.zeros(frames.shape[1:3], np.float32)
    base, known0 = [], []
    for f in range(n):
        img, kn = reproject.warp(frames[f], flat, K, K, reproject.c2c(cin[f], creq[f]))
        base.append(img)
        known0.append(kn)
    known0 = np.stack(known0)
    if not np.array_equal(known0, np.load(d / "e3i_mask.npz")["known"]):
        raise SystemExit(f"{role}: this script's known mask differs from e3i_mask.npz: E3I's target is not reproduced")

    # the depth, from the input alone
    src_m = load_mask(str(d / "source_mask.npz"), E.G) > 0
    vis = D.visible_frames(case)
    tr, rule, scale, counts = object_tracks(D.grey(frames), src_m, vis, cin, K, T.pose(creq[0][:3, :3], P0))
    report.update({"depthRule": rule, "depthScale": scale, "depthTracks": len(tr), "tracksByScale": counts})

    # can anything be pasted?
    why = None
    registered = E.tracked(c["track"]) if c["track"] else None
    start = paste_frames[0] - 1
    if c["pass1"] is None:
        why = "no rotation-only clip of this case exists"
    elif not registered[start].any():
        why = f"the rotation-only clip's track has no object at video frame {start}"
    elif rule == "none":
        why = "no depth from the input"
    if why:
        shutil.copyfile(d / "e3i_target.mp4", d / "e3j_target.mp4")
        shutil.copyfile(d / "e3i_mask.npz", d / "e3j_mask.npz")
        report.update({"pasted": False, "why": why, "knownShare": {"e3i": float(known0.mean()), "e3j": float(known0.mean())},
                       "sha256": {"video": sha16(d / "e3j_target.mp4"), "mask": sha16(d / "e3j_mask.npz")},
                       "sameFilesAsE3I": sha16(d / "e3j_target.mp4") == sha16(d / "e3i_target.mp4")
                       and sha16(d / "e3j_mask.npz") == sha16(d / "e3i_mask.npz")})
        print(f"{role} ({c['name']}): nothing pasted ({why}); depth rule {rule}; tracks by scale {counts}; the E3J target "
              f"is E3I's files {report['sha256']}")
        return report

    # 2. the rotation-only clip's object in every paste frame, slid to the requested camera
    clip = E.m.clip_frames(_paths.RESULTS / "outputs" / c["pass1"] / f"{uid}_s0" / "video.mp4")
    assert clip.shape == frames.shape, (clip.shape, frames.shape)
    track_frames = [start] + paste_frames
    dense = dense_track(f"e3j_{c['track'][4:]}_dense", clip, registered[start], track_frames)
    agree = {f: iou(dense[track_frames.index(f)], registered[f]) for f in paste_frames if registered[f].any()}
    out, known, rows = [b.copy() for b in base], known0.copy(), []
    paste = np.zeros_like(known0)
    slid_all = np.zeros_like(known0)
    for f in paste_frames:
        mask = dense[track_frames.index(f)]
        src = T.pose(creq[f][:3, :3], P0)                                # the pure turn the clip was rendered from
        z = D.depth_in(tr, cin, K, src)
        if z is None or not mask.any():
            rows.append({"frame": f, "z": z, "object_px": int(mask.sum()), "slid_px": 0, "pasted_px": 0})
            continue
        Tm = reproject.c2c(src, creq[f])
        rho = np.zeros(mask.shape, np.float32)
        rho[mask] = 1.0 / z
        rgb, _ = reproject.warp(clip[f], rho, K, K, Tm)
        slid = D.slide_z(mask, z, src, creq[f], K)
        p = slid & ~known0[f]
        out[f][p] = rgb[p]
        known[f] |= p
        paste[f], slid_all[f] = p, slid
        cy, cx = np.nonzero(mask)
        sy, sx = np.nonzero(slid) if slid.any() else (cy, cx)
        rows.append({"frame": f, "z": float(z), "t": [float(x) for x in Tm[:3, 3]],
                     "rotErr": float(np.abs(Tm[:3, :3] - np.eye(3)).max()), "object_px": int(mask.sum()),
                     "slid_px": int(slid.sum()), "pasted_px": int(p.sum()),
                     "shift_px": [float(sx.mean() - cx.mean()), float(sy.mean() - cy.mean())]})

    # 3. fill what is still unknown, and write
    final = [cv2.inpaint(o, (~k).astype(np.uint8), 5, cv2.INPAINT_TELEA) if (~k).any() else o for o, k in zip(out, known)]
    imageio.mimwrite(d / "e3j_target.mp4", final, fps=30, quality=9)
    np.savez_compressed(d / "e3j_mask.npz", known=known)
    np.savez_compressed(_paths.ANALYSIS / f"e3j_paste_{role}.npz", paste=np.packbits(paste, axis=None),
                        slid=np.packbits(slid_all, axis=None), shape=np.array(paste.shape))

    # what the hook will hold, and (analysis only) where the paste lands against the requested view's object
    held0, held1 = held_cells(known0), held_cells(known)
    obj_cells = (held1 & ~held0).reshape(21, -1).sum(1)
    land = {k: iou(slid_all[lat[k]], refm[lat[k]]) for k in hid}
    before = {k: iou(registered[lat[k]], refm[lat[k]]) for k in hid}
    zs = [r["z"] for r in rows if r.get("z")]
    report.update({
        "pasted": True, "sha256": {"video": sha16(d / "e3j_target.mp4"), "mask": sha16(d / "e3j_mask.npz")},
        "denseVsRegisteredIoU": agree, "depth": [float(min(zs)), float(max(zs))] if zs else None,
        "knownShare": {"e3i": float(known0.mean()), "e3j": float(known.mean())},
        "heldCells": {"e3i": int(held0.sum()), "e3j": int(held1.sum()),
                      "objectPerLatent": {int(k): int(obj_cells[k]) for k in range(21) if obj_cells[k]}},
        "unchangedOutsidePaste": bool(np.array_equal(known[: paste_frames[0]], known0[: paste_frames[0]])),
        "analysisOnly": {"pasteIoUWithReference": land, "mean": float(np.mean(list(land.values()))),
                         "unslidIoUWithReference": float(np.mean(list(before.values())))},
        "frames": rows})

    ref = E.m.input_rgb(d / "reference.mp4")
    sheet = {"E3I target": [], "E3J target": [], "requested view": []}
    for f in STRIP:
        a = cv2.inpaint(base[f], (~known0[f]).astype(np.uint8), 5, cv2.INPAINT_TELEA) if (~known0[f]).any() else base[f].copy()
        b, r = final[f].copy(), ref[f].copy()
        a[~known0[f]] = (0.4 * a[~known0[f]] + 0.6 * 128).astype(np.uint8)
        b[~known[f]] = (0.4 * b[~known[f]] + 0.6 * 128).astype(np.uint8)
        for msk, im, col in ((paste[f], b, (0, 255, 0)), (refm[f], r, (255, 255, 255)), (refm[f], b, (255, 255, 255))):
            cnts, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cnts, -1, col, 2)
        for key, im in zip(sheet, (a, b, r)):
            for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                cv2.putText(im, f"{c['name']}: {key} f{f}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, th)
            sheet[key].append(cv2.resize(im, (416, 240)))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    fig = _paths.FIGURES / f"e3j_target_{role}.jpg"
    cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate([np.concatenate(v, 1) for v in sheet.values()], 0),
                                       cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

    print(f"{role} ({c['name']}): paste frames {paste_frames[0]}-{paste_frames[-1]} (hidden latents {hid}); depth rule "
          f"{rule} at scale {scale} from {len(tr)} tracks: {report['depth']}; tracks by scale {counts}")
    print("  dense track vs the registered one at its frames:", {f: round(v, 3) for f, v in agree.items()})
    for r in rows:
        if r["frame"] % 4 == 0 and r.get("slid_px"):
            print(f"  frame {r['frame']}: depth {r['z']:.1f}, shift {r['shift_px'][0]:+.1f} / {r['shift_px'][1]:+.1f} px, "
                  f"object {r['object_px']} px -> slid {r['slid_px']} px, pasted {r['pasted_px']} px")
    print(f"  known share {known0.mean():.1%} -> {known.mean():.1%}; held latent cells {held0.sum()} -> {held1.sum()}; "
          f"object cells per hidden latent {report['heldCells']['objectPerLatent']}")
    print(f"  analysis only: the paste's IoU with the requested view's object, hidden latents: "
          f"{ {k: round(v, 3) for k, v in land.items()} } (mean {report['analysisOnly']['mean']:.3f}; unslid "
          f"{report['analysisOnly']['unslidIoUWithReference']:.3f})")
    print("  target", report["sha256"], "| wrote", fig)
    return report


def main(argv=None) -> int:
    roles = list(argv if argv is not None else sys.argv[1:]) or list(CASES)
    bad = [r for r in roles if r not in CASES]
    if bad:
        raise SystemExit(f"unknown case(s) {bad}; known: {list(CASES)}")
    f = _paths.ANALYSIS / "e3j_target.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res = {k: v for k, v in res.items() if k in CASES}                   # drop an older single-case layout
    for role in roles:
        res[role] = build(role)
        f.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
