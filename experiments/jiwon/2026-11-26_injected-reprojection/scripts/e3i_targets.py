"""E3I targets (prereg/E3I.md): each case's input frames reprojected into the dataset's requested camera, for
hooks.inject.

    python e3i_targets.py      # writes e3i_target.mp4 and e3i_mask.npz into each case's media folder

The cases are PersistBench's (data/cases/dev.csv): input = the input view (source.mp4, input_c2w.npy), requested
camera = the reference view's camera (target_c2w.npy), exactly what the benchmark asks ReCamMaster for. PersistBench
renders both views from one 360-degree camera, so they share the camera centre in every frame (checked here). Per
video frame f the camera-to-camera matrix (vmem.data.reproject) is then a pure rotation,

    T_f = inv(c2w_requested,f) @ c2w_input,f = [ R_ref,f^T R_in,f | 0 ]

and the reprojection is the homography K R K^-1: exact at any depth, no depth map needed. (The method is general:
vmem.data.reproject also moves each point by its depth when the cameras stand apart. Such pairs need a depth map here,
so this builder refuses them.) Pixels the input frame does
not see (outside its view at that moment: among them the object once it has left the input view) are unknown. Built
from the input only, its frames and cameras plus the requested camera (AGENTS.md rule 12); the reference footage
and masks are only drawn in the check figure.

Per case: e3i_target.mp4 (832 x 480, 81 frames; unknown pixels filled smoothly so the VAE sees no hard edge, never
injected) and e3i_mask.npz ("known", (81, 480, 832) bool); $E3M_RESULTS/figures/e3i_targets.jpg (rows: input,
target with unknown greyed, the reference footage with the object's reference outline; video frames 0-80).
"""
import json
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import imageio.v2 as imageio
import numpy as np

from vmem.data.inputs import load_mask
from vmem.data.reproject import c2c, warp
from vmem.data.tokens import TokenGrid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
import e3o_measure as m  # noqa: E402  (input_rgb: the model's frames; model_K: intrinsics after its crop)

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
NAME = "e3i"
STRIP = (0, 20, 40, 60, 72, 80)


def main() -> int:
    sheet, report = [], {}
    for role, uid in CASES.items():
        d = _paths.MEDIA / "static" / uid
        frames = m.input_rgb(d / "source.mp4")
        ref = m.input_rgb(d / "reference.mp4")
        c2w_in, c2w_req = np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
        gap = float(np.abs(c2w_in[:, :3, 3] - c2w_req[:, :3, 3]).max())
        if gap > 1e-4:
            raise SystemExit(f"{uid}: the two cameras do not share a centre (gap {gap}); a rotation-only "
                             "reprojection would be wrong")
        K = m.model_K(d)
        flat = np.zeros(frames.shape[1:3], np.float32)                     # depth is irrelevant to a pure rotation
        out, known = [], []
        for f in range(len(frames)):
            img, kn = warp(frames[f], flat, K, K, c2c(c2w_in[f], c2w_req[f]))
            out.append(cv2.inpaint(img, (~kn).astype(np.uint8), 5, cv2.INPAINT_TELEA) if (~kn).any() else img)
            known.append(kn)
        known = np.stack(known)
        imageio.mimwrite(d / f"{NAME}_target.mp4", out, fps=30, quality=9)
        np.savez_compressed(d / f"{NAME}_mask.npz", known=known)
        refm = load_mask(str(d / "reference_mask.npz"), TokenGrid())
        obj_known = [float((known[f] & refm[f]).sum() / max(refm[f].sum(), 1)) for f in range(len(known))]
        report[role] = {"uid": uid, "centreGap": gap, "knownShare": float(known.mean()),
                        "knownSharePerFrame": [float(k.mean()) for k in known],
                        "objectInKnownRegion": obj_known}
        print(f"{role:<5} {uid[:30]}: centres shared (gap {gap:.1e}); known {known.mean():.0%} overall; "
              f"frames 0/40/60/80: {[f'{known[f].mean():.0%}' for f in (0, 40, 60, 80)]}; share of the object (reference "
              f"mask) the target knows at frames 0/40/60/80: {[f'{obj_known[f]:.0%}' for f in (0, 40, 60, 80)]}")
        rows = {"input": [], "target": [], "reference": []}
        for f in STRIP:
            t = out[f].copy()
            t[~known[f]] = (0.4 * t[~known[f]] + 0.6 * 128).astype(np.uint8)
            r = ref[f].copy()
            cnts, _ = cv2.findContours(refm[f].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for im in (t, r):
                cv2.drawContours(im, cnts, -1, (0, 0, 0), 5)
                cv2.drawContours(im, cnts, -1, (255, 255, 255), 2)
            for k, im in (("input", frames[f]), ("target", t), ("reference", r)):
                im = im.copy()
                for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                    cv2.putText(im, f"{role} {k} f{f}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
                rows[k].append(cv2.resize(im, (320, 185)))
        sheet += [np.concatenate(rows[k], 1) for k in ("input", "target", "reference")]
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(_paths.FIGURES / "e3i_targets.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 84])
    (_paths.ANALYSIS / "e3i_targets.json").write_text(json.dumps(report, indent=1))
    print("wrote", _paths.FIGURES / "e3i_targets.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
