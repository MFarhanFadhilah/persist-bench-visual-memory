"""E3I targets (prereg/E3I.md): each case's input frames reprojected to the requested camera, for hooks.inject.

    python e3i_targets.py      # writes e3i_side1_target.mp4 and e3i_side1_mask.npz into each case's media folder

For every video frame f, one camera-to-camera matrix T_f = inv(c2w_requested,f) @ c2w_input,f (vmem.data.reproject):
source = the input camera at frame f (the case's camera_reference), target = the requested camera at frame f (the
case's camera with sampling.camera_offset, here 1 unit right in the first pose's axes, ramped in over video frames
0-20 exactly as the latent ramp 0-5 the model is given). The input frame f is warped with its own inverse depth (plane-
sweep stereo with the known cameras, e3o_truth.dense: smoothed over ~40 px); pixels it cannot fill (past the frame's
edge, behind a nearer object) are unknown. Built from the input only: its frames, its cameras, its stereo depth and
the requested camera (AGENTS.md rule 12).

Per case: e3i_side1_target.mp4 (832 x 480, 81 frames; unknown pixels filled smoothly so the VAE sees no hard edge, and
never injected) and e3i_side1_mask.npz ("known", (81, 480, 832) bool); $E3M_RESULTS/figures/e3i_targets.jpg.
"""
import json
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import imageio.v2 as imageio
import numpy as np

from vmem.data.reproject import c2c, warp

E3O = Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"
sys.path.insert(0, str(E3O))
import e3o_measure as m  # noqa: E402
import e3o_truth  # noqa: E402

SCENES = {"near": m.SCENES["near"], "far": m.SCENES["far"]}
OFFSET = np.array([1.0, 0.0, 0.0])       # configs/e3i_inject.yaml: camera_offset x 1, ramp_latent 5
RAMP_FRAMES = 20                         # ramp_latent 5 x 4 video frames per latent pose
NAME = "e3i_side1"


def requested_poses(c2w_in: np.ndarray) -> np.ndarray:
    """The requested camera per video frame: the input's own pose with its centre moved by w(f) * R_0 @ OFFSET."""
    out = c2w_in.copy()
    R0 = c2w_in[0][:3, :3]
    for f in range(len(c2w_in)):
        out[f][:3, 3] = c2w_in[f][:3, 3] + min(f / RAMP_FRAMES, 1.0) * (R0 @ OFFSET)
    return out


def main() -> int:
    sheet, report = [], {}
    for role, uid in SCENES.items():
        d = _paths.MEDIA / "static" / uid
        frames = m.input_rgb(d / "reference.mp4")                                 # the case's source video
        c2w_in = np.load(d / "target_c2w.npy")                                    # its camera_reference
        c2w_req = requested_poses(c2w_in)
        K = m.model_K(d)
        z = np.load(_paths.ANALYSIS / "e3o" / f"stereo_all_{role}.npz")
        floor = float(z["rho_max"]) / 159
        rho_all, valid_all = z["rho"], z["valid"]                                  # decompressed once
        out, known = [], []
        for f in range(len(frames)):
            rho = e3o_truth.dense(rho_all[f], valid_all[f], floor)
            img, kn = warp(frames[f], rho, K, K, c2c(c2w_in[f], c2w_req[f]))
            fill = cv2.inpaint(img, (~kn).astype(np.uint8), 5, cv2.INPAINT_TELEA) if (~kn).any() else img
            out.append(fill)
            known.append(kn)
        known = np.stack(known)
        imageio.mimwrite(d / f"{NAME}_target.mp4", out, fps=30, quality=9)
        np.savez_compressed(d / f"{NAME}_mask.npz", known=known)
        report[role] = {"knownShare": float(known.mean()), "knownShareFrames20to80": float(known[20:].mean()),
                        "knownShareFrame0": float(known[0].mean())}
        print(f"{role}: known {known[20:].mean():.0%} of pixels in frames 20-80 (frame 0: {known[0].mean():.0%})")
        row = []
        for f in (0, 20, 40, 60, 80):
            a, b = frames[f].copy(), out[f].copy()
            b[~known[f]] = (0.4 * b[~known[f]] + 0.6 * 128).astype(np.uint8)       # holes greyed in the sheet only
            row.append(np.concatenate([cv2.resize(a, (300, 173)), cv2.resize(b, (300, 173))], 0))
        sheet.append(np.concatenate(row, 1))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(_paths.FIGURES / "e3i_targets.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR))
    (_paths.ANALYSIS / "e3i_targets.json").write_text(json.dumps(report, indent=1))
    print("wrote", _paths.FIGURES / "e3i_targets.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
