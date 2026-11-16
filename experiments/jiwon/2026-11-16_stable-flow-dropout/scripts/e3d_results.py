"""E3D readout: each step-10 preview of the lost case (baseline and the ten zero_branch block groups), tracked with
SAM2 and read on position only (prereg/E3D.md).

Per condition: IoU of the tracked tower with the requested footprint and with the input object's screen position per
latent frame, the tower's x-centre, first_off (first latent frame >= 1 with IoU < 0.2 against the requested footprint),
mean IoU over latent 4-14, PSNR against the baseline preview per latent frame and its mean over latent 0-3, and the
pre-registered call (fixes / moves earlier / leaves / image broken). Also the determinism check: the baseline preview
against E3M's tweedie_s10.mp4. Tracks missing previews first (track_output_object.py, CPU, ~2.5 min each).
Writes analysis/e3d_results.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

UID = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
CONDS = ["baseline"] + [f"drop_b{s:02d}-{s + 2:02d}" for s in range(0, 30, 3)]
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"
OFF, VIS = 0.2, list(range(4, 15))


def frames(p):
    r = imageio.get_reader(p)
    out = np.stack([np.asarray(f, np.float32) for f in r])
    r.close()
    return out


def psnr(a, b):
    m = float(((a - b) ** 2).mean())
    return 99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m))


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


ref_clip = Clip.load(str(_paths.RESULTS / "outputs" / "E3R" / "baseline" / f"{UID}_s0"))
ref, inp = ref_clip.object_grids()
xs = np.mgrid[0:ref_clip.height, 0:ref_clip.width][1]
out = {"conditions": {}, "off": OFF}
base_video = None
for cond in CONDS:
    clip_dir = _paths.RESULTS / "outputs" / "E3D" / cond / f"{UID}_s0"
    if not (clip_dir / "video.mp4").exists():
        print(f"{cond}: no clip yet")
        continue
    name = f"e3d_{cond}"
    if not (_paths.MASKS / f"{name}.npz").exists():
        subprocess.run([sys.executable, str(TRACKER), name, "--run", f"E3D/{cond}", "--uid", UID, "--subset", "static"],
                       check=True, stdout=subprocess.DEVNULL)
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    video = frames(clip_dir / "video.mp4")
    if cond == "baseline":
        base_video = video
    rows = []
    for f in range(ref_clip.frames):
        d = drawn[f]
        rows.append({"frame": f, "drawn": int(d.sum()), "iouRequested": iou(d, ref[f]), "iouInput": iou(d, inp[f]),
                     "x": float(xs[d].mean()) if d.any() else None,
                     "psnr": (psnr(base_video[min(4 * f, 80)], video[min(4 * f, 80)]) if base_video is not None else None)})
    first_off = next((f for f in range(1, ref_clip.frames) if rows[f]["iouRequested"] < OFF), None)
    iou_vis = float(np.mean([rows[f]["iouRequested"] for f in VIS]))
    psnr_early = (float(np.mean([rows[f]["psnr"] for f in range(4)])) if rows[0]["psnr"] is not None else None)
    if psnr_early is not None and cond != "baseline" and psnr_early < 15:
        call = "image broken"
    elif (first_off is None or first_off >= 10) and iou_vis >= 0.2:
        call = "fixes the placement"
    elif first_off is not None and first_off <= 2:
        call = "moves it earlier"
    else:
        call = "leaves it"
    out["conditions"][cond] = {"frames": rows, "firstOff": first_off, "iouVisible": iou_vis, "psnrEarly": psnr_early,
                               "call": call if cond != "baseline" else "baseline"}
    print(f"{cond:<13} first_off {first_off!s:>4}  IoU(4-14) {iou_vis:.3f}  PSNR(0-3) "
          f"{(psnr_early if psnr_early is not None else float('nan')):5.1f}  -> {out['conditions'][cond]['call']}")
e3m_prev = _paths.RESULTS / "outputs" / "E3M" / "baseline" / f"{UID}_s0" / "tweedie_s10.mp4"
if base_video is not None and e3m_prev.exists():
    e = frames(e3m_prev)
    out["determinism"] = float(np.mean([psnr(e[i], base_video[i]) for i in range(min(len(e), len(base_video)))]))
    print(f"determinism: baseline preview vs E3M tweedie_s10.mp4, mean PSNR {out['determinism']:.1f} dB (expect >= 40)")
(_paths.ANALYSIS / "e3d_results.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3d_results.json")
