"""E3G readout: each oracle clip of the lost case against the unboosted baseline (the E3R lost clip), per
prereg/E3G.md. ORACLE: every number here comes from a run that used the reference mask to change the generation.

Per clip: the SAM2 track (IoU with the requested footprint per latent frame, mean over latent 4-14, hidden frames with
IoU >= 0.15, x-centre), the pre-registered call (places / partial / does not), PSNR against the baseline per latent
frame, the audit from meta.json (did the queries reach the target mass), and from the logged key maps the reading of
the input object at the requested footprint per block (does the lift carry to the blocks after the boosted ones?).
Tracks missing clips first (track_output_object.py). Writes analysis/e3g_results.json.
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

UID = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
CLIPS = {"baseline": ("E3R/baseline", "lost"), "gt_b18": ("E3G/gt_b18", "e3g_gt_b18"),
         "gt_b15_22": ("E3G/gt_b15_22", "e3g_gt_b15_22")}
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"
VIS, HID = list(range(4, 15)), list(range(15, 21))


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


out = {"clips": {}}
base = None
for name, (run, mask) in CLIPS.items():
    d = _paths.RESULTS / "outputs" / run / f"{UID}_s0"
    if not (d / "video.mp4").exists():
        print(f"{name}: no clip yet")
        continue
    if not (_paths.MASKS / f"{mask}.npz").exists():
        subprocess.run([sys.executable, str(TRACKER), mask, "--run", run, "--uid", UID, "--subset", "static"],
                       check=True, stdout=subprocess.DEVNULL)
    c = Clip.load(str(d))
    ref, _ = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{mask}.npz")["grid"]
    video = frames(d / "video.mp4")
    base = video if name == "baseline" else base
    xs = np.mgrid[0:c.height, 0:c.width][1]
    track = [{"frame": f, "drawn": int(drawn[f].sum()), "iouRequested": iou(drawn[f], ref[f]),
              "x": float(xs[drawn[f]].mean()) if drawn[f].any() else None,
              "psnr": psnr(base[min(4 * f, 80)], video[min(4 * f, 80)])} for f in range(c.frames)]
    iou_vis = float(np.mean([track[f]["iouRequested"] for f in VIS]))
    hid_at = sum(track[f]["iouRequested"] >= 0.15 for f in HID)
    a, b = iou_vis >= 0.25, hid_at >= 3
    call = "baseline" if name == "baseline" else ("places the object" if a and b else "partial" if a or b else "does not")
    km = c.array("key_maps")
    share = None
    with np.load(d / "logs.npz") as z:
        share = int(z["attn_groups_key_set_sizes"][0]) / (2 * c.frames * c.height * c.width)
    reading = {str(s): [float((np.nan_to_num(np.asarray(km[c.steps["key_maps"].index(s), b, 0, :c.frames], np.float64))[ref]
                               * share).mean()) for b in range(30)] for s in (0, 10, 30) if s in c.steps["key_maps"]}
    audit = None
    if name != "baseline":
        rec = json.load(open(d / "meta.json"))["record"]["hooks"]["ablation"]["boost"]
        au = [e for e in rec.get("audit") or [] if not e.get("skipped")]
        audit = {"oracle": rec.get("oracle"), "target": rec.get("target_mass"), "calls": len(au),
                 "before": statistics.mean(e["chosen_before"] for e in au) if au else None,
                 "after": statistics.mean(e["chosen_after"] for e in au) if au else None}
    out["clips"][name] = {"track": track, "iouVisible": iou_vis, "hiddenAtRequested": hid_at, "call": call,
                          "massAtFootprint": reading, "audit": audit}
    print(f"{name:<10} IoU(4-14) {iou_vis:.3f}  hidden frames at the requested spot {hid_at}/6  -> {call}"
          + (f"  | audit {audit['before']:.3f} -> {audit['after']:.3f} (target {audit['target']:.3f}, {audit['calls']} calls)"
             if audit and audit["calls"] else ""))
(_paths.ANALYSIS / "e3g_results.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3g_results.json")
