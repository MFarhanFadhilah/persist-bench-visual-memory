"""E3S2 readout (prereg/E3M.md amendment 7): is Comedy_8lCTOnkF5jQ_0000003_obj_0000 a true "lost" clip?

Per seed: tracks the clip (track_output_object.py, prompted with the input mask at frame 0), then (a) the mean IoU of
the tracked object with the requested footprint over latent frames 1-7, (b) the tracked area over the hidden latent
frames 16-20 as a share of its mean over latent 1-7, and the automatic calls. The camera's final yaw comes from
scripts/camera_follow_check.py on main (run separately, from a worktree of main) and the eye check overrules both;
pass them as --yaw-follows s0,s1 and --eye "s0=lost,s1=kept" to record them. Needs the case's media under
$E3M_MEDIA/dynamic/<uid>/ (copied to the bucket by the launcher). Writes analysis/e3s2_results.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.data.inputs import load_mask  # noqa: E402
from vmem.data.tokens import TokenGrid, mask_to_token_grid  # noqa: E402

UID, SUBSET, HIDDEN_VIDEO = "Comedy_8lCTOnkF5jQ_0000003_obj_0000", "dynamic", "61-80"
VISIBLE, HIDDEN = list(range(1, 8)), list(range(16, 21))
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"
arg = {k: sys.argv[sys.argv.index(k) + 1] for k in ("--yaw-follows", "--eye") if k in sys.argv}
yaw_follows = {s for s in arg.get("--yaw-follows", "").split(",") if s}
eye = dict(kv.split("=") for kv in arg.get("--eye", "").split(",") if "=" in kv)

media = _paths.MEDIA / SUBSET / UID
if not (media / "reference_mask.npz").exists():
    sys.exit(f"no media at {media}: copy gs://persistbench-e3m-outputs/vmem-e3m/media/{SUBSET}/{UID} there first")
G = TokenGrid()
req = mask_to_token_grid(load_mask(str(media / "reference_mask.npz"), G), G)
out = {"seeds": {}}
for seed in (0, 1, 2):
    clip = _paths.RESULTS / "outputs" / "E3S2" / "baseline" / f"{UID}_s{seed}" / "video.mp4"
    if not clip.exists():
        print(f"seed {seed}: no clip yet")
        continue
    name = f"e3s2_s{seed}"
    if not (_paths.MASKS / f"{name}.npz").exists():
        subprocess.run([sys.executable, str(TRACKER), name, "--run", "E3S2/baseline", "--uid", UID, "--subset", SUBSET,
                        "--seed", str(seed), "--hidden", HIDDEN_VIDEO], check=True, stdout=subprocess.DEVNULL)
    grid = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    iou = [float((grid[f] & req[f]).sum() / max(1, (grid[f] | req[f]).sum())) for f in range(G.f)]
    area = grid.reshape(G.f, -1).sum(1)
    iou_vis = float(np.mean([iou[f] for f in VISIBLE]))
    ratio = float(area[HIDDEN].mean() / max(1e-9, area[VISIBLE].mean()))
    a_iou = iou_vis >= 0.3
    a = a_iou and (f"s{seed}" in yaw_follows if yaw_follows else True)
    b = ratio <= 0.5
    auto = ("lost" if b else "kept") if a else "camera failure"
    out["seeds"][str(seed)] = {"iouVisible": iou_vis, "hiddenAreaRatio": ratio, "iouPerFrame": iou,
                               "areaPerFrame": area.tolist(), "cameraFollowsByIou": a_iou,
                               "yawChecked": bool(yaw_follows), "automatic": auto, "eye": eye.get(f"s{seed}")}
    print(f"seed {seed}: IoU with the requested footprint over latent 1-7 {iou_vis:.2f} "
          f"({'>=' if a_iou else '<'} 0.3); hidden/visible tracked area {ratio:.2f} "
          f"({'<=' if b else '>'} 0.5) -> automatic: {auto}" + ("" if yaw_follows else " (yaw check not yet passed)")
          + (f"; eye: {eye[f's{seed}']}" if f"s{seed}" in eye else ""))
calls = [v["eye"] or v["automatic"] for v in out["seeds"].values()]
if len(calls) == 3:
    for label, verdict in (("lost", "Comedy is the memory-thread case"), ("kept", "the archive failure does not reproduce"),
                           ("camera failure", "a camera-failure case")):
        if calls.count(label) >= 2:
            out["decision"] = verdict
            break
    else:
        out["decision"] = "mixed"
    print("decision:", out["decision"], calls)
(_paths.ANALYSIS / "e3s2_results.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3s2_results.json")
