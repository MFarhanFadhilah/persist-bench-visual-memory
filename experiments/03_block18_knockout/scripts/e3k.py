"""E3K's pre-registered outcome (prereg/E3K.md): the object's tracked area in the hidden frames as a fraction of the
baseline's, the decision rule, and the secondary PSNR/SSIM against the baseline. Needs the tracked masks from
track_clip.py (output_masks/e3k_<condition>.npz). Writes analysis/e3k.json (with frame tiles for the results page)
and figures/e3k_frames.png (every condition's frames with its tracked object, for the by-eye check).
"""
import base64
import io
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

from vmem.analysis.frames import frame_scores  # noqa: E402

UID = "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"
CONDITIONS = ["baseline", "cut_b18", "cut_b15_25", "random_b15_25"]
CUTS = ["cut_b18", "cut_b15_25"]
HIDDEN, VISIBLE = range(16, 21), range(0, 14)          # latent frames, prereg
HIDDEN_VIDEO, VISIBLE_VIDEO = range(64, 81), range(0, 53)
TILES = [12, 14, 16, 18, 19, 20]                       # latent frames shown on the page
YELLOW, CHANGE = np.array([237, 161, 0]), np.array([235, 104, 52])


def video(cond):
    r = imageio.get_reader(_paths.RESULTS / "outputs/E3K" / cond / f"{UID}_s0/video.mp4")
    v = np.stack([np.asarray(f) for f in r]); r.close()
    return v


def masks(cond):
    z = np.load(_paths.MASKS / f"e3k_{cond}.npz")
    m = np.unpackbits(z["masks"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    return m, [int(f) for f in z["tracked_video_frames"]]


def outlined(frame, mask):
    out = frame.copy()
    edge = mask & ~binary_erosion(mask, iterations=3)
    out[edge] = YELLOW
    return out


def changed(frame, base):
    diff = np.abs(frame.astype(np.float32) - base.astype(np.float32)).mean(-1, keepdims=True)
    a = np.clip(diff / 60, 0, 1)
    return (frame * 0.3 * (1 - a) + CHANGE * a).astype(np.uint8)


def jpeg(img, size=(416, 240), quality=78):
    buf = io.BytesIO()
    Image.fromarray(img).resize(size, Image.BILINEAR).save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def masked_psnr(a, b, m):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2)[m].mean()
    return float(min(100.0, 10 * np.log10(255 ** 2 / mse))) if mse > 0 else 100.0


videos = {c: video(c) for c in CONDITIONS}
tracked = {c: masks(c) for c in CONDITIONS}
frames_at = tracked["baseline"][1]                     # video frame of each latent frame: 0, 4, ..., 80
base, bmask = videos["baseline"], tracked["baseline"][0]

out = {"conditions": CONDITIONS, "videoFrames": frames_at, "hidden": list(HIDDEN), "tiles": TILES, "cond": {}}
for c in CONDITIONS:
    v, (m, _) = videos[c], tracked[c]
    area = [int(m[f].sum()) for f in frames_at]
    scores = frame_scores(v, base)
    inside_psnr = [masked_psnr(v[f], base[f], bmask[f]) for f in frames_at]
    inside_ssim = []
    for f in frames_at:
        _, smap = structural_similarity(base[f], v[f], channel_axis=-1, data_range=255, full=True)
        inside_ssim.append(float(smap.mean(-1)[bmask[f]].mean()))
    out["cond"][c] = {
        "area": area,
        "psnr": [min(100.0, x) for x in scores.psnr.tolist()], "ssim": scores.ssim.tolist(),
        "insidePsnr": inside_psnr, "insideSsim": inside_ssim,
        "tiles": [jpeg(outlined(v[frames_at[t]], m[frames_at[t]])) for t in TILES],
        "changeTiles": [jpeg(changed(v[frames_at[t]], base[frames_at[t]])) for t in TILES] if c != "baseline" else None,
    }

b = out["cond"]["baseline"]["area"]
frac = lambda c, frames: sum(out["cond"][c]["area"][t] for t in frames) / sum(b[t] for t in frames)
mean = lambda xs, idx: float(np.mean([xs[i] for i in idx]))
summary = {}
for c in CONDITIONS:
    d = out["cond"][c]
    summary[c] = {"hiddenArea": frac(c, HIDDEN), "visibleArea": frac(c, VISIBLE),
                  "psnrHidden": mean(d["psnr"], HIDDEN_VIDEO), "psnrVisible": mean(d["psnr"], VISIBLE_VIDEO),
                  "ssimHidden": mean(d["ssim"], HIDDEN_VIDEO), "ssimVisible": mean(d["ssim"], VISIBLE_VIDEO),
                  "insidePsnrHidden": mean(d["insidePsnr"], HIDDEN), "insideSsimHidden": mean(d["insideSsim"], HIDDEN),
                  "firstChangedFrame": next((i for i, p in enumerate(d["psnr"]) if p < 100), None)}
control_ok = summary["random_b15_25"]["hiddenArea"] >= 0.8
for c in CUTS:
    s = summary[c]
    s["removes"] = bool(s["hiddenArea"] <= 0.5 and abs(s["visibleArea"] - 1) <= 0.25 and control_ok)
out["summary"], out["controlOk"] = summary, control_ok
(_paths.ANALYSIS / "e3k.json").write_text(json.dumps(out, separators=(",", ":")))

rows = [np.concatenate([outlined(videos[c][frames_at[t]], tracked[c][0][frames_at[t]]) for t in TILES], 1) for c in CONDITIONS]
rows += [np.concatenate([changed(videos[c][frames_at[t]], base[frames_at[t]]) for t in TILES], 1) for c in CONDITIONS[1:]]
Image.fromarray(np.concatenate(rows, 0)).resize((6 * 416, len(rows) * 240)).save(_paths.FIGURES / "e3k_frames.png")

print(" condition      | hidden area | visible area | PSNR hidden / visible | SSIM hidden / visible | inside obj PSNR, SSIM (hidden) | first changed frame")
for c in CONDITIONS:
    s = summary[c]
    print(f" {c:14s} | {s['hiddenArea']:5.2f}       | {s['visibleArea']:5.2f}        | {s['psnrHidden']:5.1f} / {s['psnrVisible']:5.1f}         |"
          f" {s['ssimHidden']:.3f} / {s['ssimVisible']:.3f}         | {s['insidePsnrHidden']:5.1f}, {s['insideSsimHidden']:.3f}"
          f"                  | {s['firstChangedFrame']}")
print("area per latent frame:")
for c in CONDITIONS:
    print(f" {c:14s}", out["cond"][c]["area"])
print("random control keeps >= 80%:", control_ok, "| removes:", {c: summary[c]["removes"] for c in CUTS})
