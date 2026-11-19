"""The E3P results page: the camera-prefix patch and its window conditions (amendment 2), from the readout.

Reads analysis/e3p_results.json (run e3p_results.py first), the
SAM2 tracks under output_masks/, the requested footprint (the case's reference mask on the token grid, from the
E3R clip) and the step-10 preview videos. Writes $E3M_RESULTS/site/e3p/: index.html (e3p_template.html with the data
inlined), strips/<clip>.jpg (video frames 0, 8, 16, 32, 48, 64, 80 = latent 0, 2, 4, 8, 12, 16, 20, with the
requested footprint outlined in white and the tracked tower tinted magenta) and videos/<clip>.mp4.
"""
import json
import shutil
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from vmem.analysis.e3m import Clip  # noqa: E402

UID = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
LATENT = [0, 2, 4, 8, 12, 16, 20]
TW, TH = 208, 120                       # 4 px per token on the 30 x 52 grid
SITE = _paths.SITE / "e3p"
HERE = Path(__file__).resolve().parent


def outline(mask):
    m = np.kron(mask.astype(np.uint8), np.ones((4, 4), np.uint8)).astype(bool)
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~inner


def strip(video, track, ref, out):
    r = imageio.get_reader(video)
    frames = {i: np.asarray(f) for i, f in enumerate(r) if i in [4 * k for k in LATENT]}
    r.close()
    tiles = []
    for k in LATENT:
        im = np.asarray(Image.fromarray(frames[4 * k]).resize((TW, TH), Image.BILINEAR)).astype(np.float32)
        if track is not None:
            t = np.kron(track[k].astype(np.uint8), np.ones((4, 4), np.uint8)).astype(bool)
            im[t] = 0.55 * im[t] + 0.45 * np.array([232, 123, 164], np.float32)
        edge = outline(ref[k])
        halo = np.zeros_like(edge)
        halo[1:, :] |= edge[:-1, :]
        halo[:-1, :] |= edge[1:, :]
        halo[:, 1:] |= edge[:, :-1]
        halo[:, :-1] |= edge[:, 1:]
        im[halo & ~edge] = 0
        im[edge] = 255
        tiles.append(im.clip(0, 255).astype(np.uint8))
    gap = np.full((TH, 3, 3), 255, np.uint8)
    row = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], axis=1)
    Image.fromarray(row).save(out, quality=82)


def blocks_of(cond):
    if cond == "units":
        return list(range(30))
    if cond.startswith("pre_b00-"):
        return list(range(0, int(cond[-2:]) + 1))
    if cond.startswith("suf_b"):
        return list(range(int(cond[5:7]), 30))
    if cond.startswith("win_b"):
        return list(range(int(cond[5:7]), int(cond[8:10]) + 1))
    if cond.startswith("ex_b"):
        return [i for i in range(30) if not int(cond[4:6]) <= i <= int(cond[7:9])]
    return []


ref_clip = Clip.load(str(_paths.RESULTS / "outputs" / "E3R" / "baseline" / f"{UID}_s0"))
ref, _ = ref_clip.object_grids()
for d in ("strips", "videos"):
    (SITE / d).mkdir(parents=True, exist_ok=True)

e3p = json.loads((_paths.ANALYSIS / "e3p_results.json").read_text())
rows = []
for key, r in e3p["runs"].items():
    clip = _paths.RESULTS / "outputs" / "E3P" / r["condition"] / f"{UID}_s{r['seed']}"
    track = np.load(_paths.MASKS / f"e3p_{key}.npz")["grid"]
    strip(clip / "video.mp4", track, ref, SITE / "strips" / f"e3p_{key}.jpg")
    shutil.copy(clip / "video.mp4", SITE / "videos" / f"e3p_{key}.mp4")
    meta = json.loads((clip / "meta.json").read_text())["record"]
    rows.append({**{k: r[k] for k in ("condition", "seed", "inPlace", "iouHidden", "iouVisible", "presentHidden",
                                       "firstOff", "sizeRatioHidden", "iouPerFrame", "areaPerFrame", "psnrEarly",
                                       "brokenFlag", "imageBroken")},
                 "key": key, "blocks": blocks_of(r["condition"]), "sha": r["sha256"][:12],
                 "minutes": meta["minutes"], "strip": f"strips/e3p_{key}.jpg", "video": f"videos/e3p_{key}.mp4"})

data = {"e3p": {"rows": rows, "reading": e3p["reading"], "rule": e3p["rule"]},
        "footprintTokens": [int(ref[k].sum()) for k in range(ref_clip.frames)],
        "latentStrip": LATENT}
html = (HERE / "e3p_template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(SITE / "index.html").write_text(html)
print("wrote", SITE / "index.html", f"({len(rows)} clips)")
