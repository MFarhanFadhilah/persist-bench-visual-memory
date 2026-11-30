"""Data for the E3M map explorer: the saved head-averaged attention maps of five query regions, as compressed byte
files (base64 text, since the artifact host serves no binary files), one per (case, step); plus every frame as the
model saw it and the region outlines, inlined into the page.

Values are true multiples of an even share: the saved maps are probability x 32,760 (the keys of one video), but
the model's softmax runs over both videos' 65,520 keys, so an even share is 0.5 in saved units."""
import base64
import gzip
import io
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np
from PIL import Image

from vmem.analysis.e3m import BACKGROUND, NEAR, OBJECT, Clip  # noqa: E402
from vmem.data.inputs import load_source_video  # noqa: E402
from vmem.data.tokens import TokenGrid  # noqa: E402

OUT = str(_paths.OUT) + "/"
MEDIA = str(_paths.MEDIA / "static") + "/"
HERE = _paths.SITE
MAPS = HERE / "maps"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
GRID = TokenGrid()
F = GRID.f
QUERIES = [("object", 18, OBJECT), ("near", 18, NEAR), ("background", 18, BACKGROUND), ("object", 6, OBJECT), ("object", 2, OBJECT)]
TO_EVEN_SHARE = 2.0                     # saved units (x keys of one video) -> x an even share over both videos
DECADES = 3.3                           # codes 1..255 span (1, 10**3.3] = (1, ~2000] times an even share


def enc(v: np.ndarray) -> np.ndarray:
    """0 = at or below an even share; 1..255 = log10 of the multiple of an even share over (1, 10**DECADES]."""
    return np.where(v <= 1, 0, np.clip(np.round(1 + 254 * np.log10(np.maximum(v, 1)) / DECADES), 1, 255)).astype(np.uint8)


def frames_as_model_sees(path):
    v = load_source_video(path, GRID)
    return ((v.permute(1, 2, 3, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)


def jpeg(img, size=(208, 120), quality=70):
    buf = io.BytesIO()
    Image.fromarray(img).resize(size, Image.BILINEAR).save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def bits(mask):
    return base64.b64encode(np.packbits(mask.reshape(-1).astype(bool)).tobytes()).decode()


def video_frame(latent):
    return 0 if latent == 0 else 4 * latent


MAPS.mkdir(parents=True, exist_ok=True)
meta = {"queries": [{"kind": k, "frame": f} for k, f, _ in QUERIES], "cases": {}}
total = 0
for name, uid in CASES.items():
    c = Clip.load(OUT + uid + "_s0")
    maps = c.array("maps")
    q = [c.gid(0, f, kind) for _, f, kind in QUERIES]
    assert all(c.sizes[g] > 0 for g in q), (name, [int(c.sizes[g]) for g in q])
    assert c.blocks["maps"] == list(range(30))
    for si, step in enumerate(c.steps["maps"]):
        b = enc(TO_EVEN_SHARE * np.asarray(maps[si][:, q], np.float64))   # (30 blocks, 5 queries, 42, 30, 52)
        z = base64.b64encode(gzip.compress(b.tobytes(), 9))
        (MAPS / f"{name}_s{step:02d}.txt").write_bytes(z)
        total += len(z)
    gen_obj, inp_obj = c.object_grids()
    tg = c.token_group
    src = frames_as_model_sees(MEDIA + uid + "/source.mp4")
    gen = frames_as_model_sees(OUT + uid + "_s0/video.mp4")
    meta["cases"][name] = {
        "uid": uid, "hidden": c.hidden, "inputVisible": c.input_visible,
        "inputFrames": [jpeg(src[video_frame(t)]) for t in range(F)],
        "generatedFrames": [jpeg(gen[video_frame(t)]) for t in range(F)],
        "inputObject": [bits(inp_obj[t]) for t in range(F)],
        "generatedObject": [bits(gen_obj[t]) for t in range(F)],
        "queryRegion": [bits((tg[:F * 1560] == g).reshape(F, 30, 52)[f]) for g, (_, f, _) in zip(q, QUERIES)],
        "queryTokens": [int(c.sizes[g]) for g in q],
    }
    meta["steps"], meta["decades"] = c.steps["maps"], DECADES
    print(name, "done")
(HERE / "explorer_data.json").write_text(json.dumps(meta, separators=(",", ":")))
print("map files %.1f MB; inline data %.1f MB" % (total / 1e6, (HERE / "explorer_data.json").stat().st_size / 1e6))
