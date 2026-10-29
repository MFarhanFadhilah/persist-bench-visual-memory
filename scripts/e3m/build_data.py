"""Collect everything the E3M results page draws into one JSON file (numbers from the analysis tables and the
raw arrays; frames as the model saw them, via the repo's own loader)."""
import base64
import io
import json
import sys

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np
import pandas as pd
from PIL import Image

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402
from vmem.data.inputs import load_source_video  # noqa: E402
from vmem.data.tokens import TokenGrid  # noqa: E402

OUT = str(_paths.OUT) + "/"
AN = str(_paths.ANALYSIS) + "/"
MEDIA = str(_paths.MEDIA / "static") + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
GRID = TokenGrid()
F, H, W = GRID.f, GRID.h, GRID.w
STRIP = [0, 3, 6, 9, 12, 15, 18]            # input latent frames shown in the spatial strip
QUERY_FRAME = 18                           # a hidden latent frame in both cases
BLOCK, STEP = 18, 10
HEADS = [5, 8, 11]


def video_frame(latent: int) -> int:
    return 0 if latent == 0 else 4 * latent


def frames_as_model_sees(path):
    v = load_source_video(path, GRID)                       # (C, T, 480, 832) in [-1, 1]
    return ((v.permute(1, 2, 3, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, size=(208, 120), quality=72) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).resize(size, Image.BILINEAR).save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def quantize(v: np.ndarray) -> str:
    """x-uniform values to one byte each on a log scale: byte = 100 + 40 log10(v), so 1.0 -> 100."""
    b = np.clip(np.round(100 + 40 * np.log10(np.maximum(v, 1e-4))), 0, 255).astype(np.uint8)
    return base64.b64encode(b.tobytes()).decode()


def bits(mask: np.ndarray) -> str:
    return base64.b64encode(np.packbits(mask.reshape(-1).astype(bool)).tobytes()).decode()


prim = pd.read_csv(AN + "primary.csv")
loc = pd.read_csv(AN + "localization.csv")
paths = pd.read_csv(AN + "paths.csv")
dec = pd.read_csv(AN + "decision.csv")
data = {"strip": STRIP, "queryFrame": QUERY_FRAME, "block": BLOCK, "step": STEP, "heads": HEADS,
        "decision": {"retrieving": dec.block[dec.retrieving].tolist(), "strict": dec.block[dec.strict].tolist()},
        "cases": {}}

for name, uid in CASES.items():
    c = Clip.load(OUT + uid + "_s0")
    p = prim[prim.case == name]
    steps_m = c.steps["masses"]
    case = {"uid": uid, "hidden": c.hidden, "inputVisible": c.input_visible,
            "objectTokens": {"generated": int(c.sizes[0:3 * F:3].sum()), "input": int(c.sizes[3 * F::3].sum())}}
    case["R10"] = p[p.step == STEP].sort_values("block").R.round(3).tolist()
    case["P10"] = p[p.step == STEP].sort_values("block").P.round(3).tolist()
    case["Rsteps"] = steps_m
    case["Rgrid"] = [p[p.step == s].sort_values("block").R.round(3).tolist() for s in steps_m]
    lo = loc[(loc.case == name) & (loc.step == STEP)].sort_values("block")
    case["enrich"] = {"hidden": lo.hidden_object.round(3).tolist(), "visible": lo.visible_object.round(3).tolist()}
    early = paths[(paths.case == name) & (paths.step <= 20)]
    case["paths"] = {k: early[early.path == k].groupby("block").enrichment.mean().round(3).tolist()
                     for k in ("direct", "hop1", "hop2")}
    case["directHeads"] = (early[early.path == "direct"].groupby(["block", "head"]).enrichment.mean()
                           .unstack("head").round(2).values.tolist())

    # what block 18's attention adds to the object, in the direction of the input object's state
    ws = c.array("attention_write")
    sizes = c.sizes

    def mean(x, groups):
        g = [k for k in groups if sizes[k] > 0]  # noqa: B023 - used within the same iteration
        w = sizes[g].astype(float)  # noqa: B023 - used within the same iteration
        return (x[g] * w[:, None]).sum(0) / w.sum()

    def cos(a, b):
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    write = {"steps": c.steps["states"], "hidden": [], "visible": []}
    every = range(F)
    for i, _ in enumerate(c.steps["states"]):
        x = np.asarray(ws[i, c.blocks["states"].index(BLOCK)], np.float64)
        target = mean(x, [c.gid(1, t, OBJECT) for t in every]) - mean(x, [c.gid(1, t, BACKGROUND) for t in every])
        for key, frames in (("hidden", c.hidden), ("visible", c.generated_visible)):
            d = mean(x, [c.gid(0, f, OBJECT) for f in frames]) - mean(x, [c.gid(0, f, BACKGROUND) for f in frames])
            write[key].append(round(cos(d, target), 3))
    case["write18"] = write

    # spatial strip: where the hidden-frame object (frame QUERY_FRAME) looks in the input, at block 18, step 10
    maps = c.array("maps")
    si = c.steps["maps"].index(STEP)
    bi = c.blocks["maps"].index(BLOCK)
    g = c.gid(0, QUERY_FRAME, OBJECT)
    avg = np.asarray(maps[si, bi, g, F:], np.float64)                       # (21, 30, 52) x uniform
    hm = c.array("head_maps")
    hsi = c.steps["head_maps"].index(STEP)
    hmg = [int(x) for x in np.load(OUT + uid + "_s0/logs.npz")["attn_groups_head_map_groups"]]
    per_head = np.asarray(hm[hsi, bi, hmg.index(g)], np.float64)            # (12, 21, 30, 52)
    case["maps"] = {"avg": [quantize(avg[t]) for t in STRIP]}
    for h in HEADS:
        case["maps"][f"h{h}"] = [quantize(per_head[h, t]) for t in STRIP]
    case["mapMax"] = {k: float(np.max(avg[STRIP])) if k == "avg" else float(np.max(per_head[int(k[1:]), STRIP]))
                      for k in case["maps"]}
    gen_obj, inp_obj = c.object_grids()
    case["inputObject"] = [bits(inp_obj[t]) for t in STRIP]
    case["queryObject"] = bits(gen_obj[QUERY_FRAME])

    src = frames_as_model_sees(MEDIA + uid + "/source.mp4")
    ref = frames_as_model_sees(MEDIA + uid + "/reference.mp4")
    gen = frames_as_model_sees(OUT + uid + "_s0/video.mp4")
    case["inputFrames"] = [jpeg(src[video_frame(t)]) for t in STRIP]
    first_hidden_video = video_frame(c.hidden[0])
    shown = [0, 40, first_hidden_video, 80]
    case["outputFrames"] = {"frames": shown, "generated": [jpeg(gen[i]) for i in shown],
                            "reference": [jpeg(ref[i]) for i in shown]}
    case["queryFrames"] = {"video": video_frame(QUERY_FRAME), "generated": jpeg(gen[video_frame(QUERY_FRAME)]),
                           "reference": jpeg(ref[video_frame(QUERY_FRAME)])}
    data["cases"][name] = case
    print(name, "done; map max avg", round(case["mapMax"]["avg"], 1))

out = sys.argv[1] if len(sys.argv) > 1 else str(_paths.SITE / "data.json")
with open(out, "w") as fh:
    json.dump(data, fh, separators=(",", ":"))
print("wrote", out)
