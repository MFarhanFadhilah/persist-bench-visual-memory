"""Data for the findings page: one figure per claim. Reads the saved arrays and the JSON written by
looking_back.py and frame_matrix.py; frames as the model saw them."""
import base64
import io
import json
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np
from PIL import Image

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402
from vmem.data.inputs import load_source_video  # noqa: E402
from vmem.data.tokens import TokenGrid  # noqa: E402

OUT = str(_paths.OUT) + "/"
MEDIA = str(_paths.MEDIA / "static") + "/"
AN = _paths.ANALYSIS
DEST = Path(sys.argv[1])
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
STRIP = {"kept": [0, 2, 4, 6, 8, 10, 12], "lost": [0, 3, 6, 9, 12, 15, 18]}
QF, BLOCK, STEP = 18, 18, 10
G = TokenGrid()
F, H, W = 21, 30, 52


def frames(path):
    v = load_source_video(path, G)
    return ((v.permute(1, 2, 3, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)


def jpeg(img, size=(208, 120), q=72):
    buf = io.BytesIO()
    Image.fromarray(img).resize(size, Image.BILINEAR).save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def quantize(v):
    b = np.clip(np.round(100 + 40 * np.log10(np.maximum(v, 1e-4))), 0, 255).astype(np.uint8)
    return base64.b64encode(b.tobytes()).decode()


def bits(m):
    return base64.b64encode(np.packbits(m.reshape(-1).astype(bool)).tobytes()).decode()


def follow(maps_sb, c, kind, inp_obj, pairs):
    """Same-frame vs other-frame object positions (input side), averaged over the hidden frames' queries."""
    rr = []
    for f in c.hidden:
        g = c.gid(0, f, kind)
        if c.sizes[g] == 0:
            continue
        x = np.asarray(maps_sb[g, F:], np.float64)
        a = x / x.reshape(F, -1).sum(1)[:, None, None]
        enr = lambda t, m: a[t][m].sum() / (m.sum() / (H * W))  # noqa: B023 - used within the same iteration
        rr.append(np.mean([enr(t, inp_obj[t]) for t, _ in pairs]) / np.mean([enr(t, inp_obj[u]) for t, u in pairs]))
    return float(np.mean(rr))


lb = json.load(open(AN / "looking_back.json"))
fm = json.load(open(AN / "frame_matrix.json"))
data = {"strip": STRIP, "queryFrame": QF, "block": BLOCK, "step": STEP, "cases": {}, "matrixSteps": fm["steps"],
        "matrixBlocks": fm["blocks"]}
for name, uid in CASES.items():
    c = Clip.load(OUT + uid + "_s0")
    gen_obj, inp_obj = c.object_grids()
    vis = [t for t in c.input_visible if inp_obj[t].sum() >= 4]
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    pairs = [(t, u) for t in vis for u in vis if t != u and iou(inp_obj[t], inp_obj[u]) < 0.2]
    maps = c.array("maps")
    steps = c.steps["maps"]
    case = {"uid": uid, "hidden": c.hidden, "inputVisible": vis}
    # following score by block (step 10) and by step (block 18, and median of blocks 15-25), object and background
    case["followByBlock"] = {k: [follow(maps[steps.index(STEP), b], c, kind, inp_obj, pairs) for b in range(30)]
                             for k, kind in (("object", OBJECT), ("background", BACKGROUND))}
    by_step = {"object18": [], "objectMid": [], "background18": []}
    for s in steps:
        si = steps.index(s)
        by_step["object18"].append(follow(maps[si, BLOCK], c, OBJECT, inp_obj, pairs))
        by_step["background18"].append(follow(maps[si, BLOCK], c, BACKGROUND, inp_obj, pairs))
        by_step["objectMid"].append(float(np.median([follow(maps[si, b], c, OBJECT, inp_obj, pairs) for b in range(15, 26)])))
    case["followByStep"], case["steps"] = by_step, steps
    # strips: hidden frame 18, block 18, step 10, object and background queries
    si = steps.index(STEP)
    src, gen, ref = (frames(MEDIA + uid + "/source.mp4"), frames(OUT + uid + "_s0/video.mp4"),
                     frames(MEDIA + uid + "/reference.mp4"))
    case["strip"] = {}
    for k, kind in (("object", OBJECT), ("background", BACKGROUND)):
        x = np.asarray(maps[si, BLOCK, c.gid(0, QF, kind), F:], np.float64)
        case["strip"][k] = [quantize(x[t]) for t in STRIP[name]]
        case["strip"][k + "Peak"] = [int(np.argmax(x[t])) for t in STRIP[name]]
        case["strip"][k + "Max"] = float(max(x[t].max() for t in STRIP[name]))
    case["stripFrames"] = [jpeg(src[0 if t == 0 else 4 * t]) for t in STRIP[name]]
    case["stripObject"] = [bits(inp_obj[t]) for t in STRIP[name]]
    tg = c.token_group[:F * H * W].reshape(F, H, W)
    case["queryMasks"] = {"object": bits(tg[QF] == c.gid(0, QF, OBJECT)), "background": bits(tg[QF] == c.gid(0, QF, BACKGROUND))}
    case["queryFrame"] = jpeg(ref[4 * QF])
    # outputs: input / generated / reference at six frames
    shown = [0, 16, 32, 48, 64, 80]
    case["views"] = {"frames": shown, "input": [jpeg(src[t]) for t in shown], "generated": [jpeg(gen[t]) for t in shown],
                     "reference": [jpeg(ref[t]) for t in shown]}
    # where the hidden-frame object's attention goes (step 10), and the per-head picture
    L = lb[name]
    sidx = L["steps"].index(STEP)
    case["destinations"] = {"names": L["destinations"], "uniform": L["uniform"],
                            "object": np.array(L["share"]["object"])[sidx].tolist(),
                            "background": np.array(L["share"]["background"])[sidx].tolist()}
    # per head: attention on the input object (x area) and following, step 10
    hm = c.array("head_maps")
    hsi = c.steps["head_maps"].index(STEP)
    hmg = [int(g) for g in np.load(str(c.path / "logs.npz"))["attn_groups_head_map_groups"]]
    on, tr = np.zeros((30, 12)), np.zeros((30, 12))
    for b in range(30):
        x = np.nan_to_num(np.stack([np.asarray(hm[hsi, b, hmg.index(c.gid(0, f, OBJECT))], np.float64) for f in c.hidden])).mean(0)
        for h in range(12):
            a = x[h] / np.maximum(x[h].reshape(F, -1).sum(1)[:, None, None], 1e-12)
            enr = lambda t, m: a[t][m].sum() / (m.sum() / (H * W))  # noqa: B023 - used within the same iteration
            on[b, h] = np.mean([enr(t, inp_obj[t]) for t in vis])
            mm = np.mean([enr(t, inp_obj[u]) for t, u in pairs])
            tr[b, h] = np.mean([enr(t, inp_obj[t]) for t, _ in pairs]) / mm if mm > 1e-3 else np.nan
    case["heads"] = {"onObject": np.round(on, 2).tolist(), "follow": np.round(np.nan_to_num(tr, nan=-1), 2).tolist()}
    # generated frame x input frame matrices
    M = fm["cases"][name]
    case["matrix"] = {"frame": M["frame"], "onObject": M["onObject"]}
    data["cases"][name] = case
    print(name, "done")
def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


DEST.write_text(json.dumps(clean(data), separators=(",", ":"), allow_nan=False))
print("wrote", DEST, round(DEST.stat().st_size / 1e6, 2), "MB")
