"""Everything the E3R page shows, from the E3R clips: analysis/e3r_page.json and site/e3r/*.png.

Per case (kept, lost, and the two E3S candidates once `track_output_object.py` has tracked them):
  blocks      per step and block, the mean one-hop reading of the input object (x an average token) by the drawn
              object in the visible / hidden frames, the reference footprint in the hidden frames, the rest of the
              generated video, and the input's object / near ring / background; and the share of all the input
              object gives out that lands on each of those.
  frames      per frame and block (steps 10 and 30): the reading on the drawn object, on the reference footprint, on
              the rest; the x-centre of the frame's reading; the drawn and reference x-centres.
  hops        per step, after the last block: the hidden drawn object's mass in exactly k hops (k = 1..30), the same
              for the reference footprint, and the two-hop split by the first hop's region.
  inputFrames per block (step 10): which input frame's object the hidden drawn object reads (share on the first three
              input frames, on the last three that show the object, centre of mass).
  pooling     per block (step 10): the input object's reading of its own frame's object and of the other frames'.
  sprites     one PNG per (case, step in 0/10/30): rows = blocks, columns = generated frames 0-20 then input frames
              0-20 (30 x 52 each), the one-hop map log-encoded (0 = at most even, 255 = 2000x); and one PNG per case
              of the hop maps after block 29 at step 10 (rows k = 1..8).
  masks       the drawn and reference token grids per frame (packed bits, base64) for the viewer's outlines.
"""
import base64
import json
from pathlib import Path
from math import comb

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "Ll9U": "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "YMZw": "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
SITE = _paths.SITE / "e3r"
SPRITE_STEPS = (0, 10, 30)
FRAME_STEPS = (10, 30)
POOL_BLOCKS = (0, 1, 2, 3, 5, 10, 18, 22)
DECADES, HOP_ROWS = 3.3, 8
START, LAST = 3, 3
PRESENT = 30                                   # a frame "has" the drawn object from this many tokens


def enc(v: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(v.astype(np.float64))
    return np.where(v <= 1, 0, np.clip(np.round(1 + 254 * np.log10(np.maximum(v, 1)) / DECADES), 1, 255)).astype(np.uint8)


def packed(grid: np.ndarray) -> str:
    return base64.b64encode(np.packbits(grid.reshape(-1))).decode()


def nanmean(v: np.ndarray, m: np.ndarray) -> float:
    return float(np.nanmean(v[m])) if m.any() else float("nan")


def rollout(T: np.ndarray, seed: np.ndarray, n: int) -> np.ndarray:
    w = np.array([comb(n, k) / 2 ** n for k in range(0, n + 1)])
    return w[0] * seed + np.tensordot(w[1:], T[:n], axes=(0, 0))


SITE.mkdir(parents=True, exist_ok=True)
out = {"spriteSteps": list(SPRITE_STEPS), "frameSteps": list(FRAME_STEPS), "poolBlocks": list(POOL_BLOCKS),
       "decades": DECADES, "hopRows": HOP_ROWS, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
        set_sizes = z["attn_groups_key_set_sizes"]
    F, h, w = c.frames, c.height, c.width
    S, P = 2 * F * h * w, F * h * w
    steps = c.steps["key_maps"]
    ref, _ = c.object_grids()
    mask_file = _paths.MASKS / f"{name}.npz"
    if not mask_file.exists():
        print(f"{name}: no output track ({mask_file}); run track_output_object.py first - skipped")
        continue
    drawn = np.load(mask_file)["grid"]
    tg = c.token_group
    video, frame, kind = tg // (3 * F), (tg // 3) % F, tg % 3
    D = np.zeros(S, bool); D[:P] = drawn.reshape(-1)
    Rf = np.zeros(S, bool); Rf[:P] = ref.reshape(-1)
    present = [f for f in range(F) if drawn[f].sum() >= PRESENT]
    hid_present = [f for f in present if f in hidden]
    D_vis = D & np.isin(frame, [f for f in present if f not in hidden])
    D_hid = D & np.isin(frame, hid_present)
    R_hid = Rf & np.isin(frame, hidden) & (video == 0)
    regions = {"drawnVis": D_vis, "drawnHid": D_hid, "refHid": R_hid, "refOnly": Rf & ~D,
               "genRest": (video == 0) & ~D & ~Rf, "inObj": (video == 1) & (kind == 0),
               "inNear": (video == 1) & (kind == 1), "inBg": (video == 1) & (kind == 2)}
    shares = {"drawn": D, "refOnly": Rf & ~D, "genRest": (video == 0) & ~D & ~Rf, "inObj": regions["inObj"],
              "inNear": regions["inNear"], "inBg": regions["inBg"]}
    visible = [f for f in range(F) if set_sizes[1 + f] > 0]
    seed = regions["inObj"].astype(np.float64) * S / regions["inObj"].sum()
    km, hm = c.array("key_maps"), c.array("hop_maps")
    ys, xs = np.mgrid[0:h, 0:w]
    case = out["cases"][name] = {
        "uid": uid, "hidden": hidden, "inputVisible": visible, "present": present,
        "tokens": {"ref": ref.reshape(F, -1).sum(1).tolist(), "drawn": drawn.reshape(F, -1).sum(1).tolist(),
                   "inObj": [int(s) for s in set_sizes[1:]]},
        "xCentre": {"drawn": [float(xs[drawn[f]].mean()) if drawn[f].any() else None for f in range(F)],
                    "ref": [float(xs[ref[f]].mean()) if ref[f].any() else None for f in range(F)]},
        "masks": {"drawn": packed(drawn), "ref": packed(ref)},
        "steps": steps, "blocks": [], "shares": [], "frames": {}, "hops": {}, "inputFrames": [], "pooling": {}}
    print(f"== {name}: hidden {hidden}, drawn present in {present[0]}-{present[-1]} ({len(present)} frames)")
    for si, step in enumerate(steps):
        K = np.asarray(km[si], np.float32).reshape(30, 22, S)
        case["blocks"].append([{k: nanmean(K[b, 0], m) for k, m in regions.items()} for b in range(30)])
        tot = K[:, 0].sum(1)
        case["shares"].append([{k: float(K[b, 0][m].sum() / tot[b]) for k, m in shares.items()} for b in range(30)])
        # hops after the last block
        H29 = np.asarray(hm[si, 29], np.float32).reshape(35, S)
        case["hops"][str(step)] = {
            "drawnHid": [nanmean(H29[k], D_hid) for k in range(30)],
            "refHid": [nanmean(H29[k], R_hid) for k in range(30)],
            "viaDrawnHid": [nanmean(H29[30 + j], D_hid) for j in range(5)],
            "viaRefHid": [nanmean(H29[30 + j], R_hid) for j in range(5)]}
        if step in FRAME_STEPS:
            rows = []
            for f in range(F):
                r, d = ref[f], drawn[f]
                rest = ~(r | d)
                rec = {"drawn": [], "ref": [], "rest": [], "x": [], "topDrawn": []}
                for b in range(30):
                    g = K[b, 0, f * h * w:(f + 1) * h * w].reshape(h, w).astype(np.float64)
                    rec["drawn"].append(nanmean(g, d)); rec["ref"].append(nanmean(g, r)); rec["rest"].append(nanmean(g, rest))
                    rec["x"].append(float((g * xs).sum() / g.sum()))
                    top = g >= np.quantile(g, 0.99)
                    rec["topDrawn"].append(float((top & (d | r)).sum() / top.sum()))
                rows.append(rec)
            case["frames"][str(step)] = rows
        if step == 10:
            # which input frame the hidden drawn object reads, per block
            for b in range(30):
                m = np.array([nanmean(K[b, 1 + f], D_hid) * set_sizes[1 + f] for f in visible])
                share = m / m.sum()
                case["inputFrames"].append({"start": float(share[:START].sum()), "last": float(share[-LAST:].sum()),
                                            "com": float((share * np.array(visible)).sum())})
            # the input object pooling itself: reader frame x key frame, and the own-frame vs other-frame summary
            pool = {}
            for b in POOL_BLOCKS:
                M = np.full((F, F), np.nan)
                for fr in visible:
                    readers = (video == 1) & (frame == fr) & (kind == 0)
                    for fk in visible:
                        M[fr, fk] = nanmean(K[b, 1 + fk], readers)
                own = float(np.nanmean([M[f, f] for f in visible]))
                other = float(np.nanmean([M[f, g] for f in visible for g in visible if g != f]))
                pool[str(b)] = {"matrix": np.nan_to_num(M, nan=-1).round(2).tolist(), "own": own, "other": other}
            case["pooling"] = pool
            # rollout saturation (for the method note)
            case["rolloutHid"] = [nanmean(rollout(np.asarray(hm[si, b, :30], np.float32).reshape(30, S), seed, b + 1), D_hid)
                                  for b in range(30)]
            hop_png = np.concatenate([np.concatenate([enc(H29[k, v * P:(v + 1) * P].reshape(F, h, w)[f])
                                                      for v in range(2) for f in range(F)], 1)
                                      for k in range(HOP_ROWS)], 0)
            imageio.imwrite(SITE / f"{name}_hops_s10.png", hop_png)
        if step in SPRITE_STEPS:
            png = np.concatenate([np.concatenate([enc(K[b, 0, v * P:(v + 1) * P].reshape(F, h, w)[f])
                                                  for v in range(2) for f in range(F)], 1) for b in range(30)], 0)
            imageio.imwrite(SITE / f"{name}_key_s{step}.png", png)
        b18 = case["blocks"][-1][18]
        print(f"   step {step:2d}: block 18 drawn vis {b18['drawnVis']:.1f} hid {b18['drawnHid']:.1f} ref hid {b18['refHid']:.1f}; "
              f"hops hid drawn k=1..3 " + " ".join(f"{v:.2f}" for v in case['hops'][str(step)]['drawnHid'][:3]))

def clean(x):
    """NaN -> null, so the JSON parses in a browser."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and np.isnan(x) else x


_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_page.json").write_text(json.dumps(clean(out), separators=(",", ":")))
template = Path(__file__).with_name("e3r_template.html")
if template.exists():                          # the page: the template with the data inlined
    data = (_paths.ANALYSIS / "e3r_page.json").read_text().replace("</", "<\\/")
    (SITE / "index.html").write_text(template.read_text().replace("/*DATA*/", data))
print("wrote", _paths.ANALYSIS / "e3r_page.json", "and", SITE)
