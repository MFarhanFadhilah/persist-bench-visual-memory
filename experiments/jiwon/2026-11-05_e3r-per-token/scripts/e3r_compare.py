"""Do the three failing cases fail the same way? One table per case, from the data already on disk.

Per case: the input object's path (tokens and x-centre per latent frame, from the case mask), the requested view's
footprint (reference mask), both cameras' rotation from their first pose (input_c2w / target_c2w, per latent frame),
the drawn object (the SAM2 track of the output): where it is relative to the requested position and to the input
object's position, when it leaves the requested position and when it disappears; and from E3R's per-token one-hop
maps at step 10, for the drawn object in the visible frames: how much it reads the input object at the key blocks,
and which input frame it reads (the same-time frame, the first three, the last three that show the object).
Writes analysis/e3r_compare.json and prints the tables.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": ("static", "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000"),
         "lost": ("static", "Film_Animation_vwTFMeeFads_0000017_obj_0003"),
         "Ll9U": ("dynamic", "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002"),
         "YMZw": ("dynamic", "Howto_Style_YMZwrwxbEsA_0000002_obj_0001")}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
BLOCKS = (3, 6, 10, 13, 15, 18, 22)
STEP = 10


def rotation_deg(c2w: np.ndarray) -> np.ndarray:
    """Rotation of every pose from the first, degrees."""
    R0 = c2w[0, :3, :3]
    out = []
    for M in c2w:
        R = R0.T @ M[:3, :3]
        out.append(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
    return np.array(out)


def per_latent(x: np.ndarray, F: int) -> np.ndarray:
    """One value per latent frame from per-video-frame values (frame 0, then every 4th)."""
    idx = [0] + [4 * t for t in range(1, F)]
    return x[[min(i, len(x) - 1) for i in idx]]


def centre(grid: np.ndarray, xs: np.ndarray):
    return float(xs[grid].mean()) if grid.any() else None


out = {"blocks": list(BLOCKS), "step": STEP, "cases": {}}
for name, (subset, uid) in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
        set_sizes = z["attn_groups_key_set_sizes"]
    F, h, w = c.frames, c.height, c.width
    S, P = 2 * F * h * w, F * h * w
    ref, inp = c.object_grids()
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    media = _paths.MEDIA / subset / uid
    cams = {k: per_latent(rotation_deg(np.load(media / f"{k}_c2w.npy").reshape(-1, 4, 4)), F) for k in ("input", "target")}
    trans = {k: per_latent(np.linalg.norm(np.load(media / f"{k}_c2w.npy").reshape(-1, 4, 4)[:, :3, 3]
                                          - np.load(media / f"{k}_c2w.npy").reshape(-1, 4, 4)[0, :3, 3], axis=1), F)
             for k in ("input", "target")}
    ys, xs = np.mgrid[0:h, 0:w]
    rows = []
    for f in range(F):
        a, b, i = drawn[f], ref[f], inp[f]
        rows.append({"frame": f, "hidden": f in hidden, "inObjTokens": int(i.sum()), "inObjX": centre(i, xs),
                     "refTokens": int(b.sum()), "refX": centre(b, xs), "drawnTokens": int(a.sum()), "drawnX": centre(a, xs),
                     "iouRef": float((a & b).sum() / max(1, (a | b).sum())),
                     "iouInput": float((a & i).sum() / max(1, (a | i).sum())),
                     "camInput": float(cams["input"][f]), "camTarget": float(cams["target"][f]),
                     "transInput": float(trans["input"][f]), "transTarget": float(trans["target"][f])})
    visible = [f for f in range(F) if set_sizes[1 + f] > 0]
    leave = next((f for f in range(F) if rows[f]["iouRef"] < 0.2 and f > 0), None)
    gone = next((f for f in range(F) if rows[f]["drawnTokens"] < 30), None)
    # attention: the drawn object in the visible (non-hidden) frames, step 10
    km = c.array("key_maps")
    si = c.steps["key_maps"].index(STEP)
    tg = c.token_group
    video, frame, kind = tg // (3 * F), (tg // 3) % F, tg % 3
    D = np.zeros(S, bool); D[:P] = drawn.reshape(-1)
    att = {}
    for b in BLOCKS:
        K = np.asarray(km[si, b], np.float32).reshape(22, S)
        vis_frames = [f for f in range(F) if f not in hidden and drawn[f].sum() >= 30]
        read = float(np.nanmean(K[0][D & np.isin(frame, vis_frames)]))
        same, start, last = [], [], []
        for f in vis_frames:
            m = D & (frame == f)
            mass = np.array([np.nanmean(K[1 + g][m]) * set_sizes[1 + g] for g in visible])
            share = mass / mass.sum()
            same.append(float(share[visible.index(f)]) if f in visible else np.nan)
            start.append(float(share[:3].sum())); last.append(float(share[-3:].sum()))
        att[str(b)] = {"read": read, "sameTime": float(np.nanmean(same)), "start": float(np.mean(start)),
                       "last": float(np.mean(last)), "evenSame": float(np.mean([set_sizes[1 + f] / set_sizes[0] for f in vis_frames if f in visible]))}
    out["cases"][name] = {"subset": subset, "hidden": hidden, "inputVisible": visible, "leavesRequested": leave,
                          "drawnGone": gone, "frames": rows, "attention": att}
    print(f"\n===== {name} ({subset}); input shows the object in {visible[0]}-{visible[-1]}, hidden {hidden[0]}-{hidden[-1]}; "
          f"drawn leaves the requested position (IoU<0.2) at frame {leave}, gone (<30 tokens) at frame {gone}")
    print(" f | in obj tok  x | ref tok  x | drawn tok  x | IoU ref  IoU inp | cam rot in / target | trans in / target")
    for r in rows:
        fx = lambda v: "  –  " if v is None else f"{v:5.1f}"  # noqa: E731
        print(f"{r['frame']:2d} | {r['inObjTokens']:5d} {fx(r['inObjX'])} | {r['refTokens']:4d} {fx(r['refX'])} | {r['drawnTokens']:4d} {fx(r['drawnX'])} | "
              f"{r['iouRef']:4.2f}    {r['iouInput']:4.2f}   | {r['camInput']:5.1f} / {r['camTarget']:5.1f}       | {r['transInput']:.2f} / {r['transTarget']:.2f}"
              + ("  <- hidden" if r["hidden"] else ""))
    print("drawn object, visible frames, step 10: reading of the input object (x even) | share on the same-time input frame "
          "(even share) / first three / last three")
    for b in BLOCKS:
        a = att[str(b)]
        print(f"  block {b:2d}: {a['read']:6.2f} | same {a['sameTime']:.2f} (even {a['evenSame']:.2f})  start {a['start']:.2f}  last {a['last']:.2f}")

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_compare.json").write_text(json.dumps(out))
print("\nwrote", _paths.ANALYSIS / "e3r_compare.json")
