"""E3R: where the input object's information goes, token by token - kept against lost, block by block.

From E3R's per-token key maps (one hop: every token's attention on the input's object, x an average token) and hop
maps (the marker carried through the blocks: the mass that reached each token in exactly k hops, averaged over the
choices of k blocks, x the seed's share of the tokens), for the two E3M cases and the two E3S candidates:

1. one hop by block: the mean map value in each region (the generated hidden frames' object footprint and rest, the
   visible generated object and rest, the input object / near ring / background) - the per-token form of E3M's masses;
2. the rollout by block, R(n) = sum_k C(n, k) / 2^n T_k(n) (+ the seed, k = 0): the 0.5-residual rollout from the
   input object after n blocks, per token, so each block's arrival into the hidden object is the difference;
3. the hop-count profile after the last block: the hidden object's value at exactly k hops, and the two-hop split by
   the region the first hop landed in;
4. localisation inside the hidden frames: how much of the hidden frames' mass sits in the object footprint (as x the
   footprint's share of the hidden frames' tokens), where the top 1% of tokens are, and the distance from the mass
   centre to the footprint centre, per frame; the one-hop map at the retrieving block and the rollout at the end;
5. which input frame's object the hidden object reads (the per-frame key sets): share on the first three input
   frames and on the last three frames that show the object, and the centre of mass over input frames, by block.

Writes analysis/e3r_flow.json and prints the tables.
"""
import json
from math import comb

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "Ll9U": "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "YMZw": "Howto_Style_YMZwrwxbEsA_0000002_obj_0001"}
OUT = _paths.RESULTS / "outputs" / "E3R" / "baseline"
STEPS = (0, 10, 30)
REGIONS = ["hid obj", "hid rest", "vis obj", "vis rest", "in obj", "in near", "in bg"]
VIA = ["via vis gen obj", "via hid gen obj", "via gen rest", "via in obj", "via in rest"]
START, LAST = 3, 3


def regions(c: Clip, hidden: list[int]) -> dict[str, np.ndarray]:
    F, tg = c.frames, c.token_group
    video, frame, kind = tg // (3 * F), (tg // 3) % F, tg % 3
    hid = np.isin(frame, hidden)
    gen, inp = video == 0, video == 1
    return {"hid obj": gen & hid & (kind == 0), "hid rest": gen & hid & (kind != 0),
            "vis obj": gen & ~hid & (kind == 0), "vis rest": gen & ~hid & (kind != 0),
            "in obj": inp & (kind == 0), "in near": inp & (kind == 1), "in bg": inp & (kind == 2)}


def region_means(v: np.ndarray, R: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: float(np.nanmean(v[m])) if m.any() else float("nan") for k, m in R.items()}


def rollout(T: np.ndarray, seed: np.ndarray, n: int) -> np.ndarray:
    """0.5-residual rollout after n blocks from the stored T_1..T_K (hops axis first); seed in the same units."""
    w = np.array([comb(n, k) / 2 ** n for k in range(0, n + 1)])
    return w[0] * seed + np.tensordot(w[1:], T[:n], axes=(0, 0))


def localisation(v: np.ndarray, c: Clip, hidden: list[int], footprint: np.ndarray) -> dict:
    """Inside the hidden frames: footprint enrichment, where the top 1% tokens sit, centre distance (tokens)."""
    F, h, w = c.frames, c.height, c.width
    grid = v[:F * h * w].reshape(F, h, w)
    tg = c.token_group[:F * h * w].reshape(F, h, w) % 3
    enrich, top, dist = [], {"obj": 0, "near": 0, "bg": 0}, []
    ys, xs = np.mgrid[0:h, 0:w]
    for f in hidden:
        g, fp = np.nan_to_num(grid[f].astype(np.float64)), footprint[f]
        if not fp.any() or g.sum() <= 0:
            continue
        enrich.append(g[fp].sum() / g.sum() / (fp.mean()))
        thr = np.quantile(g, 0.99)
        sel = g >= thr
        for name, k in (("obj", 0), ("near", 1), ("bg", 2)):
            top[name] += int((sel & (tg[f] == k)).sum())
        cy, cx = (g * ys).sum() / g.sum(), (g * xs).sum() / g.sum()
        dist.append(float(np.hypot(cy - ys[fp].mean(), cx - xs[fp].mean())))
    n = sum(top.values()) or 1
    return {"footprint_x": float(np.mean(enrich)), "top1pct": {k: v / n for k, v in top.items()},
            "centre_dist": float(np.mean(dist))}


out = {"steps": list(STEPS), "regions": REGIONS, "via": VIA, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(OUT / f"{uid}_s0"))
    with np.load(c.path / "logs.npz") as z:
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
        set_sizes = z["attn_groups_key_set_sizes"]
    F, h, w, S = c.frames, c.height, c.width, len(c.token_group)
    R = regions(c, hidden)
    seed = R["in obj"].astype(np.float64) * S / R["in obj"].sum()
    gen_obj, _ = c.object_grids()
    km, hm = c.array("key_maps"), c.array("hop_maps")
    visible = [f for f in range(F) if set_sizes[1 + f] > 0]
    case = out["cases"][name] = {"hidden": hidden, "input_visible": visible, "byStep": {}}
    print(f"\n===== {name} ({uid}); hidden latent frames {hidden}, input shows the object in {visible}")
    for step in STEPS:
        si = c.steps["key_maps"].index(step)
        K = np.asarray(km[si], np.float32).reshape(30, 22, S)          # (block, set, token)
        H = np.asarray(hm[si], np.float32).reshape(30, 35, S)          # (block, hop/via, token)
        res = case["byStep"][str(step)] = {}
        # 1. one hop by block
        one = [region_means(K[b, 0], R) for b in range(30)]
        res["one_hop"] = one
        # 2. rollout by block
        roll = [region_means(rollout(H[b, :30], seed, b + 1), R) for b in range(30)]
        res["rollout"] = roll
        # 3. hop-count profile after block 29 (and the via split, every block, hidden object)
        prof = [float(np.nanmean(H[29, k][R["hid obj"]])) for k in range(30)]
        via = [[float(np.nanmean(H[b, 30 + j][R["hid obj"]])) if b >= 1 else float("nan") for j in range(5)]
               for b in range(30)]
        res["hops_end"], res["via_hid_obj"] = prof, via
        # 4. localisation inside the hidden frames
        best = int(np.argmax([o["hid obj"] for o in one]))
        res["localisation"] = {"one_hop_block": best,
                               "one_hop": localisation(K[best, 0], c, hidden, gen_obj),
                               "rollout_end": localisation(rollout(H[29, :30], seed, 30), c, hidden, gen_obj)}
        # 5. which input frame the hidden object reads: per-frame key sets -> mass share per input frame
        frames = []
        for b in range(30):
            m = np.array([np.nanmean(K[b, 1 + f][R["hid obj"]]) * set_sizes[1 + f] for f in visible])
            share = m / m.sum()
            com = float((share * np.array(visible)).sum())
            frames.append({"start": float(share[:START].sum()), "last": float(share[-LAST:].sum()), "com": com})
        res["input_frames"] = frames

        # ---- print
        print(f"\n-- step {step}: one hop (key map x even) | rollout after the block (x even)")
        print("blk | " + " ".join(f"{r:>8}" for r in REGIONS) + " | " + " ".join(f"{r:>8}" for r in REGIONS)
              + " | arrival hid obj | start/last/com")
        prev = 0.0
        for b in range(30):
            o, r, fr = one[b], roll[b], frames[b]
            arr = r["hid obj"] - prev
            prev = r["hid obj"]
            print(f"{b:3d} | " + " ".join(f"{o[k]:8.2f}" for k in REGIONS) + " | "
                  + " ".join(f"{r[k]:8.2f}" for k in REGIONS) + f" | {arr:+8.3f}        | "
                  f"{fr['start']:.2f} {fr['last']:.2f} {fr['com']:5.1f}")
        print("hidden object after block 29, exactly k hops (x even): "
              + " ".join(f"{k + 1}:{prof[k]:.2f}" for k in range(0, 30, 1) if k < 8 or k in (11, 15, 19, 29)))
        v29 = via[29]
        print("two-hop split at block 29 (hidden object): " + ", ".join(f"{VIA[j]} {v29[j]:.2f}" for j in range(5)))
        loc = res["localisation"]
        for key, lab in (("one_hop", f"one hop at block {best}"), ("rollout_end", "rollout after block 29")):
            L = loc[key]
            print(f"localisation, {lab}: footprint x{L['footprint_x']:.2f} of even; top-1% tokens in "
                  f"obj {L['top1pct']['obj']:.2f} near {L['top1pct']['near']:.2f} bg {L['top1pct']['bg']:.2f}; "
                  f"centre {L['centre_dist']:.1f} tokens from the footprint centre")

_paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
(_paths.ANALYSIS / "e3r_flow.json").write_text(json.dumps(out))
print("\nwrote", _paths.ANALYSIS / "e3r_flow.json")
