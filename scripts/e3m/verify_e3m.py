"""Independent check of the E3M analysis: does not import vmem.analysis.e3m.

Part A - data integrity and cross-checks between arrays saved separately.
Part B - headline numbers recomputed with separate code.
Part C - robustness of the claims (value weighting, temporal confound in P, per-frame vs pooled).
"""

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np
import pandas as pd

from vmem.data.inputs import load_mask  # noqa: E402
from vmem.data.tokens import (  # noqa: E402
    TokenGrid,
    latent_frames_from_video_frames,
    mask_to_token_grid,
    parse_frame_ranges,
    token_groups,
)

OUT = str(_paths.OUT) + "/"
MEDIA = str(_paths.MEDIA / "static") + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
HIDDEN_VIDEO_FRAMES = {"kept": "64-80", "lost": "60-80"}       # dev.csv
GRID = TokenGrid()
F, Hh, Ww, PF = GRID.f, GRID.h, GRID.w, GRID.h * GRID.w
N = 2 * F * PF
DEC = [0, 5, 10, 15, 20]


def load(name):
    d = OUT + CASES[name] + "_s0/"
    z = np.load(d + "logs.npz")
    idx = {k: z[k] for k in z.files if k.startswith("attn_groups")}
    arr = {k: np.load(d + f"attn_groups_{k}.npy", mmap_mode="r")
           for k in ("mass", "value_mass", "maps", "head_maps", "residual", "attention_write")}
    return idx, arr


def gid(video, frame, kind):
    return (video * F + frame) * 3 + kind


res = {}
for name in CASES:
    idx, arr = load(name)
    tg = idx["attn_groups_token_group"].astype(int)
    sizes = np.bincount(tg, minlength=6 * F)
    qc = idx["attn_groups_query_counts"]
    print(f"\n================ {name}: {CASES[name]}")

    # ---------------- A1. groups recomputed from the case media
    ref = mask_to_token_grid(load_mask(MEDIA + CASES[name] + "/reference_mask.npz", GRID), GRID)
    src = mask_to_token_grid(load_mask(MEDIA + CASES[name] + "/source_mask.npz", GRID), GRID)
    again = token_groups(ref, src, GRID, near_radius=int(idx["attn_groups_near_radius"]))
    print("A1 token groups equal to a recomputation from the masks:", np.array_equal(again, tg))
    hidden = sorted(int(g) // 3 for g in idx["attn_groups_head_map_groups"])
    lat = latent_frames_from_video_frames(parse_frame_ranges(HIDDEN_VIDEO_FRAMES[name]), GRID)
    print("A1 hidden latent frames", hidden, "| from dev.csv", list(lat), "| all with generated object:",
          all(sizes[gid(0, f, 0)] > 0 for f in lat))
    print("A1 object tokens: generated", int(sizes[0:3 * F:3].sum()), "input", int(sizes[3 * F::3].sum()),
          "| per hidden frame (generated):", [int(sizes[gid(0, f, 0)]) for f in hidden])

    # ---------------- A2. masses: rows sum to 1, NaN exactly where a query group has no queries
    m = arr["mass"]
    steps_m = list(idx["attn_groups_masses_steps"])
    worst, nan_ok, empty_cols = 0.0, True, 0.0
    for i in range(m.shape[0]):
        x = np.asarray(m[i], dtype=np.float64)
        rs = x.sum(-1)
        nanrow = np.isnan(rs).all(axis=(0, 1))
        nan_ok &= np.array_equal(nanrow, qc == 0)
        worst = max(worst, np.abs(rs[..., qc > 0] - 1).max())
        empty_cols = max(empty_cols, np.nan_to_num(x[..., sizes == 0]).max())
    print(f"A2 mass: {m.shape}, max |row sum - 1| = {worst:.2e}; NaN rows exactly the empty query groups: {nan_ok};"
          f" max mass on empty key groups = {empty_cols:.1e}")
    vm = arr["value_mass"]
    vx = np.asarray(vm[3], dtype=np.float64)
    print("A2 value_mass finite where mass is, non-negative:",
          bool(np.isfinite(vx[..., qc > 0, :]).all() and (vx[..., qc > 0, :] >= 0).all()))

    # ---------------- A3. maps (B1) against masses (A): head-mean mass to each key group == map summed over its tokens
    maps = arr["maps"]
    scale = float(idx["attn_groups_scale"])
    steps_b = list(idx["attn_groups_maps_steps"])
    worst_sum, worst_x = 0.0, 0.0
    onehot = np.zeros((N, 6 * F))
    onehot[np.arange(N), tg] = 1
    for si, s in enumerate(steps_b):
        mi = steps_m.index(s)
        for b in range(0, 30, 3):
            mp = np.asarray(maps[si, b], dtype=np.float64).reshape(3 * F, N) / scale     # (63, keys)
            have = qc[:3 * F] > 0
            worst_sum = max(worst_sum, np.abs(mp[have].sum(1) - 1).max())
            from_maps = mp[have] @ onehot                                                # (groups, 126)
            from_mass = np.asarray(m[mi, b], dtype=np.float64).mean(0)[:3 * F][have]
            worst_x = max(worst_x, np.abs(from_maps - from_mass).max())
    print(f"A3 maps: each generated group's map sums to 1 (max err {worst_sum:.1e}); "
          f"maps vs masses, max |diff| over 11 steps x 10 blocks x 126 key groups = {worst_x:.1e}")

    # ---------------- A4. head maps (B2) against masses, per head
    hm = arr["head_maps"]
    steps_h = list(idx["attn_groups_head_maps_steps"])
    hmg = list(idx["attn_groups_head_map_groups"])
    worst_h = 0.0
    inp_obj_tok = (tg[F * PF:] % 3 == 0)
    for si, s in enumerate(steps_h):
        mi = steps_m.index(s)
        for b in (0, 9, 18, 27):
            h = np.asarray(hm[si, b], dtype=np.float64).reshape(len(hmg), 12, F * PF) / scale
            for k, g in enumerate(hmg):
                a = h[k][:, inp_obj_tok].sum(-1)
                bm = np.asarray(m[mi, b, :, g, :], dtype=np.float64)[:, 3 * F::3].sum(-1)
                worst_h = max(worst_h, np.abs(a - bm).max())
    print(f"A4 head maps vs per-head masses (input object), max |diff| = {worst_h:.1e}")

    # ---------------- B. headline numbers, recomputed
    inp_obj = [gid(1, t, 0) for t in range(F) if sizes[gid(1, t, 0)] > 0]
    R = np.zeros((len(DEC), 30))
    for k, s in enumerate(DEC):
        x = np.asarray(m[steps_m.index(s)], dtype=np.float64).mean(1)          # head mean, (30, 126, 126)
        to = x[:, :, inp_obj].sum(-1)
        R[k] = to[:, [gid(0, f, 0) for f in hidden]].mean(1) / to[:, [gid(0, f, 2) for f in hidden]].mean(1)

    inp_grid = (tg[F * PF:].reshape(F, Hh, Ww) % 3 == 0)
    gen_grid = (tg[:F * PF].reshape(F, Hh, Ww) % 3 == 0)
    moves = inp_grid.any(0) & ~inp_grid.all(0)
    last_vis = max(t for t in range(F) if inp_grid[t].any())

    # The case's arrays are bound as defaults: pmr is stored and called after the loop has moved on to the next
    # case, and a plain closure would then read that case's arrays (the bug behind a wrong check on 28 Oct).
    def pmr(si, b, early_only=False, per_frame=False, maps=maps, hidden=hidden, gen_grid=gen_grid,
            inp_grid=inp_grid, moves=moves, last_vis=last_vis):
        ratios, sp, cp, sa, ca = [], 0.0, 0, 0.0, 0
        for f in hidden:
            spot = gen_grid[f] & moves
            att = np.asarray(maps[si, b, gid(0, f, 0), F:], dtype=np.float64)
            pres = spot[None] & inp_grid
            absn = spot[None] & ~inp_grid
            if early_only:
                absn[last_vis + 1:] = False
            if pres.sum() and absn.sum():
                ratios.append(att[pres].mean() / att[absn].mean())
            sp, cp, sa, ca = sp + att[pres].sum(), cp + pres.sum(), sa + att[absn].sum(), ca + absn.sum()
        return (np.mean(ratios) if per_frame else (sp / cp) / (sa / ca)), cp, ca

    P = np.array([[pmr(steps_b.index(s), b)[0] for b in range(30)] for s in DEC])
    _, cp, ca = pmr(steps_b.index(10), 18)
    res[name] = dict(R=R, P=P, sizes=sizes, hidden=hidden, idx=idx, arr=arr, tg=tg, inp_obj=inp_obj, pmr=pmr,
                     steps_m=steps_m, steps_b=steps_b, qc=qc)
    print("B  R (step 10) blocks 15/18/22:", np.round(R[2, [15, 18, 22]], 2), "| P (step 10) blocks 15/18/22:",
          np.round(P[2, [15, 18, 22]], 2), f"| P uses {int(cp)} object-present and {int(ca)} object-absent tokens")

# ---------------- B. the decision rule, recomputed
k, lo = res["kept"], res["lost"]
ok = (k["R"] >= 2) & (k["P"] > 1)
met = ok & (lo["R"] < k["R"])
strict = (ok.sum(0) >= 3) & ~(ok & ~(lo["R"] < k["R"])).any(0)
print("\nB decision rule recomputed: retrieving", list(np.flatnonzero(met.sum(0) >= 3)), "| strict",
      list(np.flatnonzero(strict)))
d = pd.read_csv(_paths.ANALYSIS / "decision.csv")
print("B matches decision.csv:", list(np.flatnonzero(met.sum(0) >= 3)) == d.block[d.retrieving].tolist(),
      list(np.flatnonzero(strict)) == d.block[d.strict].tolist())
prim = pd.read_csv(_paths.ANALYSIS / "primary.csv")
for name in CASES:
    t = prim[(prim.case == name) & prim.step.isin(DEC)]
    Rt = t.pivot(index="step", columns="block", values="R").loc[DEC].to_numpy()
    Pt = t.pivot(index="step", columns="block", values="P").loc[DEC].to_numpy()
    print(f"B {name}: max |R - primary.csv| = {np.abs(Rt - res[name]['R']).max():.1e}, "
          f"max |P - primary.csv| = {np.nanmax(np.abs(Pt - res[name]['P'])):.1e}")

# ---------------- C. robustness
print("\n================ robustness")
for name in CASES:
    c = res[name]
    vm, m = c["arr"]["value_mass"], c["arr"]["mass"]
    hid = c["hidden"]
    si = c["steps_m"].index(10)
    x = np.asarray(vm[si], dtype=np.float64).mean(1)
    to = x[:, :, c["inp_obj"]].sum(-1)
    Rv = to[:, [gid(0, f, 0) for f in hid]].mean(1) / to[:, [gid(0, f, 2) for f in hid]].mean(1)
    print(f"C {name}: value-weighted R (step 10) blocks 15/18/22: {np.round(Rv[[15, 18, 22]], 2)}; "
          f"median over blocks 2-29: {np.median(Rv[2:]):.2f} (attention-only: {np.median(c['R'][2, 2:]):.2f})")
    sb = c["steps_b"].index(10)
    early = np.array([c["pmr"](sb, b, early_only=True)[0] for b in range(30)])
    perf = np.array([c["pmr"](sb, b, per_frame=True)[0] for b in range(30)])
    print(f"C {name}: P (step 10) median over blocks 2-29 pooled {np.median(c['P'][2, 2:]):.2f} | mean of per-frame "
          f"ratios {np.median(perf[2:]):.2f} | absent tokens only from frames <= last visible frame "
          f"{np.nanmedian(early[2:]):.2f}; block 18: {c['P'][2, 18]:.2f} / {perf[18]:.2f} / {early[18]:.2f}")
    # localization, recomputed: enrichment of the input object for hidden vs visible generated-object queries
    sizes = c["sizes"]
    share = sizes[c["inp_obj"]].sum() / sizes.sum()
    x = np.asarray(m[si], dtype=np.float64).mean(1)
    vis = [f for f in range(F) if sizes[gid(1, f, 0)] > 0 and f not in hid and sizes[gid(0, f, 0)] > 0]
    eh = np.nanmean(x[:, [gid(0, f, 0) for f in hid]][:, :, c["inp_obj"]].sum(-1), 1) / share
    ev = np.nanmean(x[:, [gid(0, f, 0) for f in vis]][:, :, c["inp_obj"]].sum(-1), 1) / share
    print(f"C {name}: input-object enrichment at step 10, median blocks 2-27: hidden {np.median(eh[2:28]):.2f}, "
          f"visible {np.median(ev[2:28]):.2f}; block 18: hidden {eh[18]:.2f}, visible {ev[18]:.2f}; "
          f"input object share of all tokens {share:.4f}")
    # block 18's lead: rank of block 18 by R and by direct-path enrichment at each decision step
    ranks = [int((-c["R"][k]).argsort().tolist().index(18)) + 1 for k in range(len(DEC))]
    print(f"C {name}: rank of block 18 by R at steps {DEC}: {ranks}")
r = res["kept"]["sizes"], res["lost"]["sizes"]
print("\nC object size, lost / kept: generated", round(r[1][0:3 * F:3].sum() / r[0][0:3 * F:3].sum(), 2),
      "| input", round(r[1][3 * F::3].sum() / r[0][3 * F::3].sum(), 2))
