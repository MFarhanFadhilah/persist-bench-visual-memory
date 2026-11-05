"""Circuit-style flow, composed block by block: how the input's object reaches the hidden frames' object region.

On region-to-region attention (head-averaged, the same per-block step as vmem.analysis.e3m.rollout: half the mass kept
on the residual path), a dynamic program over the 30 blocks splits the rollout flow from a source region set to the
hidden frames' object region by the block where each path first crosses from the input video into the generated video,
and by the generated region it enters there. Sources: the input's object, and the input's background as a control.
Also scores the two-step route through the object already drawn in earlier generated frames for every pair of blocks
(input object -> earlier generated object at block b1, earlier generated object -> hidden object at a later block b2),
summed over the intermediate frames. Writes analysis/flow_paths.json.
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import numpy as np

from vmem.analysis.e3m import BACKGROUND, NEAR, OBJECT, Clip, rollout  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
STEPS = (0, 10, 20)
RESIDUAL = 0.5
ROUTES = ["hidden object (direct)", "object in earlier frames", "object, other frames", "near ring", "background"]


def attention(block_mass: np.ndarray) -> np.ndarray:
    """(G, G) head-averaged attention with rows made distributions; empty query groups get all-zero rows."""
    a = np.nan_to_num(np.asarray(block_mass, np.float64).mean(0))
    total = a.sum(1, keepdims=True)
    return np.divide(a, total, out=np.zeros_like(a), where=total > 0)


def transitions(mass_step: np.ndarray, residual: float = RESIDUAL) -> np.ndarray:
    """(blocks, G, G): residual * I + (1 - residual) * attention, rows renormalised (as in rollout)."""
    g = mass_step.shape[-1]
    out = []
    for block in mass_step:
        m = residual * np.eye(g) + (1 - residual) * attention(block)
        out.append(m / m.sum(1, keepdims=True))
    return np.stack(out)


def crossing(M: np.ndarray, source: list[int], target: list[int], inp: np.ndarray) -> np.ndarray:
    """(blocks, G): flow from the source groups to the mean target row whose path first leaves the input video at
    block c, into generated group k. Sums to the rollout entry (paths that never leave the input cannot reach a
    generated target)."""
    B, G, _ = M.shape
    down = np.zeros((B + 1, G))                       # down[c][k]: flow from group k at the input of block c to target
    down[B, target] = 1 / len(target)
    for b in range(B - 1, -1, -1):
        down[b] = down[b + 1] @ M[b]
    v = np.zeros(G)
    v[source] = 1.0                                   # source information, on paths still inside the input video
    flow = np.zeros((B, G))
    for c in range(B):
        x = M[c][:, inp] @ v[inp]
        flow[c, ~inp] = down[c + 1][~inp] * x[~inp]
        v = np.where(inp, x, 0.0)
    return flow


out = {"routes": ROUTES, "steps": list(STEPS), "residual": RESIDUAL, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(_paths.OUT / f"{uid}_s0"))
    mass, steps = c.array("mass"), c.steps["masses"]
    G, F = len(c.sizes), c.frames
    inp = np.array([g >= 3 * F for g in range(G)])
    hidden = [c.gid(0, f, OBJECT) for f in c.hidden]
    earlier = c.groups(0, c.generated_visible, OBJECT)
    route_of = {}
    for f in range(F):
        route_of[c.gid(0, f, OBJECT)] = 0 if f in c.hidden else 1 if c.gid(0, f, OBJECT) in earlier else 2
        route_of[c.gid(0, f, NEAR)], route_of[c.gid(0, f, BACKGROUND)] = 3, 4
    sources = {"object": c.groups(1, range(F), OBJECT), "background": c.groups(1, range(F), BACKGROUND)}
    share = {k: c.share(v) for k, v in sources.items()}
    case = out["cases"][name] = {"tokenShare": share, "byStep": {}}
    for step in STEPS:
        m = np.asarray(mass[steps.index(step)])
        M = transitions(m)
        roll = rollout(m, RESIDUAL)
        res = {}
        for src, groups in sources.items():
            flow = crossing(M, groups, hidden, inp)
            total = flow.sum()
            assert np.isclose(total, roll[hidden][:, groups].sum(1).mean(), rtol=1e-6), (name, step, src)
            by_route = np.zeros((len(ROUTES), M.shape[0]))
            for k in np.flatnonzero(~inp):
                by_route[route_of[k]] += flow[:, k]
            res[src] = {"total": total, "enrichment": total / share[src],
                        "byBlock": (flow.sum(1) / total).tolist(), "byRoute": (by_route.sum(1) / total).tolist(),
                        "byRouteBlock": (by_route / total).tolist()}
        # two-step route over block pairs, summed over the intermediate (earlier generated object) groups
        A = np.stack([attention(b) for b in m])                                   # (blocks, G, G)
        to_inp = A[:, earlier][:, :, sources["object"]].sum(-1)                   # (blocks, earlier): b1 edge
        from_hid = A[:, hidden][:, :, earlier].mean(1)                            # (blocks, earlier): b2 edge
        pair = from_hid @ to_inp.T                                                # [b2, b1]
        uniform = c.share(earlier) * share["object"]
        pair = np.where(np.arange(30)[:, None] > np.arange(30)[None, :], pair / uniform, np.nan)
        direct = A[:, hidden][:, :, sources["object"]].sum(-1).mean(1) / share["object"]
        res["pairs"] = [[None if np.isnan(x) else float(x) for x in row] for row in pair]
        res["direct"] = direct.tolist()
        case["byStep"][step] = res
        o, b = res["object"], res["background"]
        top = np.argsort(o["byBlock"])[::-1][:5]
        i, j = np.unravel_index(np.nanargmax(pair), pair.shape)
        print(f"{name} step {step:2d}: object flow {o['enrichment']:.2f}x its share, background {b['enrichment']:.2f}x | "
              f"object crosses most at blocks {list(top)} ({sum(o['byBlock'][t] for t in top):.0%}); "
              f"routes " + ", ".join(f"{r} {v:.0%}" for r, v in zip(ROUTES, o["byRoute"])) +
              " | background routes " + ", ".join(f"{v:.0%}" for v in b["byRoute"]) +
              f" | best block pair b1 {j} -> b2 {i}: {pair[i, j]:.1f}x; best direct block {int(np.argmax(direct))}: {direct.max():.1f}x")
(_paths.ANALYSIS / "flow_paths.json").write_text(json.dumps(out, separators=(",", ":")))
